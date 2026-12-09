#!/usr/bin/env bash
# Launch the Wan MemDual benchmark matrix from a shared VeOmni checkout.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/profile/run_memdual.sh CONFIG.yaml [launcher options] [-- benchmark/config overrides]

  --master-addr HOST    Reachable address of node 0 (or MASTER_ADDR).
  --peer USER@HOST     Start node 1 over passwordless SSH from node 0.
  --node-rank N        Node 0 or 1 when launching separately (or NODE_RANK).
  --nodes N            One or two nodes. Default: 2.
  --gpus-per-node N    Default: 8. Must be divisible by --dp-replicas for cross-node groups.
  --dp-replicas N      Number of DP replicas (default: 2 on two nodes, 1 with --single-cross-node-group).
  --single-cross-node-group
                       Put all ranks on both nodes in one Ulysses group with DP 1.
  --no-reorder-ranks   Keep default intra-node Ulysses groups (pure NVLink CP) instead of 4+4 cross-node IB groups.
  --master-port N      First rendezvous port. Default: 29500 (or MASTER_PORT).
  --modes LIST         Comma-separated modes. Default: reference modes and both DP placements for packing.
                       Use -random or -cost on packing modes for DP pairing; -sync selects sync attention.
  --nvshmem-symmetric-size SIZE
                       Heap per GPU. Default: NVSHMEM_SYMMETRIC_SIZE or 8G.
  --ib-rails N|all     Use all or the first N active InfiniBand ports on each node for NCCL and NVSHMEM.
  --calibrate-link ib  Measure effective cross-node InfiniBand bandwidth in place of training.
  --profile-boundary   Profile bs=1 vs bs=2 step runtimes to calibrate long_boundary and R(s).
  --qfirst-ablation    Run operator-level Q-First vs. KV-First forward/backward ablation.
  --operator-breakdown Profile full DiT block operator-level runtime & All-to-All share breakdown.
  --out-dir DIR        Logs and JSON results. Default: result/single in the checkout.
  --python PATH        Python executable in the training environment on both nodes.
  -h, --help           Show this help.

Example on node 0:
  bash scripts/profile/run_memdual.sh wan.yaml --master-addr 10.0.0.1 \
    --peer user@10.0.0.2 -- --benchmark.steps 20
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
config=$1
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
script_path="$script_dir/run_memdual.sh"
cd -- "$script_dir/../.."

nodes=2
gpus=8
dp_replicas_arg=
single_cross_node_group=0
no_reorder_ranks=0
node_rank=${NODE_RANK:-0}
master_addr=${MASTER_ADDR:-}
master_port=${MASTER_PORT:-29500}
modes=
nvshmem_symmetric_size=${NVSHMEM_SYMMETRIC_SIZE:-8G}
out_dir=result/single
python_bin=$(command -v python || true)
peer=
ib_rails=
calibrate_link=
profile_boundary=0
qfirst_ablation=0
operator_breakdown=0
while (($#)); do
    case "$1" in
        --master-addr|--peer|--node-rank|--nodes|--gpus-per-node|--dp-replicas|--master-port|--modes|--out-dir|--ib-rails|--calibrate-link|--python|--nvshmem-symmetric-size)
            [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1."
            case "$1" in
                --master-addr) master_addr=$2 ;;
                --peer) peer=$2 ;;
                --ib-rails) ib_rails=$2 ;;
                --calibrate-link) calibrate_link=$2 ;;
                --node-rank) node_rank=$2 ;;
                --nodes) nodes=$2 ;;
                --gpus-per-node) gpus=$2 ;;
                --dp-replicas) dp_replicas_arg=$2 ;;
                --master-port) master_port=$2 ;;
                --modes) modes=$2 ;;
                --nvshmem-symmetric-size) nvshmem_symmetric_size=$2 ;;
                --out-dir) out_dir=$2 ;;
                --python) python_bin=$2 ;;
            esac
            shift 2
            ;;
        --single-cross-node-group) single_cross_node_group=1; shift ;;
        --no-reorder-ranks) no_reorder_ranks=1; shift ;;
        --profile-boundary) profile_boundary=1; shift ;;
        --qfirst-ablation) qfirst_ablation=1; shift ;;
        --operator-breakdown) operator_breakdown=1; shift ;;
        --) shift; break ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown launcher option $1. Put training overrides after --." ;;
    esac
done
overrides=("$@")

[[ $nodes =~ ^[12]$ && $gpus =~ ^[1-9][0-9]*$ && $node_rank =~ ^[01]$ ]] ||
    fail "Invalid nodes, GPUs per node, or node rank."
((node_rank < nodes)) || fail "Node rank must be smaller than the number of nodes."
[[ $master_port =~ ^[1-9][0-9]{0,4}$ ]] || fail "Invalid rendezvous port."
[[ -f $config ]] || fail "Missing training config: $config"
[[ -n $python_bin && -x $python_bin ]] || fail "Activate the training environment or pass --python /path/to/python."
[[ -z $dp_replicas_arg || $dp_replicas_arg =~ ^[1-9][0-9]*$ ]] || fail "Invalid --dp-replicas: $dp_replicas_arg"
topology=()
if ((nodes == 2)); then
    [[ -n $master_addr ]] || fail "Set --master-addr to the reachable address of node 0."
    if ((single_cross_node_group)); then
        [[ -z $dp_replicas_arg || $dp_replicas_arg -eq 1 ]] ||
            fail "Cannot combine --single-cross-node-group with --dp-replicas != 1."
        dp_replicas=1
    else
        dp_replicas=${dp_replicas_arg:-2}
        if ((no_reorder_ranks)); then
            (((nodes * gpus) % dp_replicas == 0)) ||
                fail "Total GPUs ($((nodes * gpus))) must be divisible by --dp-replicas ($dp_replicas)."
        else
            ((gpus % dp_replicas == 0)) ||
                fail "Cross-node Ulysses groups require --gpus-per-node ($gpus) divisible by --dp-replicas ($dp_replicas)."
        fi
    fi
    topology=(--model.accelerator.ulysses_size "$((nodes * gpus / dp_replicas))" --model.accelerator.cp_size 1
              --model.accelerator.dp_replicate_size "$dp_replicas" --model.accelerator.dp_shard_size 1)
else
    [[ -z $peer ]] || fail "--peer requires two nodes."
    ((single_cross_node_group == 0)) || fail "--single-cross-node-group requires two nodes."
    master_addr=${master_addr:-127.0.0.1}
    if [[ -n $dp_replicas_arg ]]; then
        dp_replicas=$dp_replicas_arg
        ((gpus % dp_replicas == 0)) ||
            fail "Single-node --gpus-per-node ($gpus) must be divisible by --dp-replicas ($dp_replicas)."
        topology=(--model.accelerator.ulysses_size "$((gpus / dp_replicas))" --model.accelerator.cp_size 1
                  --model.accelerator.dp_replicate_size "$dp_replicas" --model.accelerator.dp_shard_size 1)
    fi
fi
if [[ -n $dp_replicas_arg && " ${overrides[*]} " != *" --train.global_batch_size "* ]]; then
    topology+=(--train.global_batch_size "$dp_replicas")
fi
if [[ -z $modes ]]; then
    if ((profile_boundary || qfirst_ablation || operator_breakdown)) || [[ -n $calibrate_link ]]; then
        modes=baseline
    else
        modes=$("$python_bin" -c '
import sys
from scripts.profile.run_memdual_matrix import standalone_modes
print(",".join(standalone_modes(sys.argv[1], sys.argv[2:])))
' "$config" "${overrides[@]}")
    fi
fi
IFS=, read -r -a cases <<< "$modes"
(("${#cases[@]}" > 0 && master_port + ${#cases[@]} - 1 <= 65535)) || fail "Invalid modes or port range."
for mode in "${cases[@]}"; do
    case "$mode" in
        baseline|kvf|anchor|combined|spfhp|bfd|bucketing|baseline-sync|anchor-sync|anchor-nozigzag|combined-nozigzag) ;;
        *-cost|*-random)
            case "${mode%-*}" in
                baseline|kvf|anchor|combined|spfhp|bfd|bucketing) ;;
                *) fail "Unknown packing mode: $mode" ;;
            esac ;;
        *) fail "Unknown benchmark mode: $mode" ;;
    esac
done

fabric_options=()
if [[ -n $ib_rails ]]; then
    ports=$("$python_bin" "$script_dir/memdual_bandwidth.py" ports "$ib_rails")
    export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=0 NCCL_IB_HCA="=$ports"
    export NVSHMEM_REMOTE_TRANSPORT=ibrc NVSHMEM_IB_ENABLE_IBGDA=0
    export NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST="$ports"
    unset NVSHMEM_HCA_PE_MAPPING
    fabric_options+=(--ib-rails "$ib_rails")
fi
if [[ -n $calibrate_link ]]; then
    [[ $calibrate_link == ib ]] || fail "Only --calibrate-link ib is supported for cross-node bandwidth calibration."
    [[ $nodes == 2 && -n $ib_rails ]] || fail "IB calibration needs two nodes and --ib-rails."
    fabric_options+=(--calibrate-link "$calibrate_link")
fi
if ((profile_boundary)); then
    [[ -z $calibrate_link ]] || fail "Cannot combine --profile-boundary and --calibrate-link."
    fabric_options+=(--profile-boundary)
fi
if ((qfirst_ablation)); then
    [[ -z $calibrate_link && $profile_boundary -eq 0 && $operator_breakdown -eq 0 ]] ||
        fail "Cannot combine --qfirst-ablation with --calibrate-link, --profile-boundary, or --operator-breakdown."
    fabric_options+=(--qfirst-ablation)
fi
if ((operator_breakdown)); then
    [[ -z $calibrate_link && $profile_boundary -eq 0 && $qfirst_ablation -eq 0 ]] ||
        fail "Cannot combine --operator-breakdown with --calibrate-link, --profile-boundary, or --qfirst-ablation."
    fabric_options+=(--operator-breakdown)
fi

mkdir -p -- "$out_dir"

if [[ -n $peer ]]; then
    ((node_rank == 0)) || fail "Use --peer only on node 0."
    # Bash-quote each argument for the SSH login shell.
    peer_topology=()
    if [[ -n $dp_replicas_arg ]]; then
        peer_topology+=(--dp-replicas "$dp_replicas_arg")
    fi
    if ((single_cross_node_group)); then
        peer_topology+=(--single-cross-node-group)
    fi
    if ((no_reorder_ranks)); then
        peer_topology+=(--no-reorder-ranks)
    fi
    peer_env=(env "PATH=$(dirname "$python_bin"):\$PATH")
    [[ -n ${LD_LIBRARY_PATH:-} ]] && peer_env+=("LD_LIBRARY_PATH=$LD_LIBRARY_PATH")
    [[ -n ${PYTHONPATH:-} ]] && peer_env+=("PYTHONPATH=$PYTHONPATH")
    printf -v remote_command '%q ' "${peer_env[@]}" bash "$script_path" "$config" \
        --master-addr "$master_addr" --master-port "$master_port" --node-rank 1 \
        --nodes "$nodes" --gpus-per-node "$gpus" --modes "$modes" --out-dir "$out_dir" \
        --nvshmem-symmetric-size "$nvshmem_symmetric_size" \
        --python "$python_bin" "${peer_topology[@]}" "${fabric_options[@]}" -- "${overrides[@]}"
    ssh -o BatchMode=yes -- "$peer" "$remote_command" &
    peer_pid=$!
    trap 'kill "$peer_pid" 2>/dev/null || true' EXIT
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MEMDUAL_DP_REPLICAS="${dp_replicas:-1}"
export MEMDUAL_REORDER_RANKS=$((nodes == 2 && ${dp_replicas:-1} > 1 && !single_cross_node_group && !no_reorder_ranks))
export NVSHMEM_SYMMETRIC_SIZE="$nvshmem_symmetric_size"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -n $calibrate_link ]]; then
    "$python_bin" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$gpus" \
        --node-rank="$node_rank" --master-addr="$master_addr" --master-port="$master_port" --rdzv-conf=timeout=90 \
        "$script_dir/memdual_microbenchmark.py" --link "$calibrate_link" --dp "${dp_replicas:-1}" \
        --output "$out_dir/calibration.json" 2>&1 | tee -- "$out_dir/calibration.node$node_rank.log"
    if [[ -n $peer ]]; then wait "$peer_pid"; trap - EXIT; fi
    exit 0
fi
if ((profile_boundary)); then
    printf 'Node %s profiling anchor boundary\n' "$node_rank"
    rc=0
    "$python_bin" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$gpus" \
        --rdzv-backend=static --node-rank="$node_rank" --master-addr="$master_addr" \
        --master-port="$master_port" --rdzv-conf=timeout=90 \
        --no-python /bin/bash -c '
            if ((MEMDUAL_REORDER_RANKS)); then
                chunk=$((LOCAL_WORLD_SIZE / MEMDUAL_DP_REPLICAS))
                export RANK=$(( (LOCAL_RANK / chunk) * (2 * chunk) + GROUP_RANK * chunk + LOCAL_RANK % chunk ))
            fi
            exec "$@"
        ' _ "$python_bin" "$script_dir/profile_anchor_boundary.py" "$config" \
        --profile.output "$out_dir/anchor_profile.json" --profile.plot "$out_dir/anchor_profile.png" \
        --train.checkpoint.output_dir "$out_dir/runargs/profile" \
        "${topology[@]}" "${overrides[@]}" 2>&1 | tee -- "$out_dir/anchor_profile.node$node_rank.log" || rc=$?
    peer_rc=0
    if [[ -n $peer ]]; then wait "$peer_pid" || peer_rc=$?; trap - EXIT; fi
    exit $((rc != 0 ? rc : peer_rc))
fi
if ((qfirst_ablation)); then
    printf 'Node %s running operator-level Q-First vs KV-First ablation\n' "$node_rank"
    rc=0
    "$python_bin" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$gpus" \
        --rdzv-backend=static --node-rank="$node_rank" --master-addr="$master_addr" \
        --master-port="$master_port" --rdzv-conf=timeout=90 \
        --no-python /bin/bash -c '
            if ((MEMDUAL_REORDER_RANKS)); then
                chunk=$((LOCAL_WORLD_SIZE / MEMDUAL_DP_REPLICAS))
                export RANK=$(( (LOCAL_RANK / chunk) * (2 * chunk) + GROUP_RANK * chunk + LOCAL_RANK % chunk ))
            fi
            exec "$@"
        ' _ "$python_bin" "$script_dir/benchmark_qfirst_ablation.py" \
        --default-config "$config" \
        --dp-size "${dp_replicas:-1}" \
        --output "$out_dir/qfirst_vs_kvfirst.json" \
        --csv "$out_dir/qfirst_vs_kvfirst.csv" \
        --plot "$out_dir/qfirst_vs_kvfirst.png" \
        "${overrides[@]}" 2>&1 | tee -- "$out_dir/qfirst_ablation.node$node_rank.log" || rc=$?
    peer_rc=0
    if [[ -n $peer ]]; then wait "$peer_pid" || peer_rc=$?; trap - EXIT; fi
    exit $((rc != 0 ? rc : peer_rc))
fi
if ((operator_breakdown)); then
    printf 'Node %s profiling full DiT block operator runtime breakdown\n' "$node_rank"
    rc=0
    "$python_bin" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$gpus" \
        --rdzv-backend=static --node-rank="$node_rank" --master-addr="$master_addr" \
        --master-port="$master_port" --rdzv-conf=timeout=90 \
        --no-python /bin/bash -c '
            if ((MEMDUAL_REORDER_RANKS)); then
                chunk=$((LOCAL_WORLD_SIZE / MEMDUAL_DP_REPLICAS))
                export RANK=$(( (LOCAL_RANK / chunk) * (2 * chunk) + GROUP_RANK * chunk + LOCAL_RANK % chunk ))
            fi
            exec "$@"
        ' _ "$python_bin" "$script_dir/profile_operator_breakdown.py" \
        --default-config "$config" \
        --dp-size "${dp_replicas:-1}" \
        --output "$out_dir/operator_breakdown.json" \
        --csv "$out_dir/operator_breakdown.csv" \
        --plot "$out_dir/operator_breakdown.png" \
        "${overrides[@]}" 2>&1 | tee -- "$out_dir/operator_breakdown.node$node_rank.log" || rc=$?
    peer_rc=0
    if [[ -n $peer ]]; then wait "$peer_pid" || peer_rc=$?; trap - EXIT; fi
    exit $((rc != 0 ? rc : peer_rc))
fi
failed_modes=()
for index in "${!cases[@]}"; do
    label=${cases[index]}
    mode=${label%-*}
    pairing=()
    if [[ $label == *-cost || $label == *-random ]]; then
        pairing=(--benchmark.dp_pairing "${label##*-}")
    elif [[ $label == *-nozigzag ]]; then
        pairing=(--benchmark.short_fill_policy sequential)
    fi
    reference=async_ulysses
    if [[ $label == *-sync ]]; then
        reference=ulysses
    fi
    printf 'Node %s starting %s\n' "$node_rank" "$label"
    # Apply rank reordering in workers, after torchrun establishes the static rendezvous.
    # Keep node 0 and node 1 advancing across port offsets in lockstep even if one mode fails.
    mode_rc=0
    "$python_bin" -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$gpus" \
        --rdzv-backend=static --node-rank="$node_rank" --master-addr="$master_addr" \
        --master-port="$((master_port + index))" --rdzv-conf=timeout=90 \
        --no-python /bin/bash -c '
            if ((MEMDUAL_REORDER_RANKS)); then
                chunk=$((LOCAL_WORLD_SIZE / MEMDUAL_DP_REPLICAS))
                export RANK=$(( (LOCAL_RANK / chunk) * (2 * chunk) + GROUP_RANK * chunk + LOCAL_RANK % chunk ))
            fi
            exec "$@"
        ' _ "$python_bin" scripts/profile/benchmark_memdual.py "$config" \
        --benchmark.mode "$mode" "${pairing[@]}" --benchmark.reference_attention "$reference" \
        --benchmark.output "$out_dir/$label.json" --train.checkpoint.output_dir "$out_dir/runargs/$label" \
        "${topology[@]}" "${overrides[@]}" 2>&1 | tee -- "$out_dir/$label.node$node_rank.log" || mode_rc=$?
    if ((mode_rc != 0)); then
        printf '[WARN] Node %s mode %s exited with status %d (log: %s/%s.node%s.log)\n' \
            "$node_rank" "$label" "$mode_rc" "$out_dir" "$label" "$node_rank" >&2
        failed_modes+=("$label")
    fi
done

peer_rc=0
if [[ -n $peer ]]; then
    wait "$peer_pid" || peer_rc=$?
    trap - EXIT
fi
if ((${#failed_modes[@]} > 0 || peer_rc != 0)); then
    exit 1
fi
