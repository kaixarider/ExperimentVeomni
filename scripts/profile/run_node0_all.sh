#!/usr/bin/env bash
# One-click entry script to run the complete MemDual experiment suite from node 0
# on a two-node x 8-GPU cluster.
#
# Usage:
#   1. Edit the paths / addresses below (or pass them via environment variables).
#   2. Run on node 0:
#        bash scripts/profile/run_node0_all.sh
#
# Optional extra flags are forwarded directly to run_memdual_matrix.py, e.g.:
#   bash scripts/profile/run_node0_all.sh --trace-only --trace-ratios 1:0:49
#   bash scripts/profile/run_node0_all.sh --qfirst-only
#   bash scripts/profile/run_node0_all.sh --skip-qfirst-ablation
#   bash scripts/profile/run_node0_all.sh --dry-run
#   bash scripts/profile/run_node0_all.sh --skip-bandwidth
#   bash scripts/profile/run_node0_all.sh --bandwidth-only
#   bash scripts/profile/run_node0_all.sh --dp-scaling-only
#   bash scripts/profile/run_node0_all.sh --ib-contention-gbps 120 240
set -euo pipefail

# ======================== User Configuration (Node 0) ========================
T2V_MODEL="${T2V_MODEL:-/shared/models/Wan2.2-T2V-A14B-Diffusers}"
TI2V_MODEL="${TI2V_MODEL:-/shared/models/Wan2.2-TI2V-5B-Diffusers}"

PANDA_META="${PANDA_META:-/shared/meta/panda.csv}"
WEBVID_META="${WEBVID_META:-/shared/meta/webvid.csv}"
MIRA_META="${MIRA_META:-/shared/meta/mira.parquet}"

# Reachable IP / hostname of node 0 (prefer the IB / high-speed host IP if applicable)
MASTER_ADDR="${MASTER_ADDR:-}"
# Passwordless SSH target for node 1 (e.g., "ubuntu@10.0.0.2" or "node1")
PEER="${PEER:-}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NVSHMEM_SYMMETRIC_SIZE="${NVSHMEM_SYMMETRIC_SIZE:-8G}"
OUT_DIR="${OUT_DIR:-result}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
# =============================================================================

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd -- "$repo_root"

fail() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

no_datasets=0
is_dry_run=0
for arg in "$@"; do
    [[ $arg == --dry-run ]] && is_dry_run=1
    [[ $arg == --trace-only || $arg == --qfirst-only || $arg == --operator-breakdown-only ]] && no_datasets=1
done

[[ -n $PYTHON_BIN && -x $PYTHON_BIN ]] || fail "Python executable not found. Activate your conda/venv environment or set PYTHON_BIN=/path/to/python."
[[ -e $T2V_MODEL ]] || fail "T2V_MODEL path does not exist: $T2V_MODEL (edit scripts/profile/run_node0_all.sh or export T2V_MODEL=...)"
[[ -e $TI2V_MODEL ]] || fail "TI2V_MODEL path does not exist: $TI2V_MODEL (edit scripts/profile/run_node0_all.sh or export TI2V_MODEL=...)"
if ((!no_datasets)); then
    [[ -e $PANDA_META ]] || fail "PANDA_META path does not exist: $PANDA_META"
    [[ -e $WEBVID_META ]] || fail "WEBVID_META path does not exist: $WEBVID_META"
    [[ -e $MIRA_META ]] || fail "MIRA_META path does not exist: $MIRA_META"
fi

mkdir -p -- "$OUT_DIR"
OUT_DIR=$(cd -- "$OUT_DIR" && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export NVSHMEM_SYMMETRIC_SIZE

run_all() {
    if ((!is_dry_run)); then
        [[ -n $MASTER_ADDR ]] || fail "Set MASTER_ADDR=<node0_ip> (candidates: $(hostname -I 2>/dev/null || echo 'unknown'))."
        [[ -n $PEER ]] || fail "Set PEER=<user@node1> (passwordless SSH target for node 1)."

        printf '[Preflight] Checking local Python & NVSHMEM runtime (%s)...\n' "$PYTHON_BIN"
        "$PYTHON_BIN" -c "import torch, diffusers, nvshmem, cuda.core; from veomni.ops.kernels.attention.kvf_nvshmem import _nvshmem_runtime; _nvshmem_runtime()" ||
            fail "node 0 Python is missing torch, diffusers, nvshmem4py, cuda.core, or libnvshmem_host.so."

        probe_file="$OUT_DIR/.shared_probe_$$"
        printf 'ok\n' > "$probe_file"
        trap 'rm -f -- "$probe_file"' EXIT

        peer_env="PYTHONPATH=$(printf '%q' "$PYTHONPATH")"
        [[ -n ${LD_LIBRARY_PATH:-} ]] && peer_env="$peer_env LD_LIBRARY_PATH=$(printf '%q' "$LD_LIBRARY_PATH")"

        printf '[Preflight] Checking passwordless SSH, shared OUT_DIR, and runtime on %s...\n' "$PEER"
        ssh -o BatchMode=yes -o ConnectTimeout=10 -- "$PEER" "test -f $(printf '%q' "$probe_file")" ||
            fail "OUT_DIR ($OUT_DIR) is not visible on $PEER. Place the repo on shared storage or pass OUT_DIR=/shared/memdual_result."
        rm -f -- "$probe_file"
        trap - EXIT

        ssh -o BatchMode=yes -o ConnectTimeout=10 -- "$PEER" \
            "test -d $(printf '%q' "$repo_root") && test -e $(printf '%q' "$T2V_MODEL") && test -e $(printf '%q' "$TI2V_MODEL") && env $peer_env $(printf '%q' "$PYTHON_BIN") -c 'import torch, diffusers, nvshmem, cuda.core; from veomni.ops.kernels.attention.kvf_nvshmem import _nvshmem_runtime; _nvshmem_runtime()'" ||
            fail "Peer check failed on $PEER. Ensure repo, models, and Python/NVSHMEM environment exist at the same paths."

        printf '[Preflight] Probing InfiniBand ports on node 0 and %s...\n' "$PEER"
        "$PYTHON_BIN" "$script_dir/memdual_bandwidth.py" probe
        ssh -o BatchMode=yes -o ConnectTimeout=10 -- "$PEER" "$(printf '%q ' "$PYTHON_BIN" "$script_dir/memdual_bandwidth.py" probe)"
    fi

    cmd=(
        "$PYTHON_BIN" "$script_dir/run_memdual_matrix.py"
        --nodes 2
        --gpus-per-node "$GPUS_PER_NODE"
        --t2v-model "$T2V_MODEL"
        --ti2v-model "$TI2V_MODEL"
        --nvshmem-symmetric-size "$NVSHMEM_SYMMETRIC_SIZE"
        --out-dir "$OUT_DIR"
    )
    if ((!no_datasets)); then
        cmd+=(--datasets "$PANDA_META" "$WEBVID_META" "$MIRA_META" --short-skew-sweep)
    fi
    [[ -n $MASTER_ADDR ]] && cmd+=(--master-addr "$MASTER_ADDR")
    [[ -n $PEER ]] && cmd+=(--peer "$PEER")
    cmd+=("$@")

    printf '[Launch] Running command:\n  %s\n' "${cmd[*]}"
    "${cmd[@]}"
}

run_all "$@" 2>&1 | tee -a -- "$OUT_DIR/node0_master.log"
