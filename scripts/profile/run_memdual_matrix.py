"""Launch Wan MemDual ablations on fixed, trace-derived, and workloads from dataset metadata."""

import argparse
import ast
import csv
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


if __package__:
    from .memdual_bandwidth import discover, new_run_directory, run_sweep
else:
    from memdual_bandwidth import discover, new_run_directory, run_sweep


ROOT = Path(__file__).resolve().parents[2]
FIXED_MODES = ("baseline", "kvf")
PACKING_MODES = ("anchor", "combined", "spfhp", "bfd", "bucketing")
# Default fair comparison (§6.2): Anchor/Combined use native Anchor pairing; SPFHP/Bucketing baselines use DP cost pairing.
CORE_MIXED_MODES = ("anchor", "combined", "spfhp-cost", "bucketing-cost")
ANCHOR_ATTRIBUTION_WORKLOADS = frozenset({"metadata", "synthetic_trace/L1_M3_S6", "synthetic_short_skew/L1_M0_S9"})
DEFAULT_GA_GLOBAL_BATCH_VIDEOS = (32, 64)
DEFAULT_DP_SCALING_REPLICAS = (2, 3, 4)
DEFAULT_DP_SCALING_SIM_REPLICAS = (2, 3, 4, 8, 16, 32)
DP_SCALING_TRACE_RATIOS = ((1, 3, 6), (1, 0, 9))
CORE_FIXED_TARGET_MODES = ("baseline-cost",)
# Exhaustive DP-pairing ablation modes (enabled via --full-pairing-ablation or standalone_modes).
MIXED_MODES = (*PACKING_MODES, "anchor-random", "combined-random", *(f"{mode}-cost" for mode in PACKING_MODES))
FIXED_TARGET_MODES = ("baseline", "baseline-cost")
FIXED_TARGET_REGIMES = ("low_mem_wall", "mid_25pct", "mid_55pct", "high_max_seq")
REFERENCE_GPU = "NVIDIA H800 80GB"
H800_SXM_DENSE_BF16_FLOPS_PER_SECOND = 989.5e12
KVF_SECONDS = (14, 21, 28, 35)
KVF_BLOCK_CANDIDATES = (3, 4, 5, 6, 8, 12)
EXTRA_KVF_CP = {"t2v": 10, "ti2v": 12}
TRACE_RATIOS = ((1, 0, 49), (1, 3, 6), (1, 49, 50), (1, 6, 3), (3, 1, 6), (3, 6, 1), (6, 1, 3), (6, 3, 1))
SHORT_SKEW_RATIOS = ((1, 0, 1), (1, 0, 4), (1, 0, 9), (1, 0, 24), (1, 0, 49))
VIDEO_FPS = 25
DATA_SEED = 42
DURATION_COLUMNS = ("seconds", "duration", "timestamp")
ISO_DURATION = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")


@dataclass
class WanModel:
    kind: str
    pipeline: Path
    transformer: Path
    patch_size: tuple[int, int, int]
    vae_temporal_factor: int
    vae_spatial_factor: int
    rope_max_seq_len: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int = 0
    attention_head_dim: int = 0


def standalone_modes(config_path, overrides):
    """List launcher defaults, including paired single-mode references when they pack to a fixed target."""
    import yaml

    with open(config_path) as stream:
        benchmark = (yaml.safe_load(stream) or {}).get("benchmark") or {}
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--benchmark.fixed_target_runtime", dest="target", default=benchmark.get("fixed_target_runtime"))
    args, _ = parser.parse_known_args(overrides)
    modes = (*FIXED_MODES, *MIXED_MODES)
    if args.target is not None:
        modes += ("baseline-cost", "kvf-cost")
    return modes


def parse_ratio(value):
    try:
        weights = tuple(int(item) for item in value.split(":"))
    except ValueError:
        weights = ()
    if len(weights) != 3 or min(weights) < 0 or not any(weights):
        raise argparse.ArgumentTypeError("Use three nonnegative integer weights such as 1:3:6.")
    divisor = math.gcd(*weights)
    return tuple(weight // divisor for weight in weights)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Wan MemDual ablations for two models and three sets of video metadata."
    )
    parser.add_argument("--t2v-model", type=Path, help="Wan2.2-T2V Diffusers pipeline or transformer.")
    parser.add_argument("--ti2v-model", type=Path, help="Wan2.2-TI2V Diffusers pipeline or transformer.")
    parser.add_argument(
        "--datasets",
        nargs=3,
        type=Path,
        metavar=("DATASET_1", "DATASET_2", "DATASET_3"),
        help="Three metadata files or directories of CSV, CSV.GZ, or Parquet shards.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Measured steps in fixed-duration KVF experiments (default: 10). Mixed workloads time all selected videos.",
    )
    parser.add_argument("--warmup-steps", type=int, default=3, help="Untimed optimizer steps (default: 3).")
    parser.add_argument("--nodes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", 0)))
    parser.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR"))
    parser.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", 29500)))
    parser.add_argument("--peer", help="Start node 1 via SSH from node 0 with shared model/data/output paths.")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "result", help="Output directory (default: <repo>/result)."
    )
    parser.add_argument("--max-pack-tokens", type=int, help="Override the SP-padded token budget for each run.")
    parser.add_argument("--long-boundary", type=int, help="Override the token threshold for singleton anchors.")
    parser.add_argument(
        "--skip-boundary-profile",
        action="store_true",
        help="Skip bs=1 vs bs=2 compute-saturation profiling and use ceil(reference_length / 2) for long_boundary.",
    )
    parser.add_argument(
        "--boundary-candidates",
        type=int,
        default=8,
        help="Number of pairable sequence-length candidates probed per model during boundary profiling (default: 8).",
    )
    parser.add_argument(
        "--boundary-tolerance",
        type=float,
        default=0.04,
        help="Relative saturation tolerance on 1 - T(bs=2)/(2*T(bs=1)) for long_boundary (default: 0.04).",
    )
    parser.add_argument(
        "--ib-contention-gbps",
        type=int,
        nargs="+",
        metavar="GBPS",
        help="Explicit CPU-side ib_write_bw contention rates (Gbps) for single-rail InfiniBand sweeps.",
    )
    parser.add_argument(
        "--fixed-target-runtime",
        type=float,
        help="Use one packing target in L² units instead of the 50/100/150/200-second H800 sweep.",
    )
    parser.add_argument(
        "--dataset-ratios",
        type=parse_ratio,
        default="1:1:1",
        metavar="A:B:C",
        help="Positive row-count weights in --datasets order (default: 1:1:1).",
    )
    parser.add_argument(
        "--metadata-samples",
        type=int,
        default=900,
        help="Maximum mixed metadata clips for each model (default: 900).",
    )
    parser.add_argument(
        "--metadata-max-seconds",
        type=float,
        default=35,
        help="Exclude metadata clips longer than this duration (default: %(default)s seconds).",
    )
    parser.add_argument(
        "--kvf-backend",
        choices=("nvshmem", "nccl"),
        default="nvshmem",
        help="Use hybrid NVSHMEM row exchanges or the all-NCCL KVF comparison.",
    )
    parser.add_argument(
        "--nvshmem-symmetric-size",
        metavar="SIZE",
        help="NVSHMEM heap per GPU (default: NVSHMEM_SYMMETRIC_SIZE or 8G).",
    )
    parser.add_argument(
        "--kvf-query-blocks",
        type=int,
        help="Pin one fixed KVF Q-block count and skip the Q-block ablation sweep.",
    )
    parser.add_argument(
        "--skip-kvf-block-ablation",
        action="store_true",
        help="Skip the Q-block count ablation sweep and use kvf_query_blocks=4.",
    )
    parser.add_argument(
        "--kvf-block-candidates",
        type=int,
        nargs="+",
        default=list(KVF_BLOCK_CANDIDATES),
        metavar="BLOCKS",
        help="Candidate Q-block counts for the Sec. 5.2.3 ablation and auto-selection (default: 3 4 5 6 8 12).",
    )
    parser.add_argument(
        "--kvf-ablation-steps",
        type=int,
        default=5,
        help="Measured steps per point during the Q-block ablation sweep (default: 5).",
    )
    parser.add_argument(
        "--kvf-seconds",
        type=int,
        nargs="+",
        choices=KVF_SECONDS,
        default=KVF_SECONDS,
        help="Paper Table 1 durations, each benchmarked separately (default: all four).",
    )
    parser.add_argument(
        "--skip-extra-kvf-cp",
        action="store_true",
        default=True,
        help="Skip the additional two-node KVF pairs at CP 10 (T2V) and CP 12 (TI2V) (default: skipped).",
    )
    parser.add_argument(
        "--enable-extra-kvf-cp",
        dest="skip_extra_kvf_cp",
        action="store_false",
        help="Opt in to the additional two-node KVF pairs at CP 10 (T2V) and CP 12 (TI2V).",
    )
    qfirst = parser.add_mutually_exclusive_group()
    qfirst.add_argument(
        "--skip-qfirst-ablation",
        action="store_true",
        help="Skip the operator-level Q-First vs. KV-First forward/backward ablation.",
    )
    qfirst.add_argument(
        "--qfirst-only",
        action="store_true",
        help="Run only the operator-level Q-First vs. KV-First forward/backward ablation.",
    )
    op_bd = parser.add_mutually_exclusive_group()
    op_bd.add_argument(
        "--skip-operator-breakdown",
        action="store_true",
        help="Skip the full DiT block operator runtime & All-to-All share breakdown.",
    )
    op_bd.add_argument(
        "--operator-breakdown-only",
        action="store_true",
        help="Run only the full DiT block operator runtime & All-to-All share breakdown.",
    )
    parser.add_argument(
        "--short-skew-sweep",
        action="store_true",
        help="Append a controlled long/short sweep from 50 to 98 percent short videos, at fixed pack capacity.",
    )
    parser.add_argument(
        "--trace-only",
        action="store_true",
        help="Only benchmark the selected trace mixtures, including calibration and fixed-target tuning.",
    )
    parser.add_argument(
        "--trace-ratios",
        type=parse_ratio,
        nargs="+",
        default=TRACE_RATIOS,
        metavar="L:M:S",
        help="Long:medium:short experiment weights (default: all eight ratios in Figure 12).",
    )
    parser.add_argument(
        "--trace-max-seconds",
        type=int,
        default=35,
        help="Upper duration bound for the open-ended trace long bin (default: 35).",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=100,
        help="Number of rows per synthetic workload (default: 100).",
    )
    parser.add_argument("--bucket-width", type=int, default=8, help="Temporal patch frames per compute-aware bucket.")
    parser.add_argument("--synthetic-latent-height", type=int, help="Override the 1080p-derived latent height.")
    parser.add_argument("--synthetic-latent-width", type=int, help="Override the 1080p-derived latent width.")
    parser.add_argument("--synthetic-context-tokens", type=int, default=512)
    parser.add_argument(
        "--synthetic-random-init",
        action="store_true",
        help="Use random weights for fixed and trace synthetic workloads.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and write configs without starting GPUs."
    )
    bandwidth = parser.add_mutually_exclusive_group()
    bandwidth.add_argument(
        "--bandwidth-only", action="store_true", help="Run only the conditional bandwidth appendix."
    )
    bandwidth.add_argument("--skip-bandwidth", action="store_true", help="Run only the original benchmark matrix.")
    parser.add_argument(
        "--bandwidth-repeats", type=int, default=2, help="Independent runs per accepted bandwidth point (default: 2)."
    )
    parser.add_argument(
        "--full-pairing-ablation",
        action="store_true",
        help="Run all random + cost DP-pairing variants across every mixed workload instead of the fair -cost baseline set.",
    )
    parser.add_argument(
        "--ga-global-batch-videos",
        type=int,
        nargs="+",
        default=list(DEFAULT_GA_GLOBAL_BATCH_VIDEOS),
        metavar="VIDEOS",
        help="Target videos per global batch for the true HSDP gradient-accumulation ablation on metadata (default: 32 64).",
    )
    parser.add_argument(
        "--skip-ga-ablation",
        action="store_true",
        help="Skip the equal-global-batch HSDP gradient-accumulation ablation on metadata.",
    )
    parser.add_argument(
        "--dp-scaling-replicas",
        type=int,
        nargs="+",
        default=list(DEFAULT_DP_SCALING_REPLICAS),
        metavar="DP",
        help="Real-GPU DP replica counts for the TI2V-5B CP=4 Anchor Batching DP-scaling ablation (default: 2 3 4).",
    )
    parser.add_argument(
        "--dp-scaling-cp",
        type=int,
        help="Override CP (Ulysses) size for the TI2V-5B DP-scaling ablation (default: max(2, main_cp // 2), i.e., CP=4 on 2x8 GPUs).",
    )
    dp_scale = parser.add_mutually_exclusive_group()
    dp_scale.add_argument(
        "--skip-dp-scaling",
        action="store_true",
        help="Skip the TI2V-5B CP=4 DP-scaling ablation.",
    )
    dp_scale.add_argument(
        "--dp-scaling-only",
        action="store_true",
        help="Run only the TI2V-5B CP=4 DP-scaling ablation (+ hardware-calibrated DP=2..32 simulation).",
    )
    args = parser.parse_args()
    if args.dp_scaling_only:
        if args.qfirst_only or args.operator_breakdown_only or args.trace_only or args.bandwidth_only:
            parser.error(
                "--dp-scaling-only cannot be combined with --qfirst-only, --operator-breakdown-only, --trace-only, or --bandwidth-only."
            )
        args.skip_bandwidth = True
    if args.qfirst_only:
        if args.trace_only or args.bandwidth_only or args.operator_breakdown_only:
            parser.error("--qfirst-only cannot be combined with --trace-only, --bandwidth-only, or --operator-breakdown-only.")
        args.skip_bandwidth = True
        args.skip_dp_scaling = True
    if args.operator_breakdown_only:
        if args.trace_only or args.bandwidth_only:
            parser.error("--operator-breakdown-only cannot be combined with --trace-only or --bandwidth-only.")
        args.skip_bandwidth = True
        args.skip_dp_scaling = True
    if args.trace_only:
        if args.bandwidth_only:
            parser.error("--trace-only and --bandwidth-only select different experiments.")
        args.skip_bandwidth = True
        args.skip_kvf_block_ablation = True
        args.skip_qfirst_ablation = True
        args.skip_operator_breakdown = True
        args.skip_extra_kvf_cp = True
        args.skip_dp_scaling = True
        args.kvf_seconds = []
    if args.bandwidth_only:
        args.skip_qfirst_ablation = True
        args.skip_operator_breakdown = True
        args.skip_dp_scaling = True
        if not args.datasets:
            parser.error("--bandwidth-only requires --datasets for the metadata Combined vs Baseline sweep.")
    if args.bandwidth_repeats < 1:
        parser.error("--bandwidth-repeats must be positive.")
    if any(g < 1 for g in args.ga_global_batch_videos):
        parser.error("--ga-global-batch-videos values must be positive integers.")
    args.ga_global_batch_videos = sorted(set(args.ga_global_batch_videos))
    if not args.dp_scaling_replicas or any(d < 2 for d in args.dp_scaling_replicas):
        parser.error("--dp-scaling-replicas values must be integers >= 2.")
    args.dp_scaling_replicas = sorted(set(args.dp_scaling_replicas))
    if args.dp_scaling_cp is not None and args.dp_scaling_cp < 1:
        parser.error("--dp-scaling-cp must be a positive integer.")
    if args.boundary_candidates < 1 or not (0.0 < args.boundary_tolerance < 0.5):
        parser.error("--boundary-candidates must be positive and --boundary-tolerance must lie in (0, 0.5).")
    if args.ib_contention_gbps is not None and any(rate <= 0 for rate in args.ib_contention_gbps):
        parser.error("--ib-contention-gbps values must be positive integers.")
    if args.kvf_query_blocks is not None and args.kvf_query_blocks < 1:
        parser.error("--kvf-query-blocks must be a positive integer.")
    if not args.kvf_block_candidates or any(b < 1 for b in args.kvf_block_candidates):
        parser.error("--kvf-block-candidates must specify positive integers.")
    args.kvf_block_candidates = sorted(set(args.kvf_block_candidates))
    if args.kvf_ablation_steps < 1:
        parser.error("--kvf-ablation-steps must be positive.")
    if args.dp_scaling_only:
        if not args.ti2v_model:
            parser.error("--dp-scaling-only requires --ti2v-model.")
    elif not args.bandwidth_only and not (
        args.t2v_model
        and args.ti2v_model
        and (args.datasets or args.trace_only or args.qfirst_only or args.operator_breakdown_only)
    ):
        parser.error("Provide both model paths and, for metadata workloads, --datasets.")
    if args.steps < 0 or args.warmup_steps < 0:
        parser.error("Step counts must be nonnegative. Use --steps 0 to measure a full epoch.")
    args.kvf_seconds = sorted(set(args.kvf_seconds))
    if not all(args.dataset_ratios):
        parser.error("--dataset-ratios requires a positive weight for each dataset.")
    if args.metadata_samples < sum(args.dataset_ratios):
        parser.error("--metadata-samples must allow at least one complete block of --dataset-ratios.")
    if not math.isfinite(args.metadata_max_seconds) or args.metadata_max_seconds <= 0:
        parser.error("--metadata-max-seconds must be finite and positive.")
    if args.trace_max_seconds <= 20:
        parser.error("--trace-max-seconds must be greater than 20.")
    if args.fixed_target_runtime is not None and (
        not math.isfinite(args.fixed_target_runtime) or args.fixed_target_runtime <= 0
    ):
        parser.error("--fixed-target-runtime must be finite and positive.")
    args.trace_ratios = list(dict.fromkeys(args.trace_ratios))
    skew_ratios = [r for r in SHORT_SKEW_RATIOS if r not in set(args.trace_ratios)] if args.short_skew_sweep else []
    ratios = args.trace_ratios + skew_ratios
    if args.bucket_width < 1:
        parser.error("--bucket-width must be positive.")
    if args.synthetic_samples < 1 or (
        not args.dp_scaling_only and any(args.synthetic_samples % sum(ratio) for ratio in ratios)
    ):
        parser.error("--synthetic-samples must be a positive multiple of each reduced trace ratio total.")
    args.extra_kvf_cp = {
        kind: cp_size
        for kind, cp_size in EXTRA_KVF_CP.items()
        if args.nodes == 2 and not args.skip_extra_kvf_cp and cp_size // 2 <= args.gpus_per_node
    }
    active_mixed = MIXED_MODES if args.full_pairing_ablation else CORE_MIXED_MODES
    active_ft = FIXED_TARGET_MODES if args.full_pairing_ablation else CORE_FIXED_TARGET_MODES
    per_mix = len(active_mixed) + len(active_ft) + 1
    ga_runs = 0 if args.skip_ga_ablation else 2 * len(args.ga_global_batch_videos) * 5
    dp_scale_runs = 0 if args.skip_dp_scaling else (1 + 3 * (4 + 5 * len(args.dp_scaling_replicas)))
    packing_runs = len(FIXED_MODES) + per_mix + len(ratios) * (1 + per_mix)
    fixed_runs = (1 + len(FIXED_MODES)) * len(args.kvf_seconds)
    ablation_runs = 2 * len(args.kvf_seconds) * (2 + len(args.kvf_block_candidates))
    runs = max(
        1000 + ga_runs + dp_scale_runs,
        ablation_runs,
        6 + ga_runs + dp_scale_runs + 2 * packing_runs + (2 + len(args.extra_kvf_cp)) * fixed_runs,
    )
    if not 0 <= args.node_rank < args.nodes or not 1 <= args.master_port <= 65536 - runs:
        parser.error(f"Invalid node rank or base port for {runs} consecutive rendezvous ports.")
    if args.gpus_per_node % 2 or args.gpus_per_node < (4 if args.nodes == 1 else 2):
        parser.error("Use an even GPU count with at least two GPUs in each Ulysses group.")
    if args.peer and (args.nodes != 2 or args.node_rank != 0):
        parser.error("--peer requires the two-node launch on node 0.")
    if args.nodes == 2 and not args.master_addr and not args.dry_run and not args.bandwidth_only:
        parser.error("Set --master-addr to the reachable address of node 0.")
    return args


def load_model(kind, path, ulysses_size, extra_ulysses_size=None):
    path = path.resolve()
    if (path / "model_index.json").is_file():
        pipeline, transformer = path, path / "transformer"
    else:
        pipeline, transformer = path.parent, path
    index = json.loads((pipeline / "model_index.json").read_text())
    config = json.loads((transformer / "config.json").read_text())
    if config.get("_class_name", config.get("model_type")) != "WanTransformer3DModel":
        raise ValueError(f"{transformer} must be a Diffusers Wan transformer.")
    if bool(index.get("expand_timesteps", False)) != (kind == "ti2v"):
        raise ValueError(f"{path} does not match the {kind.upper()} path. Check model_index.json expand_timesteps.")
    if config["in_channels"] != config["out_channels"]:
        raise ValueError(f"{path} uses channel-concatenated I2V conditioning.")
    for size in (ulysses_size, extra_ulysses_size):
        if size is not None and config["num_attention_heads"] % size:
            raise ValueError(f"{kind.upper()} attention heads must be divisible by Ulysses size {size}.")
    vae_config_path = pipeline / "vae" / "config.json"
    vae = json.loads(vae_config_path.read_text()) if vae_config_path.is_file() else {}
    return WanModel(
        kind,
        pipeline,
        transformer,
        tuple(config["patch_size"]),
        vae.get("scale_factor_temporal", 4),
        vae.get("scale_factor_spatial", 8 if kind == "t2v" else 16),
        config.get("rope_max_seq_len", 1024),
        config["num_attention_heads"] * config["attention_head_dim"],
        config["num_layers"],
        config["num_attention_heads"],
        config["attention_head_dim"],
    )


def _duration_column(columns, path):
    for column in DURATION_COLUMNS:
        if column in columns:
            return column
    raise ValueError(f"{path} needs a metadata column named seconds, duration, or timestamp.")


def _metadata_values(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        column = _duration_column(parquet.schema_arrow.names, path)
        for batch in parquet.iter_batches(columns=[column]):
            for value in batch.column(0).to_pylist():
                yield column, value
    else:
        # Panda rows can contain hundreds of captions even though only timestamps are needed.
        csv.field_size_limit(sys.maxsize)
        open_csv = gzip.open if path.suffix == ".gz" else open
        with open_csv(path, "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            column = _duration_column(reader.fieldnames or (), path)
            for row in reader:
                yield column, row[column]


def _clock_seconds(value):
    if isinstance(value, str) and ":" in value:
        seconds = 0.0
        for part in value.split(":"):
            seconds = 60 * seconds + float(part)
        return seconds
    return float(value)


def _clip_durations(column, value):
    if column != "timestamp":
        try:
            match = ISO_DURATION.fullmatch(value.strip()) if isinstance(value, str) else None
            if match:
                hours, minutes, seconds = (float(part or 0) for part in match.groups())
                yield hours * 3600 + minutes * 60 + seconds
            else:
                yield _clock_seconds(value)
        except (TypeError, ValueError):
            yield None
        return

    try:
        clips = ast.literal_eval(value) if isinstance(value, str) else value
    except (SyntaxError, ValueError):
        clips = None
    if not isinstance(clips, (list, tuple)) or not clips:
        yield None
        return
    if len(clips) == 2 and not isinstance(clips[0], (list, tuple)) and not isinstance(clips[1], (list, tuple)):
        clips = [clips]
    for clip in clips:
        try:
            if not isinstance(clip, (list, tuple)):
                raise ValueError("Expected a start and an end timestamp.")
            start, end = clip
            yield _clock_seconds(end) - _clock_seconds(start)
        except (TypeError, ValueError):
            yield None


def read_metadata(path, *, min_frames, max_frames, max_seconds):
    """Count clip lengths at the target FPS, including each interval in a Panda CSV row."""
    extensions = (".csv", ".csv.gz", ".parquet")
    if path.is_dir():
        files = sorted(file for file in path.rglob("*") if file.is_file() and file.name.endswith(extensions))
    else:
        files = [path] if path.name.endswith(extensions) else []
    if not files:
        raise ValueError(f"No CSV, CSV.GZ, or Parquet metadata found at {path}.")

    histogram = Counter()
    stats = {"total_clips": 0, "invalid": 0, "too_short": 0, "above_max_seconds": 0, "above_model_limit": 0}
    for file in files:
        for column, value in _metadata_values(file):
            for duration in _clip_durations(column, value):
                stats["total_clips"] += 1
                if duration is None or not math.isfinite(duration) or duration <= 0:
                    stats["invalid"] += 1
                elif max_seconds is not None and duration > max_seconds:
                    stats["above_max_seconds"] += 1
                else:
                    frames = round(duration * VIDEO_FPS)
                    if frames < min_frames:
                        stats["too_short"] += 1
                    elif frames > max_frames:
                        stats["above_model_limit"] += 1
                    else:
                        histogram[frames] += 1
    return histogram, stats


def mix_metadata(histograms, weights, sample_limit):
    """Sample clips without replacement, then shuffle within each block of the requested mixture."""
    available = [histogram.total() for histogram in histograms]
    blocks = min(sample_limit // sum(weights), *(count // weight for count, weight in zip(available, weights)))
    if not blocks:
        raise ValueError(f"Cannot mix usable metadata clip counts {available} at ratio {weights}.")
    rng = random.Random(DATA_SEED)
    counts = [blocks * weight for weight in weights]
    selected = []
    for histogram, count in zip(histograms, counts):
        population = sorted(histogram)
        selected.append(rng.sample(population, counts=[histogram[value] for value in population], k=count))
    order = []
    for block in range(blocks):
        clips = []
        for source, weight in zip(selected, weights):
            clips.extend(source[block * weight : (block + 1) * weight])
        rng.shuffle(clips)
        order.extend(clips)
    return order, {"weights": weights, "available_counts": available, "selected_counts": counts}


def latent_frames(model, raw_frames):
    pt = model.patch_size[0]
    frames = (raw_frames - 1) // model.vae_temporal_factor + 1
    return frames // pt * pt


def min_video_frames(model):
    min_latent = 2 if model.kind == "ti2v" else 1
    pt = model.patch_size[0]
    return (math.ceil(min_latent / pt) * pt - 1) * model.vae_temporal_factor + 1


def synthetic_workload(args, model, *, seconds, trace_ratio, metadata_frames, synthetic_samples_override=None):
    """Convert the paper's 25 FPS workloads to Wan latent geometry."""
    pt, ph, pw = model.patch_size
    spatial = model.vae_spatial_factor
    height = args.synthetic_latent_height
    width = args.synthetic_latent_width
    if height is None:
        height = 1080 // (spatial * ph) * ph
    if width is None:
        width = 1920 // (spatial * pw) * pw
    sample_total = args.synthetic_samples if synthetic_samples_override is None else int(synthetic_samples_override)

    if metadata_frames is not None:
        counts = Counter(metadata_frames)
    elif seconds is not None:
        counts = {latent_frames(model, seconds * VIDEO_FPS): sample_total}
    else:
        # Section 5.3.2 uses <5 s, 5–20 s, and >20 s. Table 2 starts at 2 s.
        bins = (
            (20 * VIDEO_FPS + 1, args.trace_max_seconds * VIDEO_FPS),
            (5 * VIDEO_FPS, 20 * VIDEO_FPS),
            (2 * VIDEO_FPS, 5 * VIDEO_FPS - 1),
        )
        blocks = sample_total // sum(trace_ratio)
        counts = Counter()
        for index, ((low, high), weight) in enumerate(zip(bins, trace_ratio)):
            rng = random.Random(DATA_SEED + index)
            counts.update(latent_frames(model, rng.randint(low, high)) for _ in range(blocks * weight))
    if (
        min(counts) < (2 if model.kind == "ti2v" else 1)
        or min(height, width, args.synthetic_context_tokens) < 1
        or height % ph
        or width % pw
    ):
        raise ValueError(f"Synthetic geometry must be positive and match the {model.kind} patch grid.")
    return {
        "frame_counts": [f"{frames}:{count}" for frames, count in sorted(counts.items())],
        "latent_height": height,
        "latent_width": width,
        "context_tokens": args.synthetic_context_tokens,
    }, (max(counts) // pt) * (height // ph) * (width // pw)


def write_config(
    args,
    model,
    workload,
    ulysses_size,
    *,
    dp_replicas=2,
    metadata=None,
    seconds=None,
    trace_ratio=None,
    fixed_target=None,
    fixed_target_ms=None,
    calibration=None,
    kvf_query_blocks=None,
    warmup_override=None,
    steps_override=None,
    synthetic_samples_override=None,
):
    directory = args.out_dir / model.kind / workload
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = ""
    frames = None
    if metadata is not None:
        raw_frames, mix = metadata
        frames = [latent_frames(model, count) for count in raw_frames]
        manifest = directory / f"metadata.node{args.node_rank}.json"
        manifest.write_text(json.dumps({"latent_frames": frames, **mix}) + "\n")
        metadata_path = str(manifest)
    synthetic, longest = synthetic_workload(
        args,
        model,
        seconds=seconds,
        trace_ratio=trace_ratio,
        metadata_frames=frames,
        synthetic_samples_override=synthetic_samples_override,
    )
    padded_longest = math.ceil(longest / ulysses_size) * ulysses_size
    reference_length = longest
    workload_group = Path(workload).parts[0]
    if trace_ratio is not None or workload_group in ("synthetic_trace", "synthetic_short_skew"):
        # Rare long samples can change the observed maximum. Fix the capacity and
        # long-sequence boundary across mixtures using the duration ceiling.
        pt, ph, pw = model.patch_size
        max_frames = latent_frames(model, args.trace_max_seconds * VIDEO_FPS)
        ceiling_length = (max_frames // pt) * (synthetic["latent_height"] // ph) * (synthetic["latent_width"] // pw)
        reference_length = max(longest, ceiling_length)
    elif metadata is not None or workload_group == "metadata":
        pt, ph, pw = model.patch_size
        max_frames = latent_frames(model, math.ceil(args.metadata_max_seconds) * VIDEO_FPS)
        ceiling_length = (max_frames // pt) * (synthetic["latent_height"] // ph) * (synthetic["latent_width"] // pw)
        reference_length = max(longest, ceiling_length)
    budget = (
        args.max_pack_tokens
        if args.max_pack_tokens is not None
        else math.ceil(reference_length / ulysses_size) * ulysses_size
    )
    runtime_coefficients = [1.0, 0.0, 0.0]
    if calibration is not None:
        profiled_boundary, runtime_coefficients = calibration
    else:
        profiled_boundary = None
    if args.long_boundary is not None:
        boundary = args.long_boundary
    elif profiled_boundary is not None:
        boundary = profiled_boundary
    else:
        boundary = math.ceil(reference_length / 2)
    if budget < padded_longest or boundary < 1:
        raise ValueError(
            f"{model.kind}/{workload} needs a pack budget ≥ {padded_longest} and positive packing settings."
        )
    benchmark = {
        "data_source": "metadata" if metadata is not None else "synthetic",
        "metadata_path": metadata_path,
        "synthetic": synthetic,
        "bucket_width": args.bucket_width,
        "warmup_steps": args.warmup_steps if warmup_override is None else warmup_override,
        "steps": args.steps if steps_override is None else steps_override,
        "measure_makespan": metadata is not None or trace_ratio is not None,
        "fixed_target_runtime": fixed_target,
        "fixed_target_runtime_ms": fixed_target_ms,
        "kvf_query_blocks": kvf_query_blocks,
    }
    config = {
        "model": {
            "config_path": str(model.transformer / "config.json"),
            "model_path": str(model.transformer) if metadata is not None or not args.synthetic_random_init else None,
            "condition_model_path": str(model.pipeline),
            "condition_model_cfg": {"expand_timesteps": model.kind == "ti2v"},
            "ops_implementation": {
                "attn_implementation": "veomni_sdpa",
                "wan_kvf_implementation": args.kvf_backend,
                "rotary_pos_emb_implementation": "eager",
                "rms_norm_implementation": "eager",
            },
            "optimizer": {
                "state_offload": "cpu" if model.kind == "t2v" else "none",
            },
            "accelerator": {
                "init_device": "meta",
                "ulysses_size": ulysses_size,
                "dp_replicate_size": dp_replicas,
                "dp_shard_size": 1,
                "fsdp_config": {
                    "fsdp_mode": "fsdp2",
                    "mixed_precision": {"enable": True, "param_dtype": "bfloat16", "reduce_dtype": "bfloat16"},
                },
            },
        },
        "data": {
            "train_path": "synthetic",
            "datasets_type": "mapping",
            "dataloader": {"num_workers": 0, "drop_last": True, "pin_memory": False, "shuffle": metadata is None},
            "anchor_batching": {
                "lengths_path": "",
                "long_boundary": boundary,
                "max_pack_tokens": budget,
                "runtime_coefficients": runtime_coefficients,
            },
        },
        "train": {
            "training_task": "offline_training",
            "global_batch_size": dp_replicas,
            "micro_batch_size": 1,
            "dyn_bsz": False,
            "checkpoint": {"output_dir": str(directory / "runargs"), "save_hf_weights": False},
        },
        "benchmark": benchmark,
    }
    # JSON is a YAML subset accepted by the runner. Per-node files avoid concurrent writes on shared storage.
    config_path = directory / f"matrix.node{args.node_rank}.yaml"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return config_path


def profile_model_boundaries(args, models, ulysses_size):
    """Run bs=1 vs bs=2 saturation profiling once per model to determine long_boundary and R(s)."""
    if args.long_boundary is not None or args.skip_boundary_profile:
        return {model.kind: None for model in models}

    ceiling_seconds = max(args.trace_max_seconds, math.ceil(args.metadata_max_seconds))
    calibrations = {}
    probe_cases = []
    for model in models:
        cfg = write_config(args, model, "anchor_profile", ulysses_size, seconds=ceiling_seconds)
        probe_cases.append((model, cfg))

    if args.dry_run:
        for model, _ in probe_cases:
            print(
                f"{model.kind}/anchor_profile: profile {args.boundary_candidates} candidate lengths "
                f"(bs=1 vs bs=2, tolerance {args.boundary_tolerance:.2f}) at native bandwidth to calibrate "
                "long_boundary and R(s)."
            )
            calibrations[model.kind] = None
        return calibrations

    base_port = args.master_port
    for idx, (model, cfg) in enumerate(probe_cases):
        args.master_port = base_port + idx
        launch_configs(
            args,
            [(cfg, ("anchor",), ulysses_size, 2)],
            args.out_dir,
            (
                "--profile-boundary",
                "--",
                "--profile.num_candidates",
                str(args.boundary_candidates),
                "--profile.tolerance",
                str(args.boundary_tolerance),
                "--profile.min_seconds",
                "2",
                "--profile.max_seconds",
                str(ceiling_seconds),
                "--profile.target_fps",
                str(VIDEO_FPS),
                "--profile.vae_temporal_factor",
                str(model.vae_temporal_factor),
                "--profile.warmup_steps",
                str(min(args.warmup_steps, 2)),
                "--profile.steps",
                str(min(max(args.steps, 1), 5)),
            ),
        )
        result_file = cfg.parent / f"anchor_profile.node{args.node_rank}.json"
        if not result_file.is_file():
            print(
                f"[OOM-GUARD] {model.kind}/anchor_profile did not produce {result_file}; "
                "falling back to analytical ceil(reference_length / 2) boundary so matrix continues.",
                flush=True,
            )
            calibrations[model.kind] = None
            continue
        metrics = json.loads(result_file.read_text())
        calibrations[model.kind] = (int(metrics["long_boundary"]), list(metrics["runtime_coefficients"]))
    args.master_port = base_port + len(probe_cases)
    return calibrations


def _parse_byte_size(text: str) -> int:
    units = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTP])?I?B?", text.strip().upper())
    if not match:
        raise ValueError(f"Cannot parse byte size {text!r}; use forms like 8G or 512M.")
    return int(float(match.group(1)) * units[match.group(2) or ""])


def _kvf_symmetric_bytes_needed(model: WanModel, max_tokens: int, ulysses_size: int, blocks: int) -> int:
    local_rows = max(1, math.ceil(max_tokens / ulysses_size))
    rows = math.ceil(local_rows / min(blocks, local_rows))
    padded_head_dim = next((d for d in (64, 96, 128, 192, 256) if d >= model.attention_head_dim), 256)
    return 8 * rows * model.num_attention_heads * padded_head_dim * 2 + 64 * ulysses_size


def _feasible_kvf_blocks(args, model: WanModel, max_tokens: int, ulysses_size: int) -> list[int]:
    """Filter candidate Q-block counts so NVSHMEM symmetric slots always stay within 85% of the heap."""
    if args.kvf_backend != "nvshmem":
        return list(args.kvf_block_candidates)
    heap_str = args.nvshmem_symmetric_size or os.environ.get("NVSHMEM_SYMMETRIC_SIZE") or "8G"
    safe_limit = int(_parse_byte_size(heap_str) * 0.85)
    valid = [
        b for b in args.kvf_block_candidates if _kvf_symmetric_bytes_needed(model, max_tokens, ulysses_size, b) <= safe_limit
    ]
    if valid:
        return valid
    local_rows = max(1, math.ceil(max_tokens / ulysses_size))
    padded_head_dim = next((d for d in (64, 96, 128, 192, 256) if d >= model.attention_head_dim), 256)
    bytes_per_row = 8 * model.num_attention_heads * padded_head_dim * 2
    max_rows = max(1, (safe_limit - 64 * ulysses_size) // max(1, bytes_per_row))
    min_blocks = min(local_rows, math.ceil(local_rows / max_rows))
    return [max(1, min_blocks)]


def plot_kvf_block_ablation(summary: dict, output_path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print(f"Skipping KVF block ablation plot {output_path}: matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    durations = [int(k) for k in summary["durations"]]
    labels = [f"{s}s" for s in durations]
    candidates = summary["candidate_blocks"]

    fig, (ax_e2e, ax_comp, ax_wait) = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    std_norm = []
    async_norm = []
    for sec in durations:
        row = summary["durations"][str(sec)]
        ref = row["standard_ms_per_step"]
        std_norm.append(1.0)
        async_norm.append(row["async_ms_per_step"] / ref)

    ax_e2e.plot(labels, std_norm, "k--", label="Standard Ulysses")
    ax_e2e.plot(labels, async_norm, "s--", label="Async Ulysses")
    for blocks in candidates:
        e2e_vals = []
        comp_vals = []
        wait_vals = []
        xs = []
        for sec, lbl in zip(durations, labels, strict=True):
            dur_row = summary["durations"][str(sec)]
            entry = dur_row["blocks"].get(str(blocks))
            if entry is None:
                continue
            xs.append(lbl)
            e2e_vals.append(entry["e2e_ms_per_step"] / dur_row["standard_ms_per_step"])
            wait_vals.append(entry["exposed_wait_max_ms_per_step"] or 0.0)
            std_comp = dur_row.get("standard_compute_ms_per_step")
            eff_comp = entry.get("effective_compute_ms_per_step")
            comp_vals.append((eff_comp / std_comp) if (eff_comp and std_comp and std_comp > 0) else 1.0)
        if xs:
            ax_e2e.plot(xs, e2e_vals, "o-", label=f"P_blk={blocks}")
            ax_comp.plot(xs, comp_vals, "o-", label=f"P_blk={blocks}")
            ax_wait.plot(xs, wait_vals, "o-", label=f"P_blk={blocks}")

    ax_comp.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="Full-Q Compute (Std)")
    ax_e2e.set(xlabel="Video duration", ylabel="Normalized step time (Std = 1.0)", title="E2E Step Time vs P_blk")
    ax_e2e.legend(fontsize="x-small")
    ax_comp.set(
        xlabel="Video duration",
        ylabel="Normalized compute time (Full-Q = 1.0)",
        title="FlashAttention Q-Split Compute Cost",
    )
    ax_comp.legend(fontsize="x-small")
    ax_wait.set(
        xlabel="Video duration",
        ylabel="Max exposed comm wait (ms/step)",
        title="Exposed Tail/Wait Comm vs P_blk",
    )
    ax_wait.legend(fontsize="x-small")
    fig.suptitle(
        f"{summary['model']} KVF P_blk Compute–Communication Tradeoff (selected model winner = {summary['model_winner']})"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_and_log_kvf_tradeoff(summary: dict, csv_path: Path) -> None:
    """Write flat CSV and print a clear P_blk FlashAttention vs. Comm tradeoff table to master log."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "cp",
        "duration_s",
        "seq_tokens",
        "p_blk",
        "q_rows_per_block",
        "e2e_ms_per_step",
        "effective_compute_ms_per_step",
        "exposed_comm_wait_ms_per_step",
        "compute_overhead_vs_full_q_pct",
        "comm_hiding_ratio",
        "is_duration_winner",
    ]
    line = "=" * 118
    dash = "-" * 118
    print(f"\n{line}")
    print(
        f"[KVF P_blk TUNING & TRADEOFF REPORT] model={summary['model']} | CP={summary['cp']} | "
        f"model_winner P_blk={summary['model_winner']} | per_duration_winners={summary['per_duration_winners']}"
    )
    print(line)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sec_str, drow in summary["durations"].items():
            std_ms = drow["standard_ms_per_step"]
            std_comm = drow.get("standard_ulysses_comm_ms_per_step")
            std_comp = drow.get("standard_compute_ms_per_step")
            async_ms = drow["async_ms_per_step"]
            toks = drow.get("seq_tokens", 0)
            winner_b = drow["winner_kvf_query_blocks"]
            print(
                f"  Duration {sec_str}s (L={toks:,} tokens) | Standard: total={std_ms:.2f}ms "
                f"(compute={std_comp or 0.0:.2f}ms, comm={std_comm or 0.0:.2f}ms) | Async: total={async_ms:.2f}ms"
            )
            print(f"  {dash[2:]}")
            print(
                f"  {'P_blk':>5s} | {'Q_rows/blk':>10s} | {'Total (ms)':>10s} | {'Compute (ms)':>12s} | "
                f"{'Exp.Comm (ms)':>13s} | {'FA Overhead':>11s} | {'Comm Hidden':>11s} | {'Choice':>8s}"
            )
            print(f"  {dash[2:]}")
            for b_str, brow in drow["blocks"].items():
                is_win = int(b_str) == winner_b
                comp_ms = brow.get("effective_compute_ms_per_step")
                wait_ms = brow.get("exposed_wait_max_ms_per_step")
                ovh_pct = brow.get("compute_overhead_vs_full_q_pct")
                hid = brow.get("comm_hiding_ratio")
                q_rows = brow.get("q_rows_per_block", 0)
                print(
                    f"  {b_str:>5s} | {q_rows:10,d} | {brow['e2e_ms_per_step']:10.2f} | "
                    f"{(comp_ms if comp_ms is not None else 0.0):12.2f} | "
                    f"{(wait_ms if wait_ms is not None else 0.0):13.2f} | "
                    f"{(f'{ovh_pct:+.2f}%' if ovh_pct is not None else 'n/a'):>11s} | "
                    f"{(f'{100.0 * hid:.1f}%' if hid is not None else 'n/a'):>11s} | "
                    f"{('*WINNER*' if is_win else ''):>8s}"
                )
                writer.writerow(
                    {
                        "model": summary["model"],
                        "cp": summary["cp"],
                        "duration_s": sec_str,
                        "seq_tokens": toks,
                        "p_blk": int(b_str),
                        "q_rows_per_block": q_rows,
                        "e2e_ms_per_step": brow["e2e_ms_per_step"],
                        "effective_compute_ms_per_step": comp_ms,
                        "exposed_comm_wait_ms_per_step": wait_ms,
                        "compute_overhead_vs_full_q_pct": ovh_pct,
                        "comm_hiding_ratio": hid,
                        "is_duration_winner": is_win,
                    }
                )
            print(f"  {dash[2:]}")
    print(f"{line}\n", flush=True)


def select_kvf_query_blocks(args, models, ulysses_size, calibrations):
    """Run the Sec. 5.2.3 Q-block count ablation and choose optimal blocks per duration and per model."""
    if args.kvf_query_blocks is not None or args.skip_kvf_block_ablation:
        chosen = args.kvf_query_blocks if args.kvf_query_blocks is not None else 4
        per_duration = {(m.kind, sec): chosen for m in models for sec in args.kvf_seconds}
        per_model = {m.kind: chosen for m in models}
        return per_duration, per_model

    ablation_steps = min(args.kvf_ablation_steps, args.steps) if args.steps > 0 else args.kvf_ablation_steps
    ablation_warmup = min(args.warmup_steps, 2)
    ceiling_seconds = max([args.trace_max_seconds, math.ceil(args.metadata_max_seconds), *args.kvf_seconds])

    model_candidates = {}
    cases = []
    case_index = defaultdict(dict)
    ref_index = {}
    for model in models:
        _, ceiling_tokens = synthetic_workload(args, model, seconds=ceiling_seconds, trace_ratio=None, metadata_frames=None)
        if args.max_pack_tokens is not None:
            ceiling_tokens = max(ceiling_tokens, args.max_pack_tokens)
        feasible = _feasible_kvf_blocks(args, model, ceiling_tokens, ulysses_size)
        model_candidates[model.kind] = feasible
        skipped = [b for b in args.kvf_block_candidates if b not in feasible]
        if skipped:
            print(
                f"{model.kind}/kvf_block_ablation: skipping Q-block counts {skipped} exceeding 85% of NVSHMEM heap; "
                f"testing feasible counts {feasible}.",
                flush=True,
            )
        for sec in args.kvf_seconds:
            ref_cfg = write_config(
                args,
                model,
                f"kvf_block_ablation/{sec}s/reference",
                ulysses_size,
                seconds=sec,
                calibration=calibrations[model.kind],
                warmup_override=ablation_warmup,
                steps_override=ablation_steps,
            )
            cases.append((ref_cfg, ("baseline-sync", "baseline"), ulysses_size, 2))
            ref_index[model.kind, sec] = ref_cfg.parent
            for blocks in feasible:
                blk_cfg = write_config(
                    args,
                    model,
                    f"kvf_block_ablation/{sec}s/blocks_{blocks}",
                    ulysses_size,
                    seconds=sec,
                    calibration=calibrations[model.kind],
                    kvf_query_blocks=blocks,
                    warmup_override=ablation_warmup,
                    steps_override=ablation_steps,
                )
                cases.append((blk_cfg, ("kvf",), ulysses_size, 2))
                case_index[model.kind, sec][blocks] = blk_cfg.parent

    if args.dry_run:
        for model in models:
            print(
                f"{model.kind}/kvf_block_ablation: sweep Q-blocks {model_candidates[model.kind]} "
                f"(+ Standard/Async reference) across {list(args.kvf_seconds)}s at native bandwidth; "
                "select per-duration winners for synthetic_fixed and model-wide winner for mixed/extra-CP runs."
            )
        default_per_dur = {(m.kind, sec): model_candidates[m.kind][0] for m in models for sec in args.kvf_seconds}
        default_per_mod = {m.kind: model_candidates[m.kind][0] for m in models}
        return default_per_dur, default_per_mod

    launch_configs(args, cases, args.out_dir, ("--", "--benchmark.tune_kvf_blocks", "true"))

    per_duration = {}
    per_model = {}
    for model in models:
        feasible = model_candidates[model.kind]
        norm_scores = defaultdict(list)
        duration_records = {}
        for sec in args.kvf_seconds:
            _, seq_tokens = synthetic_workload(args, model, seconds=sec, trace_ratio=None, metadata_frames=None)
            ref_dir = ref_index[model.kind, sec]
            std_file = ref_dir / f"baseline-sync.node{args.node_rank}.json"
            async_file = ref_dir / f"baseline.node{args.node_rank}.json"
            if not (std_file.is_file() and async_file.is_file()):
                print(
                    f"[OOM-GUARD] {model.kind}/kvf_block_ablation/{sec}s missing reference JSON; "
                    f"defaulting {sec}s winner to {feasible[0]}.",
                    flush=True,
                )
                per_duration[model.kind, sec] = feasible[0]
                continue
            std_metrics = json.loads(std_file.read_text())
            async_metrics = json.loads(async_file.read_text())
            std_ms = std_metrics["e2e_ms_per_step"]
            async_ms = async_metrics["e2e_ms_per_step"]
            std_comm = (std_metrics.get("ulysses_comm_ms_per_step") or {}).get("max_across_ranks")
            std_compute = (std_ms - std_comm) if (std_comm is not None and std_ms > std_comm) else None
            block_entries = {}
            for blocks in feasible:
                blk_dir = case_index[model.kind, sec][blocks]
                blk_file = blk_dir / f"kvf.node{args.node_rank}.json"
                if not blk_file.is_file():
                    print(
                        f"[OOM-GUARD] Skipping failed KVF block candidate {blocks} at {model.kind}/{sec}s.",
                        flush=True,
                    )
                    continue
                metrics = json.loads(blk_file.read_text())
                waits = metrics.get("kvf_exposed_wait_ms_per_step") or {}
                kvf_ms = metrics["e2e_ms_per_step"]
                wait_max = waits.get("max_across_ranks")
                eff_compute = (kvf_ms - wait_max) if (wait_max is not None and kvf_ms > wait_max) else None
                comp_ovh_pct = (
                    round(100.0 * (eff_compute - std_compute) / std_compute, 3)
                    if (eff_compute is not None and std_compute is not None and std_compute > 0)
                    else None
                )
                hiding = ((std_ms - kvf_ms) / std_comm) if std_comm and std_comm > 0 else None
                block_entries[blocks] = {
                    "q_rows_per_block": math.ceil(seq_tokens / blocks),
                    "e2e_ms_per_step": kvf_ms,
                    "effective_compute_ms_per_step": round(eff_compute, 3) if eff_compute is not None else None,
                    "compute_overhead_vs_full_q_pct": comp_ovh_pct,
                    "samples_per_second": metrics["samples_per_second"],
                    "exposed_wait_mean_ms_per_step": waits.get("mean_across_ranks"),
                    "exposed_wait_max_ms_per_step": wait_max,
                    "comm_hiding_ratio": hiding,
                }
            if not block_entries:
                per_duration[model.kind, sec] = feasible[0]
                continue
            winner = min(block_entries, key=lambda b: block_entries[b]["e2e_ms_per_step"])
            best_ms = block_entries[winner]["e2e_ms_per_step"]
            per_duration[model.kind, sec] = winner
            for blocks, entry in block_entries.items():
                norm_scores[blocks].append(entry["e2e_ms_per_step"] / best_ms)
            duration_records[str(sec)] = {
                "seq_tokens": seq_tokens,
                "winner_kvf_query_blocks": winner,
                "standard_ms_per_step": std_ms,
                "standard_ulysses_comm_ms_per_step": std_comm,
                "standard_compute_ms_per_step": round(std_compute, 3) if std_compute is not None else None,
                "async_ms_per_step": async_ms,
                "async_comm_hiding_ratio": ((std_ms - async_ms) / std_comm) if std_comm and std_comm > 0 else None,
                "winner_kvf_comm_hiding_ratio": block_entries[winner]["comm_hiding_ratio"],
                "blocks": {str(b): row for b, row in block_entries.items()},
            }
        scored_blocks = [b for b in feasible if norm_scores[b]]
        model_winner = (
            min(scored_blocks, key=lambda b: sum(norm_scores[b]) / len(norm_scores[b]))
            if scored_blocks
            else feasible[0]
        )
        per_model[model.kind] = model_winner
        if args.node_rank == 0:
            ablation_dir = args.out_dir / model.kind / "kvf_block_ablation"
            summary = {
                "model": model.kind,
                "cp": ulysses_size,
                "dp": 2,
                "num_attention_heads": model.num_attention_heads,
                "heads_per_rank": model.num_attention_heads // ulysses_size,
                "candidate_blocks": feasible,
                "ablation_warmup_steps": ablation_warmup,
                "ablation_steps": ablation_steps,
                "per_duration_winners": {str(sec): per_duration[model.kind, sec] for sec in args.kvf_seconds},
                "mean_normalized_step_time": {
                str(b): sum(norm_scores[b]) / len(norm_scores[b]) for b in feasible if norm_scores[b]
            },
                "model_winner": model_winner,
                "durations": duration_records,
            }
            (ablation_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            _write_and_log_kvf_tradeoff(summary, ablation_dir / "kvf_block_tradeoff.csv")
            plot_kvf_block_ablation(summary, ablation_dir / "kvf_block_ablation.png")
            print(
                f"{model.kind}/kvf_block_ablation: selected per-duration winners {summary['per_duration_winners']} "
                f"and model winner kvf_query_blocks={model_winner}",
                flush=True,
            )
    return per_duration, per_model


def run_qfirst_ablation(args, models, ulysses_size, kvf_by_duration, kvf_by_model):
    """Run the operator-level Q-First vs. KV-First forward/backward ablation on both Wan models."""
    if args.skip_qfirst_ablation and not args.qfirst_only:
        return

    durations = list(args.kvf_seconds) if args.kvf_seconds else list(KVF_SECONDS)
    kvf_blocks = sorted({*args.kvf_block_candidates, *kvf_by_model.values(), *kvf_by_duration.values()})
    models_by_kind = {model.kind: model for model in models}

    ablation_dir = args.out_dir / "qfirst_ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    anchor_cfg = write_config(
        args,
        models[0],
        "../qfirst_ablation",
        ulysses_size,
        seconds=durations[0],
        kvf_query_blocks=kvf_blocks[0],
    ).resolve()

    nvlink_cfg = None
    if args.nodes == 2:
        nvlink_dir = args.out_dir / "qfirst_ablation_intranode_nvlink"
        nvlink_dir.mkdir(parents=True, exist_ok=True)
        nvlink_cfg = write_config(
            args,
            models[0],
            "../qfirst_ablation_intranode_nvlink",
            ulysses_size,
            seconds=durations[0],
            kvf_query_blocks=kvf_blocks[0],
        ).resolve()

    if args.dry_run:
        print(
            f"qfirst_ablation (cross-node IB CP={ulysses_size}): benchmark operator-level Standard / Async / "
            f"Q-First (RingKV, SaveAllKV, NVSHMEM) / KV-First (NCCL & NVSHMEM, P_blk={kvf_blocks}) on T2V & TI2V "
            f"across {durations}s -> {ablation_dir.relative_to(args.out_dir)}/qfirst_vs_kvfirst.{{json,csv,png}}"
        )
        if nvlink_cfg is not None:
            print(
                f"qfirst_ablation_intranode_nvlink (intra-node pure NVLink CP={ulysses_size}): benchmark same "
                f"operator matrix on single-node NVLink -> "
                f"{nvlink_cfg.parent.relative_to(args.out_dir)}/qfirst_vs_kvfirst.{{json,csv,png}}"
            )
        return

    warmup_steps = max(3, min(args.warmup_steps, 5))
    timed_steps = max(5, min(args.steps if args.steps > 0 else 15, 15))
    core_args = [
        "--",
        "--ulysses-size",
        str(ulysses_size),
        "--t2v-model",
        str(models_by_kind["t2v"].pipeline),
        "--ti2v-model",
        str(models_by_kind["ti2v"].pipeline),
        "--durations",
        *(str(sec) for sec in durations),
        "--kvf-blocks",
        *(str(blk) for blk in kvf_blocks),
        "--kvf-backend",
        args.kvf_backend,
        "--warmup-steps",
        str(warmup_steps),
        "--steps",
        str(timed_steps),
    ]
    if args.synthetic_latent_height is not None:
        core_args.extend(("--latent-height", str(args.synthetic_latent_height)))
    if args.synthetic_latent_width is not None:
        core_args.extend(("--latent-width", str(args.synthetic_latent_width)))

    launch_configs(args, [(anchor_cfg, ("kvf",), ulysses_size, 2)], args.out_dir, ("--qfirst-ablation", *core_args))
    if nvlink_cfg is not None:
        base_port = args.master_port
        args.master_port = base_port + 1
        try:
            launch_configs(
                args,
                [(nvlink_cfg, ("kvf",), ulysses_size, 2)],
                args.out_dir,
                ("--no-reorder-ranks", "--qfirst-ablation", *core_args),
            )
        finally:
            args.master_port = base_port


def run_operator_breakdown(args, models, ulysses_size):
    """Profile full DiT block operator breakdown (Cross-Node IB vs. Intra-Node NVLink) across durations."""
    if args.skip_operator_breakdown and not args.operator_breakdown_only:
        return

    base_durs = list(args.kvf_seconds) if args.kvf_seconds else list(KVF_SECONDS)
    durations = sorted({5, *base_durs})
    models_by_kind = {model.kind: model for model in models}

    inter_dir = args.out_dir / "operator_breakdown"
    inter_dir.mkdir(parents=True, exist_ok=True)
    inter_cfg = write_config(
        args,
        models[0],
        "../operator_breakdown",
        ulysses_size,
        seconds=base_durs[0],
        kvf_query_blocks=4,
    ).resolve()

    intra_cfg = None
    if args.nodes == 2:
        intra_dir = args.out_dir / "operator_breakdown_intranode_nvlink"
        intra_dir.mkdir(parents=True, exist_ok=True)
        intra_cfg = write_config(
            args,
            models[0],
            "../operator_breakdown_intranode_nvlink",
            ulysses_size,
            seconds=base_durs[0],
            kvf_query_blocks=4,
        ).resolve()

    if args.dry_run:
        print(
            f"operator_breakdown (cross-node IB CP={ulysses_size}): profile full WanTransformerBlock operator times "
            f"(FlashAttn Fwd/Bwd, Ulysses All-to-All, FFN/MLP, QKVO Proj, Cross-Attn, Norm/RoPE/AdaLN) across "
            f"{durations}s on T2V & TI2V -> {inter_dir.relative_to(args.out_dir)}/operator_breakdown.{{json,csv,png}}"
        )
        if intra_cfg is not None:
            print(
                f"operator_breakdown_intranode_nvlink (intra-node NVLink CP={ulysses_size}): profile same operator "
                f"breakdown on single-node NVLink and generate Cross-Node IB vs. NVLink A2A bottleneck shift report -> "
                f"{inter_dir.relative_to(args.out_dir)}/inter_vs_intra_a2a_bottleneck.{{json,csv,png}}"
            )
        return

    warmup_steps = max(2, min(args.warmup_steps, 3))
    timed_steps = max(5, min(args.steps if args.steps > 0 else 8, 8))
    common_args = [
        "--",
        "--ulysses-size",
        str(ulysses_size),
        "--t2v-model",
        str(models_by_kind["t2v"].pipeline),
        "--ti2v-model",
        str(models_by_kind["ti2v"].pipeline),
        "--durations",
        *(str(sec) for sec in durations),
        "--context-tokens",
        str(args.synthetic_context_tokens),
        "--warmup-steps",
        str(warmup_steps),
        "--steps",
        str(timed_steps),
    ]
    if args.synthetic_latent_height is not None:
        common_args.extend(("--latent-height", str(args.synthetic_latent_height)))
    if args.synthetic_latent_width is not None:
        common_args.extend(("--latent-width", str(args.synthetic_latent_width)))

    base_port = args.master_port
    args.master_port = base_port + 2
    try:
        inter_topo = "Cross-Node IB" if args.nodes == 2 else "Intra-Node"
        launch_configs(
            args,
            [(inter_cfg, ("baseline",), ulysses_size, 2)],
            args.out_dir,
            ("--operator-breakdown", *common_args, "--topology-label", inter_topo),
        )
        if intra_cfg is not None:
            args.master_port = base_port + 3
            launch_configs(
                args,
                [(intra_cfg, ("baseline",), ulysses_size, 2)],
                args.out_dir,
                ("--no-reorder-ranks", "--operator-breakdown", *common_args, "--topology-label", "Intra-Node NVLink"),
            )
            if args.node_rank == 0:
                from scripts.profile.profile_operator_breakdown import compare_topologies

                compare_topologies(
                    inter_dir / "operator_breakdown.json",
                    intra_cfg.parent / "operator_breakdown.json",
                    inter_dir,
                )
    finally:
        args.master_port = base_port


def compute_physical_fixed_targets(
    args,
    model: WanModel,
    workload: str,
    ulysses_size: int,
    *,
    metadata=None,
    trace_ratio=None,
    calibration=None,
    synthetic_samples_override=None,
) -> list[tuple[str, float, int]]:
    """Derive 4 physical Fixed-Target budgets covering Low (short memory-wall), Mid, and High (long singleton) regimes."""
    frames = None
    if metadata is not None:
        raw_frames, _ = metadata
        frames = [latent_frames(model, count) for count in raw_frames]
    synthetic, longest = synthetic_workload(
        args,
        model,
        seconds=None,
        trace_ratio=trace_ratio,
        metadata_frames=frames,
        synthetic_samples_override=synthetic_samples_override,
    )
    pt, ph, pw = model.patch_size
    spatial_tokens = (synthetic["latent_height"] // ph) * (synthetic["latent_width"] // pw)
    reference_length = longest
    workload_group = Path(workload).parts[0]
    if trace_ratio is not None or workload_group in ("synthetic_trace", "synthetic_short_skew"):
        max_frames = latent_frames(model, args.trace_max_seconds * VIDEO_FPS)
        reference_length = max(longest, (max_frames // pt) * spatial_tokens)
    elif metadata is not None or workload_group == "metadata":
        max_frames = latent_frames(model, math.ceil(args.metadata_max_seconds) * VIDEO_FPS)
        reference_length = max(longest, (max_frames // pt) * spatial_tokens)
    budget = (
        args.max_pack_tokens
        if args.max_pack_tokens is not None
        else math.ceil(reference_length / ulysses_size) * ulysses_size
    )
    a, b, c = calibration[1] if calibration is not None else [1.0, 0.0, 0.0]

    def var_runtime_of(tokens: int) -> float:
        return (a * tokens + b) * tokens

    # Low regime: runtime ceiling of a pure-short pack (~3.5 s clip) hitting the memory wall S_max,
    # with per-step intercept c charged once per microbatch.
    short_frames = max(2 if model.kind == "ti2v" else 1, latent_frames(model, round(3.5 * VIDEO_FPS)))
    short_tokens = min((short_frames // pt) * spatial_tokens, max(1, budget // 2))
    short_padded = math.ceil(short_tokens / ulysses_size) * ulysses_size
    max_short_batch = max(1, budget // max(1, short_padded))
    var_low = max_short_batch * var_runtime_of(short_tokens)
    var_max = var_runtime_of(reference_length)

    sample_counts = [
        ((int(fc.split(":")[0]) // pt) * spatial_tokens, int(fc.split(":")[1]))
        for fc in synthetic["frame_counts"]
    ]
    total_samples = sum(cnt for _, cnt in sample_counts)
    mean_sample_var = sum(var_runtime_of(tok) * cnt for tok, cnt in sample_counts) / max(1, total_samples)

    var_mid_low = max(var_low * 1.25, mean_sample_var, 0.25 * var_max)
    if var_max > var_low * 1.5:
        var_mid_low = min(var_mid_low, 0.45 * var_max)
    var_mid_high = max(var_mid_low * 1.25, 0.55 * var_max)
    if var_max > var_mid_low * 1.3:
        var_mid_high = min(var_mid_high, 0.80 * var_max)
    var_high = max(var_mid_high * 1.15, var_max)

    flops_per_l2 = 12 * model.num_layers * model.hidden_size
    l2_per_ms = H800_SXM_DENSE_BF16_FLOPS_PER_SECOND * ulysses_size / (1000 * flops_per_l2)
    regimes = (
        ("low_mem_wall", c + var_low),
        ("mid_25pct", c + var_mid_low),
        ("mid_55pct", c + var_mid_high),
        ("high_max_seq", c + var_high),
    )
    return [(label, float(val), max(1, round(val / l2_per_ms))) for label, val in regimes]


def packing_configs(
    args,
    model,
    workload,
    ulysses_size,
    *,
    metadata=None,
    trace_ratio=None,
    calibration=None,
    kvf_query_blocks=None,
):
    if args.fixed_target_runtime is None:
        targets = compute_physical_fixed_targets(
            args,
            model,
            workload,
            ulysses_size,
            metadata=metadata,
            trace_ratio=trace_ratio,
            calibration=calibration,
        )
    else:
        targets = [("custom", args.fixed_target_runtime, None)]
    fixed_target_modes = FIXED_TARGET_MODES if args.full_pairing_ablation else CORE_FIXED_TARGET_MODES
    mixed_modes = MIXED_MODES if args.full_pairing_ablation else CORE_MIXED_MODES
    for label, target, target_ms in targets:
        config = write_config(
            args,
            model,
            f"{workload}/fixed_target/{label}",
            ulysses_size,
            metadata=metadata,
            trace_ratio=trace_ratio,
            fixed_target=target,
            fixed_target_ms=target_ms,
            calibration=calibration,
            kvf_query_blocks=kvf_query_blocks,
        )
        yield config, fixed_target_modes, ulysses_size, 2
    config = write_config(
        args,
        model,
        workload,
        ulysses_size,
        metadata=metadata,
        trace_ratio=trace_ratio,
        calibration=calibration,
        kvf_query_blocks=kvf_query_blocks,
    )
    # Metadata also has a KVF-only comparison with fixed-size microbatches.
    modes = (*FIXED_MODES, *mixed_modes) if metadata is not None else ("baseline", *mixed_modes)
    if workload in ANCHOR_ATTRIBUTION_WORKLOADS and "anchor-nozigzag" not in modes:
        modes = (*modes, "anchor-nozigzag")
    yield config, modes, ulysses_size, 2


def load_metadata_mix(args, models):
    paths = [path.resolve() for path in args.datasets]
    if len(set(paths)) != 3 or not all(path.exists() for path in paths):
        raise ValueError("--datasets requires three distinct existing metadata paths.")
    min_frames = max(min_video_frames(model) for model in models)
    # The temporal RoPE table caps patch tokens per axis, before packing.
    max_frames = min(
        ((model.rope_max_seq_len + 1) * model.patch_size[0] - 1) * model.vae_temporal_factor for model in models
    )
    sources = [
        read_metadata(path, min_frames=min_frames, max_frames=max_frames, max_seconds=args.metadata_max_seconds)
        for path in paths
    ]
    histograms, source_stats = zip(*sources)
    raw_frames, mix = mix_metadata(histograms, args.dataset_ratios, args.metadata_samples)
    mix.update(
        datasets=[str(path) for path in paths],
        source_stats=source_stats,
        sample_limit=args.metadata_samples,
        max_seconds=args.metadata_max_seconds,
        min_frames=min_frames,
        max_model_frames=max_frames,
        target_fps=VIDEO_FPS,
        seed=DATA_SEED,
    )
    return raw_frames, mix


def main():
    args = parse_args()
    fabrics = None
    if args.bandwidth_only and not args.dry_run:
        fabrics = discover(
            args.nodes,
            args.peer,
            args.gpus_per_node,
            master_addr=args.master_addr,
            contention_gbps=args.ib_contention_gbps,
        )
        if not fabrics:
            return
    if not args.dp_scaling_only and not (
        args.t2v_model
        and args.ti2v_model
        and (args.datasets or args.trace_only or args.qfirst_only or args.operator_breakdown_only)
    ):
        raise ValueError("Provide both model paths and, for metadata workloads, --datasets.")
    if args.nodes == 2 and not args.master_addr and not args.dry_run:
        raise ValueError("Set --master-addr to the reachable address of node 0.")
    orig_out_dir = args.out_dir.resolve()
    args.out_dir = orig_out_dir
    if args.bandwidth_only:
        args.out_dir = new_run_directory(args.out_dir) / "inputs"
    ulysses_size = args.gpus_per_node * args.nodes // 2
    dp_scaling_cp = args.dp_scaling_cp if args.dp_scaling_cp is not None else max(2, ulysses_size // 2)
    if args.dp_scaling_only:
        ti2v_only = load_model("ti2v", args.ti2v_model, dp_scaling_cp)
        models = [load_model("t2v", args.t2v_model, ulysses_size)] + [ti2v_only] if args.t2v_model else [ti2v_only]
        dp_meta = load_metadata_mix(args, models) if args.datasets else None
        default_blk = args.kvf_query_blocks if args.kvf_query_blocks is not None else 4
        run_dp_scaling_ablation(args, ti2v_only, dp_meta, {"ti2v": default_blk}, ulysses_size)
        return
    models = [
        load_model("t2v", args.t2v_model, ulysses_size, args.extra_kvf_cp.get("t2v")),
        load_model("ti2v", args.ti2v_model, ulysses_size, args.extra_kvf_cp.get("ti2v")),
    ]
    if args.qfirst_only:
        default_blk = args.kvf_query_blocks if args.kvf_query_blocks is not None else 4
        run_qfirst_ablation(
            args,
            models,
            ulysses_size,
            {(m.kind, sec): default_blk for m in models for sec in (args.kvf_seconds or KVF_SECONDS)},
            {m.kind: default_blk for m in models},
        )
        return
    if args.operator_breakdown_only:
        run_operator_breakdown(args, models, ulysses_size)
        return
    metadata = None if args.trace_only else load_metadata_mix(args, models)
    if args.bandwidth_only:
        calibrations = {}
        kvf_by_model = {}
        for m in models:
            prev_cal = orig_out_dir / m.kind / "anchor_profile" / "anchor_profile.json"
            if prev_cal.is_file():
                cal_data = json.loads(prev_cal.read_text())
                calibrations[m.kind] = (int(cal_data["long_boundary"]), list(cal_data["runtime_coefficients"]))
            else:
                calibrations[m.kind] = None
            prev_kvf = orig_out_dir / m.kind / "kvf_block_ablation" / "ablation_summary.json"
            if args.kvf_query_blocks is not None:
                kvf_by_model[m.kind] = args.kvf_query_blocks
            elif prev_kvf.is_file():
                kvf_by_model[m.kind] = int(json.loads(prev_kvf.read_text())["model_winner"])
            else:
                kvf_by_model[m.kind] = 4
        if any(calibrations[m.kind] is None for m in models):
            fresh_cals = profile_model_boundaries(args, models, ulysses_size)
            for m in models:
                if calibrations[m.kind] is None:
                    calibrations[m.kind] = fresh_cals[m.kind]
        kvf_by_duration = {(m.kind, sec): kvf_by_model[m.kind] for m in models for sec in args.kvf_seconds}
    else:
        calibrations = profile_model_boundaries(args, models, ulysses_size)
        kvf_by_duration, kvf_by_model = select_kvf_query_blocks(args, models, ulysses_size, calibrations)
        run_qfirst_ablation(args, models, ulysses_size, kvf_by_duration, kvf_by_model)
        run_operator_breakdown(args, models, ulysses_size)
    configs = []
    for model in models:
        calibration = calibrations[model.kind]
        model_blocks = kvf_by_model[model.kind]
        if metadata is not None:
            configs.extend(
                packing_configs(
                    args,
                    model,
                    "metadata",
                    ulysses_size,
                    metadata=metadata,
                    calibration=calibration,
                    kvf_query_blocks=model_blocks,
                )
            )
        if args.bandwidth_only:
            continue
        for seconds in args.kvf_seconds:
            fixed = write_config(
                args,
                model,
                f"synthetic_fixed/{seconds}s",
                ulysses_size,
                seconds=seconds,
                calibration=calibration,
                kvf_query_blocks=kvf_by_duration[model.kind, seconds],
            )
            configs.append((fixed, ("baseline-sync", *FIXED_MODES), ulysses_size, 2))
        traces = [("synthetic_trace", args.trace_ratios)]
        if args.short_skew_sweep:
            dedup_skew = [r for r in SHORT_SKEW_RATIOS if r not in set(args.trace_ratios)]
            if dedup_skew:
                traces.append(("synthetic_short_skew", dedup_skew))
        for group, ratios in traces:
            for long, medium, short in ratios:
                workload = f"{group}/L{long}_M{medium}_S{short}"
                configs.extend(
                    packing_configs(
                        args,
                        model,
                        workload,
                        ulysses_size,
                        trace_ratio=(long, medium, short),
                        calibration=calibration,
                        kvf_query_blocks=model_blocks,
                    )
                )

    if not args.bandwidth_only:
        for model in models:
            if model.kind not in args.extra_kvf_cp:
                continue
            cp_size = args.extra_kvf_cp[model.kind]
            for seconds in args.kvf_seconds:
                workload = f"synthetic_fixed_cp{cp_size}/{seconds}s"
                fixed = write_config(
                    args,
                    model,
                    workload,
                    cp_size,
                    dp_replicas=1,
                    seconds=seconds,
                    calibration=calibrations[model.kind],
                    kvf_query_blocks=kvf_by_model[model.kind],
                )
                configs.append((fixed, ("baseline-sync", *FIXED_MODES), cp_size, 1))

    run_configs = configs
    if not args.bandwidth_only:
        configs, run_configs = select_fixed_targets(args, configs)
        launch_configs(args, run_configs, args.out_dir)
        if args.node_rank == 0 and not args.dry_run:
            plot_packing_results(args, configs)
            summarize_anchor_component_attribution(args, models, configs)
        if metadata is not None and not args.skip_ga_ablation:
            run_global_batch_ga_ablation(args, models, metadata, calibrations, kvf_by_model, ulysses_size, configs)
        if not args.skip_dp_scaling:
            ti2v_model = next(m for m in models if m.kind == "ti2v")
            run_dp_scaling_ablation(args, ti2v_model, metadata, kvf_by_model, ulysses_size)
    if not args.skip_bandwidth:
        # Scope bandwidth sweep to the flagship real-distribution main experiment on multimodal & Anchor packing:
        # Compute-Aware Bucketing + Async-Ulysses ("bucketing-cost") and Anchor + Async-Ulysses ("anchor")
        # vs. Anchor Batching + KVF ("combined") on metadata.
        appendix = []
        for config, modes, cp, dp in configs:
            rel_parts = config.parent.relative_to(args.out_dir).parts
            if len(rel_parts) == 2 and rel_parts[1] == "metadata":
                preferred_bw = ("bucketing-cost", "anchor", "combined")
                bw_modes = tuple(m for m in preferred_bw if m in modes)
                if bw_modes:
                    appendix.append((config, bw_modes, cp, dp))
        if args.dry_run:
            runs = sum(len(modes) for _, modes, _, _ in appendix)
            print(
                f"Bandwidth appendix (metadata Compute-Aware Bucketing+Async vs Anchor+Async vs Anchor+KVF): "
                f"{runs} runs per accepted point × {args.bandwidth_repeats} repetitions; InfiniBand user-space "
                "multi-rail (all/half/1) or single-rail CPU RDMA contention (ib_write_bw SW), subject to calibration."
            )
        elif appendix:
            if fabrics is None:
                fabrics = discover(
                    args.nodes,
                    args.peer,
                    args.gpus_per_node,
                    master_addr=args.master_addr,
                    contention_gbps=args.ib_contention_gbps,
                )
            run_sweep(args, appendix, fabrics, launch_configs, None)


def select_fixed_targets(args, configs):
    """Choose one native-bandwidth target per model/workload/placement and reuse the winning measurement."""
    import shutil

    tune_mode = "baseline" if args.full_pairing_ablation else "baseline-cost"
    groups = defaultdict(list)
    for case in configs:
        path, _, cp, dp = case
        if path.parent.parent.name == "fixed_target":
            groups[path.parents[2], cp, dp].append(case)
    excluded = set()
    reused_winner_modes: dict[Path, str] = {}
    previews = {}
    tuning = args.out_dir / "fixed_target_tuning"
    for (workload, cp, dp), cases in groups.items():
        candidates = []
        if len(cases) == 1:
            winner = cases[0][0]
        elif args.dry_run:
            print(
                f"{workload.relative_to(args.out_dir)}: tune {len(cases)} fixed targets ({tune_mode}) on the same full "
                "input at native bandwidth; the measured winner is reused directly without redundant re-run."
            )
            winner = cases[0][0]
            previews[winner] = workload / "fixed_target" / "selected-at-runtime" / winner.name
            reused_winner_modes[previews[winner]] = tune_mode
        else:
            tuning_cases = [(path, (tune_mode,), cp, dp) for path, _, cp, dp in cases]
            launch_configs(args, tuning_cases, tuning, ("--", "--benchmark.tune_fixed_target", "true"))
            valid_case_indices = []
            for case_idx, (path, _, _, _) in enumerate(cases):
                result_path = tuning / path.parent.relative_to(args.out_dir) / f"{tune_mode}.node{args.node_rank}.json"
                if not result_path.is_file():
                    print(
                        f"[OOM-GUARD] Skipping failed fixed-target tuning candidate {result_path}.",
                        flush=True,
                    )
                    continue
                metrics = json.loads(result_path.read_text())
                if metrics.get("video_execution") != "varlen_concat":
                    raise ValueError(f"Expected varlen_concat execution for fixed-target tuning in {result_path}.")
                elapsed = metrics["makespan_seconds"]
                if not math.isfinite(elapsed) or elapsed <= 0 or metrics["samples"] < 1:
                    raise ValueError(f"Invalid fixed-target tuning measurement in {result_path}")
                valid_case_indices.append(case_idx)
                candidates.append(
                    dict(
                        budget=path.parent.name,
                        samples=metrics["samples"],
                        workload_digest=metrics["workload_digest"],
                        seconds=elapsed,
                        result=str(result_path.relative_to(args.out_dir)),
                    )
                )
            if not candidates:
                print(
                    f"[OOM-GUARD] No fixed-target candidate succeeded for {workload}; defaulting to {cases[0][0].parent.name}.",
                    flush=True,
                )
                winner = cases[0][0]
            else:
                if len({(row["samples"], row["workload_digest"]) for row in candidates}) != 1:
                    raise ValueError(f"Fixed-target tuning did not cover the same videos for {workload}.")
                best_cand = min(range(len(candidates)), key=lambda i: candidates[i]["seconds"])
                winner = cases[valid_case_indices[best_cand]][0]
                reused_winner_modes[winner] = tune_mode
                if args.node_rank == 0:
                    src_json = tuning / winner.parent.relative_to(args.out_dir) / f"{tune_mode}.node0.json"
                    dst_json = winner.parent / f"{tune_mode}.json"
                    dst_json.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_json, dst_json)
        excluded.update(path for path, _, _, _ in cases if path != winner)
        if args.node_rank == 0 and not args.dry_run:
            fixed = json.loads(winner.read_text())["benchmark"]
            selection = dict(
                cp=cp,
                dp=dp,
                budget=winner.parent.name,
                tune_mode=tune_mode,
                fixed_target_runtime=fixed["fixed_target_runtime"],
                fixed_target_runtime_ms=fixed["fixed_target_runtime_ms"],
                candidates=candidates,
            )
            (workload / "fixed_target_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    selected_all = [(previews.get(path, path), modes, cp, dp) for path, modes, cp, dp in configs if path not in excluded]
    selected_to_run = []
    for path, modes, cp, dp in selected_all:
        reused = reused_winner_modes.get(path)
        rem_modes = tuple(m for m in modes if m != reused) if reused else modes
        if rem_modes:
            selected_to_run.append((path, rem_modes, cp, dp))
    return selected_all, selected_to_run


def plot_packing_results(args, configs):
    try:
        import matplotlib
    except ImportError:
        print("Skipping packing comparison plots: matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = defaultdict(lambda: defaultdict(dict))
    pack_digests = {}
    for path, modes, _, _ in configs:
        fixed = path.parent.parent.name == "fixed_target"
        if not fixed and "anchor" not in modes:
            continue
        workload = path.parents[2] if fixed else path.parent
        trace = workload.parent.name in ("synthetic_trace", "synthetic_short_skew")
        directory = workload.parent if trace else workload
        for mode in modes:
            base, _, suffix = mode.partition("-")
            if suffix == "nozigzag":
                # Summarized and plotted separately in summarize_anchor_component_attribution.
                continue
            label = {"baseline": "No packing", "bucketing": "Compute-Aware Bucketing"}.get(base, base)
            if fixed:
                label = "Fixed Target" if trace else f"Fixed Target ({path.parent.name})"
            mode_file = path.parent / f"{mode}.json"
            if not mode_file.is_file():
                print(f"[WARN] Skipping missing result {mode_file} during plotting.", flush=True)
                continue
            row = json.loads(mode_file.read_text())
            if "pack_digest" in row:
                key = (path, base, row.get("short_fill_policy"))
                if pack_digests.setdefault(key, row["pack_digest"]) != row["pack_digest"]:
                    raise ValueError(f"DP pairing changed packs for {path.parent}/{base}.")
            if not args.full_pairing_ablation:
                comparisons[directory, "fair"][label][workload.name] = row
            else:
                if not suffix:
                    comparisons[directory, "native"][label][workload.name] = row
                pairing = row.get("dp_pairing")
                if pairing in ("cost", "random"):
                    comparisons[directory, pairing][label][workload.name] = row

    # Share deduplicated short-skew ratios (e.g., L1_M0_S49) from synthetic_trace into synthetic_short_skew plots.
    if args.short_skew_sweep:
        skew_mix_names = {f"L{l}_M{m}_S{s}" for l, m, s in SHORT_SKEW_RATIOS}
        for (directory, pairing), series in list(comparisons.items()):
            if directory.name != "synthetic_trace":
                continue
            skew_dir = directory.parent / "synthetic_short_skew"
            for label, mixtures in series.items():
                for mix_name, row in mixtures.items():
                    if mix_name in skew_mix_names:
                        comparisons[skew_dir, pairing][label].setdefault(mix_name, row)

    for (directory, pairing), series in comparisons.items():
        if "anchor" not in series:
            continue
        anchors = series["anchor"]
        skew = directory.name == "synthetic_short_skew"
        trace = skew or directory.name == "synthetic_trace"
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for label, mixtures in series.items():
            seconds, normalized, valid_mixes = [], [], []
            ordered_items = (
                sorted(mixtures.items(), key=lambda kv: int(kv[0].split("_S")[1])) if skew else list(mixtures.items())
            )
            for mix, row in ordered_items:
                if mix not in anchors:
                    continue
                anchor = anchors[mix]
                expected_exec = "dense_rows" if label == "Compute-Aware Bucketing" else "varlen_concat"
                if row.get("video_execution") != expected_exec or anchor.get("video_execution") != "varlen_concat":
                    raise ValueError(f"Regenerate {directory}/{mix} with matching video execution before plotting.")
                if (row["workload_digest"], row["samples"]) != (anchor["workload_digest"], anchor["samples"]):
                    raise ValueError(f"{label} and Anchor measured different inputs for {directory}/{mix}.")
                valid_mixes.append(mix)
                seconds.append(row["makespan_seconds"])
                normalized.append(seconds[-1] / anchor["makespan_seconds"])
            if not valid_mixes:
                continue
            for ax, values in zip(axes, (seconds, normalized)):
                if skew:
                    shorts = [int(mix.split("_S")[1]) for mix in valid_mixes]
                    percentages = [100 * n / (1 + n) for n in shorts]
                    ax.plot(percentages, values, "o-", label=label)
                elif trace:
                    ax.plot(valid_mixes, values, "o-", label=label)
                else:
                    ax.barh(label, values[0])
        for ax, unit in zip(axes, ("Makespan (s)", "Normalized makespan (Anchor = 1)")):
            if skew:
                ax.set(xlabel="Short videos (%)", ylabel=unit)
            elif trace:
                ax.tick_params(axis="x", labelrotation=35)
                ax.set(xlabel="Video length mixture (long / medium / short)", ylabel=unit)
            else:
                ax.set_xlabel(unit)
        if trace:
            axes[-1].legend(fontsize="small")
        fig.suptitle(f"{directory.relative_to(args.out_dir)} ({pairing} DP pairing)")
        filename = "packing_comparison.png" if pairing in ("native", "fair") else f"packing_comparison_{pairing}.png"
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / filename, dpi=160)
        plt.close(fig)


def summarize_anchor_component_attribution(args, models, configs) -> None:
    """Report (1) per-round Long vs. Short GPU seconds across all workloads and (2) Long-Anchor vs. ZigzagFill attribution."""
    for model in models:
        m_dir = args.out_dir / model.kind
        workload_entries: dict[str, dict[str, dict]] = defaultdict(dict)
        for path, modes, _, _ in configs:
            rel = path.parent.relative_to(args.out_dir).parts
            if not rel or rel[0] != model.kind:
                continue
            fixed = path.parent.parent.name == "fixed_target"
            w_path = path.parents[2] if fixed else path.parent
            w_name = str(w_path.relative_to(m_dir))
            if w_name.startswith("synthetic_fixed"):
                continue
            for mode in modes:
                m_file = path.parent / f"{mode}.json"
                if not m_file.is_file():
                    continue
                key = "fixed_target" if fixed else mode
                workload_entries[w_name][key] = json.loads(m_file.read_text())

        if not workload_entries:
            continue

        regime_rows = []
        attrib_rows = []
        sep = "=" * 124
        dash = "-" * 124
        print(f"\n{sep}")
        print(f"[ANCHOR BATCHING LONG-ROUND vs. SHORT-ZIGZAG RUNTIME & ATTRIBUTION REPORT] model={model.kind}")
        print(sep)
        for w_name in sorted(workload_entries):
            modes_map = workload_entries[w_name]
            for m_key, row in modes_map.items():
                rb = row.get("regime_runtime_breakdown") or {}
                lr = rb.get("long_rounds") or {}
                sr = rb.get("short_rounds") or {}
                regime_rows.append(
                    {
                        "model": model.kind,
                        "workload": w_name,
                        "mode": m_key,
                        "makespan_s": round(row.get("makespan_seconds", 0.0), 4),
                        "long_rounds": lr.get("rounds", 0),
                        "long_videos": lr.get("videos", 0),
                        "long_gpu_s": lr.get("gpu_seconds", 0.0),
                        "long_pct_time": lr.get("pct_of_round_time", 0.0),
                        "short_rounds": sr.get("rounds", 0),
                        "short_videos": sr.get("videos", 0),
                        "short_gpu_s": sr.get("gpu_seconds", 0.0),
                        "short_pct_time": sr.get("pct_of_round_time", 0.0),
                    }
                )

            if all(k in modes_map for k in ("spfhp-cost", "anchor-nozigzag", "anchor")):
                t_spfhp = modes_map["spfhp-cost"]["makespan_seconds"]
                t_nozig = modes_map["anchor-nozigzag"]["makespan_seconds"]
                t_anchor = modes_map["anchor"]["makespan_seconds"]
                t_comb = modes_map.get("combined", {}).get("makespan_seconds")
                t_bkt = modes_map.get("bucketing-cost", {}).get("makespan_seconds")
                t_ft = modes_map.get("fixed_target", {}).get("makespan_seconds")
                total_saved = t_spfhp - t_anchor
                long_saved = t_spfhp - t_nozig
                zigzag_saved = t_nozig - t_anchor
                long_share_pct = round(100.0 * long_saved / total_saved, 2) if abs(total_saved) > 1e-6 else 0.0
                zigzag_share_pct = round(100.0 * zigzag_saved / total_saved, 2) if abs(total_saved) > 1e-6 else 0.0
                anc_rb = modes_map["anchor"].get("regime_runtime_breakdown") or {}
                anc_long_s = (anc_rb.get("long_rounds") or {}).get("gpu_seconds", 0.0)
                anc_short_s = (anc_rb.get("short_rounds") or {}).get("gpu_seconds", 0.0)
                print(
                    f"  Workload: {w_name:<28s} | SPFHP-cost={t_spfhp:.2f}s -> +LongAnchorOnly={t_nozig:.2f}s "
                    f"-> +ZigzagFill(Anchor)={t_anchor:.2f}s"
                    + (f" -> +KVF(Combined)={t_comb:.2f}s" if t_comb else "")
                )
                print(
                    f"    Total Saved vs SPFHP-cost: {total_saved:+.2f}s | "
                    f"Long-Sequence Anchor Isolation: {long_saved:+.2f}s ({long_share_pct:.1f}%) | "
                    f"Short-Sequence ZigzagFill: {zigzag_saved:+.2f}s ({zigzag_share_pct:.1f}%)"
                )
                print(
                    f"    Anchor Internal Round Time: Long-Anchor Rounds = {anc_long_s:.2f}s, "
                    f"Short-Zigzag Rounds = {anc_short_s:.2f}s"
                )
                print(f"  {dash[2:]}")
                attrib_rows.append(
                    {
                        "model": model.kind,
                        "workload": w_name,
                        "bucketing_cost_s": round(t_bkt, 4) if t_bkt is not None else None,
                        "fixed_target_cost_s": round(t_ft, 4) if t_ft is not None else None,
                        "spfhp_cost_s": round(t_spfhp, 4),
                        "anchor_no_zigzag_s": round(t_nozig, 4),
                        "anchor_full_s": round(t_anchor, 4),
                        "combined_kvf_s": round(t_comb, 4) if t_comb is not None else None,
                        "total_saved_vs_spfhp_s": round(total_saved, 4),
                        "long_anchor_isolation_saved_s": round(long_saved, 4),
                        "short_zigzag_fill_saved_s": round(zigzag_saved, 4),
                        "long_anchor_contribution_pct": long_share_pct,
                        "short_zigzag_contribution_pct": zigzag_share_pct,
                        "anchor_long_rounds_gpu_s": anc_long_s,
                        "anchor_short_rounds_gpu_s": anc_short_s,
                    }
                )
        print(f"{sep}\n", flush=True)

        summary_payload = {
            "model": model.kind,
            "component_attribution": attrib_rows,
            "regime_runtime_breakdown": regime_rows,
        }
        (m_dir / "anchor_component_attribution.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
        if regime_rows:
            with (m_dir / "anchor_long_short_round_times.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(regime_rows[0].keys()))
                writer.writeheader()
                writer.writerows(regime_rows)
        if attrib_rows:
            with (m_dir / "anchor_component_attribution.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(attrib_rows[0].keys()))
                writer.writeheader()
                writer.writerows(attrib_rows)
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, (ax_m, ax_s) = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
                xs = list(range(len(attrib_rows)))
                w_lbls = [r["workload"].replace("synthetic_", "") for r in attrib_rows]
                w = 0.22
                ax_m.bar([x - 1.5 * w for x in xs], [r["spfhp_cost_s"] for r in attrib_rows], width=w, label="SPFHP-cost")
                ax_m.bar(
                    [x - 0.5 * w for x in xs],
                    [r["anchor_no_zigzag_s"] for r in attrib_rows],
                    width=w,
                    label="+ Long-Anchor Only (w/o Zigzag)",
                )
                ax_m.bar([x + 0.5 * w for x in xs], [r["anchor_full_s"] for r in attrib_rows], width=w, label="+ ZigzagFill (Anchor)")
                if all(r["combined_kvf_s"] is not None for r in attrib_rows):
                    ax_m.bar(
                        [x + 1.5 * w for x in xs],
                        [r["combined_kvf_s"] for r in attrib_rows],
                        width=w,
                        label="+ KVF (Combined)",
                    )
                ax_m.set_xticks(xs, w_lbls)
                ax_m.set_ylabel("Makespan (s)")
                ax_m.set_title(f"{model.kind.upper()} — Stepwise Component Ablation")
                ax_m.legend(fontsize="x-small")

                long_s = [r["anchor_long_rounds_gpu_s"] for r in attrib_rows]
                short_s = [r["anchor_short_rounds_gpu_s"] for r in attrib_rows]
                ax_s.bar(xs, long_s, width=0.45, color="#d0021b", label="Long-Anchor Rounds (s >= L_bound)")
                ax_s.bar(xs, short_s, bottom=long_s, width=0.45, color="#4a90e2", label="Short-Zigzag Rounds (s < L_bound)")
                ax_s.set_xticks(xs, w_lbls)
                ax_s.set_ylabel("Synchronized Round GPU Time (s)")
                ax_s.set_title(f"{model.kind.upper()} — Anchor Time in Long vs. Short Rounds")
                ax_s.legend(fontsize="x-small")
                fig.savefig(m_dir / "anchor_component_attribution.png", dpi=160)
                plt.close(fig)
            except ImportError:
                pass


def run_global_batch_ga_ablation(args, models, metadata, calibrations, kvf_by_model, ulysses_size, configs) -> None:
    """Evaluate KVF + Anchor training-time savings under equal Global Batch Size and true HSDP gradient accumulation."""
    selected_ft: dict[str, tuple[float | None, int | None]] = {}
    for path, _, _, _ in configs:
        rel = path.parent.relative_to(args.out_dir).parts
        if len(rel) >= 4 and rel[1] == "metadata" and rel[2] == "fixed_target":
            if path.is_file():
                bench = json.loads(path.read_text()).get("benchmark") or {}
                selected_ft[rel[0]] = (bench.get("fixed_target_runtime"), bench.get("fixed_target_runtime_ms"))
            else:
                selected_ft[rel[0]] = (None, None)

    ga_modes = ("bucketing-cost", "spfhp-cost", "anchor", "combined")
    if args.dry_run:
        print(
            f"metadata_ga_ablation: benchmark equal-global-batch true HSDP gradient accumulation "
            f"(target_global_batch_videos={args.ga_global_batch_videos}; main matrix stays GA=1) across "
            f"Fixed-Target-cost + {list(ga_modes)} on T2V & TI2V metadata ({args.metadata_samples} clips) -> "
            "<model>/metadata_ga_ablation/ga_global_batch_summary.{json,csv,png}"
        )
        return

    base_port = args.master_port
    port_cursor = base_port + 800
    try:
        for model in models:
            cal = calibrations[model.kind]
            m_blocks = kvf_by_model[model.kind]
            ft_val, ft_ms = selected_ft.get(model.kind, (None, None))
            for gbs in args.ga_global_batch_videos:
                w_base = f"metadata_ga_ablation/gbs_{gbs}"
                cases = []
                if ft_val is not None:
                    ft_cfg = write_config(
                        args,
                        model,
                        f"{w_base}/fixed_target",
                        ulysses_size,
                        metadata=metadata,
                        fixed_target=ft_val,
                        fixed_target_ms=ft_ms,
                        calibration=cal,
                        kvf_query_blocks=m_blocks,
                        warmup_override=1,
                    )
                    cases.append((ft_cfg, ("baseline-cost",), ulysses_size, 2))
                main_cfg = write_config(
                    args,
                    model,
                    w_base,
                    ulysses_size,
                    metadata=metadata,
                    calibration=cal,
                    kvf_query_blocks=m_blocks,
                    warmup_override=1,
                )
                cases.append((main_cfg, ga_modes, ulysses_size, 2))
                args.master_port = port_cursor
                port_cursor += sum(len(m) for _, m, _, _ in cases)
                launch_configs(
                    args,
                    cases,
                    args.out_dir,
                    ("--", "--benchmark.target_global_batch_videos", str(gbs)),
                )

            if args.node_rank == 0:
                _summarize_ga_global_batch(args, model)
    finally:
        args.master_port = base_port


def _summarize_ga_global_batch(args, model: WanModel) -> None:
    m_dir = args.out_dir / model.kind
    ga_root = m_dir / "metadata_ga_ablation"
    ga_root.mkdir(parents=True, exist_ok=True)

    # Collect GA=1 reference from Stage 5 metadata + each GBS setting
    points: list[tuple[str, int, Path, Path | None]] = []
    ft_sel_file = m_dir / "metadata" / "fixed_target_selection.json"
    ga1_ft_dir = None
    if ft_sel_file.is_file():
        sel_b = json.loads(ft_sel_file.read_text()).get("budget")
        if sel_b:
            ga1_ft_dir = m_dir / "metadata" / "fixed_target" / sel_b
    points.append(("GA=1 (Main)", 0, m_dir / "metadata", ga1_ft_dir))
    for gbs in args.ga_global_batch_videos:
        d = ga_root / f"gbs_{gbs}"
        points.append((f"GBS={gbs} (True GA)", gbs, d, d / "fixed_target"))

    rows = []
    sep = "=" * 124
    dash = "-" * 124
    print(f"\n{sep}")
    print(f"[EQUAL GLOBAL BATCH & TRUE HSDP GRADIENT ACCUMULATION REPORT] model={model.kind} (metadata {args.metadata_samples} clips)")
    print(sep)
    for setting_lbl, gbs_val, main_d, ft_d in points:
        entries: dict[str, dict] = {}
        if ft_d and (ft_d / "baseline-cost.json").is_file():
            entries["Fixed-Target (-cost)"] = json.loads((ft_d / "baseline-cost.json").read_text())
        for m_file, m_lbl in (
            ("bucketing-cost.json", "Compute-Aware Bucketing"),
            ("spfhp-cost.json", "SPFHP (-cost)"),
            ("anchor.json", "Anchor Batching"),
            ("combined.json", "Combined (Anchor+KVF)"),
        ):
            fp = main_d / m_file
            if fp.is_file():
                entries[m_lbl] = json.loads(fp.read_text())
        if not entries:
            continue
        comb_s = entries.get("Combined (Anchor+KVF)", {}).get("makespan_seconds")
        anc_s = entries.get("Anchor Batching", {}).get("makespan_seconds")
        print(f"  Setting: {setting_lbl}")
        print(f"  {dash[2:]}")
        print(
            f"  {'Strategy':<25s} | {'Makespan(s)':>11s} | {'Opt.Steps':>9s} | {'Mean GA':>8s} | "
            f"{'Vids/Step':>9s} | {'Saved by Anchor':>15s} | {'Saved by Anchor+KVF':>19s}"
        )
        print(f"  {dash[2:]}")
        for strat_lbl, data in entries.items():
            ms_s = data["makespan_seconds"]
            opt_steps = data["steps"]
            mean_ga = data.get("mean_ga_microbatches_per_step", 1.0)
            vids_step = data.get("mean_videos_per_global_batch", data["samples"] / max(1, opt_steps))
            anc_save = (100.0 * (ms_s - anc_s) / ms_s) if (anc_s and ms_s > 0) else 0.0
            comb_save = (100.0 * (ms_s - comb_s) / ms_s) if (comb_s and ms_s > 0) else 0.0
            print(
                f"  {strat_lbl:<25s} | {ms_s:11.2f} | {opt_steps:9d} | {mean_ga:8.2f} | "
                f"{vids_step:9.1f} | {anc_save:+14.1f}% | {comb_save:+18.1f}%"
            )
            rows.append(
                {
                    "model": model.kind,
                    "setting": setting_lbl,
                    "target_global_batch_videos": gbs_val,
                    "strategy": strat_lbl,
                    "makespan_seconds": round(ms_s, 4),
                    "samples_per_second": round(data["samples_per_second"], 4),
                    "optimizer_steps": opt_steps,
                    "total_microbatch_rounds": data.get("total_microbatch_rounds", opt_steps),
                    "mean_ga_microbatches_per_step": mean_ga,
                    "mean_videos_per_global_batch": vids_step,
                    "time_saved_by_anchor_pct": round(anc_save, 2),
                    "time_saved_by_combined_kvf_pct": round(comb_save, 2),
                }
            )
        print(f"  {dash[2:]}")
    print(f"{sep}\n", flush=True)

    (ga_root / "ga_global_batch_summary.json").write_text(json.dumps({"model": model.kind, "rows": rows}, indent=2) + "\n")
    if rows:
        with (ga_root / "ga_global_batch_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            settings = list(dict.fromkeys(r["setting"] for r in rows))
            strats = list(dict.fromkeys(r["strategy"] for r in rows))
            fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
            n_s = max(1, len(strats))
            w = min(0.16, 0.78 / n_s)
            for s_idx, strat in enumerate(strats):
                xs = []
                ys = []
                for g_idx, setting in enumerate(settings):
                    match = next((r for r in rows if r["setting"] == setting and r["strategy"] == strat), None)
                    if match is not None:
                        xs.append(g_idx + (s_idx - (n_s - 1) / 2) * w)
                        ys.append(match["makespan_seconds"])
                if xs:
                    ax.bar(xs, ys, width=w * 0.92, label=strat)
            ax.set_xticks(range(len(settings)), settings)
            ax.set_ylabel("Epoch Makespan (s)")
            ax.set_title(f"{model.kind.upper()} — Training Time under GA=1 vs. Equal-Global-Batch HSDP Gradient Accumulation")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(fontsize="x-small")
            fig.savefig(ga_root / "ga_global_batch_summary.png", dpi=160)
            plt.close(fig)
        except ImportError:
            pass


def _feasible_dp_scaling_replicas(args, model: WanModel, cp_size: int) -> list[int]:
    if model.num_attention_heads % cp_size != 0:
        raise ValueError(
            f"{model.kind.upper()} num_attention_heads ({model.num_attention_heads}) must be divisible by CP={cp_size}."
        )
    feasible = []
    for dp in args.dp_scaling_replicas:
        total_gpus = cp_size * dp
        if total_gpus % args.nodes != 0:
            continue
        gpn = total_gpus // args.nodes
        if gpn > args.gpus_per_node or gpn < 1:
            continue
        if args.nodes == 2 and gpn % dp != 0:
            continue
        feasible.append(dp)
    return feasible


def run_dp_scaling_ablation(args, model: WanModel, metadata, kvf_by_model: dict[str, int], main_ulysses_size: int) -> None:
    """Run real-GPU Anchor Batching DP-scaling ablation on TI2V-5B (CP=4, DP in {2,3,4}) + calibrated DP=2..32 simulation."""
    import shutil

    cp_size = args.dp_scaling_cp if args.dp_scaling_cp is not None else max(2, main_ulysses_size // 2)
    feasible_dps = _feasible_dp_scaling_replicas(args, model, cp_size)
    skipped_dps = [d for d in args.dp_scaling_replicas if d not in feasible_dps]
    if skipped_dps:
        print(
            f"{model.kind}/dp_scaling_ablation: skipping DP={skipped_dps} not fitting {args.nodes}x{args.gpus_per_node} GPUs "
            f"at CP={cp_size}; running feasible real-GPU DP={feasible_dps}.",
            flush=True,
        )
    if not feasible_dps:
        print(f"[WARN] No feasible DP replicas at CP={cp_size} on {args.nodes}x{args.gpus_per_node} GPUs; skipping.", flush=True)
        return

    lcm_dp = math.lcm(*feasible_dps)
    workloads: list[tuple[str, tuple | None, tuple[int, int, int] | None, int | None]] = []
    if metadata is not None:
        raw_frames, mix = metadata
        aligned_n = (len(raw_frames) // lcm_dp) * lcm_dp
        if aligned_n >= lcm_dp:
            dp_meta = (raw_frames[:aligned_n], {**mix, "dp_scaling_aligned_samples": aligned_n})
            workloads.append(("metadata", dp_meta, None, None))
    for ratio in DP_SCALING_TRACE_RATIOS:
        unit = math.lcm(sum(ratio), lcm_dp)
        syn_n = max(unit, math.ceil(args.synthetic_samples / unit) * unit)
        l, m, s = ratio
        workloads.append((f"L{l}_M{m}_S{s}", None, ratio, syn_n))

    ceiling_seconds = max(args.trace_max_seconds, math.ceil(args.metadata_max_seconds))
    _, ceiling_tokens = synthetic_workload(args, model, seconds=ceiling_seconds, trace_ratio=None, metadata_frames=None)
    if args.max_pack_tokens is not None:
        ceiling_tokens = max(ceiling_tokens, args.max_pack_tokens)
    feasible_blks = _feasible_kvf_blocks(args, model, ceiling_tokens, cp_size)
    pref_blk = kvf_by_model.get(model.kind, 4)
    cp_kvf_blocks = pref_blk if pref_blk in feasible_blks else min(feasible_blks, key=lambda b: abs(b - pref_blk))

    dp_modes = ("bucketing-cost", "spfhp-cost", "anchor", "combined")
    if args.dry_run:
        w_desc = [f"{w_name} ({syn_n or len(w_meta[0])} clips)" for w_name, w_meta, _, syn_n in workloads]
        print(
            f"{model.kind}/dp_scaling_ablation (CP={cp_size}, real-GPU DP={feasible_dps} + calibrated sim DP={list(DEFAULT_DP_SCALING_SIM_REPLICAS)}): "
            f"calibrate CP={cp_size} boundary & R(s), tune Fixed-Target (-cost) at DP={max(feasible_dps)}, and benchmark "
            f"Fixed-Target-cost + {list(dp_modes)} across {w_desc} -> "
            f"{model.kind}/dp_scaling_ablation/dp_scaling_summary.{{json,csv,png}}"
        )
        return

    base_port = args.master_port
    port_cursor = base_port + 900
    try:
        # 1. Calibrate hardware compute-saturation boundary L_bound and quadratic cost model R(s) at CP=cp_size.
        cp_calibration = None
        fit_ms_coeffs = None
        if args.long_boundary is None and not args.skip_boundary_profile:
            prof_dp = feasible_dps[0]
            prof_cfg = write_config(
                args,
                model,
                f"dp_scaling_ablation/anchor_profile_cp{cp_size}",
                cp_size,
                dp_replicas=prof_dp,
                seconds=ceiling_seconds,
            )
            args.master_port = port_cursor
            port_cursor += 2
            launch_configs(
                args,
                [(prof_cfg, ("anchor",), cp_size, prof_dp)],
                args.out_dir,
                (
                    "--profile-boundary",
                    "--",
                    "--profile.num_candidates",
                    str(args.boundary_candidates),
                    "--profile.tolerance",
                    str(args.boundary_tolerance),
                    "--profile.min_seconds",
                    "2",
                    "--profile.max_seconds",
                    str(ceiling_seconds),
                    "--profile.target_fps",
                    str(VIDEO_FPS),
                    "--profile.vae_temporal_factor",
                    str(model.vae_temporal_factor),
                    "--profile.warmup_steps",
                    str(min(args.warmup_steps, 2)),
                    "--profile.steps",
                    str(min(max(args.steps, 1), 5)),
                ),
            )
            prof_file = prof_cfg.parent / f"anchor_profile.node{args.node_rank}.json"
            if prof_file.is_file():
                p_metrics = json.loads(prof_file.read_text())
                cp_calibration = (int(p_metrics["long_boundary"]), list(p_metrics["runtime_coefficients"]))
                fit_ms_coeffs = list(p_metrics.get("fit_ms_coefficients") or p_metrics["runtime_coefficients"])
            else:
                print(
                    f"[OOM-GUARD] {prof_file} not produced; falling back to analytical ceil(reference_length / 2) at CP={cp_size}.",
                    flush=True,
                )

        # 2. Tune Fixed-Target (-cost) once per workload at max(feasible_dps) (reusing winner directly), then run all DP degrees.
        tune_dp = max(feasible_dps)
        tune_root = args.out_dir / "fixed_target_tuning"
        selected_targets: dict[str, tuple[str, float | None, int | None]] = {}
        for w_name, w_meta, w_ratio, syn_n in workloads:
            if args.fixed_target_runtime is not None:
                selected_targets[w_name] = ("custom", args.fixed_target_runtime, None)
            else:
                targets = compute_physical_fixed_targets(
                    args,
                    model,
                    f"dp_scaling_ablation/{w_name}",
                    cp_size,
                    metadata=w_meta,
                    trace_ratio=w_ratio,
                    calibration=cp_calibration,
                    synthetic_samples_override=syn_n,
                )
                t_cases = []
                for t_lbl, t_val, t_ms in targets:
                    t_cfg = write_config(
                        args,
                        model,
                        f"dp_scaling_ablation/{w_name}/dp_{tune_dp}/fixed_target_candidates/{t_lbl}",
                        cp_size,
                        dp_replicas=tune_dp,
                        metadata=w_meta,
                        trace_ratio=w_ratio,
                        fixed_target=t_val,
                        fixed_target_ms=t_ms,
                        calibration=cp_calibration,
                        kvf_query_blocks=cp_kvf_blocks,
                        synthetic_samples_override=syn_n,
                    )
                    t_cases.append((t_lbl, t_val, t_ms, t_cfg))
                args.master_port = port_cursor
                port_cursor += len(t_cases)
                launch_configs(
                    args,
                    [(cfg, ("baseline-cost",), cp_size, tune_dp) for _, _, _, cfg in t_cases],
                    tune_root,
                    ("--", "--benchmark.tune_fixed_target", "true"),
                )
                best_entry = None
                for t_lbl, t_val, t_ms, t_cfg in t_cases:
                    res_p = tune_root / t_cfg.parent.relative_to(args.out_dir) / f"baseline-cost.node{args.node_rank}.json"
                    if not res_p.is_file():
                        continue
                    t_metrics = json.loads(res_p.read_text())
                    elapsed = t_metrics.get("makespan_seconds", float("inf"))
                    if math.isfinite(elapsed) and elapsed > 0 and (best_entry is None or elapsed < best_entry[0]):
                        best_entry = (elapsed, t_lbl, t_val, t_ms, res_p)
                if best_entry is None:
                    t_lbl, t_val, t_ms, _ = t_cases[0]
                    selected_targets[w_name] = (t_lbl, t_val, t_ms)
                else:
                    _, t_lbl, t_val, t_ms, best_res_p = best_entry
                    selected_targets[w_name] = (t_lbl, t_val, t_ms)
                    if args.node_rank == 0:
                        reused_dst = (
                            args.out_dir
                            / model.kind
                            / "dp_scaling_ablation"
                            / w_name
                            / f"dp_{tune_dp}"
                            / "fixed_target"
                            / "baseline-cost.json"
                        )
                        reused_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(best_res_p, reused_dst)

            win_lbl, win_val, win_ms = selected_targets[w_name]
            for dp in feasible_dps:
                dp_base = f"dp_scaling_ablation/{w_name}/dp_{dp}"
                dp_cases = []
                ft_cfg = write_config(
                    args,
                    model,
                    f"{dp_base}/fixed_target",
                    cp_size,
                    dp_replicas=dp,
                    metadata=w_meta,
                    trace_ratio=w_ratio,
                    fixed_target=win_val,
                    fixed_target_ms=win_ms,
                    calibration=cp_calibration,
                    kvf_query_blocks=cp_kvf_blocks,
                    synthetic_samples_override=syn_n,
                )
                reused_ft = (
                    dp == tune_dp
                    and args.fixed_target_runtime is None
                    and (ft_cfg.parent / "baseline-cost.json").is_file()
                )
                # Keep node 0 and node 1 strictly synchronized: only skip re-running tune_dp when
                # tune_fixed_target succeeded on this node as well.
                tune_ok_here = (
                    dp == tune_dp
                    and args.fixed_target_runtime is None
                    and (
                        tune_root
                        / model.kind
                        / "dp_scaling_ablation"
                        / w_name
                        / f"dp_{tune_dp}"
                        / "fixed_target_candidates"
                        / win_lbl
                        / f"baseline-cost.node{args.node_rank}.json"
                    ).is_file()
                )
                if not (reused_ft or tune_ok_here):
                    dp_cases.append((ft_cfg, ("baseline-cost",), cp_size, dp))
                main_cfg = write_config(
                    args,
                    model,
                    dp_base,
                    cp_size,
                    dp_replicas=dp,
                    metadata=w_meta,
                    trace_ratio=w_ratio,
                    calibration=cp_calibration,
                    kvf_query_blocks=cp_kvf_blocks,
                    synthetic_samples_override=syn_n,
                )
                dp_cases.append((main_cfg, dp_modes, cp_size, dp))
                args.master_port = port_cursor
                port_cursor += sum(len(m) for _, m, _, _ in dp_cases)
                launch_configs(args, dp_cases, args.out_dir)

        if args.node_rank == 0:
            _summarize_dp_scaling_ablation(
                args,
                model,
                cp_size,
                feasible_dps,
                workloads,
                selected_targets,
                cp_calibration,
                fit_ms_coeffs,
            )
    finally:
        args.master_port = base_port


def _simulate_dp_scaling_curve(
    args,
    model: WanModel,
    cp_size: int,
    base_lengths: list[int],
    spatial_grid: tuple[int, int],
    boundary: int,
    budget: int,
    norm_coeffs: list[float],
    cost_ms_coeffs: list[float],
    fixed_target_val: float | None,
    sim_dps: tuple[int, ...],
    real_dps: set[int],
) -> list[dict]:
    """Simulate DP scaling across DP=2..32 with the exact runtime planners and CP=4 hardware-calibrated R(s)."""
    from scripts.profile.benchmark_memdual import _fixed_target_rounds
    from scripts.profile.memdual_packing import (
        align_packs,
        bucket_rounds,
        capacity_rounds,
        dense_pack_cost,
        packing_plan_stats,
        pair_microbatches,
        varlen_pack_cost,
    )
    from veomni.data.diffusion.anchor_batching import AnchorBatchingConfig, plan_anchor_rounds

    sim_rows = []
    base_n = len(base_lengths)
    if base_n < 2:
        return sim_rows

    for dp in sim_dps:
        if dp in real_dps and base_n >= dp and base_n % dp == 0:
            windows = [list(base_lengths)]
        else:
            # Evaluate 8 streaming dataloader windows of W <= 256 samples (DP-aligned) so all
            # strategies share the exact same bounded online lookahead buffer W=256 as DP scales to 8..32.
            win = max(dp, (256 // dp) * dp)
            rng = random.Random(DATA_SEED + dp)
            windows = []
            pool_reps = math.ceil(win / base_n) + 1
            for _ in range(8):
                blk = list(base_lengths) * pool_reps
                rng.shuffle(blk)
                windows.append(blk[:win])

        strat_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0, 0])
        for w_idx, lengths in enumerate(windows):
            geometries = [spatial_grid] * len(lengths)
            w_seed = DATA_SEED if len(windows) == 1 else (DATA_SEED + w_idx)
            cfg = AnchorBatchingConfig(
                lengths_path="",
                long_boundary=boundary,
                max_pack_tokens=budget,
                window_size=256,
                runtime_coefficients=list(norm_coeffs),
            )

            plans: list[tuple[str, list[list[list[int]]], bool]] = []
            if fixed_target_val is not None and fixed_target_val > 0:
                ft_r, ft_tail = _fixed_target_rounds(lengths, cfg, fixed_target_val, dp, cp_size, seed=w_seed)
                if ft_tail:
                    pks = [p for g in ft_r for p in g] + [[i] for i in ft_tail]
                    align_packs(pks, dp)
                    ft_r = [pks[i : i + dp] for i in range(0, len(pks), dp)]
                ft_r = pair_microbatches(ft_r, lengths, dp, norm_coeffs, "cost", w_seed, dense=False)
                plans.append(("Fixed-Target (-cost)", ft_r, False))

            bkt_r, bkt_tail, _ = bucket_rounds(lengths, geometries, args.bucket_width, cfg, dp, cp_size, w_seed)
            if bkt_tail:
                pks = [p for g in bkt_r for p in g] + [[i] for i in bkt_tail]
                align_packs(pks, dp)
                bkt_r = [pks[i : i + dp] for i in range(0, len(pks), dp)]
            bkt_r = pair_microbatches(bkt_r, lengths, dp, norm_coeffs, "cost", w_seed, dense=True)
            plans.append(("Compute-Aware Bucketing", bkt_r, True))

            sp_r, sp_tail = capacity_rounds(lengths, budget, dp, cp_size, w_seed, "spfhp")
            if sp_tail:
                pks = [p for g in sp_r for p in g] + [[i] for i in sp_tail]
                align_packs(pks, dp)
                sp_r = [pks[i : i + dp] for i in range(0, len(pks), dp)]
            sp_r = pair_microbatches(sp_r, lengths, dp, norm_coeffs, "cost", w_seed, dense=False)
            plans.append(("SPFHP (-cost)", sp_r, False))

            anc_r, anc_tail = plan_anchor_rounds(lengths, dp, cp_size, cfg)
            if anc_tail:
                pks = [p for g in anc_r for p in g] + [[i] for i in anc_tail]
                align_packs(pks, dp)
                anc_r = [pks[i : i + dp] for i in range(0, len(pks), dp)]
            plans.append(("Anchor Batching", anc_r, False))

            for strat_lbl, rounds, is_dense in plans:
                cost_fn = dense_pack_cost if is_dense else varlen_pack_cost
                w_total_ms = sum(
                    max(cost_fn([lengths[i] for i in pack], cost_ms_coeffs) for pack in group) for group in rounds
                )
                w_sum_pack_ms = sum(
                    cost_fn([lengths[i] for i in pack], cost_ms_coeffs) for group in rounds for pack in group
                )
                stats = packing_plan_stats(rounds, lengths, cp_size, budget, norm_coeffs, dense=is_dense)
                acc = strat_totals[strat_lbl]
                acc[0] += w_total_ms
                acc[1] += w_sum_pack_ms
                acc[2] += stats["mean_dp_max_over_mean_sum_l2"] * len(rounds)
                acc[3] += stats["plan_over_oracle_lb_ratio"] * len(rounds)
                acc[4] += len(rounds)
                acc[5] += len(lengths)

        dp_entries = {}
        for strat_lbl, (tot_ms, sum_pk_ms, imb_w, ora_w, n_rds, n_vids) in strat_totals.items():
            bubble_pct = 100.0 * max(0.0, dp * tot_ms - sum_pk_ms) / max(1e-9, dp * tot_ms)
            proj_cohort_s = (tot_ms / 1000.0) * (base_n / max(1, n_vids))
            dp_entries[strat_lbl] = (
                proj_cohort_s,
                bubble_pct,
                imb_w / max(1, n_rds),
                ora_w / max(1, n_rds),
                n_rds,
                n_vids,
            )

        anc_proj_s = dp_entries["Anchor Batching"][0]
        for strat_lbl, (proj_s, bubble_pct, mean_imb, mean_ora, n_rounds, n_vids) in dp_entries.items():
            sim_rows.append(
                {
                    "model": model.kind,
                    "cp": cp_size,
                    "dp": dp,
                    "total_gpus": cp_size * dp,
                    "strategy": strat_lbl,
                    "simulated_videos": n_vids,
                    "base_cohort_videos": base_n,
                    "rounds": n_rounds,
                    "simulated_cohort_makespan_s": round(proj_s, 4),
                    "simulated_replica_gpu_s": round(dp * proj_s, 4),
                    "simulated_dp_straggler_bubble_pct": round(bubble_pct, 2),
                    "simulated_anchor_speedup_x": round(proj_s / max(1e-9, anc_proj_s), 4),
                    "mean_dp_max_over_mean_sum_l2": round(mean_imb, 4),
                    "plan_over_oracle_lb_ratio": round(mean_ora, 4),
                }
            )
    return sim_rows


def _summarize_dp_scaling_ablation(
    args,
    model: WanModel,
    cp_size: int,
    feasible_dps: list[int],
    workloads: list,
    selected_targets: dict,
    cp_calibration: tuple[int, list[float]] | None,
    fit_ms_coeffs: list[float] | None,
) -> None:
    from scripts.profile.benchmark_memdual import SyntheticDataConfig, _synthetic_frames

    root = args.out_dir / model.kind / "dp_scaling_ablation"
    root.mkdir(parents=True, exist_ok=True)
    real_rows = []
    all_sim_rows = []
    fidelity_rows = []

    sep = "=" * 128
    dash = "-" * 128
    print(f"\n{sep}")
    print(
        f"[ANCHOR BATCHING DP-SCALING ABLATION REPORT] model={model.kind} | CP={cp_size} | "
        f"Real-GPU DP={feasible_dps} + Hardware-Calibrated Simulation DP={list(DEFAULT_DP_SCALING_SIM_REPLICAS)}"
    )
    print(sep)

    for w_name, w_meta, w_ratio, syn_n in workloads:
        # Reconstruct exact token lengths and geometry from the written DP config so simulator matches 100%.
        ref_dp = feasible_dps[0]
        ref_cfg_path = root / w_name / f"dp_{ref_dp}" / f"matrix.node{args.node_rank}.yaml"
        base_lengths: list[int] = []
        spatial_grid = (1, 1)
        boundary = 1
        budget = 1
        norm_coeffs = [1.0, 0.0, 0.0]
        if ref_cfg_path.is_file():
            cfg_obj = json.loads(ref_cfg_path.read_text())
            ab_cfg = cfg_obj["data"]["anchor_batching"]
            boundary = int(ab_cfg["long_boundary"])
            budget = int(ab_cfg["max_pack_tokens"])
            norm_coeffs = list(ab_cfg["runtime_coefficients"])
            bench_cfg = cfg_obj["benchmark"]
            syn_dict = bench_cfg["synthetic"]
            pt, ph, pw = model.patch_size
            sh = int(syn_dict["latent_height"]) // ph
            sw = int(syn_dict["latent_width"]) // pw
            spatial_grid = (sh, sw)
            if bench_cfg["data_source"] == "metadata" and bench_cfg.get("metadata_path"):
                m_frames = json.loads(Path(bench_cfg["metadata_path"]).read_text())["latent_frames"]
                base_lengths = [(int(f) // pt) * sh * sw for f in m_frames]
            else:
                syn_dc = SyntheticDataConfig(
                    frame_counts=list(syn_dict["frame_counts"]),
                    latent_height=int(syn_dict["latent_height"]),
                    latent_width=int(syn_dict["latent_width"]),
                    context_tokens=int(syn_dict["context_tokens"]),
                )
                s_frames = _synthetic_frames(syn_dc, DATA_SEED)
                base_lengths = [(int(f) // pt) * sh * sw for f in s_frames]

        if cp_calibration is not None:
            boundary, norm_coeffs = cp_calibration
        ms_coeffs = fit_ms_coeffs if fit_ms_coeffs is not None else norm_coeffs
        _, ft_val, _ = selected_targets.get(w_name, ("default", None, None))

        sim_w_rows = _simulate_dp_scaling_curve(
            args,
            model,
            cp_size,
            base_lengths,
            spatial_grid,
            boundary,
            budget,
            norm_coeffs,
            ms_coeffs,
            ft_val,
            DEFAULT_DP_SCALING_SIM_REPLICAS,
            set(feasible_dps),
        )
        for sr in sim_w_rows:
            sr["workload"] = w_name
        all_sim_rows.extend(sim_w_rows)
        sim_lookup = {(r["dp"], r["strategy"]): r for r in sim_w_rows}

        print(f"  Workload: {w_name} ({len(base_lengths)} common videos across all real-GPU DP={feasible_dps})")
        print(f"  {dash[2:]}")
        print(
            f"  {'DP (GPUs)':<11s} | {'Strategy':<25s} | {'Makespan(s)':>11s} | {'Vids/s':>8s} | "
            f"{'DP*Time(s)':>10s} | {'Anchor Spdup':>12s} | {'Sim Spdup':>9s} | {'Sim Err':>8s}"
        )
        print(f"  {dash[2:]}")
        for dp in feasible_dps:
            dp_dir = root / w_name / f"dp_{dp}"
            entries: dict[str, dict] = {}
            ft_file = dp_dir / "fixed_target" / "baseline-cost.json"
            if ft_file.is_file():
                entries["Fixed-Target (-cost)"] = json.loads(ft_file.read_text())
            for fname, lbl in (
                ("bucketing-cost.json", "Compute-Aware Bucketing"),
                ("spfhp-cost.json", "SPFHP (-cost)"),
                ("anchor.json", "Anchor Batching"),
                ("combined.json", "Combined (Anchor+KVF)"),
            ):
                fp = dp_dir / fname
                if fp.is_file():
                    entries[lbl] = json.loads(fp.read_text())
            if not entries:
                continue
            anc_s = entries.get("Anchor Batching", {}).get("makespan_seconds")
            comb_s = entries.get("Combined (Anchor+KVF)", {}).get("makespan_seconds")
            for strat_lbl, data in entries.items():
                ms_s = data["makespan_seconds"]
                vps = data["samples_per_second"]
                rep_s = dp * ms_s
                anc_sp = (ms_s / anc_s) if (anc_s and anc_s > 0) else 1.0
                comb_sp = (ms_s / comb_s) if (comb_s and comb_s > 0) else 1.0
                p_stats = data.get("packing_plan") or {}
                sim_match = sim_lookup.get((dp, strat_lbl))
                sim_sp = sim_match["simulated_anchor_speedup_x"] if sim_match else None
                sim_err_pct = (
                    round(100.0 * (sim_sp - anc_sp) / anc_sp, 2)
                    if (sim_sp is not None and anc_sp > 0 and strat_lbl != "Combined (Anchor+KVF)")
                    else None
                )
                if sim_err_pct is not None and strat_lbl != "Anchor Batching":
                    fidelity_rows.append(
                        {
                            "workload": w_name,
                            "dp": dp,
                            "strategy": strat_lbl,
                            "real_gpu_anchor_speedup_x": round(anc_sp, 4),
                            "simulated_anchor_speedup_x": round(sim_sp, 4),
                            "relative_error_pct": sim_err_pct,
                        }
                    )
                print(
                    f"  {f'DP={dp} ({cp_size*dp:2d}G)':<11s} | {strat_lbl:<25s} | {ms_s:11.2f} | {vps:8.2f} | "
                    f"{rep_s:10.2f} | {anc_sp:11.3f}x | "
                    f"{(f'{sim_sp:.3f}x' if sim_sp is not None else 'n/a'):>9s} | "
                    f"{(f'{sim_err_pct:+.2f}%' if sim_err_pct is not None else 'n/a'):>8s}"
                )
                real_rows.append(
                    {
                        "model": model.kind,
                        "workload": w_name,
                        "cp": cp_size,
                        "dp": dp,
                        "total_gpus": cp_size * dp,
                        "strategy": strat_lbl,
                        "samples": data["samples"],
                        "makespan_seconds": round(ms_s, 4),
                        "samples_per_second": round(vps, 4),
                        "replica_gpu_seconds": round(rep_s, 4),
                        "anchor_speedup_over_strategy_x": round(anc_sp, 4),
                        "combined_speedup_over_strategy_x": round(comb_sp, 4),
                        "simulated_anchor_speedup_x": sim_sp,
                        "sim_vs_real_speedup_error_pct": sim_err_pct,
                        "mean_dp_max_over_mean_sum_l2": round(p_stats.get("mean_dp_max_over_mean_sum_l2", 1.0), 4),
                        "plan_over_oracle_lb_ratio": round(p_stats.get("plan_over_oracle_lb_ratio", 1.0), 4),
                    }
                )
            print(f"  {dash[2:]}")

        # Print extrapolated DP=8, 16, 32 summary for this workload
        extrap_dps = [d for d in DEFAULT_DP_SCALING_SIM_REPLICAS if d not in set(feasible_dps)]
        if extrap_dps and sim_w_rows:
            print(f"  Hardware-Calibrated Cost-Model Extrapolation ({w_name}, CP={cp_size}, DP={extrap_dps}):")
            for dp in extrap_dps:
                parts = [
                    f"{r['strategy']}: {r['simulated_anchor_speedup_x']:.3f}x (bubble {r['simulated_dp_straggler_bubble_pct']:.1f}%)"
                    for r in sim_w_rows
                    if r["dp"] == dp and r["strategy"] != "Anchor Batching"
                ]
                anc_b = next(
                    (r["simulated_dp_straggler_bubble_pct"] for r in sim_w_rows if r["dp"] == dp and r["strategy"] == "Anchor Batching"),
                    0.0,
                )
                print(f"    DP={dp:<2d} ({cp_size*dp:3d} GPUs) | Anchor bubble={anc_b:.1f}% | Anchor speedup vs -> " + " ; ".join(parts))
            print(f"  {dash[2:]}")
    mean_abs_err = (
        round(sum(abs(r["relative_error_pct"]) for r in fidelity_rows) / len(fidelity_rows), 2)
        if fidelity_rows
        else None
    )
    if mean_abs_err is not None:
        print(f"  [SIMULATOR FIDELITY] Mean absolute Anchor-speedup error across real-GPU DP={feasible_dps}: {mean_abs_err:.2f}%")
    print(f"{sep}\n", flush=True)

    summary_payload = {
        "model": model.kind,
        "cp": cp_size,
        "real_gpu_dps": feasible_dps,
        "simulated_dps": list(DEFAULT_DP_SCALING_SIM_REPLICAS),
        "long_boundary": cp_calibration[0] if cp_calibration else None,
        "runtime_coefficients": cp_calibration[1] if cp_calibration else None,
        "fit_ms_coefficients": fit_ms_coeffs,
        "simulator_mean_abs_speedup_error_pct": mean_abs_err,
        "simulator_fidelity_checks": fidelity_rows,
        "real_gpu_rows": real_rows,
        "calibrated_simulation_rows": all_sim_rows,
    }
    (root / "dp_scaling_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    if real_rows:
        with (root / "dp_scaling_real_gpu.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(real_rows[0].keys()))
            writer.writeheader()
            writer.writerows(real_rows)
    if all_sim_rows:
        with (root / "dp_scaling_calibrated_sim.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_sim_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_sim_rows)

    if real_rows or all_sim_rows:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            w_names = [w[0] for w in workloads]
            fig, axes = plt.subplots(len(w_names), 2, figsize=(12.5, 3.8 * max(1, len(w_names))), squeeze=False, layout="constrained")
            for row_idx, w_name in enumerate(w_names):
                ax_real, ax_sim = axes[row_idx]
                w_real = [r for r in real_rows if r["workload"] == w_name]
                w_sim = [r for r in all_sim_rows if r["workload"] == w_name]
                for strat in ("Fixed-Target (-cost)", "Compute-Aware Bucketing", "SPFHP (-cost)", "Anchor Batching", "Combined (Anchor+KVF)"):
                    pts = sorted((r for r in w_real if r["strategy"] == strat), key=lambda x: x["dp"])
                    if pts:
                        ax_real.plot(
                            [p["dp"] for p in pts],
                            [1.0 / max(1e-9, p["anchor_speedup_over_strategy_x"]) for p in pts],
                            "o-",
                            label=strat,
                        )
                ax_real.set_xticks(feasible_dps, [f"DP={d}\n({cp_size*d} GPUs)" for d in feasible_dps])
                ax_real.set_ylabel("Normalized Throughput\n(Anchor = 1.0)")
                ax_real.set_title(f"{w_name} — Real {REFERENCE_GPU} (CP={cp_size})")
                ax_real.grid(True, linestyle="--", alpha=0.35)
                ax_real.legend(fontsize="x-small")

                for strat, marker in (
                    ("Fixed-Target (-cost)", "s"),
                    ("Compute-Aware Bucketing", "^"),
                    ("SPFHP (-cost)", "D"),
                ):
                    s_pts = sorted((r for r in w_sim if r["strategy"] == strat), key=lambda x: x["dp"])
                    if s_pts:
                        line = ax_sim.plot(
                            [p["dp"] for p in s_pts],
                            [p["simulated_anchor_speedup_x"] for p in s_pts],
                            "--",
                            marker=marker,
                            alpha=0.8,
                            label=f"{strat} (Sim)",
                        )
                        color = line[0].get_color()
                        r_pts = sorted((r for r in w_real if r["strategy"] == strat), key=lambda x: x["dp"])
                        if r_pts:
                            ax_sim.scatter(
                                [p["dp"] for p in r_pts],
                                [p["anchor_speedup_over_strategy_x"] for p in r_pts],
                                color=color,
                                marker="o",
                                s=55,
                                zorder=5,
                                label=f"{strat} (Real GPU)",
                            )
                ax_sim.axhline(1.0, color="k", linestyle=":", linewidth=1.0, label="Anchor Batching = 1.0x")
                ax_sim.set_xscale("log", base=2)
                ax_sim.set_xticks(list(DEFAULT_DP_SCALING_SIM_REPLICAS), [str(d) for d in DEFAULT_DP_SCALING_SIM_REPLICAS])
                ax_sim.set_xlabel("DP Replicas (log2 scale)")
                ax_sim.set_ylabel("Anchor Speedup over Baseline (x)")
                ax_sim.set_title(f"{w_name} — Real GPU (DP={feasible_dps}) + Calibrated Extrapolation (to DP=32)")
                ax_sim.grid(True, linestyle="--", alpha=0.35)
                ax_sim.legend(fontsize="xx-small", ncol=2)

            fig.suptitle(f"{model.kind.upper()} (1080p, CP={cp_size}) — Anchor Batching DP-Scaling Ablation")
            fig.savefig(root / "dp_scaling_ablation.png", dpi=160)
            plt.close(fig)
        except ImportError:
            pass


def _expected_mode_artifacts(directory: Path, modes: tuple[str, ...], node_rank: int, options: tuple) -> dict[str, Path]:
    opts = tuple(str(o) for o in options)
    if "--profile-boundary" in opts:
        return {"anchor_profile": directory / f"anchor_profile.node{node_rank}.json"}
    if "--qfirst-ablation" in opts:
        return {"qfirst_ablation": directory / "qfirst_vs_kvfirst.json"}
    if "--operator-breakdown" in opts:
        return {"operator_breakdown": directory / "operator_breakdown.json"}
    is_node_tuning = "--benchmark.tune_fixed_target" in opts or "--benchmark.tune_kvf_blocks" in opts
    suffix = f".node{node_rank}.json" if is_node_tuning else ".json"
    return {mode: directory / f"{mode}{suffix}" for mode in modes}


def _with_memory_saver_overrides(options: tuple) -> list[str]:
    opts = [str(o) for o in options]
    if "--qfirst-ablation" in opts:
        # Fallback to lower symmetric-memory pressure / smaller wait probe if needed
        return opts + ["--wait-probe-steps", "2"]
    if "--operator-breakdown" in opts:
        return opts + ["--steps", "4"]
    saver = [
        "--model.optimizer.state_offload",
        "cpu",
        "--model.accelerator.offload_config.enable_activation",
        "true",
    ]
    if "--" in opts:
        return opts + saver
    return opts + ["--", *saver]


def _record_isolated_failure(out_dir: Path, entry: dict) -> None:
    log_path = out_dir / "isolated_oom_or_failed_runs.json"
    existing = []
    if log_path.is_file():
        try:
            existing = json.loads(log_path.read_text())
        except Exception:
            existing = []
    existing.append(entry)
    log_path.write_text(json.dumps(existing, indent=2) + "\n")


def launch_configs(args, configs, output, options=()):
    is_calibrate = "--calibrate-link" in tuple(str(o) for o in options)
    port = args.master_port
    for config, modes, cp_size, dp_replicas in configs:
        directory = output / config.parent.relative_to(args.out_dir)
        gpus_per_node = cp_size * dp_replicas // args.nodes
        # The appendix reuses ports after each foreground launcher and its peer have exited.
        if output != args.out_dir:
            port = args.master_port
        last_port = port + len(modes) - 1
        modes_arg = ",".join(modes)
        print(
            f"{config.parent.relative_to(args.out_dir)}: {modes_arg} "
            f"(reference GPU {REFERENCE_GPU}, CP {cp_size}, DP {dp_replicas}, "
            f"{gpus_per_node} GPUs/node, ports {port}–{last_port})",
            flush=True,
        )
        first_port, port = port, last_port + 1
        if args.dry_run:
            continue

        def _build_cmd(run_modes: tuple[str, ...], base_port: int) -> list[str]:
            cmd = [
                "bash",
                str(ROOT / "scripts/profile/run_memdual.sh"),
                str(config),
                "--nodes",
                str(args.nodes),
                "--gpus-per-node",
                str(gpus_per_node),
                "--node-rank",
                str(args.node_rank),
                "--master-port",
                str(base_port),
                "--python",
                sys.executable,
                "--out-dir",
                str(directory),
                "--modes",
                ",".join(run_modes),
            ]
            if dp_replicas == 1 and args.nodes == 2:
                cmd.append("--single-cross-node-group")
            elif dp_replicas is not None:
                cmd.extend(("--dp-replicas", str(dp_replicas)))
            if args.master_addr:
                cmd.extend(("--master-addr", args.master_addr))
            if args.nvshmem_symmetric_size is not None:
                cmd.extend(("--nvshmem-symmetric-size", args.nvshmem_symmetric_size))
            if args.peer:
                cmd.extend(("--peer", args.peer))
            return cmd

        if is_calibrate:
            subprocess.run(_build_cmd(tuple(modes), first_port) + list(options), check=True, cwd=ROOT)
            continue

        proc = subprocess.run(_build_cmd(tuple(modes), first_port) + list(options), check=False, cwd=ROOT)
        expected = _expected_mode_artifacts(directory, tuple(modes), args.node_rank, options)
        is_node_local_out = any(str(p).endswith(f".node{args.node_rank}.json") for p in expected.values())
        check_files = args.node_rank == 0 or is_node_local_out
        missing = [m for m, artifact in expected.items() if not artifact.is_file()] if check_files else []
        if proc.returncode == 0 and not missing:
            continue

        # Retry the entire comparison tuple under identical memory-saver flags so all
        # compared modes share the exact same runtime configuration and both nodes stay in lockstep.
        retry_modes = tuple(modes)
        retry_opts = _with_memory_saver_overrides(options)
        print(
            f"[OOM-RECOVERY] {config.parent.relative_to(args.out_dir)} had unfinished mode(s) {missing or list(retry_modes)} "
            f"(exit={proc.returncode}); automatically retrying full comparison group {list(retry_modes)} "
            f"with CPU optimizer-state & activation offload for strict fairness...",
            flush=True,
        )
        retry_proc = subprocess.run(_build_cmd(retry_modes, first_port) + retry_opts, check=False, cwd=ROOT)
        still_missing = [m for m, artifact in expected.items() if not artifact.is_file()] if check_files else []
        if retry_proc.returncode != 0 or still_missing:
            print(
                f"[OOM-GUARD] Isolated persistent failure on {config.parent.relative_to(args.out_dir)} "
                f"modes={still_missing or list(retry_modes)} (retry_exit={retry_proc.returncode}); "
                "recorded to isolated_oom_or_failed_runs.json and continuing experiment suite.",
                flush=True,
            )
            _record_isolated_failure(
                args.out_dir,
                {
                    "workload": str(config.parent.relative_to(args.out_dir)),
                    "directory": str(directory),
                    "failed_modes": still_missing or list(retry_modes),
                    "cp": cp_size,
                    "dp": dp_replicas,
                    "initial_exit_code": proc.returncode,
                    "retry_exit_code": retry_proc.returncode,
                },
            )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
