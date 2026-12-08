"""Profile bs=1 vs bs=2 step runtimes to calibrate Anchor Batching's long_boundary and R(s)."""

import gc
import json
import math
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Optional

import torch
import torch.distributed as dist

from scripts.profile.benchmark_memdual import (
    BenchmarkArguments,
    MemDualBenchmarkTrainer,
    SyntheticWanDataset,
    _benchmark_iterator,
    configure_benchmark,
)
from scripts.profile.run_memdual_matrix import REFERENCE_GPU
from veomni.arguments import parse_args
from veomni.distributed.offloading import _reset_training_state
from veomni.ops.kernels.attention.kvf import active_wan_flash_kernel_name


@dataclass
class BoundaryProfileConfig:
    """Controls for bs=1 vs bs=2 compute saturation profiling."""

    num_candidates: int = field(
        default=8, metadata={"help": "Number of pairable candidate sequence lengths to probe."}
    )
    tolerance: float = field(
        default=0.04,
        metadata={"help": "Relative tolerance on 1 - T(bs=2)/(2*T(bs=1)) for compute saturation (default: 0.04)."},
    )
    min_seconds: float = field(default=2.0, metadata={"help": "Shortest video duration in seconds at target_fps."})
    max_seconds: float = field(default=35.0, metadata={"help": "Longest video duration in seconds at target_fps."})
    target_fps: int = field(default=25, metadata={"help": "Video frame rate used to map durations to latent frames."})
    vae_temporal_factor: int = field(default=4, metadata={"help": "VAE temporal compression ratio."})
    warmup_steps: int = field(default=2, metadata={"help": "Untimed optimizer steps per probe point."})
    steps: int = field(default=5, metadata={"help": "Timed optimizer steps per probe point."})
    output: Optional[str] = field(default=None, metadata={"help": "Output JSON path for the calibration profile."})
    plot: Optional[str] = field(default=None, metadata={"help": "Optional PNG plot path on rank zero."})


@dataclass
class BoundaryProfileArguments(BenchmarkArguments):
    """Regular Wan training + benchmark arguments plus boundary profiling controls."""

    profile: BoundaryProfileConfig = field(default_factory=BoundaryProfileConfig)


def candidate_latent_frames(
    *,
    min_latent_frames: int,
    max_pack_tokens: int,
    spatial_tokens: int,
    patch_t: int,
    sp_size: int,
    num_candidates: int,
) -> tuple[list[int], int]:
    """Build sorted pairable latent-frame candidates plus the full-budget bs=1 endpoint."""
    if min_latent_frames < patch_t or min_latent_frames % patch_t:
        min_latent_frames = math.ceil(max(1, min_latent_frames) / patch_t) * patch_t
    if spatial_tokens < 1 or max_pack_tokens < 1 or num_candidates < 1:
        raise ValueError("Candidate generation requires positive spatial tokens, budget, and candidate count.")

    # Find largest patch-aligned frame count whose bs=1 SP-padded cost fits max_pack_tokens,
    # and largest frame count whose bs=2 SP-padded cost (2 * SP_round(tokens)) fits max_pack_tokens.
    max_single_frames = 0
    max_pair_frames = 0
    upper_frames = max(min_latent_frames, (max_pack_tokens // spatial_tokens) * patch_t)
    for frames in range(min_latent_frames, upper_frames + patch_t, patch_t):
        tokens = (frames // patch_t) * spatial_tokens
        padded = math.ceil(tokens / sp_size) * sp_size
        if padded <= max_pack_tokens:
            max_single_frames = frames
        if 2 * padded <= max_pack_tokens:
            max_pair_frames = frames

    if max_single_frames < min_latent_frames:
        raise ValueError(
            f"Minimum clip ({min_latent_frames} latent frames) exceeds max_pack_tokens ({max_pack_tokens})."
        )
    if max_pair_frames < min_latent_frames:
        return [], max_single_frames

    if num_candidates == 1 or max_pair_frames == min_latent_frames:
        pair_frames = [min_latent_frames]
    else:
        span = max_pair_frames - min_latent_frames
        raw = [
            min_latent_frames + round(i * span / (num_candidates - 1) / patch_t) * patch_t
            for i in range(num_candidates)
        ]
        pair_frames = sorted({max(min_latent_frames, min(max_pair_frames, f)) for f in raw})
    return pair_frames, max_single_frames


def fit_nonnegative_quadratic(lengths: list[int], times_ms: list[float]) -> tuple[list[float], list[float], float]:
    """Fit T(L) = a*L^2 + b*L + c with a > 0, b >= 0, c >= 0; return raw ms coeffs, L^2-normalized coeffs, and R^2."""
    if len(lengths) < 2 or len(lengths) != len(times_ms):
        return [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0

    x = torch.tensor(lengths, dtype=torch.float64)
    y = torch.tensor(times_ms, dtype=torch.float64)
    scale_x = float(x.max().item()) or 1.0
    u = x / scale_x

    # Enumerate active-set combinations on the 3 basis columns [u^2, u, 1] to guarantee
    # exact global KKT optimality for nonnegative least squares without scipy.
    basis = torch.stack([u * u, u, torch.ones_like(u)], dim=1)
    best_loss = float("inf")
    best_w = None
    for mask in (
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (True, False, False),
    ):
        cols = [idx for idx, active in enumerate(mask) if active]
        design = basis[:, cols]
        sol = torch.linalg.lstsq(design, y.unsqueeze(1)).solution.squeeze(1)
        if sol[0].item() <= 0 or any(val.item() < -1e-12 for val in sol[1:]):
            continue
        sol = torch.clamp(sol, min=0.0)
        w = torch.zeros(3, dtype=torch.float64)
        for pos, col in enumerate(cols):
            w[col] = sol[pos]
        pred = basis @ w
        loss = float(((pred - y) ** 2).sum().item())
        if loss < best_loss:
            best_loss = loss
            best_w = w

    if best_w is None or best_w[0].item() <= 0:
        return [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0

    a = float(best_w[0].item()) / (scale_x * scale_x)
    b = float(best_w[1].item()) / scale_x
    c = float(best_w[2].item())
    pred = a * x * x + b * x + c
    ss_res = float(((y - pred) ** 2).sum().item())
    ss_tot = float(((y - y.mean()) ** 2).sum().item())
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    r_squared = max(0.0, min(1.0, r_squared))
    normalized = [1.0, b / a, c / a] if r_squared >= 0.80 else [1.0, 0.0, 0.0]
    return [a, b, c], normalized, r_squared


def select_long_boundary(
    points: list[dict],
    *,
    max_pack_tokens: int,
    tolerance: float,
) -> tuple[int, str, Optional[float]]:
    """Select the smallest profiled token length where T(bs=2) / (2 * T(bs=1)) >= 1 - tolerance."""
    threshold = 1.0 - tolerance
    for row in sorted(points, key=lambda item: item["tokens"]):
        ratio = row.get("ratio_bs2_over_2bs1")
        if row.get("bs2_oom"):
            return row["tokens"], "bs2_oom", None
        if ratio is not None and ratio >= threshold:
            return row["tokens"], "compute_saturation", ratio
    return math.ceil(max_pack_tokens / 2), "memory_pair_limit", None


def _measure_point(trainer, frames: int, batch_size: int, warmup_steps: int, steps: int) -> list[float]:
    args = trainer.base.args
    parallel = trainer.base.model.parallel_state
    dp_size = parallel.dp_size
    total_steps = warmup_steps + steps
    total_clips = total_steps * dp_size * batch_size

    if not parallel.sp_enabled or parallel.sp_rank == 0:
        dataset = SyntheticWanDataset(
            args.benchmark.synthetic,
            trainer.base.model.model_config,
            args.train.seed,
            expand_timesteps=trainer.base.model.condition_model.config.expand_timesteps,
            frames=[frames] * total_clips,
        )
        trainer.base.train_dataset = dataset
        trainer.anchor_lengths = dataset.lengths
        rounds = [
            [[step * dp_size * batch_size + r * batch_size + j for j in range(batch_size)] for r in range(dp_size)]
            for step in range(total_steps)
        ]
        from veomni.data.diffusion.anchor_batching import AnchorStepSampler

        trainer.anchor_sampler = AnchorStepSampler(rounds, parallel.dp_rank, dp_size, 1, False, args.train.seed)
    else:
        trainer.base.train_dataset = None
        trainer.anchor_sampler = None

    args._train_steps = total_steps
    trainer.base.train_steps = total_steps

    step_times_ms = []
    with _benchmark_iterator(trainer) as iterator:
        for _ in range(warmup_steps):
            trainer.train_step(iterator)
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(steps):
            start = perf_counter()
            trainer.train_step(iterator)
            torch.cuda.synchronize()
            elapsed_ms = torch.tensor((perf_counter() - start) * 1000.0, device=trainer.base.device, dtype=torch.float64)
            dist.all_reduce(elapsed_ms, op=dist.ReduceOp.MAX)
            step_times_ms.append(float(elapsed_ms.item()))
    gc.collect()
    torch.cuda.empty_cache()
    return step_times_ms


def _recover_trainer_after_oom(trainer) -> None:
    """Reset FSDP2 state, drop partial grads/activations, and reclaim CUDA cache after an OOM."""
    model = getattr(trainer.base.model, "model", None)
    if model is not None:
        _reset_training_state(model)
        reshard = getattr(model, "reshard", None)
        if callable(reshard):
            try:
                reshard()
            except Exception:
                pass
        model.zero_grad(set_to_none=True)
    optimizer = getattr(trainer.base.model, "optimizer", None)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()


def plot_boundary_profile(profile: dict, output_path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print(f"Skipping boundary profile plot {output_path}: matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = profile["points"]
    tokens = [row["tokens"] for row in points]
    bs1 = [row["bs1_median_ms"] for row in points]
    pair_points = [row for row in points if row.get("bs2_median_ms") is not None]

    fig, (ax_time, ax_ratio) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    ax_time.plot(tokens, bs1, "o-", label="Measured bs=1")
    if pair_points:
        ax_time.plot(
            [row["tokens"] for row in pair_points],
            [row["bs2_median_ms"] for row in pair_points],
            "s-",
            label="Measured bs=2 (varlen_concat)",
        )
    a, b, c = profile["fit_ms_coefficients"]
    if tokens:
        grid = [tokens[0] + i * (tokens[-1] - tokens[0]) / 100 for i in range(101)]
        ax_time.plot(
            grid,
            [(a * x + b) * x + c for x in grid],
            "--",
            label=f"Quadratic fit (R²={profile['fit_r_squared']:.4f})",
        )
    ax_time.axvline(profile["long_boundary"], color="#666666", linestyle=":", label=f"L_bound={profile['long_boundary']}")
    ax_time.set(xlabel="Tokens per video", ylabel="Step time (ms)", title="Step Runtime & Quadratic Fit")
    ax_time.legend(fontsize="small")

    if pair_points:
        ax_ratio.plot(
            [row["tokens"] for row in pair_points],
            [row["ratio_bs2_over_2bs1"] for row in pair_points],
            "o-",
            color="#16685c",
            label="T(bs=2) / [2 × T(bs=1)]",
        )
    tol = profile["tolerance"]
    ax_ratio.axhline(1.0 - tol, color="#b55b2d", linestyle="--", label=f"Saturation threshold ({1.0 - tol:.2f})")
    ax_ratio.axhspan(1.0 - tol, 1.0 + tol, color="#b5cfaa", alpha=0.25)
    ax_ratio.axvline(profile["long_boundary"], color="#666666", linestyle=":", label=f"L_bound={profile['long_boundary']}")
    ax_ratio.set(xlabel="Tokens per video", ylabel="T(bs=2) / [2 × T(bs=1)]", title="Compute Saturation Ratio")
    ax_ratio.legend(fontsize="small")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_boundary_profile(args: BoundaryProfileArguments) -> dict:
    prof = args.profile
    if prof.num_candidates < 1 or not (0.0 < prof.tolerance < 0.5):
        raise ValueError("Use positive num_candidates and a saturation tolerance in (0, 0.5).")
    if prof.warmup_steps < 0 or prof.steps < 1:
        raise ValueError("Boundary profiling requires nonnegative warmup_steps and at least one measured step.")

    args.benchmark.mode = "anchor"
    args.benchmark.reference_attention = "async_ulysses"
    args.benchmark.measure_makespan = False
    args.benchmark.measure_exposed_wait = False
    if args.benchmark.data_source == "real":
        args.benchmark.data_source = "synthetic"
    args.benchmark.metadata_path = ""
    configure_benchmark(args)

    trainer = MemDualBenchmarkTrainer(args)
    try:
        model_cfg = trainer.base.model.model_config
        parallel = trainer.base.model.parallel_state
        pt, ph, pw = model_cfg.patch_size
        spatial_tokens = (args.benchmark.synthetic.latent_height // ph) * (args.benchmark.synthetic.latent_width // pw)
        expand = trainer.base.model.condition_model.config.expand_timesteps
        raw_min = max(1, round(prof.min_seconds * prof.target_fps))
        latent_min = ((raw_min - 1) // prof.vae_temporal_factor + 1) // pt * pt
        min_frames = max(2 * pt if expand else pt, latent_min)
        budget = args.data.anchor_batching.max_pack_tokens

        pair_frames, max_single_frames = candidate_latent_frames(
            min_latent_frames=min_frames,
            max_pack_tokens=budget,
            spatial_tokens=spatial_tokens,
            patch_t=pt,
            sp_size=parallel.sp_size,
            num_candidates=prof.num_candidates,
        )
        probe_frames = sorted(set(pair_frames) | {max_single_frames})
        pair_set = set(pair_frames)

        points = []
        for frames in probe_frames:
            tokens = (frames // pt) * spatial_tokens
            try:
                bs1_trials = _measure_point(trainer, frames, 1, prof.warmup_steps, prof.steps)
            except torch.cuda.OutOfMemoryError:
                _recover_trainer_after_oom(trainer)
                if dist.get_rank() == 0:
                    print(
                        f"Boundary probe frames={frames} tokens={tokens}: bs1 hit CUDA OOM; capping profile early.",
                        flush=True,
                    )
                break
            bs1_med = median(bs1_trials)
            row = {
                "latent_frames": frames,
                "tokens": tokens,
                "sp_padded_tokens": math.ceil(tokens / parallel.sp_size) * parallel.sp_size,
                "pair_fits_budget": frames in pair_set,
                "bs1_trials_ms": bs1_trials,
                "bs1_median_ms": bs1_med,
                "bs2_trials_ms": None,
                "bs2_median_ms": None,
                "bs2_oom": False,
                "ratio_bs2_over_2bs1": None,
            }
            if frames in pair_set:
                try:
                    bs2_trials = _measure_point(trainer, frames, 2, prof.warmup_steps, prof.steps)
                    bs2_med = median(bs2_trials)
                    row["bs2_trials_ms"] = bs2_trials
                    row["bs2_median_ms"] = bs2_med
                    row["ratio_bs2_over_2bs1"] = bs2_med / (2.0 * bs1_med)
                except torch.cuda.OutOfMemoryError:
                    _recover_trainer_after_oom(trainer)
                    row["bs2_oom"] = True
            points.append(row)
            if dist.get_rank() == 0:
                ratio_str = f"{row['ratio_bs2_over_2bs1']:.3f}" if row["ratio_bs2_over_2bs1"] is not None else "n/a"
                print(
                    f"Boundary probe frames={frames} tokens={tokens}: bs1={bs1_med:.2f}ms "
                    f"bs2={row['bs2_median_ms'] or 'n/a'} ratio={ratio_str}",
                    flush=True,
                )

        boundary, reason, matched_ratio = select_long_boundary(
            points, max_pack_tokens=budget, tolerance=prof.tolerance
        )
        fit_ms, norm_coeffs, r_squared = fit_nonnegative_quadratic(
            [row["tokens"] for row in points],
            [row["bs1_median_ms"] for row in points],
        )
        result = {
            "reference_gpu": REFERENCE_GPU,
            "host": socket.gethostname(),
            "gpu_name": torch.cuda.get_device_name(trainer.base.device),
            "video_execution": "varlen_concat",
            "attention_kernel": active_wan_flash_kernel_name(trainer.base.device),
            "dp_size": parallel.dp_size,
            "ulysses_size": parallel.ulysses_size,
            "world_size": dist.get_world_size(),
            "max_pack_tokens": budget,
            "spatial_tokens_per_latent_frame": spatial_tokens,
            "patch_size": list(model_cfg.patch_size),
            "tolerance": prof.tolerance,
            "warmup_steps": prof.warmup_steps,
            "steps": prof.steps,
            "long_boundary": boundary,
            "selection_reason": reason,
            "matched_ratio": matched_ratio,
            "fit_ms_coefficients": fit_ms,
            "runtime_coefficients": norm_coeffs,
            "fit_r_squared": r_squared,
            "points": points,
        }
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if dist.get_rank() == 0 or local_rank == 0:
            payload = json.dumps(result, indent=2)
            if dist.get_rank() == 0:
                print(payload, flush=True)
            if prof.output:
                out_path = Path(prof.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                node_path = out_path.with_suffix(f".node{os.environ.get('GROUP_RANK', '0')}.json")
                node_path.write_text(payload + "\n")
                if dist.get_rank() == 0:
                    out_path.write_text(payload + "\n")
            if dist.get_rank() == 0 and prof.plot:
                plot_boundary_profile(result, Path(prof.plot))
        return result
    finally:
        trainer.base.destroy_distributed()


def main():
    args = parse_args(BoundaryProfileArguments)
    run_boundary_profile(args)


if __name__ == "__main__":
    main()
