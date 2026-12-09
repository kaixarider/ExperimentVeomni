"""Benchmark Wan offline training with KVF and Anchor Batching."""

import hashlib
import json
import math
import os
import random
import socket
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal, Optional

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Subset

from scripts.profile.memdual_packing import (
    align_packs,
    bucket_rounds,
    capacity_rounds,
    packing_plan_stats,
    pair_microbatches,
)
from scripts.profile.run_memdual_matrix import REFERENCE_GPU
from veomni.arguments import parse_args
from veomni.data.diffusion.anchor_batching import _refine_round_packs, plan_anchor_rounds
from veomni.distributed.parallel_state import use_parallel_state
from veomni.distributed.sequence_parallel.ulysses import observe_ulysses_waits
from veomni.ops.kernels.attention.kvf import active_wan_flash_kernel_name, should_use_wan_fa3
from veomni.ops.kernels.attention.kvf_nvshmem import (
    close_nvshmem_kvf,
    kvf_block_bytes,
    nvshmem_kvf_symmetric_bytes,
    prepare_nvshmem_kvf,
)
from veomni.trainer.base import VeOmniIter
from veomni.trainer.dit_trainer import DiTModelRuntime, DiTTrainer, VeOmniDiTArguments


@dataclass
class SyntheticDataConfig:
    """Geometry and exact histogram of generated offline Wan samples."""

    frame_counts: list[str] = field(
        default_factory=lambda: ["4:48", "8:12", "16:4"],
        metadata={"help": "Exact latent-frame histogram as FRAMES:COUNT entries."},
    )
    latent_height: int = 8
    latent_width: int = 8
    context_tokens: int = 32


@dataclass
class BenchmarkConfig:
    """Select the MemDual ablation and measurement window."""

    mode: Literal["baseline", "kvf", "anchor", "combined", "spfhp", "bfd", "bucketing"] = "combined"
    bucket_width: int = field(default=8, metadata={"help": "Temporal patch frames per dense video bucket."})
    dp_pairing: Literal["native", "random", "cost"] = "native"
    short_fill_policy: Literal["zigzag", "sequential"] = field(
        default="zigzag",
        metadata={"help": "Short-sequence round packing policy inside Anchor Batching ('zigzag' or 'sequential')."},
    )
    target_global_batch_videos: int = field(
        default=0,
        metadata={"help": "Target videos per optimizer step under true HSDP gradient accumulation (0 keeps GA=1)."},
    )
    tune_fixed_target: bool = False
    tune_kvf_blocks: bool = False
    measure_makespan: Optional[bool] = field(
        default=None,
        metadata={"help": "Time a complete common DP-aligned cohort. Enabled by default for packing comparisons."},
    )
    data_source: Literal["real", "synthetic", "metadata"] = "real"
    shuffle_real_samples: bool = False
    real_dataset_mix_path: str = ""
    metadata_path: str = ""
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    reference_attention: Literal["ulysses", "async_ulysses"] = field(
        default="ulysses", metadata={"help": "Attention backend for baseline and anchor modes."}
    )
    warmup_steps: int = 3
    steps: int = field(default=20, metadata={"help": "Measured optimizer steps. Zero measures the full epoch."})
    kvf_query_blocks: Optional[int] = field(default=None, metadata={"help": "Override the KVF block count."})
    fixed_target_runtime: Optional[float] = field(
        default=None, metadata={"help": "Enable fixed-runtime packing for baseline and KVF modes."}
    )
    fixed_target_runtime_ms: Optional[int] = field(
        default=None, metadata={"help": "H800 peak-compute runtime budget used to derive the fixed packing target."}
    )
    measure_exposed_wait: Optional[bool] = field(
        default=None, metadata={"help": "Run a separate wait measurement. Enabled by default for kvf mode."}
    )
    output: Optional[str] = field(default=None, metadata={"help": "JSON result path on rank zero."})


@dataclass
class BenchmarkArguments(VeOmniDiTArguments):
    """Use a regular Wan training config plus benchmark options."""

    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)


def configure_benchmark(args):
    """Apply one ablation before constructing the training runtime."""
    bench = args.benchmark
    if bench.mode not in ("baseline", "kvf", "anchor", "combined", "spfhp", "bfd", "bucketing"):
        raise ValueError(f"Unknown benchmark mode {bench.mode!r}.")
    if bench.data_source not in ("real", "synthetic", "metadata"):
        raise ValueError(f"Unknown benchmark data source {bench.data_source!r}.")
    if (bench.data_source == "metadata") != bool(bench.metadata_path):
        raise ValueError("Set benchmark.metadata_path for the metadata data source.")
    if bench.data_source != "real":
        args.train.training_task = "offline_training"
    if args.train.training_task != "offline_training" or args.data.dataset_name != "mapping":
        raise ValueError("The benchmark requires Wan offline_training with a mapping dataset.")
    if args.train.checkpoint.load_path:
        raise ValueError("Use model weights through model.model_path for this benchmark, with no DCP resume.")
    if min(bench.warmup_steps, bench.steps) < 0:
        raise ValueError("Benchmark step counts must be nonnegative.")

    with_kvf = bench.mode in ("kvf", "combined")
    with_anchor = bench.mode in ("anchor", "combined")
    if bench.reference_attention not in ("ulysses", "async_ulysses"):
        raise ValueError(f"Unknown reference attention {bench.reference_attention!r}.")
    args.model.accelerator.enable_async = not with_kvf and bench.reference_attention == "async_ulysses"
    if bench.measure_exposed_wait is None:
        bench.measure_exposed_wait = bench.mode == "kvf"
    if bench.measure_exposed_wait and not with_kvf:
        raise ValueError("Exposed-wait timing requires KVF.")
    if args.model.accelerator.ulysses_size < 2 and (with_kvf or args.model.accelerator.enable_async):
        raise ValueError("KVF and async Ulysses require model.accelerator.ulysses_size > 1.")
    if bench.measure_exposed_wait:
        if os.getenv("TORCH_NCCL_BLOCKING_WAIT", "0") == "1" or os.getenv("NCCL_BLOCKING_WAIT", "0") == "1":
            raise ValueError("Exposed-wait timing requires NCCL stream waits. Unset NCCL blocking-wait variables.")

    args.model.model_config = dict(args.model.model_config or {})
    if with_kvf:
        blocks = bench.kvf_query_blocks
        if blocks is None:
            blocks = args.model.model_config.get("kvf_query_blocks") or 4
        if blocks < 1:
            raise ValueError("KVF requires a positive query block count.")
        args.model.model_config["kvf_query_blocks"] = blocks
        ops = args.model.ops_implementation
        if ops.wan_kvf_implementation is None:
            ops.wan_kvf_implementation = "nvshmem"
    else:
        args.model.model_config["kvf_query_blocks"] = 0

    if bench.mode in ("spfhp", "bfd", "bucketing"):
        # The synthetic smoke config also contains a fixed target for its baseline.
        bench.fixed_target_runtime = bench.fixed_target_runtime_ms = None
    if bench.tune_fixed_target and (bench.mode != "baseline" or bench.fixed_target_runtime is None):
        raise ValueError("Fixed-target tuning requires a baseline with a runtime budget.")
    if bench.tune_kvf_blocks and bench.mode not in ("kvf", "baseline"):
        raise ValueError("KVF block ablation tuning applies only to kvf and baseline reference runs.")
    fixed_target = bench.fixed_target_runtime
    if fixed_target is not None and (not math.isfinite(fixed_target) or fixed_target <= 0):
        raise ValueError("Fixed runtime target must be finite and positive.")
    if bench.fixed_target_runtime_ms is not None and (fixed_target is None or bench.fixed_target_runtime_ms <= 0):
        raise ValueError("A millisecond runtime budget requires a positive fixed packing target.")
    packed = with_anchor or bench.mode in ("spfhp", "bfd", "bucketing") or fixed_target is not None
    if bench.dp_pairing != "native" and not packed:
        raise ValueError("Alternative DP pairings require a packing strategy.")
    if bench.measure_makespan is None:
        bench.measure_makespan = packed or args.data.anchor_batching is not None
    if bench.tune_fixed_target:
        bench.measure_makespan = True
    if packed or bench.measure_makespan:
        if args.data.anchor_batching is None:
            raise ValueError("Packing and makespan experiments require data.anchor_batching calibration.")
        if bench.short_fill_policy not in ("zigzag", "sequential"):
            raise ValueError(f"Unknown short_fill_policy {bench.short_fill_policy!r}.")
        if bench.target_global_batch_videos < 0:
            raise ValueError("target_global_batch_videos must be nonnegative.")
        args.data.anchor_batching.short_fill_policy = bench.short_fill_policy
        args.data.anchor_batching.target_global_batch_videos = bench.target_global_batch_videos
    else:
        args.data.anchor_batching = None

    args.train.max_steps = None
    args.data.log_sample = False


def _synthetic_frames(config, seed):
    try:
        pairs = [str(entry).split(":") for entry in config.frame_counts]
        counts = [(int(frames), int(count)) for frames, count in pairs]
    except ValueError as exc:
        raise ValueError("Synthetic frame_counts entries must use FRAMES:COUNT.") from exc
    if not counts or any(frames < 1 or count < 1 for frames, count in counts):
        raise ValueError("Synthetic frame_counts must specify positive frames and sample counts.")
    result = [frames for frames, count in counts for _ in range(count)]
    random.Random(seed).shuffle(result)
    return result


class SyntheticWanDataset(Dataset):
    """Generate a deterministic latent posterior and text context per row."""

    def __init__(self, config, model_config, seed, *, expand_timesteps, frames=None):
        self.frames = _synthetic_frames(config, seed) if frames is None else frames
        if not self.frames or any(type(count) is not int or count < 1 for count in self.frames):
            raise ValueError("Generated Wan samples require positive integer latent frame counts.")
        if min(config.latent_height, config.latent_width, config.context_tokens) < 1:
            raise ValueError("Synthetic latent height, width, and context token count must be positive.")
        self.height = config.latent_height
        self.width = config.latent_width
        self.context_shape = (1, config.context_tokens, model_config.text_dim)
        self.channels = model_config.out_channels
        self.seed = seed
        pt, ph, pw = model_config.patch_size
        if self.height % ph or self.width % pw or any(frames % pt for frames in self.frames):
            raise ValueError("Synthetic latent dimensions must be divisible by the Wan patch size.")
        if expand_timesteps and min(self.frames) < 2:
            raise ValueError("Synthetic expanded timesteps require at least two latent frames per clip.")
        spatial_tokens = (self.height // ph) * (self.width // pw)
        self.lengths = [frames // pt * spatial_tokens for frames in self.frames]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frames = self.frames[index]
        generator = torch.Generator().manual_seed(self.seed + index % len(self))
        return [
            {
                "latents": torch.randn(1, 2 * self.channels, frames, self.height, self.width, generator=generator),
                "context": torch.randn(self.context_shape, generator=generator, dtype=torch.bfloat16),
            }
        ]


class SyntheticWanRuntime(DiTModelRuntime):
    """Run Wan offline conditioning without tokenizer, T5, or VAE weights."""

    def _build_condition_model(self, condition_model_type):
        from diffusers import FlowMatchEulerDiscreteScheduler

        from veomni.models.diffusers.wan_t2v.wan_condition.configuration_wan_condition import (
            WanTransformer3DConditionModelConfig,
        )
        from veomni.models.diffusers.wan_t2v.wan_condition.modeling_wan_condition import WanTransformer3DConditionModel

        class SyntheticWanCondition(WanTransformer3DConditionModel):
            def _load_components(self):
                self.scheduler = FlowMatchEulerDiscreteScheduler(
                    num_train_timesteps=self.config.num_train_timesteps, shift=self.config.shift
                )

            def _normalize_latents(self, latents):
                return latents

        model_config = self.model_config
        overrides = dict(self.args.condition_model_cfg or {})
        if (
            condition_model_type != "WanTransformer3DConditionModel"
            or model_config.in_channels != model_config.out_channels
            or overrides.get("image_conditioning")
        ):
            raise ValueError(
                "Synthetic input supports Wan T2V and TI2V without channel-concatenated image conditioning."
            )
        overrides.update(
            seed=self.train_args.seed,
            patch_size=model_config.patch_size,
            cfg_negative_prob=0.0,
        )
        config = WanTransformer3DConditionModelConfig(**overrides)
        self.condition_model = SyntheticWanCondition(config)


def _fixed_target_rounds(lengths, config, target, dp_size, sp_size, geometries=None, seed=42, *, dense=False):
    """Greedily form microbatches under one fixed runtime target and dispatch shuffled packs across DP."""
    costs = [(length + sp_size - 1) // sp_size * sp_size for length in lengths]
    if any(type(length) is not int or length <= 0 for length in lengths) or any(
        cost > config.max_pack_tokens for cost in costs
    ):
        raise ValueError("Each sample must have a positive integer length and fit the SP-padded token budget.")
    a, b, c = config.runtime_coefficients
    # Per-step intercept c is paid once per microbatch; marginal per-sample cost is a*L^2 + b*L.
    var_runtimes = [(a * length + b) * length for length in lengths]
    var_target = max(0.0, target - c)
    packs = []
    remaining = []
    for start in range(0, len(lengths), config.window_size):
        remaining.extend(range(start, min(len(lengths), start + config.window_size)))
        if dense:
            remaining.sort(key=lengths.__getitem__, reverse=True)
        while remaining:
            first, *remaining = remaining
            pack = [first]
            tokens = costs[first]
            longest = costs[first]
            runtime = var_runtimes[first]
            # An over-target individual sample runs as a singleton.
            skipped = []
            for index in remaining:
                if dense:
                    fits_memory = (
                        (geometries is None or geometries[first] == geometries[index])
                        and (len(pack) + 1) * max(longest, costs[index]) <= config.max_pack_tokens
                    )
                else:
                    fits_memory = tokens + costs[index] <= config.max_pack_tokens
                if fits_memory and runtime + var_runtimes[index] <= var_target:
                    pack.append(index)
                    tokens += costs[index]
                    longest = max(longest, costs[index])
                    runtime += var_runtimes[index]
                else:
                    skipped.append(index)
            packs.append(pack)
            remaining = skipped
    dropped = align_packs(packs, dp_size)
    random.Random(seed).shuffle(packs)
    return [packs[i : i + dp_size] for i in range(0, len(packs), dp_size)], dropped


class MemDualBenchmarkTrainer(DiTTrainer):
    """Run actual DiT optimizer steps without logging or checkpoint callbacks."""

    samples = 0

    def _build_model_runtime(self):
        args = self.base.args
        if args.train.local_rank == 0:
            gpu_name = torch.cuda.get_device_name(self.base.device)
            kernel_name = active_wan_flash_kernel_name(self.base.device)
            print(
                f"MemDual reference GPU: {REFERENCE_GPU} | CUDA GPU on {socket.gethostname()}: {gpu_name} | "
                f"Attention kernel: {kernel_name}",
                flush=True,
            )
        if args.benchmark.data_source != "real":
            return SyntheticWanRuntime(args.model, "base", train=args.train)
        return super()._build_model_runtime()

    def _load_training_dataset(self):
        args = self.base.args
        if args.benchmark.data_source == "real":
            super()._load_training_dataset()
            dataset = self.base.train_dataset
            if args.benchmark.real_dataset_mix_path:
                mix = json.loads(Path(args.benchmark.real_dataset_mix_path).read_text())
                order = mix.pop("indices")
                if len(dataset) != sum(mix["available_counts"]):
                    raise ValueError("Real dataset row count does not match the mix manifest.")
                self.real_dataset_mix = mix
                self.base.train_dataset = Subset(dataset, order)
                args.compute_train_steps(len(order) / args.model.accelerator.dp_size)
                self.base.train_steps = args.train_steps
            elif args.benchmark.shuffle_real_samples:
                order = list(range(len(dataset)))
                random.Random(args.train.seed).shuffle(order)
                self.base.train_dataset = Subset(dataset, order)
            return
        frames = None
        if args.benchmark.data_source == "metadata":
            mix = json.loads(Path(args.benchmark.metadata_path).read_text())
            frames = mix.pop("latent_frames")
            self.metadata_mix = mix
        model = self.base.model
        self.base.train_dataset = SyntheticWanDataset(
            args.benchmark.synthetic,
            model.model_config,
            args.train.seed,
            expand_timesteps=model.condition_model.config.expand_timesteps,
            frames=frames,
        )
        args.compute_train_steps(len(self.base.train_dataset) / args.model.accelerator.dp_size)
        self.base.train_steps = args.train_steps

    def _load_anchor_lengths(self, config):
        if self.base.args.benchmark.data_source != "real":
            return self.base.train_dataset.lengths
        lengths = super()._load_anchor_lengths(config)
        if (
            self.base.args.benchmark.shuffle_real_samples
            and not self.base.args.benchmark.real_dataset_mix_path
            and isinstance(lengths, list)
        ):
            dataset = self.base.train_dataset
            if len(lengths) == len(dataset):
                return [lengths[index] for index in dataset.indices]
        return lengths

    def _plan_packed_rounds(self, lengths, dp_size, sp_size, config):
        args = self.base.args
        bench = args.benchmark
        count = len(lengths)
        if bench.measure_makespan:
            # An unpacked reference needs one sample per replica. Select its
            # complete DP rounds before any strategy can reorder the inputs.
            count -= count % dp_size
        selected = lengths[:count]
        dataset = self.base.train_dataset
        _, ph, pw = self.base.model.model_config.patch_size
        uses_dense_rows = bench.mode == "bucketing"
        if not uses_dense_rows:
            geometries = None
        elif bench.data_source == "real":
            geometries = []
            for i in range(count):
                (row,) = dataset[i]
                h, w = row["latents"].shape[-2:]
                geometries.append((h // ph, w // pw, *row["context"].shape[1:]))
        else:
            geometries = [(dataset.height // ph, dataset.width // pw)] * count
        widths = [(length + sp_size - 1) // sp_size * sp_size for length in selected]
        if any(width > config.max_pack_tokens for width in widths):
            raise ValueError("An individual video exceeds the SP-rounded token budget.")
        if bench.mode == "bucketing":
            rounds, tail, self.bucket_plan = bucket_rounds(
                selected, geometries, bench.bucket_width, config, dp_size, sp_size, args.train.seed
            )
        elif bench.mode in ("spfhp", "bfd"):
            rounds, tail = capacity_rounds(
                selected, config.max_pack_tokens, dp_size, sp_size, args.train.seed, bench.mode
            )
        elif bench.mode in ("anchor", "combined"):
            rounds, tail = plan_anchor_rounds(selected, dp_size, sp_size, config)
        elif bench.fixed_target_runtime is not None:
            rounds, tail = _fixed_target_rounds(
                selected, config, bench.fixed_target_runtime, dp_size, sp_size, seed=args.train.seed
            )
        else:
            rounds = [
                [[i] for i in range(start, start + dp_size)] for start in range(0, count - count % dp_size, dp_size)
            ]
            tail = list(range(count - count % dp_size, count))
        is_anchor = bench.mode in ("anchor", "combined")
        if bench.measure_makespan and tail:
            packs = [pack for group in rounds for pack in group] + [[i] for i in tail]
            if align_packs(packs, dp_size):
                raise RuntimeError("Could not complete the final DP round on the common workload.")
            rounds = [packs[i : i + dp_size] for i in range(0, len(packs), dp_size)]
            if is_anchor:
                rounds[-1] = _refine_round_packs(rounds[-1], selected, sp_size, config)
        # Capacity, bucket and fixed-target planners already shuffle their completed packs.
        if bench.dp_pairing == "cost" or (bench.dp_pairing == "random" and is_anchor):
            rounds = pair_microbatches(
                rounds,
                selected,
                dp_size,
                config.runtime_coefficients,
                bench.dp_pairing,
                args.train.seed,
                dense=uses_dense_rows,
            )
        for group in rounds:
            for pack in group:
                if uses_dense_rows:
                    tokens = len(pack) * max(widths[i] for i in pack)
                    if tokens > config.max_pack_tokens or any(geometries[i] != geometries[pack[0]] for i in pack):
                        raise RuntimeError(f"{bench.mode} produced an incompatible dense microbatch: {pack}.")
                else:
                    tokens = sum(widths[i] for i in pack)
                    if tokens > config.max_pack_tokens:
                        raise RuntimeError(f"{bench.mode} produced an over-budget varlen microbatch: {pack}.")
        if not bench.measure_makespan:
            return rounds, tail
        if sorted(i for group in rounds for pack in group for i in pack) != list(range(count)):
            raise RuntimeError("The makespan plan must cover each selected row exactly once.")
        # Row order, seed and geometry identify generated videos across independently launched modes.
        dataset = self.base.train_dataset
        rows = dataset.indices[:count] if isinstance(dataset, Subset) else range(count)
        signature = hashlib.sha256()
        signature.update(str((bench.data_source, args.train.seed, asdict(bench.synthetic))).encode())
        for index, length in zip(rows, selected, strict=True):
            signature.update(f"{index},{length}\n".encode())
        self.workload_digest = signature.hexdigest()
        return rounds, list(range(count, len(lengths)))

    def _configure_video_batch(self, micro_batch):
        if self.base.args.benchmark.mode == "bucketing":
            micro_batch["batch_videos"] = True
        else:
            super()._configure_video_batch(micro_batch)

    def forward_backward_step(self, micro_batch):
        if getattr(self, "_record_micro_events", False):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            loss, loss_dict = super().forward_backward_step(micro_batch)
            ev_e.record()
            self._micro_events.append((ev_s, ev_e))
            return loss, loss_dict
        return super().forward_backward_step(micro_batch)

    def on_step_begin(self, micro_batches=None):
        """Count each offline sample once across its Ulysses group."""
        if not self.base.model.parallel_state.sp_enabled or self.base.model.parallel_state.sp_rank == 0:
            self.samples += sum(len(batch["latents"]) for batch in micro_batches)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None):
        """Keep checkpoint, evaluation and metric logging outside the timed experiment."""


class _ExposedWaits:
    def __init__(self):
        self.events = []

    def __call__(self, wait):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        wait()
        end.record()
        self.events.append((start, end))

    def drain(self):
        torch.cuda.synchronize()
        elapsed = sum(start.elapsed_time(end) for start, end in self.events)
        count = len(self.events)
        self.events.clear()
        return elapsed, count


@contextmanager
def _benchmark_iterator(trainer):
    parallel = trainer.base.model.parallel_state
    with use_parallel_state(parallel):
        trainer._build_dataloader()
    loader = trainer.base.train_dataloader
    iterator = None
    if loader is not None:
        loader.set_epoch(0)
        iterator = VeOmniIter(
            loader, use_background_prefetcher=trainer.base.args.data.dataloader.use_background_prefetcher
        )
    try:
        yield iterator
    finally:
        if iterator is not None:
            iterator.stop()


def _kvf_backend(model_args):
    if model_args.model_config["kvf_query_blocks"]:
        return getattr(getattr(model_args, "ops_implementation", None), "wan_kvf_implementation", None) or "nccl"
    return None


def _reserve_benchmark_kvf(trainer, bench):
    """Reserve the largest dense query block before any measured step."""
    args = trainer.base.args.model
    if _kvf_backend(args) != "nvshmem":
        return
    config = trainer.base.model.model_config
    parallel = trainer.base.model.parallel_state
    device = torch.device("cuda", torch.cuda.current_device())
    use_fa3 = should_use_wan_fa3(device)

    def required_bytes(batch, tokens):
        return kvf_block_bytes(
            batch,
            math.ceil(tokens / parallel.ulysses_size),
            config.num_attention_heads,
            config.attention_head_dim,
            args.model_config["kvf_query_blocks"],
            use_fa3=use_fa3,
        )

    if trainer.base.args.data.anchor_batching is not None:
        size = [None]
        if dist.get_rank() == 0:
            uses_dense_rows = bench.mode == "bucketing"
            size[0] = max(
                required_bytes(len(pack), max(trainer.anchor_lengths[i] for i in pack))
                if uses_dense_rows
                else required_bytes(1, sum(trainer.anchor_lengths[i] for i in pack))
                for group in trainer.anchor_sampler.rounds
                for pack in group
            )
        dist.broadcast_object_list(size, src=0)
        block_bytes = size[0]
    elif bench.data_source != "real":
        if bench.data_source == "metadata":
            frames = max(json.loads(Path(bench.metadata_path).read_text())["latent_frames"])
        else:
            frames = max(int(entry.split(":")[0]) for entry in bench.synthetic.frame_counts)
        pt, ph, pw = config.patch_size
        tokens = (frames // pt) * (bench.synthetic.latent_height // ph) * (bench.synthetic.latent_width // pw)
        block_bytes = required_bytes(trainer.base.args.train.micro_batch_size, tokens)
    else:
        return
    prepare_nvshmem_kvf(parallel.ulysses_group, torch.device("cuda", torch.cuda.current_device()), block_bytes)


def run_benchmark(trainer, bench):
    """Measure an uninstrumented training window and optionally collect KVF waits."""
    total_steps = trainer.base.train_steps
    steps = total_steps if bench.measure_makespan else bench.steps or total_steps
    warmup_steps = min(bench.warmup_steps, total_steps) if bench.measure_makespan else bench.warmup_steps
    if steps > total_steps or warmup_steps > total_steps or steps < 1:
        raise ValueError(f"The loader provides {total_steps} steps; adjust benchmark.steps or warmup_steps.")

    if warmup_steps:
        with _benchmark_iterator(trainer) as iterator:
            for _ in range(warmup_steps):
                trainer.train_step(iterator)
    trainer.samples = 0
    record_rounds = bool(bench.measure_makespan and trainer.base.args.data.anchor_batching is not None)
    trainer._micro_events = []
    trainer._record_micro_events = record_rounds
    with _benchmark_iterator(trainer) as iterator:
        torch.cuda.synchronize()
        dist.barrier()
        start = perf_counter()
        for _ in range(steps):
            trainer.train_step(iterator)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    trainer._record_micro_events = False

    synced_round_seconds = None
    if record_rounds and trainer._micro_events:
        local_round_sec = [s.elapsed_time(e) / 1000.0 for s, e in trainer._micro_events]
        trainer._micro_events.clear()
        round_vec = torch.tensor(local_round_sec, device=trainer.base.device, dtype=torch.float64)
        dist.all_reduce(round_vec, op=dist.ReduceOp.MAX)
        synced_round_seconds = round_vec.tolist()

    parallel = trainer.base.model.parallel_state
    rank = dist.get_rank()
    group_root = dist.get_global_rank(parallel.ulysses_group, 0) if parallel.ulysses_enabled else rank
    rank_stats = [None] * dist.get_world_size()
    dist.all_gather_object(
        rank_stats,
        (
            elapsed,
            trainer.samples,
            {
                "rank": rank,
                "host": socket.gethostname(),
                "local_rank": parallel.local_rank,
                "ulysses_group_root": group_root,
                "gpu_name": torch.cuda.get_device_name(),
            },
            nvshmem_kvf_symmetric_bytes(),
            (len(trainer.anchor_lengths), trainer.workload_digest) if hasattr(trainer, "workload_digest") else None,
        ),
    )
    slowest_rank = max(range(len(rank_stats)), key=lambda rank: rank_stats[rank][0])
    seconds = rank_stats[slowest_rank][0]
    samples = sum(row[1] for row in rank_stats)
    kvf_backend = _kvf_backend(trainer.base.args.model)
    uses_anchor = bench.mode in ("anchor", "combined")
    uses_dense_rows = bench.mode == "bucketing"
    result = {
        "mode": bench.mode,
        "video_execution": "dense_rows" if uses_dense_rows else "varlen_concat",
        "reference_gpu": REFERENCE_GPU,
        "data_source": bench.data_source,
        "model_config_path": getattr(trainer.base.args.model, "config_path", None),
        "model_weights_path": getattr(trainer.base.args.model, "model_path", None),
        "synthetic": asdict(bench.synthetic) if bench.data_source != "real" else None,
        "metadata_mix": getattr(trainer, "metadata_mix", None),
        "real_dataset_mix": getattr(trainer, "real_dataset_mix", None),
        "packing": "anchor"
        if uses_anchor
        else "fixed_runtime"
        if bench.fixed_target_runtime is not None
        else bench.mode
        if bench.mode in ("spfhp", "bfd", "bucketing")
        else "fixed_samples",
        "fixed_target_runtime": bench.fixed_target_runtime if not uses_anchor else None,
        "fixed_target_runtime_ms": bench.fixed_target_runtime_ms if not uses_anchor else None,
        "attention": "kvf" if bench.mode in ("kvf", "combined") else bench.reference_attention,
        "attention_kernel": active_wan_flash_kernel_name(),
        "long_boundary": (
            trainer.base.args.data.anchor_batching.long_boundary
            if trainer.base.args.data.anchor_batching is not None
            else None
        ),
        "runtime_coefficients": (
            list(trainer.base.args.data.anchor_batching.runtime_coefficients)
            if trainer.base.args.data.anchor_batching is not None
            else None
        ),
        "kvf_query_blocks": trainer.base.args.model.model_config["kvf_query_blocks"],
        "kvf_backend": kvf_backend,
        "nvshmem_symmetric_size": os.environ.get("NVSHMEM_SYMMETRIC_SIZE") if kvf_backend == "nvshmem" else None,
        "kvf_symmetric_bytes_per_rank": [stats[3] for stats in rank_stats],
        "dp_size": parallel.dp_size,
        "ulysses_size": parallel.ulysses_size,
        "world_size": len(rank_stats),
        "warmup_steps": warmup_steps,
        "steps": steps,
        "short_fill_policy": bench.short_fill_policy if uses_anchor else None,
        "target_global_batch_videos": bench.target_global_batch_videos,
        "gradient_accumulation_steps": trainer.base.args.train.gradient_accumulation_steps,
        "samples": samples,
        "e2e_seconds": seconds,
        "e2e_slowest_rank": slowest_rank,
        "rank_placement": [stats[2] for stats in rank_stats],
        "e2e_ms_per_step": 1000 * seconds / steps,
        "samples_per_second": samples / seconds,
    }

    if bench.measure_makespan:
        identities = {stats[4] for stats in rank_stats if stats[4] is not None}
        if len(identities) != 1:
            raise RuntimeError("DP replicas planned different makespan workloads.")
        available, digest = identities.pop()
        expected = available - available % parallel.dp_size
        if samples != expected:
            raise RuntimeError(f"Timed {samples} videos, expected {expected} videos in the common workload.")
        result.update(makespan_seconds=seconds, input_videos=available, excluded_tail=available - expected)
        result["workload_digest"] = digest

    if rank == 0 and getattr(trainer, "anchor_sampler", None) is not None:
        # Whole-plan proxies computed outside the timed window. Sequences attend independently.
        rounds = trainer.anchor_sampler.rounds
        pack_members = sorted(tuple(pack) for group in rounds for pack in group)
        result["pack_digest"] = hashlib.sha256(json.dumps(pack_members).encode()).hexdigest()
        pairing = bench.dp_pairing
        if pairing == "native":
            if uses_anchor:
                pairing = "anchor"
            elif result["packing"] == "fixed_samples":
                pairing = "input_order"
            else:
                pairing = "random"
        result["dp_pairing"] = pairing
        result["total_microbatch_rounds"] = len(rounds)
        result["mean_ga_microbatches_per_step"] = round(len(rounds) / max(1, steps), 3)
        result["mean_videos_per_global_batch"] = round(samples / max(1, steps), 3)
        result["packing_plan"] = packing_plan_stats(
            rounds,
            trainer.anchor_lengths,
            parallel.sp_size,
            trainer.base.args.data.anchor_batching.max_pack_tokens,
            trainer.base.args.data.anchor_batching.runtime_coefficients,
            dense=uses_dense_rows,
        )
        if synced_round_seconds is not None and len(synced_round_seconds) == len(rounds):
            long_bound = trainer.base.args.data.anchor_batching.long_boundary
            exec_order = trainer.anchor_sampler.round_order(epoch=0)
            long_r = short_r = 0
            long_v = short_v = 0
            long_tok = short_tok = 0
            long_sec = short_sec = 0.0
            for step_pos, r_idx in enumerate(exec_order):
                r_packs = rounds[r_idx]
                r_lens = [trainer.anchor_lengths[i] for pack in r_packs for i in pack]
                r_sec = synced_round_seconds[step_pos]
                if max(r_lens) >= long_bound:
                    long_r += 1
                    long_v += len(r_lens)
                    long_tok += sum(r_lens)
                    long_sec += r_sec
                else:
                    short_r += 1
                    short_v += len(r_lens)
                    short_tok += sum(r_lens)
                    short_sec += r_sec
            tot_r_sec = max(1e-9, long_sec + short_sec)
            result["regime_runtime_breakdown"] = {
                "long_boundary_tokens": long_bound,
                "sum_microbatch_gpu_seconds": round(long_sec + short_sec, 4),
                "long_rounds": {
                    "rounds": long_r,
                    "videos": long_v,
                    "tokens": long_tok,
                    "gpu_seconds": round(long_sec, 4),
                    "pct_of_round_time": round(100.0 * long_sec / tot_r_sec, 2),
                },
                "short_rounds": {
                    "rounds": short_r,
                    "videos": short_v,
                    "tokens": short_tok,
                    "gpu_seconds": round(short_sec, 4),
                    "pct_of_round_time": round(100.0 * short_sec / tot_r_sec, 2),
                },
            }

    if rank == 0 and bench.mode == "bucketing":
        result["bucket_plan"] = trainer.bucket_plan

    measure_sync_ulysses_comm = (
        bench.mode == "baseline" and bench.reference_attention == "ulysses" and parallel.ulysses_enabled
    )
    if bench.measure_exposed_wait or measure_sync_ulysses_comm:
        tracker = _ExposedWaits()
        elapsed_ms = count = 0
        probe_steps = min(steps, 5) if measure_sync_ulysses_comm and not bench.measure_exposed_wait else steps
        with _benchmark_iterator(trainer) as iterator, observe_ulysses_waits(tracker):
            for _ in range(probe_steps):
                trainer.train_step(iterator)
                step_ms, step_count = tracker.drain()
                elapsed_ms += step_ms
                count += step_count
        waited = [None] * dist.get_world_size()
        dist.all_gather_object(waited, (elapsed_ms / probe_steps, count))
        waits, counts = zip(*waited, strict=True)
        if not sum(counts):
            raise RuntimeError("No Ulysses communication events were observed.")
        metric_key = "kvf_exposed_wait_ms_per_step" if bench.measure_exposed_wait else "ulysses_comm_ms_per_step"
        count_key = "kvf_wait_count_per_rank" if bench.measure_exposed_wait else "ulysses_comm_count_per_rank"
        result[metric_key] = {
            "mean_across_ranks": mean(waits),
            "max_across_ranks": max(waits),
        }
        result[count_key] = list(counts)
    return result


def main():
    """Build Wan and run one benchmark mode through the usual distributed launcher."""
    args = parse_args(BenchmarkArguments)
    configure_benchmark(args)
    trainer = MemDualBenchmarkTrainer(args)
    try:
        if trainer.base.model.model_config.model_type != "WanTransformer3DModel":
            raise ValueError("The MemDual benchmark requires WanTransformer3DModel.")
        _reserve_benchmark_kvf(trainer, args.benchmark)
        result = run_benchmark(trainer, args.benchmark)
        close_nvshmem_kvf()
        is_node_tuning = args.benchmark.tune_fixed_target or args.benchmark.tune_kvf_blocks
        if dist.get_rank() == 0 or (is_node_tuning and int(os.environ["LOCAL_RANK"]) == 0):
            payload = json.dumps(result, indent=2)
            if dist.get_rank() == 0:
                print(payload, flush=True)
            if args.benchmark.output:
                path = Path(args.benchmark.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                if is_node_tuning:
                    node_path = path.with_suffix(f".node{os.environ.get('GROUP_RANK', '0')}.json")
                    node_path.write_text(payload + "\n")
                if dist.get_rank() == 0 and not args.benchmark.tune_fixed_target:
                    path.write_text(payload + "\n")
    finally:
        trainer.base.destroy_distributed()


if __name__ == "__main__":
    main()
