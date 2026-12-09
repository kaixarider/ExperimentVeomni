"""Step-aligned, length-aware Anchor Batching for Wan DiT."""

import math
import random
from dataclasses import dataclass, field
from itertools import cycle

from torch.utils.data import Dataset, Sampler

from ...utils.device import get_device_type
from ..data_loader import DistributedDataloader, _build_worker_init_fn


@dataclass
class AnchorBatchingConfig:
    """Memory and runtime calibration for the anchor planner."""

    lengths_path: str
    long_boundary: int
    max_pack_tokens: int
    window_size: int = 256
    runtime_coefficients: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    short_fill_policy: str = "zigzag"
    target_global_batch_videos: int = 0

    def __post_init__(self):
        if min(self.long_boundary, self.max_pack_tokens, self.window_size) < 1:
            raise ValueError("Anchor boundaries, memory budget, and window size must be positive.")
        if (
            len(self.runtime_coefficients) != 3
            or any(not math.isfinite(c) or c < 0 for c in self.runtime_coefficients)
            or not any(self.runtime_coefficients)
        ):
            raise ValueError("Set three finite, nonnegative runtime coefficients [quadratic, linear, constant].")
        if self.short_fill_policy not in ("zigzag", "sequential"):
            raise ValueError(f"short_fill_policy must be 'zigzag' or 'sequential', got {self.short_fill_policy!r}.")
        if self.target_global_batch_videos < 0:
            raise ValueError("target_global_batch_videos must be nonnegative.")


def _can_append(pack, index, tokens, costs, budget, dense_shapes):
    if dense_shapes is None:
        return tokens + costs[index] <= budget
    # Candidates arrive longest first. The first row sets the padded width.
    if not pack:
        return costs[index] <= budget
    first = pack[0]
    return dense_shapes[first] == dense_shapes[index] and (len(pack) + 1) * costs[first] <= budget


def _dense_variable_cost(lengths, pack, a, b, dense_shapes):
    if not pack:
        return 0.0
    if dense_shapes is None:
        return sum((a * lengths[i] + b) * lengths[i] for i in pack)
    first_len = lengths[pack[0]]
    return a * first_len * sum(lengths[i] for i in pack) + b * len(pack) * first_len


def _long_round(remaining, dp_size, lengths, costs, config, dense_shapes):
    a, b, _ = config.runtime_coefficients
    budget = config.max_pack_tokens
    boundary = config.long_boundary
    anchor, *remaining = remaining
    anchor_var_cost = _dense_variable_cost(lengths, [anchor], a, b, dense_shapes)
    packs = [[anchor]]
    for rank in range(1, dp_size):
        if dense_shapes is not None and remaining and lengths[remaining[0]] >= boundary:
            # Under dense_rows padding, appending shorts to a peer anchor pads them to the anchor width.
            peer_anchor, *remaining = remaining
            packs.append([peer_anchor])
            continue
        pack = []
        tokens = 0
        skipped = []
        reserve = dp_size - rank - 1
        for position, index in enumerate(remaining):
            if (
                len(remaining) - position + len(skipped) > reserve
                and not (pack and lengths[pack[0]] >= boundary and lengths[index] >= boundary)
                and _can_append(pack, index, tokens, costs, budget, dense_shapes)
            ):
                candidate = [*pack, index]
                if _dense_variable_cost(lengths, candidate, a, b, dense_shapes) <= anchor_var_cost:
                    pack = candidate
                    tokens += costs[index]
                    continue
            skipped.append(index)
        if not pack and skipped:
            pack = [skipped.pop(0)]
        packs.append(pack)
        remaining = skipped
    return packs, remaining


def _short_round(remaining, dp_size, costs, budget, dense_shapes):
    packs = [[index] for index in remaining[:dp_size]]
    tokens = [costs[pack[0]] for pack in packs]
    destinations = cycle([*range(dp_size - 1, -1, -1), *range(dp_size)])
    skipped = []
    for index in remaining[dp_size:]:
        for _ in range(2 * dp_size):
            rank = next(destinations)
            if _can_append(packs[rank], index, tokens[rank], costs, budget, dense_shapes):
                packs[rank].append(index)
                tokens[rank] += costs[index]
                break
        else:
            skipped.append(index)
    return packs, skipped


def _short_round_sequential(remaining, dp_size, costs, budget, dense_shapes):
    """Fill short-sequence packs sequentially one pack at a time (ablating ZigzagFill)."""
    packs = [[] for _ in range(dp_size)]
    tokens = [0] * dp_size
    pool = list(remaining)
    for rank in range(dp_size):
        reserve = dp_size - rank - 1
        skipped = []
        for pos, index in enumerate(pool):
            if len(pool) - pos + len(skipped) > reserve and _can_append(
                packs[rank], index, tokens[rank], costs, budget, dense_shapes
            ):
                packs[rank].append(index)
                tokens[rank] += costs[index]
            else:
                skipped.append(index)
        if not packs[rank] and skipped:
            packs[rank].append(skipped.pop(0))
        pool = skipped
    return packs, pool


def plan_anchor_rounds(lengths, dp_size, sp_size, config, *, dense_shapes=None):
    """Return synchronized DP packs and the unscheduled final indices."""
    if dp_size < 1 or sp_size < 1 or config.window_size < dp_size:
        raise ValueError("Anchor Batching requires a planning window at least as large as the DP group.")
    if not all(type(length) is int and length > 0 for length in lengths):
        raise ValueError("Anchor Batching requires one positive integer token length per dataset row.")
    costs = [(length + sp_size - 1) // sp_size * sp_size for length in lengths]
    if any(cost > config.max_pack_tokens for cost in costs):
        raise ValueError("An individual SP-padded sample exceeds anchor_batching.max_pack_tokens.")
    short_fn = _short_round_sequential if getattr(config, "short_fill_policy", "zigzag") == "sequential" else _short_round
    rounds = []
    remaining = []
    for start in range(0, len(lengths), config.window_size):
        remaining.extend(range(start, min(len(lengths), start + config.window_size)))
        remaining.sort(key=lengths.__getitem__, reverse=True)
        while len(remaining) >= dp_size:
            if lengths[remaining[0]] >= config.long_boundary:
                packs, remaining = _long_round(remaining, dp_size, lengths, costs, config, dense_shapes)
            else:
                packs, remaining = short_fn(remaining, dp_size, costs, config.max_pack_tokens, dense_shapes)
            rounds.append(packs)
    return rounds, remaining


class _AnchorDataset(Dataset):
    def __init__(self, dataset, lengths, patch_size):
        self.dataset = dataset
        self.lengths = lengths
        self.patch_size = patch_size

    def __getitem__(self, key):
        index, pack, global_count = key
        (sample,) = self.dataset[index]
        grid = sample["latents"].shape[-3:]
        if any(size % patch for size, patch in zip(grid, self.patch_size)):
            raise ValueError(f"Wan latent dimensions {grid} at dataset row {index} must divide by patch_size.")
        length = math.prod(size // patch for size, patch in zip(grid, self.patch_size))
        if length != self.lengths[index]:
            raise ValueError(f"Anchor length metadata for dataset row {index} is {self.lengths[index]}, got {length}.")
        return sample, pack, global_count

    def __len__(self):
        return len(self.dataset)


class AnchorStepSampler(Sampler):
    """Yield per-replica indices for synchronized optimizer steps."""

    def __init__(self, rounds, dp_rank, dp_size, accumulation, shuffle, seed, *, target_global_batch_videos=0):
        self.rounds = rounds
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.accumulation = accumulation
        self.shuffle = shuffle
        self.seed = seed
        self.target_global_batch_videos = int(target_global_batch_videos or 0)
        self.epoch = 0

    def round_order(self, epoch=None):
        ep = self.epoch if epoch is None else epoch
        order = list(range(len(self.rounds)))
        if self.shuffle:
            random.Random(self.seed + ep).shuffle(order)
        return order

    def step_round_groups(self, epoch=None):
        order = self.round_order(epoch)
        if self.target_global_batch_videos > 0:
            groups = []
            cur = []
            cur_vids = 0
            for r_idx in order:
                vids = sum(len(pack) for pack in self.rounds[r_idx])
                cur.append(r_idx)
                cur_vids += vids
                if cur_vids >= self.target_global_batch_videos:
                    groups.append((cur, cur_vids))
                    cur = []
                    cur_vids = 0
            if cur:
                groups.append((cur, cur_vids))
            return groups
        groups = []
        for start in range(0, len(order), self.accumulation):
            r_ids = order[start : start + self.accumulation]
            vids = sum(len(pack) for r_idx in r_ids for pack in self.rounds[r_idx])
            groups.append((r_ids, vids))
        return groups

    def __len__(self):
        return len(self.step_round_groups())

    def __iter__(self):
        for round_ids, global_count in self.step_round_groups():
            yield [
                (sample, micro_step, global_count)
                for micro_step, index in enumerate(round_ids)
                for sample in self.rounds[index][(self.dp_rank + index + self.epoch) % self.dp_size]
            ]


class _AnchorCollator:
    def __init__(self, collate):
        self.collate = collate

    def __call__(self, rows):
        packs = {}
        for sample, pack, _ in rows:
            packs.setdefault(pack, []).append(sample)
        return [self.collate(pack) for pack in packs.values()], rows[0][2]


class _AnchorDataLoader(DistributedDataloader):
    def set_epoch(self, epoch):
        """Keep the ordering and rank rotation synchronized across replicas."""
        self.batch_sampler.epoch = epoch


def build_anchor_dataloader(dataset, lengths, patch_size, sampler, collate, config):
    """Load the packs assigned to this replica with VeOmni's stateful dataloader."""
    worker_init_fn = (
        _build_worker_init_fn(config.worker_num_threads) if config.worker_num_threads is not None else None
    )
    return _AnchorDataLoader(
        _AnchorDataset(dataset, lengths, patch_size),
        batch_sampler=sampler,
        collate_fn=_AnchorCollator(collate),
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        pin_memory_device=get_device_type(),
        prefetch_factor=config.prefetch_factor,
        persistent_workers=config.persistent_workers and config.num_workers > 0,
        in_order=config.in_order,
        worker_init_fn=worker_init_fn,
    )
