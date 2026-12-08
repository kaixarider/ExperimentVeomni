"""Capacity-only offline packing baselines for the Wan experiments."""

import heapq
import math
import random
from bisect import bisect_left, insort
from collections import defaultdict


def _spfhp(buckets, budget, *, dense=False):
    # A heap entry represents all copies of one length combination. A new
    # histogram bin starts singleton packs in bulk when no open strategy fits.
    open_strategies = []
    finished = []
    serial = 0
    for length in sorted(buckets, reverse=True):
        count = len(buckets[length])
        while count:
            if open_strategies and -open_strategies[0][0] >= length:
                negative_space, tie, pattern, copies = heapq.heappop(open_strategies)
                used = min(count, copies)
                if used < copies:
                    heapq.heappush(open_strategies, (negative_space, tie, pattern, copies - used))
                space = -negative_space - length
                pattern = (*pattern, length)
            else:
                used, space, pattern = count, budget - length, (length,)
            can_extend = ((len(pattern) + 1) * pattern[0] <= budget) if dense else (space > 0)
            if can_extend:
                serial += 1
                heapq.heappush(open_strategies, (-space, -serial, pattern, used))
            else:
                finished.append((pattern, used))
            count -= used
    finished.extend((pattern, copies) for _, _, pattern, copies in open_strategies)
    return [[buckets[length].pop() for length in pattern] for pattern, copies in finished for _ in range(copies)]


def _bfd(buckets, budget, *, dense=False):
    # Index open packs by remaining capacity. Equal-capacity packs are interchangeable.
    spaces, packs = [], []
    by_space = defaultdict(list)
    for length in sorted(buckets, reverse=True):
        for index in buckets[length]:
            position = bisect_left(spaces, length)
            if position == len(spaces):
                pack, space, longest = [], budget, length
                packs.append(pack)
            else:
                space = spaces[position]
                pack, longest = by_space[space].pop()
                if not by_space[space]:
                    del by_space[space]
                    spaces.pop(position)
            pack.append(index)
            space -= length
            can_extend = ((len(pack) + 1) * longest <= budget) if dense else (space > 0)
            if can_extend:
                if space not in by_space:
                    insort(spaces, space)
                by_space[space].append((pack, longest))
    return packs


def align_packs(packs, dp_size):
    """Split packs for a final full DP round when possible, preserving the token cap."""
    needed = -len(packs) % dp_size
    if not needed:
        return []
    if sum(len(pack) - 1 for pack in packs) < needed:
        # There aren't enough videos for another nonempty DP round. Keep the
        # fullest packs, so this drops the smallest possible number of rows.
        packs.sort(key=len, reverse=True)
        keep = len(packs) // dp_size * dp_size
        dropped = [i for pack in packs[keep:] for i in pack]
        del packs[keep:]
        return dropped
    for pack in reversed(packs.copy()):
        while len(pack) > 1 and needed:
            packs.append([pack.pop()])
            needed -= 1
        if not needed:
            break
    return []


def capacity_rounds(lengths, budget, dp_size, sp_size, seed, mode, geometries=None, *, dense=False):
    shapes = defaultdict(lambda: defaultdict(list))
    for index, length in enumerate(lengths):
        cost = (length + sp_size - 1) // sp_size * sp_size
        if length <= 0 or cost > budget:
            raise ValueError(f"Sample {index} with length {length} cannot fit the {budget}-token capacity.")
        group_key = geometries[index] if (dense and geometries is not None) else ()
        shapes[group_key][cost].append(index)
    planner = _spfhp if mode == "spfhp" else _bfd
    packs = [pack for buckets in shapes.values() for pack in planner(buckets, budget, dense=dense)]
    dropped = align_packs(packs, dp_size)
    random.Random(seed).shuffle(packs)
    return [packs[i : i + dp_size] for i in range(0, len(packs), dp_size)], dropped


def bucket_rounds(lengths, geometries, width, config, dp_size, sp_size, seed):
    """Form homogeneous dense batches and assign shuffled whole microbatches to DP."""
    if width < 1 or not lengths:
        raise ValueError("Bucketing requires a positive frame interval and a nonempty cohort.")
    a, b, _ = config.runtime_coefficients
    longest = max(lengths)
    # Per-step intercept cancels across homogeneous microbatches; compare marginal per-video work.
    reference = (a * longest + b) * longest
    if reference <= 0:
        reference = float(longest)
    buckets = defaultdict(list)
    for i, (length, geometry) in enumerate(zip(lengths, geometries, strict=True)):
        height, spatial_width, *_ = geometry  # post-patch spatial dimensions
        area = height * spatial_width
        if length < 1 or area < 1 or length % area:
            raise ValueError("Video length must match its post-patch spatial grid.")
        buckets[geometry, (length // area - 1) // width].append(i)

    batches = []
    limits, profiles = {}, []
    for (geometry, interval), rows in buckets.items():
        size = max(lengths[i] for i in rows)
        padded = math.ceil(size / sp_size) * sp_size
        if padded > config.max_pack_tokens:
            raise ValueError("A video exceeds the SP-rounded memory budget.")
        runtime = (a * size + b) * size
        if runtime <= 0:
            runtime = float(size)
        batch_size = max(1, min(config.max_pack_tokens // padded, math.floor(reference / runtime)))
        for i in rows:
            limits[i] = batch_size
        batches.extend(rows[i : i + batch_size] for i in range(0, len(rows), batch_size))
        profiles.append(
            dict(grid=geometry, temporal_bin=interval, videos=len(rows), max_tokens=size, batch_size=batch_size)
        )
    tails = sum(len(batch) < limits[batch[0]] for batch in batches)
    dropped = align_packs(batches, dp_size)
    random.Random(seed).shuffle(batches)
    rounds = [batches[i : i + dp_size] for i in range(0, len(batches), dp_size)]
    return (
        rounds,
        dropped,
        dict(
            bucket_width_temporal_patches=width,
            reference_tokens=longest,
            reference_runtime=reference,
            buckets=profiles,
            partial_batches_before_dp_alignment=tails,
            partial_batches=sum(len(batch) < limits[batch[0]] for batch in batches),
            microbatches=len(batches),
            padded_video_tokens=sum(len(batch) * max(lengths[i] for i in batch) for batch in batches),
            video_tokens=sum(lengths[i] for batch in batches for i in batch),
        ),
    )


def oracle_runtime_lower_bound(
    lengths, dp_size, sp_size, budget, runtime_coefficients=(1.0, 0.0, 0.0), *, dense=False
) -> float:
    """Compute a provable lower bound on synchronized DP makespan cost under varlen or dense-row memory budget."""
    if not lengths or dp_size < 1:
        return 0.0
    a, b, c = runtime_coefficients
    items = []
    min_packs_from_memory = 0.0
    for length in lengths:
        padded = (length + sp_size - 1) // sp_size * sp_size
        var_runtime = (a * length + b) * length
        items.append((padded, var_runtime))
        min_packs_from_memory += padded / max(1, budget)

    min_rounds = max(1, math.ceil(math.ceil(min_packs_from_memory - 1e-12) / dp_size))
    total_var_work = sum(r for _, r in items)
    lb_volume = min_rounds * c + total_var_work / dp_size
    lb_single_max = c + max(r for _, r in items)

    if not dense:
        if len(items) < 2:
            return max(lb_volume, lb_single_max)
        smallest = sorted(m for m, _ in items)[:2]
        mandatory_singletons = sorted(
            (
                r
                for m, r in items
                if m + (smallest[1] if m == smallest[0] else smallest[0]) > budget
            ),
            reverse=True,
        )
        if not mandatory_singletons:
            return max(lb_volume, lb_single_max)
        singleton_rounds = math.ceil(len(mandatory_singletons) / dp_size)
        lb_singletons_only = singleton_rounds * c + sum(mandatory_singletons[0::dp_size])
        return max(lb_volume, lb_single_max, lb_singletons_only)

    # Items with 2 * padded > budget cannot share a dense microbatch with any other item.
    mandatory_singletons = sorted((r for m, r in items if 2 * m > budget), reverse=True)
    if not mandatory_singletons:
        return max(lb_volume, lb_single_max)

    singleton_rounds = math.ceil(len(mandatory_singletons) / dp_size)
    lb_singletons_only = singleton_rounds * c + sum(mandatory_singletons[0::dp_size])
    if dp_size != 2:
        return max(lb_volume, lb_singletons_only)

    # For DP=2, any non-mandatory pack P with longest item j satisfies |P| <= floor(budget / m_j),
    # so its variable runtime cannot exceed max_{2*m <= budget} floor(budget / m) * r.
    packable = [(m, r) for m, r in items if 2 * m <= budget]
    multi_cap = max(((budget // max(1, m)) * r for m, r in packable), default=0.0)
    count = len(mandatory_singletons)
    dp_bubble = [0.0] * (count + 1)
    for idx in range(1, count + 1):
        solo_gap = max(0.0, mandatory_singletons[idx - 1] - multi_cap)
        best = dp_bubble[idx - 1] + solo_gap
        if idx >= 2:
            pair_gap = mandatory_singletons[idx - 2] - mandatory_singletons[idx - 1]
            best = min(best, dp_bubble[idx - 2] + pair_gap)
        dp_bubble[idx] = best
    lb_dp2_matching = max(min_rounds, singleton_rounds) * c + 0.5 * (total_var_work + dp_bubble[count])
    return max(lb_volume, lb_singletons_only, lb_dp2_matching)


def varlen_pack_cost(sizes, runtime_coefficients):
    """Calibrated time proxy for zero-padding concatenated varlen microbatches."""
    a, b, c = runtime_coefficients
    return c + sum((a * length + b) * length for length in sizes)


def dense_pack_cost(sizes, runtime_coefficients):
    """Calibrated time proxy for padded query rows and compacted keys."""
    a, b, c = runtime_coefficients
    longest = max(sizes)
    return c + a * longest * sum(sizes) + b * len(sizes) * longest


def pair_microbatches(rounds, lengths, dp_size, runtime_coefficients, pairing, seed, *, dense=False):
    """Reassign complete microbatches after tail alignment, preserving pack membership."""
    packs = [pack for group in rounds for pack in group]
    cost_fn = dense_pack_cost if dense else varlen_pack_cost
    if pairing == "cost":
        packs.sort(key=lambda pack: cost_fn([lengths[i] for i in pack], runtime_coefficients), reverse=True)
    elif pairing == "random":
        random.Random(seed).shuffle(packs)
    else:
        raise ValueError(f"Unknown DP pairing {pairing!r}.")
    return [packs[i : i + dp_size] for i in range(0, len(packs), dp_size)]


def packing_plan_stats(rounds, lengths, sp_size, budget, runtime_coefficients=(1.0, 0.0, 0.0), *, dense=False):
    tokens = padded_tokens = max_padded_tokens = videos = packs = 0
    imbalances = []
    planned_runtime_cost = 0.0
    scheduled_lengths = []
    cost_fn = dense_pack_cost if dense else varlen_pack_cost
    for group in rounds:
        work = []
        calibrated_work = []
        for pack in group:
            sizes = [lengths[i] for i in pack]
            scheduled_lengths.extend(sizes)
            sp_tokens = sum((length + sp_size - 1) // sp_size * sp_size for length in sizes)
            tokens += sp_tokens
            if dense:
                max_size = max(sizes)
                padded = len(pack) * ((max_size + sp_size - 1) // sp_size * sp_size)
            else:
                padded = sp_tokens
            padded_tokens += padded
            max_padded_tokens = max(max_padded_tokens, padded)
            work.append(sum(length * length for length in sizes))
            calibrated_work.append(cost_fn(sizes, runtime_coefficients))
            videos += len(pack)
            packs += 1
        imbalances.append(max(work) * len(work) / sum(work))
        planned_runtime_cost += max(calibrated_work)
    dp_size = len(rounds[0]) if rounds else 1
    oracle_lb = oracle_runtime_lower_bound(
        scheduled_lengths, dp_size, sp_size, budget, runtime_coefficients, dense=dense
    )
    return dict(
        planned_videos=videos,
        omitted_videos=len(lengths) - videos,
        packs=packs,
        mean_token_fill=tokens / (packs * budget),
        dense_padded_tokens=padded_tokens,
        max_dense_microbatch_tokens=max_padded_tokens,
        token_budget=budget,
        mean_dp_max_over_mean_sum_l2=sum(imbalances) / len(imbalances),
        planned_runtime_cost=planned_runtime_cost,
        oracle_runtime_lower_bound=oracle_lb,
        plan_over_oracle_lb_ratio=(planned_runtime_cost / oracle_lb) if oracle_lb > 0 else 1.0,
    )
