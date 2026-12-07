"""Capacity-only offline packing baselines for the Wan experiments."""

import heapq
import random
from bisect import bisect_left, insort
from collections import defaultdict


def _spfhp(buckets, budget):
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
            if space:
                serial += 1
                heapq.heappush(open_strategies, (-space, -serial, pattern, used))
            else:
                finished.append((pattern, used))
            count -= used
    finished.extend((pattern, copies) for _, _, pattern, copies in open_strategies)
    return [[buckets[length].pop() for length in pattern] for pattern, copies in finished for _ in range(copies)]


def _bfd(buckets, budget):
    # Index open packs by remaining capacity. Equal-capacity packs are interchangeable.
    spaces, packs = [], []
    by_space = defaultdict(list)
    for length in sorted(buckets, reverse=True):
        for index in buckets[length]:
            position = bisect_left(spaces, length)
            if position == len(spaces):
                pack, space = [], budget
                packs.append(pack)
            else:
                space = spaces[position]
                pack = by_space[space].pop()
                if not by_space[space]:
                    del by_space[space]
                    spaces.pop(position)
            pack.append(index)
            space -= length
            if space:
                if space not in by_space:
                    insort(spaces, space)
                by_space[space].append(pack)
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


def capacity_rounds(lengths, budget, dp_size, sp_size, seed, mode):
    buckets = defaultdict(list)
    for index, length in enumerate(lengths):
        cost = (length + sp_size - 1) // sp_size * sp_size
        if length <= 0 or cost > budget:
            raise ValueError(f"Sample {index} with length {length} cannot fit the {budget}-token capacity.")
        buckets[cost].append(index)
    packs = _spfhp(buckets, budget) if mode == "spfhp" else _bfd(buckets, budget)
    dropped = align_packs(packs, dp_size)
    random.Random(seed).shuffle(packs)
    return [packs[i : i + dp_size] for i in range(0, len(packs), dp_size)], dropped


def packing_plan_stats(rounds, lengths, sp_size, budget):
    tokens = videos = packs = 0
    imbalances = []
    for group in rounds:
        work = []
        for pack in group:
            sizes = [lengths[i] for i in pack]
            tokens += sum((length + sp_size - 1) // sp_size * sp_size for length in sizes)
            work.append(sum(length * length for length in sizes))
            videos += len(pack)
            packs += 1
        imbalances.append(max(work) * len(work) / sum(work))
    return dict(
        planned_videos=videos,
        omitted_videos=len(lengths) - videos,
        packs=packs,
        mean_token_fill=tokens / (packs * budget),
        mean_dp_max_over_mean_sum_l2=sum(imbalances) / len(imbalances),
    )
