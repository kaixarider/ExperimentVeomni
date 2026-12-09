"""Step-aligned, length-aware Anchor Batching with bounded backfill for Wan DiT."""

import math
import random
from dataclasses import dataclass, field
from itertools import cycle

from torch.utils.data import Dataset, Sampler

from ...utils.device import get_device_type
from ..data_loader import DistributedDataloader, _build_worker_init_fn


_TWO_PACK_WITNESS_MAX_SCALED_BUDGET = 200_000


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
    enable_backfill: bool = True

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


def _marginal_work(length: int, a: float, b: float) -> float:
    work = (a * length + b) * length
    return float(work) if work > 0.0 else float(length)


def _least_work_greedy_two_replicas(
    sample_ids: list[int],
    lengths,
    costs: dict[int, int],
    works: dict[int, float],
    budget: int,
    u0: float = 0.0,
    u1: float = 0.0,
) -> tuple[list[int], list[int]] | None:
    """Scan in nonincreasing work order, placing each item on the least-loaded feasible replica."""
    ordered = sorted(sample_ids, key=lambda i: (-works[i], -lengths[i], i))
    packs: tuple[list[int], list[int]] = ([], [])
    mem = [0, 0]
    loads = [float(u0), float(u1)]
    for item in ordered:
        m_i = costs[item]
        fit0 = mem[0] + m_i <= budget
        fit1 = mem[1] + m_i <= budget
        if fit0 and fit1:
            r = 0 if loads[0] <= loads[1] else 1
        elif fit0:
            r = 0
        elif fit1:
            r = 1
        else:
            return None
        packs[r].append(item)
        mem[r] += m_i
        loads[r] += works[item]
    if not packs[0] or not packs[1]:
        return None
    return packs


def _current_anchor_or_zigzag_two_replicas(
    sample_ids: list[int],
    lengths,
    costs_seq,
    config: AnchorBatchingConfig,
) -> tuple[list[int], list[int]] | None:
    """Supply the existing Anchor / Zigzag heuristic's 2-pack candidate if it covers S completely."""
    ordered = sorted(sample_ids, key=lambda i: (-lengths[i], i))
    if len(ordered) < 2:
        return None
    if lengths[ordered[0]] >= config.long_boundary:
        packs, skipped = _long_round(ordered, 2, lengths, costs_seq, config, None)
    else:
        short_fn = (
            _short_round_sequential
            if getattr(config, "short_fill_policy", "zigzag") == "sequential"
            else _short_round
        )
        packs, skipped = short_fn(ordered, 2, costs_seq, config.max_pack_tokens, None)
    if skipped or len(packs) != 2 or not packs[0] or not packs[1]:
        return None
    return packs[0], packs[1]


def _two_pack_capacity_witness(
    r_ids: list[int],
    h_id: int,
    costs: dict[int, int],
    works: dict[int, float],
    budget: int,
    u0: float = 0.0,
    u1: float = 0.0,
    w_h: float = 0.0,
) -> tuple[list[int], list[int]] | None:
    """Exact 0-1 subset-sum capacity fallback over R up to B - m_h."""
    if not r_ids:
        return None
    m_r = sum(costs[i] for i in r_ids)
    high = budget - costs[h_id]
    low = max(0, m_r - budget)
    if high < low or low >= m_r:
        return None
    if low == 0 and m_r <= budget:
        return [h_id], list(r_ids)

    unit = math.gcd(budget, costs[h_id], *(costs[i] for i in r_ids))
    unit = max(1, unit)
    high_u = high // unit
    low_u = (low + unit - 1) // unit
    mr_u = m_r // unit
    upper_valid_u = min(high_u, mr_u - 1)
    if upper_valid_u < low_u or high_u > _TWO_PACK_WITNESS_MAX_SCALED_BUDGET:
        return None

    reachable = 1
    mask_cap = (1 << (high_u + 1)) - 1
    pred: dict[int, tuple[int, int]] = {}
    for item in r_ids:
        step = costs[item] // unit
        if step <= 0 or step > high_u:
            continue
        shifted = (reachable << step) & mask_cap
        newly = shifted & ~reachable
        while newly:
            lsb = newly & -newly
            t_u = lsb.bit_length() - 1
            pred[t_u] = (t_u - step, item)
            newly ^= lsb
        reachable |= shifted

    band_mask = ((1 << (upper_valid_u + 1)) - 1) ^ ((1 << low_u) - 1)
    valid_bits = reachable & band_mask
    if not valid_bits:
        return None

    w_r = sum(works[i] for i in r_ids)
    best_pair = None
    best_score = float("inf")
    while valid_bits:
        lsb = valid_bits & -valid_bits
        t_u = lsb.bit_length() - 1
        valid_bits ^= lsb
        chosen = []
        cur = t_u
        while cur > 0:
            prev_t, item = pred[cur]
            chosen.append(item)
            cur = prev_t
        chosen.reverse()
        chosen_set = set(chosen)
        comp = [i for i in r_ids if i not in chosen_set]
        if not comp:
            continue
        m_a = sum(costs[i] for i in chosen)
        if m_a > high or (m_r - m_a) > budget:
            continue
        w_a = sum(works[i] for i in chosen)
        score = min(
            max(u0 + w_h + w_a, u1 + w_r - w_a),
            max(u1 + w_h + w_a, u0 + w_r - w_a),
        )
        if score < best_score:
            best_score = score
            best_pair = ([h_id, *chosen], comp)
    return best_pair


class _CostsLookup:
    """Lightweight indexable wrapper over a sparse {sample_id: cost} dict."""

    def __init__(self, mapping: dict[int, int]):
        self._m = mapping

    def __getitem__(self, key: int) -> int:
        return self._m[key]


def anchor_bounded_backfill_two_replicas(
    sample_ids,
    lengths,
    sp_size: int,
    config: AnchorBatchingConfig,
    *,
    u0: float = 0.0,
    u1: float = 0.0,
    incumbent=None,
) -> tuple[list[int], list[int]] | None:
    """Algorithm 1: Anchor Batching with bounded backfill for two DP replicas."""
    s_list = list(dict.fromkeys(sample_ids))
    if len(s_list) < 2 or len(s_list) != len(sample_ids):
        return None

    budget = config.max_pack_tokens
    boundary = config.long_boundary
    a, b, _ = config.runtime_coefficients
    m = {i: (lengths[i] + sp_size - 1) // sp_size * sp_size for i in s_list}
    if max(m.values()) > budget or sum(m.values()) > 2 * budget:
        return None

    w = {i: _marginal_work(lengths[i], a, b) for i in s_list}
    s_set = set(s_list)
    # Longest h in S; break ties deterministically by smallest sample ID.
    h = max(s_list, key=lambda i: (lengths[i], -i))
    r_list = [i for i in sorted(s_list, key=lambda i: (-lengths[i], i)) if i != h]
    m_r = sum(m[i] for i in r_list)
    w_r = sum(w[i] for i in r_list)
    w_h = w[h]
    w_s = w_h + w_r
    lower_bound = max(float(u0), float(u1), min(float(u0), float(u1)) + w_h, 0.5 * (u0 + u1 + w_s))

    best_pair: tuple[list[int], list[int]] | None = None
    best_score = float("inf")

    def _offer(pack_a: list[int], pack_b: list[int]) -> None:
        nonlocal best_pair, best_score
        if not pack_a or not pack_b:
            return
        if len(pack_a) + len(pack_b) != len(s_set):
            return
        set_a = set(pack_a)
        set_b = set(pack_b)
        if len(set_a) != len(pack_a) or len(set_b) != len(pack_b) or (set_a & set_b) or (set_a | set_b) != s_set:
            return
        if sum(m[i] for i in pack_a) > budget or sum(m[i] for i in pack_b) > budget:
            return
        wa = sum(w[i] for i in pack_a)
        wb = sum(w[i] for i in pack_b)
        f0 = max(u0 + wa, u1 + wb)
        f1 = max(u0 + wb, u1 + wa)
        if f0 <= f1:
            cand_score, cand_pair = f0, (list(pack_a), list(pack_b))
        else:
            cand_score, cand_pair = f1, (list(pack_b), list(pack_a))
        tol = 1e-12 * max(1.0, abs(best_score) if math.isfinite(best_score) else 1.0, abs(cand_score))
        if cand_score < best_score - tol:
            best_score = cand_score
            best_pair = cand_pair

    def _offer_plan(plan) -> None:
        if plan is None or len(plan) != 2:
            return
        _offer(list(plan[0]), list(plan[1]))

    if lengths[h] >= boundary:
        _offer([h], r_list)
        if best_pair is not None and best_score <= lower_bound + 1e-12 * max(1.0, abs(lower_bound)):
            return best_pair

    _offer_plan(incumbent)
    costs_lookup = _CostsLookup(m)
    z_cand = _current_anchor_or_zigzag_two_replicas(s_list, lengths, costs_lookup, config)
    _offer_plan(z_cand)

    allow_short_greedy = getattr(config, "short_fill_policy", "zigzag") != "sequential"
    if lengths[h] >= boundary or allow_short_greedy:
        j_cand = _least_work_greedy_two_replicas(s_list, lengths, m, w, budget, u0, u1)
        _offer_plan(j_cand)

    if lengths[h] >= boundary:
        low_m = max(0, m_r - budget)
        high_m = budget - m[h]
        n_r = len(r_list)
        if low_m <= high_m and n_r >= 2:
            tol_base = 1e-12 * max(1.0, w_s)
            for idx_a, i in enumerate(r_list):
                m_a = m[i]
                if low_m <= m_a <= high_m:
                    w_a = w[i]
                    cand_f = min(
                        max(u0 + w_h + w_a, u1 + w_r - w_a),
                        max(u1 + w_h + w_a, u0 + w_r - w_a),
                    )
                    if best_pair is None or cand_f < best_score - tol_base:
                        _offer([h, i], [x for x in r_list if x != i])
            if n_r >= 3:
                for idx_a in range(n_r - 1):
                    i = r_list[idx_a]
                    m_i = m[i]
                    if m_i > high_m:
                        continue
                    w_i = w[i]
                    for idx_b in range(idx_a + 1, n_r):
                        j = r_list[idx_b]
                        m_a = m_i + m[j]
                        if low_m <= m_a <= high_m:
                            w_a = w_i + w[j]
                            cand_f = min(
                                max(u0 + w_h + w_a, u1 + w_r - w_a),
                                max(u1 + w_h + w_a, u0 + w_r - w_a),
                            )
                            if best_pair is None or cand_f < best_score - tol_base:
                                _offer([h, i, j], [x for x in r_list if x != i and x != j])

    if best_pair is None:
        witness = _two_pack_capacity_witness(r_list, h, m, w, budget, u0, u1, w_h)
        _offer_plan(witness)

    return best_pair


def _refine_round_packs(
    packs: list[list[int]],
    lengths,
    sp_size: int,
    config: AnchorBatchingConfig,
    background_loads: list[float] | None = None,
) -> list[list[int]]:
    """Refine a D-replica round via Algorithm 1 (exact 2-pack or iterative heaviest/lightest pairwise)."""
    dp_size = len(packs)
    if dp_size < 2 or not getattr(config, "enable_backfill", True):
        return packs
    u = [0.0] * dp_size if background_loads is None else [float(x) for x in background_loads]
    if dp_size == 2:
        res = anchor_bounded_backfill_two_replicas(
            [*packs[0], *packs[1]],
            lengths,
            sp_size,
            config,
            u0=u[0],
            u1=u[1],
            incumbent=(packs[0], packs[1]),
        )
        return [list(res[0]), list(res[1])] if res is not None else packs

    a, b, _ = config.runtime_coefficients
    cur = [list(p) for p in packs]
    works = [sum(_marginal_work(lengths[i], a, b) for i in p) for p in cur]
    for _ in range(dp_size):
        cur_max = max(u[r] + works[r] for r in range(dp_size))
        r_hi = max(range(dp_size), key=lambda r: (u[r] + works[r], -r))
        improved = False
        peers = sorted((r for r in range(dp_size) if r != r_hi), key=lambda r: (u[r] + works[r], r))
        for r_lo in peers:
            res = anchor_bounded_backfill_two_replicas(
                [*cur[r_hi], *cur[r_lo]],
                lengths,
                sp_size,
                config,
                u0=u[r_hi],
                u1=u[r_lo],
                incumbent=(cur[r_hi], cur[r_lo]),
            )
            if res is None:
                continue
            w_hi = sum(_marginal_work(lengths[i], a, b) for i in res[0])
            w_lo = sum(_marginal_work(lengths[i], a, b) for i in res[1])
            pair_after = max(u[r_hi] + w_hi, u[r_lo] + w_lo)
            pair_before = max(u[r_hi] + works[r_hi], u[r_lo] + works[r_lo])
            if pair_after < pair_before - 1e-12 * max(1.0, cur_max):
                cur[r_hi], cur[r_lo] = list(res[0]), list(res[1])
                works[r_hi], works[r_lo] = w_hi, w_lo
                improved = True
                break
        if not improved:
            break
    return cur


def _coalesce_and_refine_window_rounds(
    win_rounds: list[list[list[int]]],
    dp_size: int,
    sp_size: int,
    lengths,
    costs: list[int],
    config: AnchorBatchingConfig,
) -> list[list[list[int]]]:
    """Coalesce under-filled rounds via bounded backfill when M(S_1 U S_2) <= D*B and 1-round cost strictly drops."""
    if dp_size < 2 or not win_rounds or not getattr(config, "enable_backfill", True):
        return win_rounds
    a, b, c = config.runtime_coefficients
    budget = config.max_pack_tokens

    def _round_var_work(rnd: list[list[int]]) -> float:
        return max(sum(_marginal_work(lengths[i], a, b) for i in p) for p in rnd)

    def _try_merge(r1: list[list[int]], r2: list[list[int]]) -> list[list[int]] | None:
        merged_ids = [i for p in r1 for i in p] + [i for p in r2 for i in p]
        if sum(costs[i] for i in merged_ids) > dp_size * budget:
            return None
        if dp_size == 2:
            pair = anchor_bounded_backfill_two_replicas(merged_ids, lengths, sp_size, config)
            return [list(pair[0]), list(pair[1])] if pair is not None else None
        # General D > 2 multi-replica greedy seed + pairwise Algorithm 1 refinement
        ordered = sorted(merged_ids, key=lambda i: (-_marginal_work(lengths[i], a, b), -lengths[i], i))
        cand = [[] for _ in range(dp_size)]
        mem = [0] * dp_size
        loads = [0.0] * dp_size
        for item in ordered:
            feas = [r for r in range(dp_size) if mem[r] + costs[item] <= budget]
            if not feas:
                return None
            r = min(feas, key=lambda idx: (loads[idx], idx))
            cand[r].append(item)
            mem[r] += costs[item]
            loads[r] += _marginal_work(lengths[item], a, b)
        if any(not p for p in cand):
            return None
        return _refine_round_packs(cand, lengths, sp_size, config)

    active = [_refine_round_packs(rnd, lengths, sp_size, config) for rnd in win_rounds]
    mems = [sum(costs[i] for p in rnd for i in p) for rnd in active]
    works = [_round_var_work(rnd) for rnd in active]

    idx = 0
    while idx < len(active):
        if mems[idx] < dp_size * budget:
            best_j = None
            best_merged = None
            best_saving = 0.0
            for j in range(idx + 1, len(active)):
                if mems[idx] + mems[j] > dp_size * budget:
                    continue
                cand = _try_merge(active[idx], active[j])
                if cand is None:
                    continue
                cand_w = _round_var_work(cand)
                before_cost = (c + works[idx]) + (c + works[j])
                after_cost = c + cand_w
                saving = before_cost - after_cost
                if saving > best_saving + 1e-12 * max(1.0, before_cost):
                    best_saving = saving
                    best_j = j
                    best_merged = cand
            if best_j is not None and best_merged is not None:
                active[idx] = best_merged
                mems[idx] = sum(costs[i] for p in best_merged for i in p)
                works[idx] = _round_var_work(best_merged)
                del active[best_j]
                del mems[best_j]
                del works[best_j]
                continue
        idx += 1
    return active


def refine_update_with_backfill(
    update_slots: list[list[list[int]]],
    lengths,
    sp_size: int,
    config: AnchorBatchingConfig,
    *,
    max_sweeps: int = 4,
) -> list[list[list[int]]]:
    """Refine a G-microbatch gradient-accumulation update across DP replicas (anchor_batching.tex, GA section)."""
    num_slots = len(update_slots)
    if num_slots <= 1 or not getattr(config, "enable_backfill", True):
        return update_slots
    dp_size = len(update_slots[0])
    if dp_size < 2:
        return update_slots

    a, b, _ = config.runtime_coefficients
    slots = [[list(p) for p in slot] for slot in update_slots]
    slot_works = [[sum(_marginal_work(lengths[i], a, b) for i in p) for p in slot] for slot in slots]
    rep_totals = [sum(slot_works[g][r] for g in range(num_slots)) for r in range(dp_size)]
    cur_obj = max(rep_totals)

    for _ in range(max_sweeps):
        improved = False
        for g in range(num_slots):
            if dp_size == 2:
                u0 = rep_totals[0] - slot_works[g][0]
                u1 = rep_totals[1] - slot_works[g][1]
                cand = anchor_bounded_backfill_two_replicas(
                    [*slots[g][0], *slots[g][1]],
                    lengths,
                    sp_size,
                    config,
                    u0=u0,
                    u1=u1,
                    incumbent=(slots[g][0], slots[g][1]),
                )
                if cand is None:
                    continue
                w0 = sum(_marginal_work(lengths[i], a, b) for i in cand[0])
                w1 = sum(_marginal_work(lengths[i], a, b) for i in cand[1])
                new_obj = max(u0 + w0, u1 + w1)
                if new_obj < cur_obj - 1e-12 * max(1.0, cur_obj):
                    slots[g] = [list(cand[0]), list(cand[1])]
                    slot_works[g] = [w0, w1]
                    rep_totals = [u0 + w0, u1 + w1]
                    cur_obj = new_obj
                    improved = True
            else:
                bg = [rep_totals[r] - slot_works[g][r] for r in range(dp_size)]
                refined = _refine_round_packs(slots[g], lengths, sp_size, config, background_loads=bg)
                new_w = [sum(_marginal_work(lengths[i], a, b) for i in p) for p in refined]
                new_totals = [bg[r] + new_w[r] for r in range(dp_size)]
                new_obj = max(new_totals)
                if new_obj < cur_obj - 1e-12 * max(1.0, cur_obj):
                    slots[g] = refined
                    slot_works[g] = new_w
                    rep_totals = new_totals
                    cur_obj = new_obj
                    improved = True
        if not improved:
            break
    return slots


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
    use_backfill = dense_shapes is None and getattr(config, "enable_backfill", True)
    rounds = []
    remaining = []
    for start in range(0, len(lengths), config.window_size):
        remaining.extend(range(start, min(len(lengths), start + config.window_size)))
        remaining.sort(key=lengths.__getitem__, reverse=True)
        win_rounds = []
        while len(remaining) >= dp_size:
            if lengths[remaining[0]] >= config.long_boundary:
                packs, remaining = _long_round(remaining, dp_size, lengths, costs, config, dense_shapes)
            else:
                packs, remaining = short_fn(remaining, dp_size, costs, config.max_pack_tokens, dense_shapes)
            win_rounds.append(packs)
        if use_backfill and win_rounds:
            win_rounds = _coalesce_and_refine_window_rounds(win_rounds, dp_size, sp_size, lengths, costs, config)
        rounds.extend(win_rounds)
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

    def __init__(
        self,
        rounds,
        dp_rank,
        dp_size,
        accumulation,
        shuffle,
        seed,
        *,
        target_global_batch_videos=0,
        backfill_context=None,
    ):
        self.rounds = rounds
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.accumulation = accumulation
        self.shuffle = shuffle
        self.seed = seed
        self.target_global_batch_videos = int(target_global_batch_videos or 0)
        self.backfill_context = backfill_context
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
            if len(round_ids) > 1 and self.backfill_context is not None:
                lengths, sp_size, config = self.backfill_context
                seed_slots = [
                    [self.rounds[index][(r + index + self.epoch) % self.dp_size] for r in range(self.dp_size)]
                    for index in round_ids
                ]
                refined_slots = refine_update_with_backfill(seed_slots, lengths, sp_size, config)
                yield [
                    (sample, micro_step, global_count)
                    for micro_step, slot in enumerate(refined_slots)
                    for sample in slot[self.dp_rank]
                ]
            else:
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
