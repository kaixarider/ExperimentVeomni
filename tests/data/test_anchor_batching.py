"""Exercise Anchor Batching planning, replica alignment, and loader resume."""

from types import SimpleNamespace

import pytest
import torch

from scripts.profile.memdual_packing import (
    bucket_rounds,
    capacity_rounds,
    dense_pack_cost,
    packing_plan_stats,
    varlen_pack_cost,
)
from veomni.data.diffusion.anchor_batching import (
    AnchorBatchingConfig,
    AnchorStepSampler,
    anchor_bounded_backfill_two_replicas,
    build_anchor_dataloader,
    plan_anchor_rounds,
    refine_update_with_backfill,
)


def test_anchor_rounds_keep_the_longest_sample_alone_and_balance_shorts():
    config = AnchorBatchingConfig("unused", long_boundary=8, max_pack_tokens=14, window_size=6)
    lengths = [12, 9, 8, 5, 4, 3, 5, 5, 4, 2, 2, 1, 1]
    rounds, dropped = plan_anchor_rounds(lengths, 3, 2, config)
    assert rounds[0][0] == [0]
    all_packs = [pack for row in rounds for pack in row]
    assert sorted(dropped + [idx for pack in all_packs for idx in pack]) == list(range(len(lengths)))
    assert all(pack and sum(lengths[i] + lengths[i] % 2 for i in pack) <= 14 for pack in all_packs)

    short_lengths = [7, 6, 5, 4, 3, 2, 1, 1, 1]
    no_backfill_cfg = AnchorBatchingConfig(
        "unused", long_boundary=8, max_pack_tokens=14, window_size=6, enable_backfill=False
    )
    zigzag_rounds, dropped = plan_anchor_rounds(short_lengths, 3, 1, no_backfill_cfg)
    assert zigzag_rounds == [[[0, 5], [1, 4], [2, 3]], [[6], [7], [8]]]
    assert not dropped

    short_rounds, dropped = plan_anchor_rounds(short_lengths, 3, 1, config)
    assert not dropped
    assert sorted(i for row in short_rounds for pack in row for i in pack) == list(range(len(short_lengths)))
    # Bounded backfill refines window 0 from [[7,2],[6,3],[5,4]] (max L^2 = 53) to [[7],[6,3],[5,4,2]] (max L^2 = 49).
    win0_max_l2 = max(sum(short_lengths[i] ** 2 for i in pack) for pack in short_rounds[0])
    assert win0_max_l2 == 49 < 53


def test_capacity_baselines_distinguish_shortest_pack_from_tightest_fit():
    lengths = [8, 8, 3, 3]
    for mode, expected in (("spfhp", [[3, 8], [3, 8]]), ("bfd", [[3, 3], [8, 8]])):
        rounds, tail = capacity_rounds(lengths, 16, 2, 1, 42, mode, [0] * len(lengths))
        assert not tail
        assert sorted(sorted(lengths[i] for i in p) for p in rounds[0]) == expected
    # SPFHP opens a whole outstanding histogram bin at once, including repeated lengths.
    rounds, _ = capacity_rounds([2] * 8, 8, 1, 1, 42, "spfhp", [0] * 8)
    assert len(rounds) == 8


@pytest.mark.parametrize("mode", ["spfhp", "bfd"])
def test_capacity_baselines_preserve_samples_and_sp_budget_when_aligning_dp(mode):
    lengths = [7, 5, 5, 3, 3, 1, 1, 1]
    rounds, tail = capacity_rounds(lengths, 12, 3, 2, 42, mode, [0] * len(lengths))
    assert sorted(tail + [i for row in rounds for pack in row for i in pack]) == list(range(len(lengths)))
    assert all(len(row) == 3 for row in rounds)
    assert all(
        pack and sum((lengths[i] + 1) // 2 * 2 for i in pack) <= 12 for row in rounds for pack in row
    )
    dense_rounds, dense_tail = capacity_rounds(lengths, 12, 3, 2, 42, mode, [0] * len(lengths), dense=True)
    assert sorted(dense_tail + [i for row in dense_rounds for pack in row for i in pack]) == list(range(len(lengths)))
    assert all(
        pack and len(pack) * max((lengths[i] + 1) // 2 * 2 for i in pack) <= 12
        for row in dense_rounds
        for pack in row
    )
    stats = packing_plan_stats([[[0], [1, 2, 3, 4]]], [8, 2, 2, 2, 2], 1, 8)
    assert stats["mean_token_fill"] == 1
    assert stats["mean_dp_max_over_mean_sum_l2"] == pytest.approx(1.6)


def test_compute_aware_bucket_limits_tails_and_sp_memory():
    # For R(s)=s² and longest=12, s=8 is compute limited to 2, s=3 is memory limited to 6.
    lengths = [12] * 3 + [8] * 4 + [3] * 8
    config = AnchorBatchingConfig("unused", long_boundary=8, max_pack_tokens=24)
    geometry = [(1, 1)] * len(lengths)
    rounds, dropped, stats = bucket_rounds(lengths, geometry, 2, config, 3, 2, 42)
    limits = {row["max_tokens"]: row["batch_size"] for row in stats["buckets"]}
    assert limits == {12: 1, 8: 2, 3: 6}
    assert not dropped
    assert sorted(i for group in rounds for batch in group for i in batch) == list(range(15))
    assert all(len(group) == 3 for group in rounds)
    assert all(len({lengths[i] for i in batch}) == 1 for group in rounds for batch in group)
    assert stats["partial_batches_before_dp_alignment"] == 1
    assert stats["partial_batches"] > 1
    assert bucket_rounds(lengths, geometry, 2, config, 3, 2, 42)[0] == rounds


def test_makespan_covers_same_rows_across_packing_strategies():
    from torch.utils.data import Subset

    from scripts.profile.benchmark_memdual import BenchmarkConfig, MemDualBenchmarkTrainer

    lengths = [12, 3, 2, 1, 11, 1, 2, 2, 1, 9]
    config = AnchorBatchingConfig("unused", long_boundary=8, max_pack_tokens=14, window_size=6)
    trainer = object.__new__(MemDualBenchmarkTrainer)
    bench = BenchmarkConfig(data_source="real", measure_makespan=True)
    args = SimpleNamespace(benchmark=bench, data=SimpleNamespace(anchor_batching=config), train=SimpleNamespace(seed=42))
    shapes = [1, 2] * 5
    rows = [
        [{"latents": torch.empty(1, 1, n, 1, 1), "context": torch.empty(1, shape, 4)}]
        for n, shape in zip(lengths, shapes, strict=True)
    ]
    trainer.base = SimpleNamespace(
        args=args,
        train_dataset=Subset(rows, list(range(len(rows)))),
        model=SimpleNamespace(model_config=SimpleNamespace(patch_size=(1, 1, 1))),
    )
    digests = set()
    for mode, target in (
        ("anchor", None),
        ("combined", None),
        ("spfhp", None),
        ("bucketing", None),
        ("kvf", 60),
        ("bfd", None),
        ("baseline", 60),
        ("baseline", None),
    ):
        bench.mode, bench.fixed_target_runtime = mode, target
        rounds, tail = trainer._plan_packed_rounds(lengths, 3, 2, config)
        assert sorted(i for group in rounds for pack in group for i in pack) == list(range(9))
        assert all(len(group) == 3 for group in rounds)
        uses_dense = mode == "bucketing"
        for group in rounds:
            for pack in group:
                if uses_dense:
                    assert len({shapes[i] for i in pack}) == 1
                    assert len(pack) * max((lengths[i] + 1) // 2 * 2 for i in pack) <= 14
                else:
                    assert sum((lengths[i] + 1) // 2 * 2 for i in pack) <= 14
        if mode not in ("kvf", "baseline") or target is not None:
            native_packs = sorted(tuple(pack) for group in rounds for pack in group)
            cost_fn = dense_pack_cost if uses_dense else varlen_pack_cost
            for pairing in ("random", "cost"):
                bench.dp_pairing = pairing
                paired, paired_tail = trainer._plan_packed_rounds(lengths, 3, 2, config)
                assert sorted(tuple(pack) for group in paired for pack in group) == native_packs
                assert all(len(group) == 3 for group in paired)
                assert paired_tail == tail
                if pairing == "cost":
                    costs = [
                        cost_fn([lengths[i] for i in pack], config.runtime_coefficients)
                        for group in paired
                        for pack in group
                    ]
                    assert costs == sorted(costs, reverse=True)
                elif mode not in ("anchor", "combined"):
                    assert paired == rounds
            bench.dp_pairing = "native"
        batch = {}
        trainer._configure_video_batch(batch)
        assert batch == ({"batch_videos": True} if uses_dense else {"pack_samples": True})
        assert tail == [9]
        digests.add(trainer.workload_digest)
    assert len(digests) == 1
    trainer.base.train_dataset.indices.reverse()
    trainer._plan_packed_rounds(lengths, 3, 1, config)
    assert trainer.workload_digest not in digests


def test_anchor_replicas_agree_on_microsteps_and_global_sample_count():
    rounds = [[[0], [1, 2]], [[3, 4], [5]], [[6], [7, 8, 9]]]
    samplers = [AnchorStepSampler(rounds, rank, 2, 2, True, 42) for rank in range(2)]
    for sampler in samplers:
        sampler.epoch = 1

    sampled = []
    for step in zip(*samplers):
        assert len({max(pack for _, pack, _ in batch) for batch in step}) == 1
        global_count = sum(map(len, step))
        for batch in step:
            assert {count for _, _, count in batch} == {global_count}
            sampled.extend(index for index, _, _ in batch)
    assert sorted(sampled) == list(range(10))


@pytest.mark.parametrize("num_workers", (0, 2))
def test_anchor_loader_resumes_at_the_same_pack(num_workers):
    rows = [[{"latents": torch.zeros(1, 2, length, 1, 1), "id": i}] for i, length in enumerate((7, 4, 5, 2, 1, 1))]
    lengths = [row[0]["latents"].size(2) for row in rows]
    rounds = [[[0], [1, 3]], [[2], [4, 5]]]
    config = SimpleNamespace(
        num_workers=num_workers,
        pin_memory=False,
        prefetch_factor=2 if num_workers else None,
        persistent_workers=False,
        in_order=True,
        worker_num_threads=None,
    )

    def build():
        sampler = AnchorStepSampler(rounds, 0, 2, 1, True, 4)
        loader = build_anchor_dataloader(rows, lengths, (1, 1, 1), sampler, lambda x: [s["id"] for s in x], config)
        loader.set_epoch(3)
        return loader

    loader = build()
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()
    expected = list(iterator)
    resumed = build()
    resumed.load_state_dict(state)
    assert list(resumed) == expected


def test_boundary_profile_selection_and_quadratic_fit():
    from scripts.profile.profile_anchor_boundary import (
        candidate_latent_frames,
        fit_nonnegative_quadratic,
        select_long_boundary,
    )

    pairs, max_single = candidate_latent_frames(
        min_latent_frames=4,
        max_pack_tokens=64,
        spatial_tokens=4,
        patch_t=1,
        sp_size=2,
        num_candidates=4,
    )
    assert max_single == 16
    assert pairs[0] == 4 and pairs[-1] == 8

    lengths = [100, 200, 400, 800, 1600]
    times_ms = [2.5e-4 * (x * x) + 0.05 * x + 12.0 for x in lengths]
    raw_ms, norm_coeffs, r2 = fit_nonnegative_quadratic(lengths, times_ms)
    assert r2 == pytest.approx(1.0, abs=1e-9)
    assert raw_ms[0] == pytest.approx(2.5e-4, rel=1e-4)
    assert norm_coeffs[0] == 1.0
    assert norm_coeffs[1] == pytest.approx(0.05 / 2.5e-4, rel=1e-4)
    assert norm_coeffs[2] == pytest.approx(12.0 / 2.5e-4, rel=1e-4)

    points = [
        {"tokens": 128, "ratio_bs2_over_2bs1": 0.62},
        {"tokens": 256, "ratio_bs2_over_2bs1": 0.92},
        {"tokens": 512, "ratio_bs2_over_2bs1": 0.98},
    ]
    boundary, reason, matched = select_long_boundary(points, max_pack_tokens=1024, tolerance=0.10)
    assert (boundary, reason, matched) == (256, "compute_saturation", 0.92)

    low_points = [{"tokens": 128, "ratio_bs2_over_2bs1": 0.55}, {"tokens": 256, "ratio_bs2_over_2bs1": 0.61}]
    fallback, fb_reason, fb_matched = select_long_boundary(low_points, max_pack_tokens=1000, tolerance=0.10)
    assert (fallback, fb_reason, fb_matched) == (500, "memory_pair_limit", None)


def test_ib_bandwidth_level_planning_and_validation():
    from scripts.profile.memdual_bandwidth import (
        CONTENTION_TOLERANCE,
        build_ib_levels,
        check_bandwidth,
        discover,
    )

    # Single-NIC 2-node cluster automatically builds 4 levels using software contention.
    single_nic = [
        {"ib_ports": ["mlx5_0:1"], "ib_rates_gbps": [400.0], "ib_write_bw": True},
        {"ib_ports": ["mlx5_0:1"], "ib_rates_gbps": [400.0], "ib_write_bw": True},
    ]
    levels = build_ib_levels(single_nic)
    assert [lvl.label for lvl in levels] == [
        "unthrottled",
        "contend-100Gbps",
        "contend-200Gbps",
        "contend-300Gbps",
    ]
    assert [lvl.contend_gbps for lvl in levels] == [0, 100, 200, 300]
    assert not levels[0].restricted and all(lvl.restricted for lvl in levels[1:])

    # 4-NIC cluster steps rails down and optionally adds 1-rail contention for a 4th operating point.
    four_nic = [
        {"ib_ports": [f"mlx5_{i}:1" for i in range(4)], "ib_rates_gbps": [400.0] * 4, "ib_write_bw": False},
        {"ib_ports": [f"mlx5_{i}:1" for i in range(4)], "ib_rates_gbps": [400.0] * 4, "ib_write_bw": False},
    ]
    rail_levels = build_ib_levels(four_nic)
    assert [(lvl.label, lvl.rails, lvl.contend_gbps) for lvl in rail_levels] == [
        ("all", "all", 0),
        ("2-rails", "2", 0),
        ("1-rail", "1", 0),
    ]
    eight_nic = [
        {"ib_ports": [f"mlx5_{i}:1" for i in range(8)], "ib_rates_gbps": [400.0] * 8, "ib_write_bw": False},
        {"ib_ports": [f"mlx5_{i}:1" for i in range(8)], "ib_rates_gbps": [400.0] * 8, "ib_write_bw": False},
    ]
    assert [(lvl.label, lvl.rails, lvl.contend_gbps) for lvl in build_ib_levels(eight_nic)] == [
        ("all", "all", 0),
        ("4-rails", "4", 0),
        ("2-rails", "2", 0),
        ("1-rail", "1", 0),
    ]

    # Single-node runs skip IB cleanly without probing NVLink.
    assert discover(1, None, 8) == {}

    def sample_point(gbps):
        trials = [gbps * f for f in (0.97, 0.99, 1.0, 1.01, 1.03)]
        return {
            case: {
                lib: {"trials_Gbit_s": trials, "median_Gbit_s": gbps}
                for lib in ("nccl", "nvshmem")
            }
            for case in ("p2p_32MiB", "alltoall_32MiB", "p2p_64MiB", "alltoall_64MiB")
        }

    ref = sample_point(180.0)
    mid = sample_point(120.0)
    assert check_bandwidth(ref, restricted=False) == ""
    assert check_bandwidth(mid, restricted=True, tolerance=CONTENTION_TOLERANCE, previous=ref) == ""


def test_kvf_block_ablation_heap_safety_filter():
    from pathlib import Path

    from scripts.profile.run_memdual_matrix import WanModel, _feasible_kvf_blocks, _parse_byte_size

    assert _parse_byte_size("8G") == 8 * 1024**3
    assert _parse_byte_size("512M") == 512 * 1024**2

    t2v = WanModel(
        kind="t2v",
        pipeline=Path("."),
        transformer=Path("."),
        patch_size=(1, 2, 2),
        vae_temporal_factor=4,
        vae_spatial_factor=8,
        rope_max_seq_len=1024,
        hidden_size=5120,
        num_layers=40,
        num_attention_heads=40,
        attention_head_dim=128,
    )
    max_tokens_35s = 219 * 67 * 120  # 1,760,760 tokens
    args_8g = SimpleNamespace(
        kvf_backend="nvshmem",
        nvshmem_symmetric_size="8G",
        kvf_block_candidates=[3, 4, 5, 6, 8, 12],
    )
    assert _feasible_kvf_blocks(args_8g, t2v, max_tokens_35s, 8) == [3, 4, 5, 6, 8, 12]

    # Under a tighter 5G heap, blocks=3 (5.60 GiB) is safely filtered out while >=5 remain valid.
    args_5g = SimpleNamespace(
        kvf_backend="nvshmem",
        nvshmem_symmetric_size="5G",
        kvf_block_candidates=[3, 4, 5, 6, 8, 12],
    )
    filtered = _feasible_kvf_blocks(args_5g, t2v, max_tokens_35s, 8)
    assert 3 not in filtered and 5 in filtered


def test_physical_fixed_targets_and_oracle_lower_bound(monkeypatch):
    from pathlib import Path

    from scripts.profile.run_memdual_matrix import WanModel, compute_physical_fixed_targets
    from veomni.ops.kernels.attention import kvf as kvf_mod

    args = SimpleNamespace(
        synthetic_latent_height=None,
        synthetic_latent_width=None,
        synthetic_context_tokens=512,
        synthetic_samples=100,
        trace_max_seconds=35,
        max_pack_tokens=None,
    )
    for kind, spatial, layers, hidden, heads in (
        ("t2v", 8, 40, 5120, 40),
        ("ti2v", 16, 30, 3072, 24),
    ):
        model = WanModel(
            kind=kind,
            pipeline=Path("."),
            transformer=Path("."),
            patch_size=(1, 2, 2),
            vae_temporal_factor=4,
            vae_spatial_factor=spatial,
            rope_max_seq_len=1024,
            hidden_size=hidden,
            num_layers=layers,
            num_attention_heads=heads,
            attention_head_dim=128,
        )
        targets = compute_physical_fixed_targets(
            args,
            model,
            "synthetic_trace/L1_M3_S6",
            8,
            trace_ratio=(1, 3, 6),
            calibration=(400_000, [1.0, 0.0, 0.0]),
        )
        labels = [name for name, _, _ in targets]
        values = [val for _, val, _ in targets]
        assert labels == ["low_mem_wall", "mid_25pct", "mid_55pct", "high_max_seq"]
        assert values == sorted(values) and len(set(values)) == 4
        # Low regime (~9% of S_max^2) must sit strictly below High regime (S_max^2) on both T2V and TI2V.
        assert 0.05 < values[0] / values[-1] < 0.25

    # Verify Oracle Lower Bound never exceeds any feasible DP=2 schedule's planned runtime cost (varlen & dense).
    lengths = [16, 15, 10, 4, 3, 3, 2, 2, 2, 2]
    config = AnchorBatchingConfig("unused", long_boundary=10, max_pack_tokens=16, window_size=16)
    anchor_varlen, _ = plan_anchor_rounds(lengths, 2, 2, config)
    bfd_varlen, _ = capacity_rounds(lengths, 16, 2, 2, 42, "bfd")
    assert packing_plan_stats(anchor_varlen, lengths, 2, 16, config.runtime_coefficients)["plan_over_oracle_lb_ratio"] >= 1.0 - 1e-9
    assert packing_plan_stats(bfd_varlen, lengths, 2, 16, config.runtime_coefficients)["plan_over_oracle_lb_ratio"] >= 1.0 - 1e-9

    anchor_rounds, _ = plan_anchor_rounds(lengths, 2, 2, config, dense_shapes=[(1, 1)] * len(lengths))
    spfhp_rounds, _ = capacity_rounds(lengths, 16, 2, 2, 42, "spfhp", [(1, 1)] * len(lengths), dense=True)
    anchor_stats = packing_plan_stats(anchor_rounds, lengths, 2, 16, config.runtime_coefficients, dense=True)
    spfhp_stats = packing_plan_stats(spfhp_rounds, lengths, 2, 16, config.runtime_coefficients, dense=True)
    assert anchor_stats["plan_over_oracle_lb_ratio"] >= 1.0 - 1e-9
    assert spfhp_stats["plan_over_oracle_lb_ratio"] >= 1.0 - 1e-9

    # Verify Anchor Batching prevents bottleneck pollution while absorbing short shadow fillers under varlen.
    skew_lengths = [12, 8, 3, 3, 3, 3]
    skew_cfg = AnchorBatchingConfig("unused", long_boundary=8, max_pack_tokens=15, window_size=16)
    anc_skew, _ = plan_anchor_rounds(skew_lengths, 2, 1, skew_cfg)
    # Rank 0 isolates the bottleneck [12] (cost 144), while Rank 1 packs [8, 3, 3] (tokens=14<=15, cost=82<=144)!
    assert [ [skew_lengths[i] for i in p] for p in anc_skew[0] ] == [[12], [8, 3, 3]]
    bfd_skew, _ = capacity_rounds(skew_lengths, 15, 2, 1, 42, "bfd")
    bfd_packs = sorted([skew_lengths[i] for i in p] for g in bfd_skew for p in g)
    # BFD pollutes the bottleneck 12 with a 3 ([12, 3], cost 153 > 144)!
    assert [12, 3] in bfd_packs or [3, 12] in [sorted(p) for p in bfd_packs]

    # Verify Hopper SM90+ -> FA3 and Ampere SM80 -> FA2 dispatch contract without touching GPUs.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    monkeypatch.setenv("VEOMNI_WAN_FLASH_BACKEND", "auto")
    assert not kvf_mod.should_use_wan_fa3("cuda:0")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    monkeypatch.setattr(kvf_mod, "_load_fa3_ops", lambda: ("fwd", "bwd"))
    assert kvf_mod.should_use_wan_fa3("cuda:0")
    monkeypatch.setenv("VEOMNI_WAN_FLASH_BACKEND", "fa2")
    assert not kvf_mod.should_use_wan_fa3("cuda:0")

    # Verify _bind_signature_runner maps all dense & varlen FA3 arguments accurately across FA3 signatures.
    def fake_fa3_fwd(
        q, k, v, k_new, v_new, qv, out, cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new,
        seqused_q, seqused_k, max_seqlen_q, max_seqlen_k, page_table, kv_batch_idx, leftpad_k,
        rotary_cos, rotary_sin, seqlens_rotary, q_descale, k_descale, v_descale,
        softmax_scale, causal, window_size=(-1, -1), attention_chunk=0, softcap=0.0, sm_margin=0,
    ):
        return (q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal, window_size)

    def fake_fa3_bwd(
        dout, q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, sequed_q, sequed_k,
        max_seqlen_q, max_seqlen_k, dq, dk, dv, softmax_scale, causal,
        window_size=(-1, -1), softcap=0.0, deterministic=False, sm_margin=0,
    ):
        return (dout, softmax_lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dq, dk, dv, softmax_scale, causal)

    fwd_runner = kvf_mod._bind_signature_runner(fake_fa3_fwd)
    bwd_runner = kvf_mod._bind_signature_runner(fake_fa3_bwd)
    assert fwd_runner({"q": "Q", "k": "K", "v": "V", "cu_seqlens_q": "CQ", "cu_seqlens_k": "CK", "max_seqlen_q": 16, "max_seqlen_k": 32, "softmax_scale": 0.125, "causal": False}) == (
        "Q", "K", "V", "CQ", "CK", 16, 32, 0.125, False, (-1, -1)
    )
    assert bwd_runner({"dout": "DO", "q": "Q", "k": "K", "v": "V", "out": "O", "softmax_lse": "LSE", "cu_seqlens_q": None, "cu_seqlens_k": None, "max_seqlen_q": None, "max_seqlen_k": None, "dq": "DQ", "dk": "DK", "dv": "DV", "softmax_scale": 0.125, "causal": False}) == (
        "DO", "LSE", None, None, None, None, "DQ", "DK", "DV", 0.125, False
    )


def test_dp_scaling_feasible_replicas_and_calibrated_simulation():
    from pathlib import Path

    from scripts.profile.benchmark_memdual import SyntheticDataConfig, _synthetic_frames
    from scripts.profile.run_memdual_matrix import (
        DATA_SEED,
        VIDEO_FPS,
        WanModel,
        _feasible_dp_scaling_replicas,
        _simulate_dp_scaling_curve,
        latent_frames,
        synthetic_workload,
    )

    ti2v = WanModel("ti2v", Path("."), Path("."), (1, 2, 2), 4, 16, 1024, 3072, 30, 24, 128)
    args_2x8 = SimpleNamespace(
        nodes=2,
        gpus_per_node=8,
        dp_scaling_replicas=[2, 3, 4],
        synthetic_latent_height=None,
        synthetic_latent_width=None,
        synthetic_samples=120,
        trace_max_seconds=35,
        metadata_max_seconds=35,
        synthetic_context_tokens=512,
        max_pack_tokens=None,
        bucket_width=8,
    )
    assert _feasible_dp_scaling_replicas(args_2x8, ti2v, 4) == [2, 3, 4]

    args_1x6 = SimpleNamespace(**{**args_2x8.__dict__, "nodes": 1, "gpus_per_node": 6})
    assert _feasible_dp_scaling_replicas(args_1x6, ti2v, 2) == [2, 3]

    syn, _ = synthetic_workload(
        args_2x8, ti2v, seconds=None, trace_ratio=(1, 3, 6), metadata_frames=None, synthetic_samples_override=120
    )
    pt, ph, pw = ti2v.patch_size
    sh, sw = syn["latent_height"] // ph, syn["latent_width"] // pw
    budget = ((latent_frames(ti2v, 35 * VIDEO_FPS) // pt) * sh * sw + 3) // 4 * 4
    boundary = int(0.55 * budget)
    a_ms, b_ms, c_ms = 4.6e-9, 1.8e-4, 18.0
    norm_c = [1.0, b_ms / a_ms, c_ms / a_ms]
    s_frames = _synthetic_frames(
        SyntheticDataConfig(syn["frame_counts"], syn["latent_height"], syn["latent_width"], 512), DATA_SEED
    )
    base_lengths = [(f // pt) * sh * sw for f in s_frames]
    rows = _simulate_dp_scaling_curve(
        args_2x8,
        ti2v,
        4,
        base_lengths,
        (sh, sw),
        boundary,
        budget,
        norm_c,
        [a_ms, b_ms, c_ms],
        norm_c[2] + 0.45 * ((budget + norm_c[1]) * budget),
        (2, 3, 4, 8, 16, 32),
        {2, 3, 4},
    )
    by_dp_strat = {(r["dp"], r["strategy"]): r["simulated_anchor_speedup_x"] for r in rows}
    assert by_dp_strat[4, "SPFHP (-cost)"] > by_dp_strat[3, "SPFHP (-cost)"] > by_dp_strat[2, "SPFHP (-cost)"] >= 1.0
    assert by_dp_strat[32, "SPFHP (-cost)"] > by_dp_strat[4, "SPFHP (-cost)"]
    assert by_dp_strat[4, "Compute-Aware Bucketing"] > by_dp_strat[2, "Compute-Aware Bucketing"] > 1.0


def test_anchor_bounded_backfill_algorithm_and_ga_sweeps():
    # 1. Motivating [9, 8, 7, 6] example: backfill achieves [[9, 6], [8, 7]] (9^2 + 6^2 = 117 < 9^2 + 7^2 = 130).
    lengths = [9, 8, 7, 6]
    for boundary in (8, 9, 10):
        for budget in (15, 16):
            cfg = AnchorBatchingConfig("unused", long_boundary=boundary, max_pack_tokens=budget, window_size=16)
            pair = anchor_bounded_backfill_two_replicas([0, 1, 2, 3], lengths, 1, cfg)
            assert pair is not None
            assert sorted(sorted(lengths[i] for i in p) for p in pair) == [[6, 9], [7, 8]]
            rounds, tail = plan_anchor_rounds(lengths, 2, 1, cfg)
            assert not tail and len(rounds) == 1
            assert sorted(sorted(lengths[i] for i in p) for p in rounds[0]) == [[6, 9], [7, 8]]
            assert max(sum(lengths[i] ** 2 for i in p) for p in rounds[0]) == 9**2 + 6**2 == 117

    # 2. |A| = 2 bounded backfill with asymmetric background load u0 != u1 targeting delta_r.
    bg_lens = [10, 6, 6, 3, 3]  # h=10 (100), R=[6,6,3,3] (V=90). With u0=0, u1=40 -> delta_0 = (40+90-100)/2 = 15.
    # Moving A={3, 3} (w=18, M=10+6=16<=16) onto rep 0 gives max(0+118, 40+72) = 118 vs singleton max(100, 130) = 130!
    bg_cfg = AnchorBatchingConfig("unused", long_boundary=10, max_pack_tokens=16, window_size=16)
    bg_pair = anchor_bounded_backfill_two_replicas([0, 1, 2, 3, 4], bg_lens, 1, bg_cfg, u0=0.0, u1=40.0)
    assert bg_pair is not None
    assert sorted(bg_lens[i] for i in bg_pair[0]) == [3, 3, 10]
    assert sorted(bg_lens[i] for i in bg_pair[1]) == [6, 6]

    # 3. Exact 0-1 subset-sum fallback TwoPackCapacityWitness when |A| <= 2 and greedy have no feasible split:
    # sum([8, 7, 5, 5, 3, 3, 3]) = 34 = 2 * 17; only {8, 3, 3, 3} (|A|=3, sum=17) vs {7, 5, 5} (sum=17) fits B=17.
    wit_lens = [8, 7, 5, 5, 3, 3, 3]
    wit_cfg = AnchorBatchingConfig("unused", long_boundary=8, max_pack_tokens=17, window_size=16)
    wit_pair = anchor_bounded_backfill_two_replicas(list(range(len(wit_lens))), wit_lens, 1, wit_cfg)
    assert wit_pair is not None
    assert sorted(sorted(wit_lens[i] for i in p) for p in wit_pair) == [[3, 3, 3, 8], [5, 5, 7]]

    # Genuinely infeasible 2-pack instance returns None.
    infeas_lens = [6, 6, 6, 4]
    infeas_cfg = AnchorBatchingConfig("unused", long_boundary=6, max_pack_tokens=11, window_size=16)
    assert anchor_bounded_backfill_two_replicas([0, 1, 2, 3], infeas_lens, 1, infeas_cfg) is None

    # 4. Multi-slot HSDP Gradient Accumulation update refinement via AnchorStepSampler & refine_update_with_backfill.
    ga_lens = [10, 4, 9, 6, 5, 4]
    ga_cfg = AnchorBatchingConfig("unused", long_boundary=9, max_pack_tokens=15, window_size=16)
    seed_slots = [[[0], [1]], [[2], [3, 4, 5]]]
    refined = refine_update_with_backfill(seed_slots, ga_lens, 1, ga_cfg)
    rep_loads = [sum(ga_lens[i] ** 2 for g in range(2) for i in refined[g][r]) for r in range(2)]
    assert max(rep_loads) == 141 < 177
    assert sorted(i for slot in refined for p in slot for i in p) == list(range(len(ga_lens)))
    assert all(p and sum(ga_lens[i] for i in p) <= 15 for slot in refined for p in slot)

    # Verify AnchorStepSampler yields synchronized, disjoint, nonempty micro-steps across DP replicas under GA=2.
    samplers = [
        AnchorStepSampler(seed_slots, rank, 2, 2, False, 42, backfill_context=(ga_lens, 1, ga_cfg))
        for rank in range(2)
    ]
    (step_r0,), (step_r1,) = list(samplers[0]), list(samplers[1])
    assert {m for _, m, _ in step_r0} == {0, 1} == {m for _, m, _ in step_r1}
    assert sorted([i for i, _, _ in step_r0] + [i for i, _, _ in step_r1]) == list(range(len(ga_lens)))
