"""Profile full WanTransformerBlock operator-level Forward/Backward runtime breakdown.

Quantifies every operator inside a multimodal DiT training step (FlashAttention Fwd/Bwd,
Ulysses All-to-All Fwd/Bwd, QKVO Linear Projections, FFN/MLP, Cross-Attention, and
Norm/RoPE/AdaLN) across sequence lengths and topologies (Cross-Node IB vs. Intra-Node NVLink).

Provides direct quantitative evidence for two core paper claims:
  1. Cross-node Ulysses All-to-All communication inflates sharply relative to intra-node NVLink,
     becoming a major bottleneck operator (especially at realistic short/medium video durations
     and high CP degrees) and far exceeding QKVO projection runtime (explaining Async-Ulysses's ceiling).
  2. Bidirectional FlashAttention scales quadratically O(L^2) to dominate long-sequence DiT runtime,
     making Attention itself the only compute window large enough to hide All-to-All (motivating KVF).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import socket
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.distributed.sequence_parallel import gather_heads_scatter_seq, gather_seq_scatter_heads
from veomni.models.diffusers.wan_t2v.wan_transformer.modeling_wan_transformer import _wan_apply_rotary
from veomni.ops.kernels.attention.kvf import active_wan_flash_kernel_name, dense_flash_attention


DEFAULT_DURATIONS = (5, 14, 21, 28, 35)
DEFAULT_FPS = 25
DEFAULT_CONTEXT_TOKENS = 512
FFN_TILE_TOKENS = 32768

STAGE_KEYS = (
    "norm1_adaln",
    "qkv_proj",
    "qk_norm_rope",
    "all2all_qkv",
    "flash_self_attn",
    "all2all_o",
    "out_proj",
    "res1_norm2",
    "cross_attn",
    "res2_norm3",
    "ffn_mlp",
    "res3_gate",
)


class FusedRMSNorm(nn.Module):
    """ATen fused RMSNorm matching WanTransformerBlock norm_q / norm_k."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = torch.ops.aten._fused_rms_norm(x.contiguous(), (x.shape[-1],), self.weight, self.eps)
        return out


class StandaloneWanBlock(nn.Module):
    """Exact single-layer WanTransformerBlock architecture for distortion-free operator timing."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        ffn_dim: int,
        text_dim: int,
        *,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.hidden_size = hidden_size
        self.heads = num_heads
        self.head_dim = head_dim
        self.ffn_dim = ffn_dim

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, hidden_size) * 0.02)
        self.norm1 = nn.LayerNorm(hidden_size, eps=eps, elementwise_affine=False)

        # Self-attention (attn1)
        self.to_q = nn.Linear(hidden_size, inner_dim, bias=True)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=True)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=True)
        self.norm_q = FusedRMSNorm(inner_dim, eps=eps)
        self.norm_k = FusedRMSNorm(inner_dim, eps=eps)
        self.to_out = nn.Linear(inner_dim, hidden_size, bias=True)

        # Cross-attention (attn2): FP32LayerNorm keeps affine weight/bias in FP32 matching Diffusers Wan
        self.norm2 = nn.LayerNorm(hidden_size, eps=eps, elementwise_affine=cross_attn_norm)
        self.c_to_q = nn.Linear(hidden_size, inner_dim, bias=True)
        self.c_to_k = nn.Linear(text_dim, inner_dim, bias=True)
        self.c_to_v = nn.Linear(text_dim, inner_dim, bias=True)
        self.c_norm_q = FusedRMSNorm(inner_dim, eps=eps)
        self.c_norm_k = FusedRMSNorm(inner_dim, eps=eps)
        self.c_to_out = nn.Linear(inner_dim, hidden_size, bias=True)

        # Feed-forward network (ffn)
        self.norm3 = nn.LayerNorm(hidden_size, eps=eps, elementwise_affine=False)
        self.ffn_in = nn.Linear(hidden_size, ffn_dim, bias=True)
        self.ffn_act = nn.GELU(approximate="tanh")
        self.ffn_out = nn.Linear(ffn_dim, hidden_size, bias=True)

    def run_ffn(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len <= FFN_TILE_TOKENS:
            return self.ffn_out(self.ffn_act(self.ffn_in(x)))
        tiles = []
        for start in range(0, seq_len, FFN_TILE_TOKENS):
            end = min(start + FFN_TILE_TOKENS, seq_len)
            tiles.append(self.ffn_out(self.ffn_act(self.ffn_in(x[:, start:end]))))
        return torch.cat(tiles, dim=1)


class _BlockStageTimer:
    """Record CUDA stream events around each forward and backward operator stage without CPU sync."""

    def __init__(self):
        self.fwd_events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self.bwd_events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._fwd_open: dict[str, torch.cuda.Event] = {}
        self._bwd_open: dict[str, torch.cuda.Event] = {}

    def reset(self) -> None:
        self.fwd_events.clear()
        self.bwd_events.clear()
        self._fwd_open.clear()
        self._bwd_open.clear()

    def fwd_start(self, stage: str) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._fwd_open[stage] = ev

    def fwd_end(self, stage: str) -> None:
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record()
        start_ev = self._fwd_open.pop(stage)
        self.fwd_events.setdefault(stage, []).append((start_ev, end_ev))

    def bwd_start(self, stage: str) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._bwd_open[stage] = ev

    def bwd_end(self, stage: str) -> None:
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record()
        start_ev = self._bwd_open.pop(stage)
        self.bwd_events.setdefault(stage, []).append((start_ev, end_ev))

    def collect_ms(self) -> tuple[dict[str, float], dict[str, float]]:
        torch.cuda.synchronize()
        fwd_ms = {
            k: sum(s.elapsed_time(e) for s, e in pairs)
            for k, pairs in self.fwd_events.items()
        }
        bwd_ms = {
            k: sum(s.elapsed_time(e) for s, e in pairs)
            for k, pairs in self.bwd_events.items()
        }
        self.reset()
        return fwd_ms, bwd_ms


class _StageEnter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, timer: _BlockStageTimer | None, stage: str, *tensors: torch.Tensor):
        ctx.timer = timer
        ctx.stage = stage
        if timer is not None:
            timer.fwd_start(stage)
        if len(tensors) == 1:
            return tensors[0].view_as(tensors[0])
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        if ctx.timer is not None:
            ctx.timer.bwd_end(ctx.stage)
        return (None, None, *grads)


class _StageExit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, timer: _BlockStageTimer | None, stage: str, *tensors: torch.Tensor):
        ctx.timer = timer
        ctx.stage = stage
        if timer is not None:
            timer.fwd_end(stage)
        if len(tensors) == 1:
            return tensors[0].view_as(tensors[0])
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        if ctx.timer is not None:
            ctx.timer.bwd_start(ctx.stage)
        return (None, None, *grads)


def run_wan_block_standard_ulysses(
    block: StandaloneWanBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_shard: tuple[torch.Tensor, torch.Tensor],
    *,
    length: int,
    group: dist.ProcessGroup,
    timer: _BlockStageTimer | None = None,
) -> torch.Tensor:
    """Execute one full WanTransformerBlock under Standard Ulysses with optional stage boundary events."""
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        block.scale_shift_table + temb.float()
    ).chunk(6, dim=1)

    # 1. Pre-Attn1 LayerNorm + AdaLN modulation
    h_in = _StageEnter.apply(timer, "norm1_adaln", hidden_states)
    norm1_h = (block.norm1(h_in.float()) * (1.0 + scale_msa) + shift_msa).type_as(hidden_states)
    norm1_h = _StageExit.apply(timer, "norm1_adaln", norm1_h)

    # 2. Self-Attention QKV linear projections
    q_in = _StageEnter.apply(timer, "qkv_proj", norm1_h)
    q_raw = block.to_q(q_in)
    k_raw = block.to_k(q_in)
    v = block.to_v(q_in).unflatten(2, (block.heads, block.head_dim))
    q_raw, k_raw, v = _StageExit.apply(timer, "qkv_proj", q_raw, k_raw, v)

    # 3. Q/K RMSNorm + Local-shard RoPE (mathematically equivalent to post-A2A RoPE & isolates pure A2A)
    q_raw, k_raw = _StageEnter.apply(timer, "qk_norm_rope", q_raw, k_raw)
    q = _wan_apply_rotary(block.norm_q(q_raw).unflatten(2, (block.heads, block.head_dim)), *rotary_shard)
    k = _wan_apply_rotary(block.norm_k(k_raw).unflatten(2, (block.heads, block.head_dim)), *rotary_shard)
    q, k = _StageExit.apply(timer, "qk_norm_rope", q, k)

    # 4. Ulysses Q/K/V All-to-All (seq-sharded -> head-sharded)
    q, k, v = _StageEnter.apply(timer, "all2all_qkv", q, k, v)
    q_full = gather_seq_scatter_heads(q.movedim(0, 2), seq_dim=0, head_dim=1, group=group).movedim(2, 0)
    k_full = gather_seq_scatter_heads(k.movedim(0, 2), seq_dim=0, head_dim=1, group=group).movedim(2, 0)
    v_full = gather_seq_scatter_heads(v.movedim(0, 2), seq_dim=0, head_dim=1, group=group).movedim(2, 0)
    q_full, k_full, v_full = _StageExit.apply(timer, "all2all_qkv", q_full, k_full, v_full)

    padded_seq = q_full.size(1)
    q_valid = q_full[:, :length]
    k_valid = k_full[:, :length]
    v_valid = v_full[:, :length]

    # 5. Bidirectional Self-Attention FlashAttention (FA3 on H800 / FA2 on A100)
    q_valid, k_valid, v_valid = _StageEnter.apply(timer, "flash_self_attn", q_valid, k_valid, v_valid)
    attn_out = dense_flash_attention(q_valid, k_valid, v_valid)
    attn_out = _StageExit.apply(timer, "flash_self_attn", attn_out)

    if padded_seq > length:
        attn_out = F.pad(attn_out, (0, 0, 0, 0, 0, padded_seq - length))

    # 6. Ulysses Output All-to-All (head-sharded -> seq-sharded)
    attn_out = _StageEnter.apply(timer, "all2all_o", attn_out)
    out_local = gather_heads_scatter_seq(attn_out.movedim(0, 2), head_dim=1, seq_dim=0, group=group).movedim(2, 0)
    out_local = _StageExit.apply(timer, "all2all_o", out_local)

    # 7. Self-Attention output projection
    out_flat = out_local.flatten(2, 3)
    out_flat = _StageEnter.apply(timer, "out_proj", out_flat)
    attn1_proj = block.to_out(out_flat)
    attn1_proj = _StageExit.apply(timer, "out_proj", attn1_proj)

    # 8. Residual 1 + Pre-CrossAttn LayerNorm
    hidden_states, attn1_proj = _StageEnter.apply(timer, "res1_norm2", hidden_states, attn1_proj)
    h1 = (hidden_states.float() + attn1_proj.float() * gate_msa).type_as(hidden_states)
    norm2_h = block.norm2(h1.float()).type_as(h1)
    h1, norm2_h = _StageExit.apply(timer, "res1_norm2", h1, norm2_h)

    # 9. Text Cross-Attention (local query shard x 512 context tokens)
    norm2_h, enc_in = _StageEnter.apply(timer, "cross_attn", norm2_h, encoder_hidden_states)
    cq = block.c_norm_q(block.c_to_q(norm2_h)).unflatten(2, (block.heads, block.head_dim))
    ck = block.c_norm_k(block.c_to_k(enc_in)).unflatten(2, (block.heads, block.head_dim))
    cv = block.c_to_v(enc_in).unflatten(2, (block.heads, block.head_dim))
    c_out = dense_flash_attention(cq, ck, cv).flatten(2, 3)
    attn2_out = block.c_to_out(c_out)
    attn2_out = _StageExit.apply(timer, "cross_attn", attn2_out)

    # 10. Residual 2 + Pre-FFN LayerNorm + AdaLN modulation
    h1, attn2_out = _StageEnter.apply(timer, "res2_norm3", h1, attn2_out)
    h2 = h1 + attn2_out
    norm3_h = (block.norm3(h2.float()) * (1.0 + c_scale_msa) + c_shift_msa).type_as(h2)
    h2, norm3_h = _StageExit.apply(timer, "res2_norm3", h2, norm3_h)

    # 11. Feed-Forward Network (MLP)
    norm3_h = _StageEnter.apply(timer, "ffn_mlp", norm3_h)
    ff_out = block.run_ffn(norm3_h)
    ff_out = _StageExit.apply(timer, "ffn_mlp", ff_out)

    # 12. Residual 3 + AdaLN gate
    h2, ff_out = _StageEnter.apply(timer, "res3_gate", h2, ff_out)
    h3 = (h2.float() + ff_out.float() * c_gate_msa).type_as(h2)
    h3 = _StageExit.apply(timer, "res3_gate", h3)
    return h3


def _load_wan_block_spec(kind: str, path: Path, ulysses_size: int) -> dict:
    path = path.resolve()
    if path.is_file() and path.name == "config.json":
        transformer = path.parent
        pipeline = transformer.parent
    elif (path / "model_index.json").is_file():
        pipeline, transformer = path, path / "transformer"
    elif (path / "config.json").is_file():
        pipeline, transformer = path.parent, path
    else:
        raise ValueError(f"Could not locate Wan config.json under {path}.")

    cfg = json.loads((transformer / "config.json").read_text())
    vae_path = pipeline / "vae" / "config.json"
    vae = json.loads(vae_path.read_text()) if vae_path.is_file() else {}
    num_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["attention_head_dim"])
    hidden_size = num_heads * head_dim
    if num_heads % ulysses_size != 0:
        raise ValueError(f"{kind} num_attention_heads ({num_heads}) must be divisible by ulysses_size ({ulysses_size}).")
    default_ffn = 13824 if kind == "t2v" else 8960
    label = "Wan2.2-T2V-A14B" if kind == "t2v" else "Wan2.2-TI2V-5B" if kind == "ti2v" else path.name
    return {
        "kind": kind,
        "name": label,
        "path": str(path),
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "ffn_dim": int(cfg.get("ffn_dim", default_ffn)),
        "text_dim": int(cfg.get("text_dim", 4096)),
        "cross_attn_norm": bool(cfg.get("cross_attn_norm", True)),
        "eps": float(cfg.get("eps", 1e-6)),
        "num_layers": int(cfg.get("num_layers", 40 if kind == "t2v" else 30)),
        "patch_size": tuple(int(v) for v in cfg.get("patch_size", (1, 2, 2))),
        "vae_temporal_factor": int(vae.get("scale_factor_temporal", 4)),
        "vae_spatial_factor": int(vae.get("scale_factor_spatial", 8 if kind == "t2v" else 16)),
    }


def _tokens_for_duration(
    spec: dict,
    seconds: int,
    *,
    fps: int,
    height: int,
    width: int,
    latent_height: int | None,
    latent_width: int | None,
) -> tuple[int, dict]:
    pt, ph, pw = spec["patch_size"]
    spatial = spec["vae_spatial_factor"]
    temporal = spec["vae_temporal_factor"]
    raw_frames = seconds * fps
    lat_f = max(pt, ((raw_frames - 1) // temporal + 1) // pt * pt)
    lat_h = latent_height if latent_height is not None else (height // (spatial * ph) * ph)
    lat_w = latent_width if latent_width is not None else (width // (spatial * pw) * pw)
    tokens = (lat_f // pt) * (lat_h // ph) * (lat_w // pw)
    return tokens, {
        "seconds": seconds,
        "fps": fps,
        "raw_frames": raw_frames,
        "latent_frames": lat_f,
        "latent_height": lat_h,
        "latent_width": lat_w,
        "tokens": tokens,
    }


def _aggregate_categories(fwd_map: dict[str, float], bwd_map: dict[str, float], num_layers: int) -> dict:
    """Group fine-grained stages into clean paper operator categories (single-layer ms & full-model seconds)."""

    def f(key: str) -> float:
        return fwd_map.get(key, 0.0)

    def b(key: str) -> float:
        return bwd_map.get(key, 0.0)

    flash_fwd = f("flash_self_attn")
    flash_bwd = b("flash_self_attn")
    a2a_fwd = f("all2all_qkv") + f("all2all_o")
    a2a_bwd = b("all2all_qkv") + b("all2all_o")
    qkvo_fwd = f("qkv_proj") + f("out_proj")
    qkvo_bwd = b("qkv_proj") + b("out_proj")
    ffn_fwd = f("ffn_mlp")
    ffn_bwd = b("ffn_mlp")
    cross_fwd = f("cross_attn")
    cross_bwd = b("cross_attn")
    norm_rope_fwd = f("norm1_adaln") + f("qk_norm_rope") + f("res1_norm2") + f("res2_norm3") + f("res3_gate")
    norm_rope_bwd = b("norm1_adaln") + b("qk_norm_rope") + b("res1_norm2") + b("res2_norm3") + b("res3_gate")

    categories_layer_ms = {
        "flash_bwd": flash_bwd,
        "flash_fwd": flash_fwd,
        "ulysses_all2all": a2a_fwd + a2a_bwd,
        "ffn_mlp": ffn_fwd + ffn_bwd,
        "qkvo_proj": qkvo_fwd + qkvo_bwd,
        "cross_attn": cross_fwd + cross_bwd,
        "norm_rope_adaln": norm_rope_fwd + norm_rope_bwd,
    }
    sum_layer_ms = max(1e-6, sum(categories_layer_ms.values()))
    self_attn_layer_ms = max(
        1e-6,
        flash_fwd + flash_bwd + a2a_fwd + a2a_bwd + qkvo_fwd + qkvo_bwd + f("qk_norm_rope") + b("qk_norm_rope"),
    )

    ranked = sorted(categories_layer_ms.items(), key=lambda kv: kv[1], reverse=True)
    a2a_rank = next(idx + 1 for idx, (name, _) in enumerate(ranked) if name == "ulysses_all2all")
    a2a_tot = categories_layer_ms["ulysses_all2all"]
    qkvo_tot = max(1e-6, categories_layer_ms["qkvo_proj"])
    flash_tot = flash_fwd + flash_bwd

    return {
        "num_layers": num_layers,
        "layer_sum_ms": round(sum_layer_ms, 3),
        "model_projected_step_s": round(sum_layer_ms * num_layers / 1000.0, 3),
        "layer_ms": {k: round(v, 3) for k, v in categories_layer_ms.items()},
        "model_seconds": {k: round(v * num_layers / 1000.0, 4) for k, v in categories_layer_ms.items()},
        "pct_of_step": {k: round(100.0 * v / sum_layer_ms, 2) for k, v in categories_layer_ms.items()},
        "detail_layer_ms": {
            "all2all_fwd_ms": round(a2a_fwd, 3),
            "all2all_bwd_ms": round(a2a_bwd, 3),
            "qkvo_proj_fwd_ms": round(qkvo_fwd, 3),
            "qkvo_proj_bwd_ms": round(qkvo_bwd, 3),
            "ffn_fwd_ms": round(ffn_fwd, 3),
            "ffn_bwd_ms": round(ffn_bwd, 3),
            "cross_attn_fwd_ms": round(cross_fwd, 3),
            "cross_attn_bwd_ms": round(cross_bwd, 3),
            "norm_rope_fwd_ms": round(norm_rope_fwd, 3),
            "norm_rope_bwd_ms": round(norm_rope_bwd, 3),
        },
        "bottleneck_metrics": {
            "a2a_rank_among_7_operators": a2a_rank,
            "a2a_pct_of_full_block": round(100.0 * a2a_tot / sum_layer_ms, 2),
            "a2a_pct_of_self_attn_module": round(100.0 * a2a_tot / self_attn_layer_ms, 2),
            "a2a_over_qkvo_proj_ratio": round(a2a_tot / qkvo_tot, 2),
            "flash_attn_pct_of_full_block": round(100.0 * flash_tot / sum_layer_ms, 2),
            "flash_over_a2a_ratio": round(flash_tot / max(1e-6, a2a_tot), 2),
        },
    }


def measure_block_breakdown(
    block: StandaloneWanBlock,
    x_base: torch.Tensor,
    dy_base: torch.Tensor,
    enc_base: torch.Tensor,
    temb_base: torch.Tensor,
    rotary_shard: tuple[torch.Tensor, torch.Tensor],
    *,
    length: int,
    group: dist.ProcessGroup,
    num_layers: int,
    warmup: int,
    steps: int,
) -> dict:
    """Measure clean E2E block time + per-operator Fwd/Bwd CUDA event breakdown (max across CP ranks)."""
    for _ in range(warmup):
        block.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        enc = enc_base.detach().requires_grad_(True)
        y = run_wan_block_standard_ulysses(
            block, x, enc, temb_base, rotary_shard, length=length, group=group, timer=None
        )
        y.backward(dy_base)
    torch.cuda.synchronize()
    dist.barrier()

    # 1. Uninstrumented E2E single-block Fwd / Bwd timing
    clean_fwd_list: list[float] = []
    clean_bwd_list: list[float] = []
    clean_tot_list: list[float] = []
    for _ in range(max(3, steps // 2)):
        block.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        enc = enc_base.detach().requires_grad_(True)
        dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        y = run_wan_block_standard_ulysses(
            block, x, enc, temb_base, rotary_shard, length=length, group=group, timer=None
        )
        e1.record()
        y.backward(dy_base)
        e2.record()
        torch.cuda.synchronize()
        vec = torch.tensor(
            [e0.elapsed_time(e1), e1.elapsed_time(e2), e0.elapsed_time(e2)],
            device=x_base.device,
            dtype=torch.float64,
        )
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        clean_fwd_list.append(float(vec[0].item()))
        clean_bwd_list.append(float(vec[1].item()))
        clean_tot_list.append(float(vec[2].item()))

    # 2. Per-operator CUDA Event timing across `steps`
    timer = _BlockStageTimer()
    fwd_trials: dict[str, list[float]] = {k: [] for k in STAGE_KEYS}
    bwd_trials: dict[str, list[float]] = {k: [] for k in STAGE_KEYS}
    for _ in range(steps):
        block.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        enc = enc_base.detach().requires_grad_(True)
        dist.barrier()
        y = run_wan_block_standard_ulysses(
            block, x, enc, temb_base, rotary_shard, length=length, group=group, timer=timer
        )
        y.backward(dy_base)
        f_ms, b_ms = timer.collect_ms()
        flat_vec = torch.tensor(
            [f_ms.get(k, 0.0) for k in STAGE_KEYS] + [b_ms.get(k, 0.0) for k in STAGE_KEYS],
            device=x_base.device,
            dtype=torch.float64,
        )
        dist.all_reduce(flat_vec, op=dist.ReduceOp.MAX)
        vals = flat_vec.tolist()
        n_k = len(STAGE_KEYS)
        for idx, key in enumerate(STAGE_KEYS):
            fwd_trials[key].append(vals[idx])
            bwd_trials[key].append(vals[n_k + idx])

    med_fwd = {k: median(fwd_trials[k]) for k in STAGE_KEYS}
    med_bwd = {k: median(bwd_trials[k]) for k in STAGE_KEYS}
    agg = _aggregate_categories(med_fwd, med_bwd, num_layers)
    agg["uninstrumented_layer_fwd_ms"] = round(median(clean_fwd_list), 3)
    agg["uninstrumented_layer_bwd_ms"] = round(median(clean_bwd_list), 3)
    agg["uninstrumented_layer_total_ms"] = round(median(clean_tot_list), 3)
    agg["uninstrumented_model_step_s"] = round(median(clean_tot_list) * num_layers / 1000.0, 3)
    return agg


def _write_csv(report: dict, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "topology_label",
        "model_kind",
        "model_name",
        "num_layers",
        "ulysses_size",
        "dp_size",
        "attention_kernel",
        "workload_key",
        "duration_s",
        "seq_len",
        "local_seq_len",
        "model_projected_step_s",
        "flash_bwd_s",
        "flash_fwd_s",
        "ulysses_all2all_s",
        "ffn_mlp_s",
        "qkvo_proj_s",
        "cross_attn_s",
        "norm_rope_adaln_s",
        "a2a_pct_of_full_block",
        "a2a_pct_of_self_attn_module",
        "a2a_over_qkvo_proj_ratio",
        "flash_attn_pct_of_full_block",
        "a2a_rank_among_7_operators",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for m_kind, m_data in report["models"].items():
            spec = m_data["spec"]
            for w_key, w_data in m_data["workloads"].items():
                bd = w_data["breakdown"]
                ms_s = bd["model_seconds"]
                bm = bd["bottleneck_metrics"]
                writer.writerow(
                    {
                        "topology_label": report["topology_label"],
                        "model_kind": m_kind,
                        "model_name": spec["name"],
                        "num_layers": spec["num_layers"],
                        "ulysses_size": report["ulysses_size"],
                        "dp_size": report["dp_size"],
                        "attention_kernel": report["attention_kernel"],
                        "workload_key": w_key,
                        "duration_s": w_data["geometry"].get("seconds", ""),
                        "seq_len": w_data["seq_len"],
                        "local_seq_len": w_data["local_seq_len"],
                        "model_projected_step_s": bd["model_projected_step_s"],
                        "flash_bwd_s": ms_s["flash_bwd"],
                        "flash_fwd_s": ms_s["flash_fwd"],
                        "ulysses_all2all_s": ms_s["ulysses_all2all"],
                        "ffn_mlp_s": ms_s["ffn_mlp"],
                        "qkvo_proj_s": ms_s["qkvo_proj"],
                        "cross_attn_s": ms_s["cross_attn"],
                        "norm_rope_adaln_s": ms_s["norm_rope_adaln"],
                        "a2a_pct_of_full_block": bm["a2a_pct_of_full_block"],
                        "a2a_pct_of_self_attn_module": bm["a2a_pct_of_self_attn_module"],
                        "a2a_over_qkvo_proj_ratio": bm["a2a_over_qkvo_proj_ratio"],
                        "flash_attn_pct_of_full_block": bm["flash_attn_pct_of_full_block"],
                        "a2a_rank_among_7_operators": bm["a2a_rank_among_7_operators"],
                    }
                )


def _plot_breakdown(report: dict, plot_path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print(f"Skipping operator breakdown plot {plot_path}: matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(report["models"].items())
    if not models:
        return

    fig, axes = plt.subplots(len(models), 2, figsize=(14.5, 4.8 * len(models)), squeeze=False, layout="constrained")
    stack_order = [
        ("flash_bwd", "FlashAttn Bwd", "#f5a623"),
        ("flash_fwd", "FlashAttn Fwd", "#7ed321"),
        ("ulysses_all2all", "Ulysses All-to-All (Fwd+Bwd)", "#d0021b"),
        ("ffn_mlp", "FFN / MLP", "#4a90e2"),
        ("qkvo_proj", "QKVO Linear Proj", "#bd10e0"),
        ("cross_attn", "Text Cross-Attn", "#50e3c2"),
        ("norm_rope_adaln", "Norm + RoPE + AdaLN", "#9b9b9b"),
    ]

    for row_idx, (_, m_data) in enumerate(models):
        ax_abs, ax_pct = axes[row_idx]
        spec = m_data["spec"]
        workloads = list(m_data["workloads"].items())
        x_labels = [
            f"{w['geometry']['seconds']}s\n({w['seq_len'] // 1000}k)"
            if "seconds" in w["geometry"]
            else f"L={w['seq_len']}"
            for _, w in workloads
        ]
        xs = list(range(len(workloads)))
        bottom_abs = [0.0] * len(workloads)
        bottom_pct = [0.0] * len(workloads)

        for key, label, color in stack_order:
            vals_abs = [w["breakdown"]["model_seconds"][key] for _, w in workloads]
            vals_pct = [w["breakdown"]["pct_of_step"][key] for _, w in workloads]
            ax_abs.bar(xs, vals_abs, bottom=bottom_abs, width=0.56, color=color, label=label)
            ax_pct.bar(xs, vals_pct, bottom=bottom_pct, width=0.56, color=color, label=label)
            bottom_abs = [b + v for b, v in zip(bottom_abs, vals_abs)]
            bottom_pct = [b + v for b, v in zip(bottom_pct, vals_pct)]

        # Annotate All-to-All share (%) directly on the percentage chart
        for idx, (_, w) in enumerate(workloads):
            bm = w["breakdown"]["bottleneck_metrics"]
            a2a_pct = bm["a2a_pct_of_full_block"]
            ratio_proj = bm["a2a_over_qkvo_proj_ratio"]
            ax_pct.text(
                idx,
                101.5,
                f"A2A={a2a_pct:.1f}%\n({ratio_proj:.1f}x Proj)",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#b00015",
                fontweight="bold",
            )

        title_prefix = f"{spec['name']} ({spec['num_layers']}L, CP={report['ulysses_size']}, {report['topology_label']})"
        ax_abs.set_xticks(xs, x_labels)
        ax_abs.set_ylabel("Full-Model Operator Time per Step (s)")
        ax_abs.set_title(f"{title_prefix} — Absolute Operator Time")
        ax_abs.grid(axis="y", linestyle="--", alpha=0.35)

        ax_pct.set_xticks(xs, x_labels)
        ax_pct.set_ylim(0, 116)
        ax_pct.set_ylabel("Share of Full DiT Block Step Time (%)")
        ax_pct.set_title(f"{title_prefix} — Operator Runtime Share (%)")
        ax_pct.grid(axis="y", linestyle="--", alpha=0.35)
        ax_pct.legend(fontsize="x-small", ncol=2, loc="lower right")

    fig.suptitle(
        f"Wan2.2 Operator Runtime Breakdown ({report['gpu_name']}, {report['topology_label']})",
        fontsize=12,
        fontweight="bold",
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


def compare_topologies(inter_json: Path, intra_json: Path, out_dir: Path) -> None:
    """Generate a side-by-side Cross-Node IB vs. Intra-Node NVLink A2A bottleneck report & plot."""
    if not (inter_json.is_file() and intra_json.is_file()):
        return
    inter = json.loads(inter_json.read_text())
    intra = json.loads(intra_json.read_text())

    rows = []
    sep = "=" * 124
    dash = "-" * 124
    print(f"\n{sep}")
    print("[CROSS-NODE IB vs. INTRA-NODE NVLINK A2A BOTTLENECK SHIFT SUMMARY]")
    print(sep)
    for m_kind, m_inter in inter["models"].items():
        m_intra = intra["models"].get(m_kind)
        if not m_intra:
            continue
        spec = m_inter["spec"]
        print(f"  Model: {spec['name']} ({spec['num_layers']} layers, CP={inter['ulysses_size']})")
        print(f"  {dash[2:]}")
        print(
            f"  {'Workload':>8s} | {'NVLink A2A(s)':>13s} | {'Cross-IB A2A(s)':>15s} | {'A2A Inflation':>13s} | "
            f"{'NVLink A2A%':>11s} | {'Cross-IB A2A%':>13s} | {'IB A2A / Proj':>13s} | {'IB A2A %Attn':>12s}"
        )
        print(f"  {dash[2:]}")
        for w_key, w_inter in m_inter["workloads"].items():
            w_intra = m_intra["workloads"].get(w_key)
            if not w_intra:
                continue
            ib_bd = w_inter["breakdown"]
            nv_bd = w_intra["breakdown"]
            ib_a2a = ib_bd["model_seconds"]["ulysses_all2all"]
            nv_a2a = max(1e-6, nv_bd["model_seconds"]["ulysses_all2all"])
            infl = ib_a2a / nv_a2a
            ib_pct = ib_bd["bottleneck_metrics"]["a2a_pct_of_full_block"]
            nv_pct = nv_bd["bottleneck_metrics"]["a2a_pct_of_full_block"]
            ib_proj_ratio = ib_bd["bottleneck_metrics"]["a2a_over_qkvo_proj_ratio"]
            ib_attn_pct = ib_bd["bottleneck_metrics"]["a2a_pct_of_self_attn_module"]
            print(
                f"  {w_key:>8s} | {nv_a2a:13.3f} | {ib_a2a:15.3f} | {infl:12.2f}x | "
                f"{nv_pct:10.1f}% | {ib_pct:12.1f}% | {ib_proj_ratio:12.2f}x | {ib_attn_pct:11.1f}%"
            )
            rows.append(
                {
                    "model_kind": m_kind,
                    "model_name": spec["name"],
                    "workload_key": w_key,
                    "seq_len": w_inter["seq_len"],
                    "nvlink_a2a_s": round(nv_a2a, 4),
                    "cross_node_ib_a2a_s": round(ib_a2a, 4),
                    "a2a_inflation_x": round(infl, 3),
                    "nvlink_a2a_pct_of_step": nv_pct,
                    "cross_node_ib_a2a_pct_of_step": ib_pct,
                    "cross_node_a2a_pct_of_self_attn": ib_attn_pct,
                    "cross_node_a2a_over_qkvo_proj_x": ib_proj_ratio,
                }
            )
        print(f"  {dash[2:]}")
    print(f"{sep}\n", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inter_vs_intra_a2a_bottleneck.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    if rows:
        csv_p = out_dir / "inter_vs_intra_a2a_bottleneck.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            by_model: dict[str, list[dict]] = {}
            for r in rows:
                by_model.setdefault(r["model_name"], []).append(r)
            fig, axes = plt.subplots(1, len(by_model), figsize=(6.8 * len(by_model), 4.4), squeeze=False, layout="constrained")
            for idx, (m_name, m_rows) in enumerate(by_model.items()):
                ax = axes[0][idx]
                xs = list(range(len(m_rows)))
                w_lbls = [r["workload_key"] for r in m_rows]
                nv_vals = [r["nvlink_a2a_pct_of_step"] for r in m_rows]
                ib_vals = [r["cross_node_ib_a2a_pct_of_step"] for r in m_rows]
                attn_vals = [r["cross_node_a2a_pct_of_self_attn"] for r in m_rows]
                w = 0.27
                ax.bar([x - w for x in xs], nv_vals, width=w, color="#4a90e2", label="Intra-Node NVLink A2A (% Step)")
                ax.bar(xs, ib_vals, width=w, color="#d0021b", label="Cross-Node IB A2A (% Step)")
                ax.bar([x + w for x in xs], attn_vals, width=w, color="#f5a623", label="Cross-Node IB A2A (% Self-Attn)")
                for x_i, r in zip(xs, m_rows):
                    ax.text(
                        x_i,
                        ib_vals[x_i] + 0.8,
                        f"{r['a2a_inflation_x']:.1f}x",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#b00015",
                        fontweight="bold",
                    )
                ax.set_xticks(xs, w_lbls)
                ax.set_ylabel("Communication Share (%)")
                ax.set_title(f"{m_name} — NVLink vs. Cross-Node IB A2A Share")
                ax.grid(axis="y", linestyle="--", alpha=0.35)
                ax.legend(fontsize="x-small")
            fig.savefig(out_dir / "inter_vs_intra_a2a_bottleneck.png", dpi=160)
            plt.close(fig)
        except ImportError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile WanTransformerBlock operator-level runtime breakdown.")
    parser.add_argument("--t2v-model", type=Path, help="Path to Wan2.2-T2V pipeline or config.json.")
    parser.add_argument("--ti2v-model", type=Path, help="Path to Wan2.2-TI2V pipeline or config.json.")
    parser.add_argument("--default-config", type=Path, help="Fallback matrix YAML config if model paths omitted.")
    parser.add_argument("--ulysses-size", type=int, help="Ulysses CP degree (default: world_size // dp_size).")
    parser.add_argument("--dp-size", type=int, default=1, help="DP replica count (default: 1).")
    parser.add_argument(
        "--durations",
        type=int,
        nargs="+",
        default=list(DEFAULT_DURATIONS),
        help="Video durations in seconds at --fps (default: 5 14 21 28 35).",
    )
    parser.add_argument("--seq-lengths", type=int, nargs="+", help="Explicit token lengths overriding --durations.")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--latent-height", type=int)
    parser.add_argument("--latent-width", type=int)
    parser.add_argument("--context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--topology-label", default="auto", help="Label such as cross_node_ib or intra_node_nvlink.")
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path.")
    parser.add_argument("--csv", type=Path, help="Optional CSV output path.")
    parser.add_argument("--plot", type=Path, help="Optional PNG plot path.")
    parser.add_argument("--compare-inter-intra", nargs=2, type=Path, metavar=("INTER_JSON", "INTRA_JSON"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare_inter_intra:
        compare_topologies(args.compare_inter_intra[0], args.compare_inter_intra[1], args.output.parent)
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")

    try:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        dp_size = args.dp_size
        ulysses_size = args.ulysses_size or (world_size // dp_size)
        if dp_size * ulysses_size != world_size:
            raise ValueError(f"dp_size ({dp_size}) * ulysses_size ({ulysses_size}) != world_size ({world_size}).")

        parallel = _init_parallel_state(
            dp_size=dp_size,
            dp_replicate_size=dp_size,
            dp_shard_size=1,
            ulysses_size=ulysses_size,
            device_type="cuda",
            async_enabled=False,
        )
        group = parallel.ulysses_group
        sp_rank = parallel.ulysses_rank
        group_root = dist.get_global_rank(group, 0)

        placement = [None] * world_size
        dist.all_gather_object(
            placement,
            {
                "rank": rank,
                "host": socket.gethostname(),
                "local_rank": local_rank,
                "ulysses_rank": sp_rank,
                "ulysses_group_root": group_root,
            },
        )
        group0_hosts = {p["host"] for p in placement if p["ulysses_group_root"] == 0}
        topology_label = args.topology_label
        if topology_label == "auto":
            topology_label = "Cross-Node IB" if len(group0_hosts) > 1 else "Intra-Node NVLink"

        gpu_name = torch.cuda.get_device_name(device)
        sm_major, sm_minor = torch.cuda.get_device_capability(device)
        kernel_name = active_wan_flash_kernel_name(device)

        specs = []
        if args.t2v_model:
            specs.append(_load_wan_block_spec("t2v", args.t2v_model, ulysses_size))
        if args.ti2v_model:
            specs.append(_load_wan_block_spec("ti2v", args.ti2v_model, ulysses_size))
        if not specs:
            if not args.default_config:
                raise ValueError("Provide --t2v-model / --ti2v-model or --default-config.")
            import yaml

            raw = yaml.safe_load(args.default_config.read_text()) or {}
            m_sec = raw.get("model") or {}
            kind = "ti2v" if (m_sec.get("condition_model_cfg") or {}).get("expand_timesteps") else "t2v"
            specs.append(_load_wan_block_spec(kind, Path(m_sec["config_path"]), ulysses_size))

        if rank == 0:
            g0_desc = ", ".join(
                f"r{p['ulysses_rank']}(g{p['rank']})@{p['host']}:GPU{p['local_rank']}"
                for p in placement
                if p["ulysses_group_root"] == 0
            )
            print("\n" + "#" * 124)
            print(f"# FULL DiT BLOCK OPERATOR BREAKDOWN ({topology_label}) — QUANTIFYING ULYSSES A2A & ATTENTION SHARE")
            print(f"# GPU: {gpu_name} (SM{sm_major}{sm_minor}) | Active Kernel: {kernel_name} | CP={ulysses_size}, DP={dp_size}")
            print(f"# Ulysses Group 0 Rank Placement: {g0_desc}")
            print("#" * 124, flush=True)

        report = {
            "experiment": "wan_block_operator_breakdown",
            "topology_label": topology_label,
            "gpu_name": gpu_name,
            "sm_capability": f"sm_{sm_major}{sm_minor}",
            "attention_kernel": kernel_name,
            "world_size": world_size,
            "dp_size": dp_size,
            "ulysses_size": ulysses_size,
            "warmup_steps": args.warmup_steps,
            "steps": args.steps,
            "rank_placement": placement,
            "models": {},
        }

        with use_parallel_state(parallel):
            for spec in specs:
                torch.manual_seed(2026)
                block = StandaloneWanBlock(
                    spec["hidden_size"],
                    spec["num_heads"],
                    spec["head_dim"],
                    spec["ffn_dim"],
                    spec["text_dim"],
                    cross_attn_norm=spec["cross_attn_norm"],
                    eps=spec["eps"],
                ).to(device=device, dtype=torch.bfloat16)
                block.norm2.float()
                block.scale_shift_table.data = block.scale_shift_table.data.float()

                if args.seq_lengths:
                    w_list = [(f"L{L}", int(L), {"tokens": int(L)}) for L in args.seq_lengths]
                else:
                    w_list = [
                        (
                            f"{sec}s",
                            *_tokens_for_duration(
                                spec,
                                sec,
                                fps=args.fps,
                                height=args.height,
                                width=args.width,
                                latent_height=args.latent_height,
                                latent_width=args.latent_width,
                            ),
                        )
                        for sec in args.durations
                    ]

                workloads_out = {}
                for w_key, length, geom in w_list:
                    local_len = math.ceil(length / ulysses_size)
                    start = sp_rank * local_len
                    valid = max(0, min(length - start, local_len))

                    g = torch.Generator(device=device).manual_seed(3000 + sp_rank + length)
                    x_base = torch.randn(1, local_len, spec["hidden_size"], generator=g, device=device, dtype=torch.bfloat16)
                    dy_base = torch.randn(1, local_len, spec["hidden_size"], generator=g, device=device, dtype=torch.bfloat16)
                    if valid < local_len:
                        x_base[:, valid:].zero_()
                        dy_base[:, valid:].zero_()
                    enc_base = torch.randn(
                        1, args.context_tokens, spec["text_dim"], generator=g, device=device, dtype=torch.bfloat16
                    )
                    temb_base = torch.randn(1, 6, spec["hidden_size"], generator=g, device=device, dtype=torch.float32)
                    cos_s = torch.randn(1, local_len, 1, spec["head_dim"], generator=g, device=device, dtype=torch.bfloat16)
                    sin_s = torch.randn(1, local_len, 1, spec["head_dim"], generator=g, device=device, dtype=torch.bfloat16)

                    bd = measure_block_breakdown(
                        block,
                        x_base,
                        dy_base,
                        enc_base,
                        temb_base,
                        (cos_s, sin_s),
                        length=length,
                        group=group,
                        num_layers=spec["num_layers"],
                        warmup=args.warmup_steps,
                        steps=args.steps,
                    )
                    workloads_out[w_key] = {
                        "seq_len": length,
                        "local_seq_len": local_len,
                        "geometry": geom,
                        "breakdown": bd,
                    }
                    del x_base, dy_base, enc_base, temb_base, cos_s, sin_s
                    gc.collect()
                    torch.cuda.empty_cache()

                report["models"][spec["kind"]] = {"spec": spec, "workloads": workloads_out}

                if rank == 0:
                    sep = "=" * 124
                    dash = "-" * 124
                    print(f"\n{sep}")
                    print(
                        f"[Operator Breakdown — {topology_label}] {spec['name']} ({spec['num_layers']}L, "
                        f"D={spec['hidden_size']}, H={spec['num_heads']}, FFN={spec['ffn_dim']}, CP={ulysses_size})"
                    )
                    print(dash)
                    print(
                        f"{'Workload':>8s} | {'Tokens':>9s} | {'Step(s)':>8s} | {'FA_Bwd(s)':>9s} | {'FA_Fwd(s)':>9s} | "
                        f"{'All2All(s)':>10s} | {'FFN(s)':>7s} | {'QKVO(s)':>8s} | {'XAttn(s)':>8s} | "
                        f"{'A2A %Step':>9s} | {'A2A %Attn':>9s} | {'A2A/Proj':>8s}"
                    )
                    print(dash)
                    for w_key, w_data in workloads_out.items():
                        bd = w_data["breakdown"]
                        ms = bd["model_seconds"]
                        bm = bd["bottleneck_metrics"]
                        print(
                            f"{w_key:>8s} | {w_data['seq_len']:9,d} | {bd['model_projected_step_s']:8.2f} | "
                            f"{ms['flash_bwd']:9.2f} | {ms['flash_fwd']:9.2f} | {ms['ulysses_all2all']:10.2f} | "
                            f"{ms['ffn_mlp']:7.2f} | {ms['qkvo_proj']:8.2f} | {ms['cross_attn']:8.2f} | "
                            f"{bm['a2a_pct_of_full_block']:8.1f}% | {bm['a2a_pct_of_self_attn_module']:8.1f}% | "
                            f"{bm['a2a_over_qkvo_proj_ratio']:7.2f}x"
                        )
                    print(sep, flush=True)

                del block
                gc.collect()
                torch.cuda.empty_cache()

        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if args.csv:
                _write_csv(report, args.csv)
            if args.plot:
                _plot_breakdown(report, args.plot)
            print(f"[Operator Breakdown] Saved report to {args.output}", flush=True)
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
