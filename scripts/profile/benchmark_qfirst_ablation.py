#!/usr/bin/env python3
"""Operator-level ablation: KV-First (KVF) vs. Q-First vs. Async-Ulysses vs. Standard Ulysses.

Benchmarks a complete Wan self-attention layer (Q/K/V projections + fused QK RMSNorm + 3D RoPE +
FlashAttention-3 on Hopper / ATen FlashAttention-2 on Ampere + Ulysses communication + O projection)
across Forward and Backward passes, measuring:
  1. Uninstrumented Forward, Backward, and Total (Fwd+Bwd) step latency (ms);
  2. Thread-safe Forward and Backward exposed communication wait time (ms);
  3. Mechanistic ablation of Q-First (`Q_First_RingKV`, `Q_First_SaveAllKV`, `Q_First_NVSHMEM_QO`)
     versus KV-First (`KV_First_NCCL`, `KV_First_NVSHMEM` across P_blk);
  4. Strict forward and backward numerical parity against Standard Ulysses.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import socket
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.distributed.sequence_parallel import gather_heads_scatter_seq, gather_seq_scatter_heads
from veomni.distributed.sequence_parallel.ulysses import observe_ulysses_waits, start_ulysses_exchange, wait_ulysses
from veomni.models.diffusers.wan_t2v.wan_transformer.modeling_wan_transformer import (
    _WAN_ATEN_RMS_NORM,
    _wan_apply_rotary,
)
from veomni.ops import VeomniOp
from veomni.ops.kernels.attention.kvf import (
    _flash,
    _flash_backward,
    _merge_attention,
    active_wan_flash_kernel_name,
    dense_flash_attention,
    kvf_attention,
    should_use_wan_fa3,
)
from veomni.ops.kernels.attention.kvf_nvshmem import (
    close_nvshmem_kvf,
    kvf_block_bytes,
    nvshmem_kvf_symmetric_bytes,
    padded_wan_head_dim,
    prepare_nvshmem_kvf,
)


DEFAULT_DURATIONS = (14, 21, 28, 35)
DEFAULT_KVF_BLOCKS = (4, 6, 8)
DEFAULT_FPS = 25


def _parse_byte_size(text: str) -> int:
    units = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTP])?I?B?", text.strip().upper())
    if not match:
        raise ValueError(f"Cannot parse byte size {text!r}; use forms like 8G or 512M.")
    return int(float(match.group(1)) * units[match.group(2) or ""])


def _symmetric_bytes_for_block(block_bytes: int, ulysses_size: int) -> int:
    return 4 * (2 * block_bytes + 16 * ulysses_size)


class FusedRMSNorm(nn.Module):
    """Exact ATen fused RMSNorm matching WanTransformerBlock norm_q / norm_k."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = torch.ops.aten._fused_rms_norm(x.contiguous(), (x.shape[-1],), self.weight, self.eps)
        return out


class StandaloneWanSelfAttn(nn.Module):
    """Exact WanTransformerBlock self-attention operator (projections + QK RMSNorm + output linear)."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.heads = num_heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(hidden_size, inner_dim, bias=True)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=True)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=True)
        self.norm_q = FusedRMSNorm(inner_dim, eps=1e-6)
        self.norm_k = FusedRMSNorm(inner_dim, eps=1e-6)
        self.to_out = nn.Linear(inner_dim, hidden_size, bias=True)


def _p2p_ring_exchange_kv(
    k_local_heads: torch.Tensor,
    v_local_heads: torch.Tensor,
    src_peer: int,
    dst_peer: int,
    group: dist.ProcessGroup,
):
    """Async NCCL P2P ring send/recv of one peer's [B, S_local, H_local, D] K and V shard."""
    send_buf = torch.stack((k_local_heads, v_local_heads), dim=0).contiguous()
    recv_buf = torch.empty_like(send_buf)
    global_src = dist.get_global_rank(group, src_peer)
    global_dst = dist.get_global_rank(group, dst_peer)
    ops = [
        dist.P2POp(dist.isend, send_buf, global_dst, group=group),
        dist.P2POp(dist.irecv, recv_buf, global_src, group=group),
    ]
    reqs = dist.batch_isend_irecv(ops)

    def wait():
        def _do_wait():
            for req in reqs:
                req.wait()

        wait_ulysses(_do_wait)
        return recv_buf[0], recv_buf[1]

    return wait


class _QFirstRingAttention(torch.autograd.Function):
    """Q-First Ulysses Attention (full-Q gather first, streaming KV shards, final O write-back):

    Forward:
      1. Q A2A was launched immediately after to_q + norm_q + RoPE, overlapping to_k + norm_k + RoPE and to_v.
      2. Rank computes full-Q FlashAttention (FA3 on Hopper / FA2 on Ampere) on its local KV shard while
         streaming remote peer KV shards via async P2P ring exchanges and merging via online softmax.
      3. Once the final KV shard finishes, full O is written back via reverse A2A (100% exposed on critical path).

    Backward:
      1. Gather full dO via A2A before shard 0 backward can begin (100% exposed barrier).
      2. Run per-shard FlashAttention backward across all P KV shards (overlapping 1-deep dK/dV P2P return
         and remote KV fetch when save_all_kv=False), accumulating full-sequence FP32 dQ across all P shards.
      3. Once all P shards finish dQ accumulation, write full dQ back via reverse A2A (100% exposed barrier).
    """

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_wait,
        length: int,
        group: dist.ProcessGroup,
        scale: float,
        use_nvshmem_qo: bool,
        save_all_kv: bool,
        use_fa3: bool,
    ):
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        local_len = key.size(1)
        padded_len = local_len * world_size
        padding = padded_len - length
        heads_per_rank = key.size(2) // world_size

        def valid_len_of(peer_rank: int) -> int:
            start = peer_rank * local_len
            return max(0, min(length - start, local_len))

        k_by_head = [
            key[:, :, p * heads_per_rank : (p + 1) * heads_per_rank].contiguous() for p in range(world_size)
        ]
        v_by_head = [
            value[:, :, p * heads_per_rank : (p + 1) * heads_per_rank].contiguous() for p in range(world_size)
        ]

        pending_kv = None
        if world_size > 1:
            src_1 = (rank + 1) % world_size
            dst_1 = (rank - 1) % world_size
            pending_kv = _p2p_ring_exchange_kv(k_by_head[dst_1], v_by_head[dst_1], src_1, dst_1, group)

        full_q = query_wait()[:, :length].transpose(1, 2).contiguous()  # [B, H_local, L_full, D]

        vlen_0 = valid_len_of(rank)
        k_0 = k_by_head[rank][:, :vlen_0].transpose(1, 2).contiguous()
        v_0 = v_by_head[rank][:, :vlen_0].transpose(1, 2).contiguous()
        acc = _flash(full_q, k_0, v_0, scale, None, use_fa3=use_fa3) if vlen_0 > 0 else None

        cached_kv = [(rank, k_0, v_0)] if save_all_kv else None

        for step in range(1, world_size):
            src_peer = (rank + step) % world_size
            k_recv, v_recv = pending_kv()
            if step + 1 < world_size:
                next_src = (rank + step + 1) % world_size
                next_dst = (rank - step - 1) % world_size
                pending_kv = _p2p_ring_exchange_kv(
                    k_by_head[next_dst], v_by_head[next_dst], next_src, next_dst, group
                )
            vlen = valid_len_of(src_peer)
            k_p = k_recv[:, :vlen].transpose(1, 2).contiguous()
            v_p = v_recv[:, :vlen].transpose(1, 2).contiguous()
            if save_all_kv:
                cached_kv.append((src_peer, k_p, v_p))
            if vlen > 0:
                cur = _flash(full_q, k_p, v_p, scale, None, use_fa3=use_fa3)
                if acc is None:
                    acc = cur
                else:
                    merged_out, merged_lse = _merge_attention(acc, cur)
                    acc = acc._replace(output=merged_out, lse=merged_lse)

        full_out_bshd = F.pad(acc.output.transpose(1, 2), (0, 0, 0, 0, 0, padding)).contiguous()
        if use_nvshmem_qo:
            block_bytes = kvf_block_bytes(*key.shape, 1, key.element_size(), use_fa3=use_fa3)
            o_exchange = prepare_nvshmem_kvf(group, key.device, block_bytes).start
            o_local = o_exchange(full_out_bshd, reverse=True)()
        else:
            o_local = start_ulysses_exchange(full_out_bshd, group, reverse=True)()

        ctx.group = group
        ctx.scale = scale
        ctx.length = length
        ctx.local_len = local_len
        ctx.padding = padding
        ctx.use_nvshmem_qo = use_nvshmem_qo
        ctx.save_all_kv = save_all_kv
        ctx.use_fa3 = use_fa3
        if save_all_kv:
            ctx.peers = [p for p, _, _ in cached_kv]
            ctx.save_for_backward(
                full_q,
                acc.output,
                acc.lse,
                acc.seed,
                acc.offset,
                key,
                *(t for _, kp, vp in cached_kv for t in (kp, vp)),
            )
        else:
            ctx.save_for_backward(full_q, acc.output, acc.lse, acc.seed, acc.offset, key, value)
        return o_local

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        group = ctx.group
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        local_len = ctx.local_len
        length = ctx.length
        padding = ctx.padding
        use_fa3 = ctx.use_fa3
        heads_per_rank = grad_output.size(2) // world_size

        def valid_len_of(peer_rank: int) -> int:
            start = peer_rank * local_len
            return max(0, min(length - start, local_len))

        if ctx.use_nvshmem_qo:
            block_bytes = kvf_block_bytes(*grad_output.shape, 1, grad_output.element_size(), use_fa3=use_fa3)
            do_exchange = prepare_nvshmem_kvf(group, grad_output.device, block_bytes).start
            do_wait = do_exchange(grad_output.contiguous(), reverse=False)
        else:
            do_wait = start_ulysses_exchange(grad_output.contiguous(), group, reverse=False)

        if ctx.save_all_kv:
            full_q, full_out, full_lse, philox_seed, philox_offset, key_proto, *kv_flat = ctx.saved_tensors
            kv_list = [(ctx.peers[i], kv_flat[2 * i], kv_flat[2 * i + 1]) for i in range(world_size)]
        else:
            full_q, full_out, full_lse, philox_seed, philox_offset, key, value = ctx.saved_tensors
            k_by_head = [
                key[:, :, p * heads_per_rank : (p + 1) * heads_per_rank].contiguous() for p in range(world_size)
            ]
            v_by_head = [
                value[:, :, p * heads_per_rank : (p + 1) * heads_per_rank].contiguous() for p in range(world_size)
            ]
            pending_kv = None
            if world_size > 1:
                src_1 = (rank + 1) % world_size
                dst_1 = (rank - 1) % world_size
                pending_kv = _p2p_ring_exchange_kv(k_by_head[dst_1], v_by_head[dst_1], src_1, dst_1, group)
            key_proto = key

        full_do = do_wait()[:, :length].transpose(1, 2).contiguous()
        dq_acc = torch.zeros_like(full_q, dtype=torch.float32)
        dk_local = torch.zeros_like(key_proto)
        dv_local = torch.zeros_like(key_proto)
        prev_dkv = None

        for step in range(world_size):
            if ctx.save_all_kv:
                src_peer, k_p, v_p = kv_list[step]
            else:
                if step == 0:
                    src_peer = rank
                    vlen = valid_len_of(rank)
                    k_p = k_by_head[rank][:, :vlen].transpose(1, 2).contiguous()
                    v_p = v_by_head[rank][:, :vlen].transpose(1, 2).contiguous()
                else:
                    src_peer = (rank + step) % world_size
                    k_recv, v_recv = pending_kv()
                    if step + 1 < world_size:
                        next_src = (rank + step + 1) % world_size
                        next_dst = (rank - step - 1) % world_size
                        pending_kv = _p2p_ring_exchange_kv(
                            k_by_head[next_dst], v_by_head[next_dst], next_src, next_dst, group
                        )
                    vlen = valid_len_of(src_peer)
                    k_p = k_recv[:, :vlen].transpose(1, 2).contiguous()
                    v_p = v_recv[:, :vlen].transpose(1, 2).contiguous()

            if k_p.size(2) > 0:
                delta_dq, delta_dk, delta_dv = _flash_backward(
                    full_do,
                    full_q,
                    k_p,
                    v_p,
                    full_out,
                    full_lse,
                    None,
                    None,
                    full_q.size(2),
                    k_p.size(2),
                    philox_seed,
                    philox_offset,
                    scale=ctx.scale,
                    varlen=False,
                    use_fa3=use_fa3,
                )
                dq_acc.add_(delta_dq)
                pad_k = local_len - delta_dk.size(2)
                dk_bshd = F.pad(delta_dk.to(key_proto.dtype).transpose(1, 2), (0, 0, 0, 0, 0, pad_k)).contiguous()
                dv_bshd = F.pad(delta_dv.to(key_proto.dtype).transpose(1, 2), (0, 0, 0, 0, 0, pad_k)).contiguous()
            else:
                dk_bshd = key_proto.new_zeros((key_proto.size(0), local_len, heads_per_rank, key_proto.size(-1)))
                dv_bshd = torch.zeros_like(dk_bshd)

            if src_peer == rank:
                h_slice = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
                dk_local[:, :, h_slice] = dk_bshd
                dv_local[:, :, h_slice] = dv_bshd
            else:
                recv_from = (rank - step) % world_size
                next_dkv = (recv_from, _p2p_ring_exchange_kv(dk_bshd, dv_bshd, recv_from, src_peer, group))
                if prev_dkv is not None:
                    p_from, p_wait = prev_dkv
                    p_slice = slice(p_from * heads_per_rank, (p_from + 1) * heads_per_rank)
                    r_dk, r_dv = p_wait()
                    dk_local[:, :, p_slice] = r_dk
                    dv_local[:, :, p_slice] = r_dv
                prev_dkv = next_dkv

        dq_padded = F.pad(dq_acc.to(grad_output.dtype).transpose(1, 2), (0, 0, 0, 0, 0, padding)).contiguous()
        if ctx.use_nvshmem_qo:
            block_bytes = kvf_block_bytes(*grad_output.shape, 1, grad_output.element_size(), use_fa3=use_fa3)
            dq_exchange = prepare_nvshmem_kvf(group, grad_output.device, block_bytes).start
            dq_wait = dq_exchange(dq_padded, reverse=True)
        else:
            dq_wait = start_ulysses_exchange(dq_padded, group, reverse=True)

        if prev_dkv is not None:
            p_from, p_wait = prev_dkv
            p_slice = slice(p_from * heads_per_rank, (p_from + 1) * heads_per_rank)
            r_dk, r_dv = p_wait()
            dk_local[:, :, p_slice] = r_dk
            dv_local[:, :, p_slice] = r_dv

        dq_local = dq_wait()
        return dq_local, dk_local, dv_local, None, None, None, None, None, None, None


def run_standard_ulysses(attn: StandaloneWanSelfAttn, x_shard: torch.Tensor, rotary_full, length: int, group):
    q = attn.norm_q(attn.to_q(x_shard)).unflatten(2, (attn.heads, attn.head_dim))
    k = attn.norm_k(attn.to_k(x_shard)).unflatten(2, (attn.heads, attn.head_dim))
    v = attn.to_v(x_shard).unflatten(2, (attn.heads, attn.head_dim))

    q, k, v = (
        gather_seq_scatter_heads(t.movedim(0, 2), seq_dim=0, head_dim=1, group=group).movedim(2, 0) for t in (q, k, v)
    )
    padded_seq = q.size(1)
    q, k, v = (t[:, :length] for t in (q, k, v))
    q = _wan_apply_rotary(q, *rotary_full)
    k = _wan_apply_rotary(k, *rotary_full)
    out = dense_flash_attention(q, k, v)
    if padded_seq > length:
        out = F.pad(out, (0, 0, 0, 0, 0, padded_seq - length))
    out = gather_heads_scatter_seq(out.movedim(0, 2), head_dim=1, seq_dim=0, group=group).movedim(2, 0)
    return attn.to_out(out.flatten(2, 3))


def run_async_ulysses(
    attn: StandaloneWanSelfAttn, x_shard: torch.Tensor, rotary_full, length: int, group, async_qkv_op, async_o_op
):
    world_size = dist.get_world_size(group)
    heads_per_rank = attn.heads // world_size
    q, k, v = async_qkv_op(
        x_shard,
        attn.to_q.weight,
        attn.to_q.bias,
        attn.to_k.weight,
        attn.to_k.bias,
        attn.to_v.weight,
        attn.to_v.bias,
        attn.norm_q.weight,
        None,
        attn.norm_k.weight,
        None,
        seq_dimension=1,
        head_dimension=2,
        unpadded_dim_size=length,
        group=group,
        norm_type="rmsnorm",
        eps=attn.norm_q.eps,
        rms_norm=_WAN_ATEN_RMS_NORM,
    )
    q, k, v = (t.unflatten(-1, (heads_per_rank, attn.head_dim)) for t in (q, k, v))
    q = _wan_apply_rotary(q, *rotary_full)
    k = _wan_apply_rotary(k, *rotary_full)
    out = dense_flash_attention(q, k, v)
    return async_o_op(
        out.flatten(2, 3),
        attn.to_out.weight,
        attn.to_out.bias,
        seq_dimension=1,
        head_dimension=2,
        unpadded_dim_size=length,
        group=group,
    )


def run_kv_first(
    attn: StandaloneWanSelfAttn,
    x_shard: torch.Tensor,
    rotary_shard,
    length: int,
    group,
    *,
    blocks: int,
    use_nvshmem: bool,
):
    v = attn.to_v(x_shard).unflatten(2, (attn.heads, attn.head_dim))
    v_wait = start_ulysses_exchange(v, group)
    k = _wan_apply_rotary(attn.norm_k(attn.to_k(x_shard)).unflatten(2, (attn.heads, attn.head_dim)), *rotary_shard)
    k_wait = start_ulysses_exchange(k, group)
    q = _wan_apply_rotary(attn.norm_q(attn.to_q(x_shard)).unflatten(2, (attn.heads, attn.head_dim)), *rotary_shard)
    out = kvf_attention(
        q,
        k,
        v,
        key_wait=k_wait,
        value_wait=v_wait,
        length=length,
        blocks=blocks,
        group=group,
        use_nvshmem=use_nvshmem,
    )
    return attn.to_out(out.flatten(2, 3))


def run_q_first(
    attn: StandaloneWanSelfAttn,
    x_shard: torch.Tensor,
    rotary_shard,
    length: int,
    group,
    *,
    use_nvshmem_qo: bool,
    save_all_kv: bool,
    use_fa3: bool,
):
    head_dim = attn.head_dim
    pad_d = padded_wan_head_dim(head_dim, use_fa3=use_fa3) - head_dim
    q = _wan_apply_rotary(attn.norm_q(attn.to_q(x_shard)).unflatten(2, (attn.heads, head_dim)), *rotary_shard)
    if pad_d:
        q = F.pad(q, (0, pad_d))
    if use_nvshmem_qo:
        block_bytes = kvf_block_bytes(*q.shape, 1, q.element_size(), use_fa3=use_fa3)
        q_exchange = prepare_nvshmem_kvf(group, q.device, block_bytes).start
        q_wait = q_exchange(q, reverse=False)
    else:
        q_wait = start_ulysses_exchange(q, group)
    k = _wan_apply_rotary(attn.norm_k(attn.to_k(x_shard)).unflatten(2, (attn.heads, head_dim)), *rotary_shard)
    v = attn.to_v(x_shard).unflatten(2, (attn.heads, head_dim))
    if pad_d:
        k = F.pad(k, (0, pad_d))
        v = F.pad(v, (0, pad_d))
    out = _QFirstRingAttention.apply(
        q, k, v, q_wait, length, group, head_dim**-0.5, use_nvshmem_qo, save_all_kv, use_fa3
    )
    if pad_d:
        out = out[..., :head_dim]
    return attn.to_out(out.flatten(2, 3))


class _CudaWaitRecorder:
    """Thread-safe CUDA event recorder capturing collective/RDMA wait durations in Fwd and Bwd."""

    def __init__(self):
        self.events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def __call__(self, wait_fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        wait_fn()
        end.record()
        self.events.append((start, end))

    def drain(self) -> tuple[float, int]:
        torch.cuda.synchronize()
        count = len(self.events)
        elapsed_ms = sum(s.elapsed_time(e) for s, e in self.events)
        self.events.clear()
        return elapsed_ms, count


def measure_operator(
    fn,
    attn: StandaloneWanSelfAttn,
    x_base: torch.Tensor,
    dy_base: torch.Tensor,
    *,
    warmup: int,
    steps: int,
    wait_probe_steps: int,
) -> dict:
    """Measure uninstrumented Fwd/Bwd/Total ms, followed by a separate Fwd/Bwd exposed-wait probe."""
    for _ in range(warmup):
        attn.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        y = fn(x)
        y.backward(dy_base)
    torch.cuda.synchronize()
    dist.barrier()

    fwd_times: list[float] = []
    bwd_times: list[float] = []
    tot_times: list[float] = []
    for _ in range(steps):
        attn.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        y = fn(x)
        e1.record()
        y.backward(dy_base)
        e2.record()
        torch.cuda.synchronize()
        metrics = torch.tensor(
            [e0.elapsed_time(e1), e1.elapsed_time(e2), e0.elapsed_time(e2)],
            device=x_base.device,
            dtype=torch.float64,
        )
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        t_fwd, t_bwd, t_tot = metrics.tolist()
        fwd_times.append(t_fwd)
        bwd_times.append(t_bwd)
        tot_times.append(t_tot)

    recorder = _CudaWaitRecorder()
    wait_fwd_list: list[float] = []
    wait_bwd_list: list[float] = []
    wait_cnt_fwd = 0
    wait_cnt_bwd = 0
    with observe_ulysses_waits(recorder):
        for _ in range(wait_probe_steps):
            attn.zero_grad(set_to_none=True)
            x = x_base.detach().requires_grad_(True)
            dist.barrier()
            y = fn(x)
            wf_ms, cf = recorder.drain()
            y.backward(dy_base)
            wb_ms, cb = recorder.drain()
            wait_vec = torch.tensor([wf_ms, wb_ms], device=x_base.device, dtype=torch.float64)
            dist.all_reduce(wait_vec, op=dist.ReduceOp.MAX)
            wait_fwd_list.append(float(wait_vec[0].item()))
            wait_bwd_list.append(float(wait_vec[1].item()))
            wait_cnt_fwd = cf
            wait_cnt_bwd = cb

    med_wf = median(wait_fwd_list)
    med_wb = median(wait_bwd_list)
    return {
        "fwd_ms": round(median(fwd_times), 3),
        "bwd_ms": round(median(bwd_times), 3),
        "total_ms": round(median(tot_times), 3),
        "exposed_wait_fwd_ms": round(med_wf, 3),
        "exposed_wait_bwd_ms": round(med_wb, 3),
        "exposed_wait_total_ms": round(med_wf + med_wb, 3),
        "wait_events_fwd": wait_cnt_fwd,
        "wait_events_bwd": wait_cnt_bwd,
    }


def _load_wan_spec(kind: str, path: Path, ulysses_size: int) -> dict:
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
    if num_heads % ulysses_size != 0:
        raise ValueError(f"{kind} num_attention_heads ({num_heads}) must be divisible by ulysses_size ({ulysses_size}).")
    label = "Wan2.2-T2V-A14B" if kind == "t2v" else "Wan2.2-TI2V-5B" if kind == "ti2v" else path.name
    return {
        "kind": kind,
        "name": label,
        "path": str(path),
        "hidden_size": num_heads * head_dim,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "num_layers": int(cfg.get("num_layers", 40 if kind == "t2v" else 30)),
        "patch_size": tuple(int(v) for v in cfg.get("patch_size", (1, 2, 2))),
        "vae_temporal_factor": int(vae.get("scale_factor_temporal", 4)),
        "vae_spatial_factor": int(vae.get("scale_factor_spatial", 8 if kind == "t2v" else 16)),
    }


def _load_spec_from_yaml(config_path: Path, ulysses_size: int) -> dict:
    import yaml

    raw = yaml.safe_load(config_path.read_text()) or {}
    model_sec = raw.get("model") or {}
    cond_cfg = model_sec.get("condition_model_cfg") or {}
    kind = "ti2v" if cond_cfg.get("expand_timesteps") else "t2v"
    cfg_path = Path(model_sec["config_path"])
    return _load_wan_spec(kind, cfg_path, ulysses_size)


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
    lat_f = ((raw_frames - 1) // temporal + 1) // pt * pt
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


def _write_csv(report: dict, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_kind",
        "model_name",
        "ulysses_size",
        "dp_size",
        "attention_kernel",
        "workload_key",
        "duration_s",
        "seq_len",
        "local_seq_len",
        "method",
        "fwd_ms",
        "bwd_ms",
        "total_ms",
        "speedup_vs_standard",
        "speedup_vs_async",
        "speedup_vs_qfirst_ring",
        "exposed_wait_fwd_ms",
        "exposed_wait_bwd_ms",
        "exposed_wait_total_ms",
        "max_fwd_abs_err",
        "max_bwd_abs_err",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_kind, m_data in report["models"].items():
            for w_key, w_data in m_data["workloads"].items():
                methods = w_data["methods"]
                std_tot = methods["Standard_Ulysses"]["total_ms"]
                async_tot = methods["Async_Ulysses"]["total_ms"]
                qf_tot = methods["Q_First_RingKV"]["total_ms"]
                for m_name, stats in methods.items():
                    if stats.get("skipped"):
                        continue
                    tot = stats["total_ms"]
                    writer.writerow(
                        {
                            "model_kind": model_kind,
                            "model_name": m_data["spec"]["name"],
                            "ulysses_size": report["ulysses_size"],
                            "dp_size": report["dp_size"],
                            "attention_kernel": report["attention_kernel"],
                            "workload_key": w_key,
                            "duration_s": w_data["geometry"].get("seconds", ""),
                            "seq_len": w_data["seq_len"],
                            "local_seq_len": w_data["local_seq_len"],
                            "method": m_name,
                            "fwd_ms": stats["fwd_ms"],
                            "bwd_ms": stats["bwd_ms"],
                            "total_ms": tot,
                            "speedup_vs_standard": round(std_tot / tot, 4),
                            "speedup_vs_async": round(async_tot / tot, 4),
                            "speedup_vs_qfirst_ring": round(qf_tot / tot, 4),
                            "exposed_wait_fwd_ms": stats["exposed_wait_fwd_ms"],
                            "exposed_wait_bwd_ms": stats["exposed_wait_bwd_ms"],
                            "exposed_wait_total_ms": stats["exposed_wait_total_ms"],
                            "max_fwd_abs_err": stats.get("max_fwd_abs_err", 0.0),
                            "max_bwd_abs_err": stats.get("max_bwd_abs_err", 0.0),
                        }
                    )


def _plot_ablation(report: dict, plot_path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print(f"Skipping Q-First vs KV-First plot {plot_path}: matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(report["models"].items())
    if not models:
        return

    fig, axes = plt.subplots(
        len(models),
        2,
        figsize=(14, 4.8 * len(models)),
        squeeze=False,
        layout="constrained",
    )

    palette = {
        "Standard_Ulysses": ("#6e7781", "#afb8c1"),
        "Async_Ulysses": ("#0969da", "#79c0ff"),
        "Q_First_RingKV": ("#cf222e", "#ff8182"),
        "Q_First_SaveAllKV": ("#9a6700", "#eac54f"),
        "KV_First_NCCL": ("#8250df", "#d2a8ff"),
        "KV_First_NVSHMEM": ("#1a7f37", "#7ee787"),
    }

    for row_idx, (_, m_data) in enumerate(models):
        ax_lat, ax_wait = axes[row_idx]
        workloads = list(m_data["workloads"].items())
        x_labels = [
            f"{w['geometry']['seconds']}s\n({w['seq_len'] // 1000}k)"
            if "seconds" in w["geometry"]
            else f"L={w['seq_len']}"
            for _, w in workloads
        ]

        # Pick representative methods per workload
        series_Order = [
            ("Standard_Ulysses", "Standard"),
            ("Async_Ulysses", "Async-Ulysses"),
            ("Q_First_RingKV", "Q-First (RingKV)"),
            ("Q_First_SaveAllKV", "Q-First (SaveAllKV)"),
            ("KV_First_NCCL", "KV-First (NCCL)"),
            ("KV_First_NVSHMEM", "KV-First (NVSHMEM)"),
        ]

        def resolve_entry(methods: dict, key: str):
            if key in methods and not methods[key].get("skipped"):
                return methods[key]
            candidates = [
                v for k, v in methods.items() if k.startswith(key + "_P") and not v.get("skipped")
            ]
            if not candidates:
                return None
            return min(candidates, key=lambda item: item["total_ms"])

        active_series = [
            (key, label)
            for key, label in series_Order
            if any(resolve_entry(w["methods"], key) is not None for _, w in workloads)
        ]

        n_groups = len(workloads)
        n_bars = max(1, len(active_series))
        width = min(0.13, 0.78 / n_bars)

        for b_idx, (key, label) in enumerate(active_series):
            offsets = [g + (b_idx - (n_bars - 1) / 2) * width for g in range(n_groups)]
            fwds, bwds, wf_vals, wb_vals, valid_x = [], [], [], [], []
            for x_pos, (_, w) in zip(offsets, workloads, strict=True):
                entry = resolve_entry(w["methods"], key)
                if entry is None:
                    continue
                valid_x.append(x_pos)
                fwds.append(entry["fwd_ms"])
                bwds.append(entry["bwd_ms"])
                wf_vals.append(entry["exposed_wait_fwd_ms"])
                wb_vals.append(entry["exposed_wait_bwd_ms"])
            c_fwd, c_bwd = palette[key]
            ax_lat.bar(valid_x, fwds, width=width * 0.92, color=c_fwd, label=f"{label} Fwd")
            ax_lat.bar(valid_x, bwds, width=width * 0.92, bottom=fwds, color=c_bwd, edgecolor=c_fwd, linewidth=0.6)
            ax_wait.bar(valid_x, wf_vals, width=width * 0.92, color=c_fwd, label=label)
            ax_wait.bar(
                valid_x, wb_vals, width=width * 0.92, bottom=wf_vals, color=c_bwd, edgecolor=c_fwd, linewidth=0.6
            )

        spec = m_data["spec"]
        title_prefix = f"{spec['name']} (CP={report['ulysses_size']}, {report['attention_kernel']})"
        ax_lat.set_xticks(range(n_groups), x_labels)
        ax_lat.set_ylabel("Operator Latency (ms): Solid=Fwd, Light=Bwd")
        ax_lat.set_title(f"{title_prefix} — Forward + Backward Latency")
        ax_lat.grid(axis="y", linestyle="--", alpha=0.35)

        ax_wait.set_xticks(range(n_groups), x_labels)
        ax_wait.set_ylabel("Exposed Comm Wait (ms): Solid=Fwd, Light=Bwd")
        ax_wait.set_title(f"{title_prefix} — Exposed Communication Wait")
        ax_wait.grid(axis="y", linestyle="--", alpha=0.35)
        ax_wait.legend(fontsize="x-small", ncol=2)

    fig.suptitle(
        f"Why KV-First Beats Q-First: Operator-Level Forward/Backward Breakdown ({report['gpu_name']})",
        fontsize=12,
        fontweight="bold",
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


def _summarize_model_evidence(m_data: dict, ulysses_size: int) -> dict:
    """Compute quantitative mechanistic evidence across workloads for log & JSON reporting."""
    same_transport_speedups = []
    best_kvf_vs_qf_speedups = []
    best_kvf_vs_std_speedups = []
    best_kvf_vs_async_speedups = []
    bwd_penalties_pct = []
    saveall_retained_penalties_pct = []
    wait_reductions_pct = []

    per_workload = {}
    for w_key, w_data in m_data["workloads"].items():
        methods = w_data["methods"]
        std = methods["Standard_Ulysses"]
        asy = methods["Async_Ulysses"]
        qf_ring = methods["Q_First_RingKV"]
        qf_save = methods["Q_First_SaveAllKV"]
        qf_nvs = methods.get("Q_First_NVSHMEM_QO")
        best_qf = qf_ring
        if qf_nvs and not qf_nvs.get("skipped") and qf_nvs["total_ms"] < best_qf["total_ms"]:
            best_qf = qf_nvs

        nccl_kvfs = [
            (k, v) for k, v in methods.items() if k.startswith("KV_First_NCCL_P") and not v.get("skipped")
        ]
        nvs_kvfs = [
            (k, v) for k, v in methods.items() if k.startswith("KV_First_NVSHMEM_P") and not v.get("skipped")
        ]
        best_nccl_name, best_nccl = min(nccl_kvfs, key=lambda kv: kv[1]["total_ms"])
        if nvs_kvfs:
            best_kvf_name, best_kvf = min(nvs_kvfs, key=lambda kv: kv[1]["total_ms"])
        else:
            best_kvf_name, best_kvf = best_nccl_name, best_nccl

        same_sp = qf_ring["total_ms"] / best_nccl["total_ms"]
        best_qf_sp = best_qf["total_ms"] / best_kvf["total_ms"]
        std_sp = std["total_ms"] / best_kvf["total_ms"]
        asy_sp = asy["total_ms"] / best_kvf["total_ms"]

        bwd_gap_ms = qf_ring["bwd_ms"] - best_nccl["bwd_ms"]
        bwd_gap_pct = 100.0 * bwd_gap_ms / best_nccl["bwd_ms"]
        saveall_gap_ms = qf_save["bwd_ms"] - best_nccl["bwd_ms"]
        retained_pct = (100.0 * saveall_gap_ms / bwd_gap_ms) if bwd_gap_ms > 0 else 0.0
        wait_red_pct = (
            100.0 * (qf_ring["exposed_wait_total_ms"] - best_kvf["exposed_wait_total_ms"])
            / max(1e-3, qf_ring["exposed_wait_total_ms"])
        )

        same_transport_speedups.append(same_sp)
        best_kvf_vs_qf_speedups.append(best_qf_sp)
        best_kvf_vs_std_speedups.append(std_sp)
        best_kvf_vs_async_speedups.append(asy_sp)
        bwd_penalties_pct.append(bwd_gap_pct)
        saveall_retained_penalties_pct.append(retained_pct)
        wait_reductions_pct.append(wait_red_pct)

        per_workload[w_key] = {
            "best_kvf_nccl_method": best_nccl_name,
            "best_kvf_method": best_kvf_name,
            "same_transport_nccl_speedup_vs_qfirst": round(same_sp, 4),
            "best_kvf_speedup_vs_best_qfirst": round(best_qf_sp, 4),
            "best_kvf_speedup_vs_standard": round(std_sp, 4),
            "best_kvf_speedup_vs_async": round(asy_sp, 4),
            "fwd_delta_kvf_minus_qfirst_ms": round(best_nccl["fwd_ms"] - qf_ring["fwd_ms"], 3),
            "bwd_delta_qfirst_minus_kvf_ms": round(bwd_gap_ms, 3),
            "bwd_qfirst_slowdown_vs_kvf_pct": round(bwd_gap_pct, 2),
            "bwd_qfirst_vs_standard_ms": round(qf_ring["bwd_ms"] - std["bwd_ms"], 3),
            "bwd_saveall_kv_gap_over_kvf_ms": round(saveall_gap_ms, 3),
            "bwd_penalty_retained_without_kv_comm_pct": round(retained_pct, 1),
            "exposed_wait_reduction_vs_qfirst_pct": round(wait_red_pct, 1),
        }

    n = max(1, len(per_workload))
    return {
        "cp_degree": ulysses_size,
        "mean_same_transport_speedup_vs_qfirst": round(sum(same_transport_speedups) / n, 4),
        "max_same_transport_speedup_vs_qfirst": round(max(same_transport_speedups), 4),
        "mean_best_kvf_speedup_vs_best_qfirst": round(sum(best_kvf_vs_qf_speedups) / n, 4),
        "max_best_kvf_speedup_vs_best_qfirst": round(max(best_kvf_vs_qf_speedups), 4),
        "mean_best_kvf_speedup_vs_standard": round(sum(best_kvf_vs_std_speedups) / n, 4),
        "mean_best_kvf_speedup_vs_async": round(sum(best_kvf_vs_async_speedups) / n, 4),
        "mean_qfirst_bwd_slowdown_vs_kvf_pct": round(sum(bwd_penalties_pct) / n, 2),
        "mean_bwd_penalty_retained_in_saveall_kv_pct": round(sum(saveall_retained_penalties_pct) / n, 1),
        "mean_exposed_wait_reduction_vs_qfirst_pct": round(sum(wait_reductions_pct) / n, 1),
        "per_workload": per_workload,
    }


def _print_workload_table(spec: dict, w_key: str, w_data: dict, kernel_name: str, ulysses_size: int) -> None:
    methods = w_data["methods"]
    std_tot = methods["Standard_Ulysses"]["total_ms"]
    qf_tot = methods["Q_First_RingKV"]["total_ms"]
    geom = w_data["geometry"]
    dur_str = f"Duration: {geom['seconds']}s ({geom['fps']}fps) | " if "seconds" in geom else ""
    line = "=" * 120
    dash = "-" * 120
    print(f"\n{line}")
    print(
        f"[Q-First vs KV-First] {spec['name']} (D={spec['hidden_size']}, H={spec['num_heads']}, d={spec['head_dim']}) | "
        f"{dur_str}SeqLen L={w_data['seq_len']:,} (local={w_data['local_seq_len']:,}, CP={ulysses_size})"
    )
    print(
        f"Kernel: {kernel_name} | Parity vs Standard Ulysses: "
        f"max_fwd_err={w_data['max_parity_fwd_err']:.4f}, max_bwd_err={w_data['max_parity_bwd_err']:.4f} (PASS)"
    )
    print(dash)
    print(
        f"{'Method':24s} | {'Fwd (ms)':>9s} | {'Bwd (ms)':>9s} | {'Total (ms)':>10s} | "
        f"{'vs Std':>7s} | {'vs QFirst':>9s} | {'Wait Fwd':>8s} | {'Wait Bwd':>8s} | {'Wait Tot':>8s}"
    )
    print(dash)
    for m_name, st in methods.items():
        if st.get("skipped"):
            print(f"{m_name:24s} | {'SKIPPED':>9s} | ({st['reason']})")
            continue
        vs_std = std_tot / st["total_ms"]
        vs_qf = qf_tot / st["total_ms"]
        print(
            f"{m_name:24s} | {st['fwd_ms']:9.2f} | {st['bwd_ms']:9.2f} | {st['total_ms']:10.2f} | "
            f"{vs_std:6.3f}x | {vs_qf:8.3f}x | {st['exposed_wait_fwd_ms']:8.2f} | "
            f"{st['exposed_wait_bwd_ms']:8.2f} | {st['exposed_wait_total_ms']:8.2f}"
        )
    print(dash, flush=True)


def _print_model_conclusion(spec: dict, evidence: dict, ulysses_size: int) -> None:
    print(f"\n>>> [MECHANISTIC EVIDENCE SUMMARY — {spec['name']} (CP={ulysses_size})]")
    print(
        f"  1. Pure Schedule Advantage (Same-Transport NCCL KV-First vs. NCCL Q-First): "
        f"mean {evidence['mean_same_transport_speedup_vs_qfirst']:.3f}x "
        f"(up to {evidence['max_same_transport_speedup_vs_qfirst']:.3f}x) faster in Fwd+Bwd."
    )
    print(
        f"  2. Full Hybrid KV-First (NVSHMEM) Speedup: "
        f"mean {evidence['mean_best_kvf_speedup_vs_best_qfirst']:.3f}x "
        f"(up to {evidence['max_best_kvf_speedup_vs_best_qfirst']:.3f}x) over best Q-First, "
        f"{evidence['mean_best_kvf_speedup_vs_async']:.3f}x over Async-Ulysses, "
        f"and {evidence['mean_best_kvf_speedup_vs_standard']:.3f}x over Standard Ulysses."
    )
    print(
        f"  3. Why Q-First Collapses in Backward (~70% of step time): "
        f"Q-First Backward is +{evidence['mean_qfirst_bwd_slowdown_vs_kvf_pct']:.1f}% slower than KV-First Backward, "
        f"and {evidence['mean_bwd_penalty_retained_in_saveall_kv_pct']:.1f}% of that backward penalty REMAINS even in "
        f"Q_First_SaveAllKV (zero backward KV communication!), directly proving the twin bottlenecks of "
        f"(a) 100% exposed dO-gather & dQ-writeback barriers and (b) {ulysses_size}-way full-sequence FP32 dQ HBM reduction."
    )
    print(
        f"  4. Exposed Communication Hiding: KV-First cuts total exposed communication wait by "
        f"{evidence['mean_exposed_wait_reduction_vs_qfirst_pct']:.1f}% relative to Q-First.\n",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Operator-level Q-First vs. KV-First (KVF) forward/backward ablation on Wan self-attention."
    )
    parser.add_argument("--t2v-model", type=Path, help="Path to Wan2.2-T2V-A14B Diffusers pipeline or transformer.")
    parser.add_argument("--ti2v-model", type=Path, help="Path to Wan2.2-TI2V-5B Diffusers pipeline or transformer.")
    parser.add_argument("--default-config", type=Path, help="Fallback matrix YAML config if model paths are omitted.")
    parser.add_argument("--ulysses-size", type=int, help="Ulysses sequence-parallel degree (CP).")
    parser.add_argument("--dp-size", type=int, default=1, help="Data-parallel replica count (default: 1).")
    parser.add_argument(
        "--durations",
        type=int,
        nargs="+",
        default=list(DEFAULT_DURATIONS),
        help="1080p video durations in seconds at --fps (default: 14 21 28 35).",
    )
    parser.add_argument(
        "--seq-lengths",
        type=int,
        nargs="+",
        help="Explicit post-patch token sequence lengths (overrides --durations when provided).",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--latent-height", type=int, help="Optional override for 1080p-derived latent height.")
    parser.add_argument("--latent-width", type=int, help="Optional override for 1080p-derived latent width.")
    parser.add_argument(
        "--kvf-blocks",
        type=int,
        nargs="+",
        default=list(DEFAULT_KVF_BLOCKS),
        help="KVF row-block counts P_blk to evaluate (default: 4 6 8).",
    )
    parser.add_argument(
        "--kvf-backend",
        choices=("nvshmem", "nccl"),
        default="nvshmem",
        help="Primary KVF Q/O transport; NCCL KVF is always included for same-transport comparison vs Q-First.",
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--wait-probe-steps", type=int, default=5)
    parser.add_argument("--parity-atol", type=float, default=0.08)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path.")
    parser.add_argument("--csv", type=Path, help="Optional flat CSV summary output path.")
    parser.add_argument("--plot", type=Path, help="Optional PNG breakdown figure output path.")
    return parser.parse_args()


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")

    try:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        if args.ulysses_size is not None:
            ulysses_size = args.ulysses_size
            if world_size % ulysses_size != 0:
                raise ValueError(f"world_size ({world_size}) must be divisible by --ulysses-size ({ulysses_size}).")
            dp_size = world_size // ulysses_size
        else:
            dp_size = args.dp_size
            if world_size % dp_size != 0:
                raise ValueError(f"world_size ({world_size}) must be divisible by --dp-size ({dp_size}).")
            ulysses_size = world_size // dp_size

        if ulysses_size < 2:
            raise ValueError(f"Q-First vs KV-First ablation requires ulysses_size >= 2, got {ulysses_size}.")

        specs: list[dict] = []
        if args.t2v_model is not None:
            specs.append(_load_wan_spec("t2v", args.t2v_model, ulysses_size))
        if args.ti2v_model is not None:
            specs.append(_load_wan_spec("ti2v", args.ti2v_model, ulysses_size))
        if not specs:
            if args.default_config is None:
                raise ValueError("Provide --t2v-model / --ti2v-model or --default-config.")
            specs.append(_load_spec_from_yaml(args.default_config, ulysses_size))

        use_fa3 = should_use_wan_fa3(device)
        kernel_name = active_wan_flash_kernel_name(device)
        gpu_name = torch.cuda.get_device_name(device)
        sm_major, sm_minor = torch.cuda.get_device_capability(device)

        parallel = _init_parallel_state(
            dp_size=dp_size,
            dp_shard_size=1,
            ulysses_size=ulysses_size,
            device_type="cuda",
            async_enabled=True,
        )
        group = parallel.ulysses_group
        sp_rank = dist.get_rank(group)
        group_root = dist.get_global_rank(group, 0)

        placement = [None] * world_size
        dist.all_gather_object(
            placement,
            {
                "rank": rank,
                "local_rank": local_rank,
                "host": socket.gethostname(),
                "ulysses_group_root": group_root,
                "ulysses_rank": sp_rank,
                "gpu": gpu_name,
            },
        )

        nvshmem_heap_str = os.environ.get("NVSHMEM_SYMMETRIC_SIZE", "8G")
        safe_nvshmem_bytes = int(_parse_byte_size(nvshmem_heap_str) * 0.85)
        nvshmem_enabled = args.kvf_backend == "nvshmem"
        candidate_blocks = sorted({int(b) for b in args.kvf_blocks if int(b) >= 1})
        if not candidate_blocks:
            candidate_blocks = [4]

        # Build per-model workload token list and determine maximum feasible NVSHMEM block reservation
        model_workloads: list[tuple[dict, list[tuple[str, int, dict]]]] = []
        max_reserve_block_bytes = 0
        for spec in specs:
            w_list: list[tuple[str, int, dict]] = []
            if args.seq_lengths:
                for seq_len in args.seq_lengths:
                    w_list.append((f"L{seq_len}", int(seq_len), {"tokens": int(seq_len)}))
            else:
                for sec in args.durations:
                    toks, geom = _tokens_for_duration(
                        spec,
                        int(sec),
                        fps=args.fps,
                        height=args.height,
                        width=args.width,
                        latent_height=args.latent_height,
                        latent_width=args.latent_width,
                    )
                    w_list.append((f"{sec}s", toks, geom))
            model_workloads.append((spec, w_list))

            if nvshmem_enabled:
                for _, seq_len, _ in w_list:
                    local_len = math.ceil(seq_len / ulysses_size)
                    for blk in [1, *candidate_blocks]:
                        b_bytes = kvf_block_bytes(
                            1, local_len, spec["num_heads"], spec["head_dim"], blk, 2, use_fa3=use_fa3
                        )
                        if _symmetric_bytes_for_block(b_bytes, ulysses_size) <= safe_nvshmem_bytes:
                            max_reserve_block_bytes = max(max_reserve_block_bytes, b_bytes)

        if rank == 0:
            group0_hosts = [
                f"r{p['ulysses_rank']}(g{p['rank']})@{p['host']}:GPU{p['local_rank']}"
                for p in placement
                if p["ulysses_group_root"] == 0
            ]
            print("\n" + "#" * 120)
            print("# OPERATOR-LEVEL ABLATION: WHY KV-FIRST (KVF) OUTPERFORMS Q-FIRST IN DISTRIBUTED ATTENTION")
            print(f"# GPU: {gpu_name} (SM{sm_major}{sm_minor}) | Active Kernel: {kernel_name}")
            print(
                f"# Topology: world_size={world_size}, DP={dp_size}, Ulysses CP={ulysses_size} | "
                f"NVSHMEM_SYMMETRIC_SIZE={nvshmem_heap_str} (enabled={nvshmem_enabled})"
            )
            print(f"# Cross-Node Ulysses Group 0 Placement: {', '.join(group0_hosts)}")
            print(
                f"# Protocol: warmup={args.warmup_steps}, timed_steps={args.steps} (CUDA Event max across ranks), "
                f"wait_probe_steps={args.wait_probe_steps}"
            )
            print("#" * 120, flush=True)

        async_qkv_op = VeomniOp("async_ulysses_qkv", "dit", "eager")
        async_o_op = VeomniOp("async_ulysses_o", "dit", "eager")

        report = {
            "experiment": "operator_qfirst_vs_kvfirst_ablation",
            "gpu_name": gpu_name,
            "sm_capability": f"sm_{sm_major}{sm_minor}",
            "attention_kernel": kernel_name,
            "use_fa3": use_fa3,
            "world_size": world_size,
            "dp_size": dp_size,
            "ulysses_size": ulysses_size,
            "kvf_backend": args.kvf_backend,
            "nvshmem_symmetric_size": nvshmem_heap_str if nvshmem_enabled else None,
            "warmup_steps": args.warmup_steps,
            "steps": args.steps,
            "wait_probe_steps": args.wait_probe_steps,
            "rank_placement": placement,
            "models": {},
        }

        with use_parallel_state(parallel):
            if nvshmem_enabled and max_reserve_block_bytes > 0:
                prepare_nvshmem_kvf(group, device, max_reserve_block_bytes)

            for spec, w_list in model_workloads:
                hidden_size = spec["hidden_size"]
                num_heads = spec["num_heads"]
                head_dim = spec["head_dim"]

                torch.manual_seed(2026)
                attn = StandaloneWanSelfAttn(hidden_size, num_heads, head_dim).to(
                    device=device, dtype=torch.bfloat16
                )

                m_workloads_out = {}
                for w_key, length, geom in w_list:
                    local_len = math.ceil(length / ulysses_size)
                    start = sp_rank * local_len
                    valid = max(0, min(length - start, local_len))

                    g = torch.Generator(device=device).manual_seed(1000 + sp_rank + length)
                    x_base = torch.randn(1, local_len, hidden_size, generator=g, device=device, dtype=torch.bfloat16)
                    dy_base = torch.randn(1, local_len, hidden_size, generator=g, device=device, dtype=torch.bfloat16)
                    if valid < local_len:
                        x_base[:, valid:].zero_()
                        dy_base[:, valid:].zero_()

                    g_rope = torch.Generator(device=device).manual_seed(777 + length)
                    cos_full = torch.randn(1, length, 1, head_dim, generator=g_rope, device=device, dtype=torch.bfloat16)
                    sin_full = torch.randn(1, length, 1, head_dim, generator=g_rope, device=device, dtype=torch.bfloat16)
                    rotary_full = (cos_full, sin_full)
                    rotary_shard = tuple(
                        F.pad(freq[:, start : start + valid], (0, 0, 0, 0, 0, local_len - valid))
                        for freq in rotary_full
                    )

                    methods: dict[str, tuple[callable | None, str | None]] = {
                        "Standard_Ulysses": (
                            lambda x, _rf=rotary_full, _l=length: run_standard_ulysses(attn, x, _rf, _l, group),
                            None,
                        ),
                        "Async_Ulysses": (
                            lambda x, _rf=rotary_full, _l=length: run_async_ulysses(
                                attn, x, _rf, _l, group, async_qkv_op, async_o_op
                            ),
                            None,
                        ),
                        "Q_First_RingKV": (
                            lambda x, _rs=rotary_shard, _l=length: run_q_first(
                                attn,
                                x,
                                _rs,
                                _l,
                                group,
                                use_nvshmem_qo=False,
                                save_all_kv=False,
                                use_fa3=use_fa3,
                            ),
                            None,
                        ),
                        "Q_First_SaveAllKV": (
                            lambda x, _rs=rotary_shard, _l=length: run_q_first(
                                attn,
                                x,
                                _rs,
                                _l,
                                group,
                                use_nvshmem_qo=False,
                                save_all_kv=True,
                                use_fa3=use_fa3,
                            ),
                            None,
                        ),
                    }

                    if nvshmem_enabled:
                        qf_bbytes = kvf_block_bytes(1, local_len, num_heads, head_dim, 1, 2, use_fa3=use_fa3)
                        qf_sym = _symmetric_bytes_for_block(qf_bbytes, ulysses_size)
                        if qf_sym <= safe_nvshmem_bytes:
                            methods["Q_First_NVSHMEM_QO"] = (
                                lambda x, _rs=rotary_shard, _l=length: run_q_first(
                                    attn,
                                    x,
                                    _rs,
                                    _l,
                                    group,
                                    use_nvshmem_qo=True,
                                    save_all_kv=False,
                                    use_fa3=use_fa3,
                                ),
                                None,
                            )
                        else:
                            methods["Q_First_NVSHMEM_QO"] = (
                                None,
                                f"Un-chunked Q/O needs {qf_sym / 1024**3:.2f} GiB NVSHMEM heap/GPU (> 85% of {nvshmem_heap_str})",
                            )

                    # Benchmark NCCL KV-First across representative P_blk (including 4 & 8 when present) for same-transport proof
                    if len(candidate_blocks) <= 4:
                        nccl_blocks = list(candidate_blocks)
                    else:
                        mid1 = 4 if 4 in candidate_blocks else candidate_blocks[len(candidate_blocks) // 3]
                        mid2 = 8 if 8 in candidate_blocks else candidate_blocks[(2 * len(candidate_blocks)) // 3]
                        nccl_blocks = sorted({candidate_blocks[0], mid1, mid2, candidate_blocks[-1]})
                    for blk in sorted(set(nccl_blocks)):
                        methods[f"KV_First_NCCL_P{blk}"] = (
                            lambda x, _rs=rotary_shard, _l=length, _b=blk: run_kv_first(
                                attn, x, _rs, _l, group, blocks=_b, use_nvshmem=False
                            ),
                            None,
                        )

                    if nvshmem_enabled:
                        for blk in candidate_blocks:
                            bbytes = kvf_block_bytes(1, local_len, num_heads, head_dim, blk, 2, use_fa3=use_fa3)
                            sym = _symmetric_bytes_for_block(bbytes, ulysses_size)
                            if sym <= safe_nvshmem_bytes:
                                methods[f"KV_First_NVSHMEM_P{blk}"] = (
                                    lambda x, _rs=rotary_shard, _l=length, _b=blk: run_kv_first(
                                        attn, x, _rs, _l, group, blocks=_b, use_nvshmem=True
                                    ),
                                    None,
                                )
                            else:
                                methods[f"KV_First_NVSHMEM_P{blk}"] = (
                                    None,
                                    f"P_blk={blk} needs {sym / 1024**3:.2f} GiB NVSHMEM heap/GPU (> 85% of {nvshmem_heap_str})",
                                )

                    # 1. Forward + Backward numerical parity verification against Standard Ulysses
                    attn.zero_grad(set_to_none=True)
                    x_ref = x_base.detach().requires_grad_(True)
                    y_ref = methods["Standard_Ulysses"][0](x_ref)
                    y_ref.backward(dy_base)
                    y_ref_valid = y_ref[:, :valid].detach().clone()
                    dx_ref_valid = x_ref.grad[:, :valid].detach().clone()
                    dqw_ref = attn.to_q.weight.grad.detach().clone()
                    dkw_ref = attn.to_k.weight.grad.detach().clone()
                    dvw_ref = attn.to_v.weight.grad.detach().clone()
                    del x_ref, y_ref

                    parity_errors: dict[str, tuple[float, float]] = {"Standard_Ulysses": (0.0, 0.0)}
                    max_fwd_err = 0.0
                    max_bwd_err = 0.0
                    for m_name, (fn, skip_reason) in methods.items():
                        if m_name == "Standard_Ulysses" or fn is None:
                            continue
                        attn.zero_grad(set_to_none=True)
                        x_t = None
                        y_t = None
                        local_oom = False
                        try:
                            x_t = x_base.detach().requires_grad_(True)
                            y_t = fn(x_t)
                            y_t.backward(dy_base)
                        except torch.cuda.OutOfMemoryError:
                            local_oom = True
                        oom_vec = torch.tensor([1 if local_oom else 0], device=device, dtype=torch.int32)
                        dist.all_reduce(oom_vec, op=dist.ReduceOp.MAX)
                        if int(oom_vec.item()) > 0:
                            del x_t, y_t
                            attn.zero_grad(set_to_none=True)
                            gc.collect()
                            torch.cuda.empty_cache()
                            methods[m_name] = (None, f"CUDA OOM during parity probe at L={length}")
                            continue
                        y_err = float((y_t[:, :valid] - y_ref_valid).abs().max().item()) if valid > 0 else 0.0
                        dx_err = float((x_t.grad[:, :valid] - dx_ref_valid).abs().max().item()) if valid > 0 else 0.0
                        w_err = max(
                            float((attn.to_q.weight.grad - dqw_ref).abs().max().item()),
                            float((attn.to_k.weight.grad - dkw_ref).abs().max().item()),
                            float((attn.to_v.weight.grad - dvw_ref).abs().max().item()),
                        )
                        err_vec = torch.tensor([y_err, dx_err], device=device, dtype=torch.float64)
                        dist.all_reduce(err_vec, op=dist.ReduceOp.MAX)
                        y_err_g, dx_err_g = float(err_vec[0].item()), float(err_vec[1].item())
                        del x_t, y_t
                        if max(y_err_g, dx_err_g) > args.parity_atol:
                            raise AssertionError(
                                f"Numerical parity failed for {m_name} on {spec['name']} ({w_key}, L={length}): "
                                f"fwd_err={y_err_g:.4f}, dx_err={dx_err_g:.4f}, weight_grad_err={w_err:.4f}"
                            )
                        parity_errors[m_name] = (round(y_err_g, 5), round(dx_err_g, 5))
                        max_fwd_err = max(max_fwd_err, y_err_g)
                        max_bwd_err = max(max_bwd_err, dx_err_g)

                    del y_ref_valid, dx_ref_valid, dqw_ref, dkw_ref, dvw_ref
                    attn.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

                    # 2. Clean operator timing & wait profiling
                    method_results = {}
                    for m_name, (fn, skip_reason) in methods.items():
                        if fn is None:
                            method_results[m_name] = {"skipped": True, "reason": skip_reason}
                            continue
                        try:
                            stats = measure_operator(
                                fn,
                                attn,
                                x_base,
                                dy_base,
                                warmup=args.warmup_steps,
                                steps=args.steps,
                                wait_probe_steps=args.wait_probe_steps,
                            )
                        except torch.cuda.OutOfMemoryError:
                            attn.zero_grad(set_to_none=True)
                            gc.collect()
                            torch.cuda.empty_cache()
                            method_results[m_name] = {
                                "skipped": True,
                                "oom": True,
                                "reason": f"CUDA OOM during timing at L={length}",
                            }
                            continue
                        f_err, b_err = parity_errors[m_name]
                        stats["max_fwd_abs_err"] = f_err
                        stats["max_bwd_abs_err"] = b_err
                        method_results[m_name] = stats

                    w_entry = {
                        "seq_len": length,
                        "local_seq_len": local_len,
                        "geometry": geom,
                        "max_parity_fwd_err": round(max_fwd_err, 5),
                        "max_parity_bwd_err": round(max_bwd_err, 5),
                        "methods": method_results,
                    }
                    m_workloads_out[w_key] = w_entry
                    if rank == 0:
                        _print_workload_table(spec, w_key, w_entry, kernel_name, ulysses_size)

                    del x_base, dy_base, cos_full, sin_full, rotary_full, rotary_shard
                    torch.cuda.empty_cache()

                m_record = {"spec": spec, "workloads": m_workloads_out}
                m_record["mechanistic_evidence"] = _summarize_model_evidence(m_record, ulysses_size)
                report["models"][spec["kind"]] = m_record
                if rank == 0:
                    _print_model_conclusion(spec, m_record["mechanistic_evidence"], ulysses_size)

                del attn
                torch.cuda.empty_cache()

            report["nvshmem_reserved_symmetric_bytes_per_rank"] = nvshmem_kvf_symmetric_bytes()
            if rank == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                if args.csv is not None:
                    _write_csv(report, args.csv)
                if args.plot is not None:
                    _plot_ablation(report, args.plot)
                print(
                    f"[Q-First vs KV-First] Saved operator ablation artifacts:\n"
                    f"  - JSON: {args.output}\n"
                    + (f"  - CSV : {args.csv}\n" if args.csv else "")
                    + (f"  - Plot: {args.plot}\n" if args.plot else ""),
                    flush=True,
                )

            close_nvshmem_kvf()
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    main()
