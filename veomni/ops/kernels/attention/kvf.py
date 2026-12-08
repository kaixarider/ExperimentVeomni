"""KV-first query/output pipelining for bidirectional Ulysses attention."""

from functools import lru_cache, partial
import importlib
import inspect
from itertools import accumulate
import os
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ....distributed.sequence_parallel.ulysses import start_ulysses_exchange
from ...platform import GpuKernelRequirement, NvidiaGpuPlatform
from ...registry import register_op
from .kvf_nvshmem import kvf_block_bytes, padded_wan_head_dim, prepare_nvshmem_kvf


def _bind_signature_runner(fn):
    sig = inspect.signature(fn)
    spec = []
    for param in sig.parameters.values():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        default = None if param.default is inspect.Parameter.empty else param.default
        spec.append((param.name, default, param.kind is inspect.Parameter.KEYWORD_ONLY))

    def call(overrides: dict):
        pos_args = []
        kw_args = {}
        for name, default, kw_only in spec:
            val = overrides[name] if name in overrides else default
            if kw_only:
                kw_args[name] = val
            else:
                pos_args.append(val)
        return fn(*pos_args, **kw_args)

    return call


@lru_cache(maxsize=1)
def _load_fa3_ops():
    """Locate FlashAttention-3 low-level forward/backward operators when installed."""
    candidates = ("flash_attn_interface", "hopper.flash_attn_interface")
    mod = None
    for module_name in candidates:
        try:
            mod = importlib.import_module(module_name)
            break
        except ImportError:
            continue
    if mod is None:
        try:
            from kernels import get_kernel

            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            mod = None
    if mod is None:
        return None
    fwd_fn = getattr(mod, "_flash_attn_forward", None)
    bwd_fn = getattr(mod, "_flash_attn_backward", None)
    if not (callable(fwd_fn) and callable(bwd_fn)):
        return None
    return _bind_signature_runner(fwd_fn), _bind_signature_runner(bwd_fn)


def should_use_wan_fa3(device: torch.device | int | str) -> bool:
    """Select FlashAttention-3 on Hopper (SM90+) and FlashAttention-2 on Ampere/Ada (SM80-89)."""
    mode = os.environ.get("VEOMNI_WAN_FLASH_BACKEND", "auto").strip().lower()
    if mode not in ("auto", "fa2", "fa3"):
        raise ValueError(
            f"Unsupported VEOMNI_WAN_FLASH_BACKEND={mode!r}; expected 'auto', 'fa3', or 'fa2'."
        )
    if mode == "fa2":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 9:
        if mode == "fa3":
            raise RuntimeError(
                f"VEOMNI_WAN_FLASH_BACKEND=fa3 requires an NVIDIA Hopper (SM90+) GPU, got SM{major}0."
            )
        return False
    if _load_fa3_ops() is None:
        raise RuntimeError(
            "Hopper GPU (SM90+) detected, but FlashAttention-3 (`flash_attn_interface`) is not installed. "
            "Install FlashAttention-3 on all nodes for H800/H100 runs, or set VEOMNI_WAN_FLASH_BACKEND=fa2."
        )
    return True


def active_wan_flash_kernel_name(device: torch.device | int | str | None = None) -> str:
    """Return the active FlashAttention kernel identifier on ``device``."""
    if not torch.cuda.is_available():
        return "unavailable"
    target = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    return "flash_attention_3" if should_use_wan_fa3(target) else "aten_flash_attention_2"


def _process_blocks(blocks, exchange, compute, reverse):
    """Prefetch the next input and drain the previous output across compute."""
    pending_input = exchange(blocks[0])
    pending_output = None
    outputs = []
    for index in range(len(blocks)):
        current = pending_input
        if index + 1 < len(blocks):
            pending_input = exchange(blocks[index + 1])
        result = compute(index, current)
        next_output = reverse(result)
        if pending_output is not None:
            outputs.append(pending_output())
        pending_output = next_output
    outputs.append(pending_output())
    return torch.cat(outputs, dim=1)


class _FlashResult(NamedTuple):
    """Attention output and the statistics needed by the fused backward."""

    output: torch.Tensor
    lse: torch.Tensor
    cu_q: torch.Tensor | None
    cu_k: torch.Tensor | None
    max_q: int
    max_k: int
    seed: torch.Tensor | None
    offset: torch.Tensor | None


class _KeyLayout(NamedTuple):
    cu: torch.Tensor
    longest: int
    indices: torch.Tensor


def _select_keys(key, value, lengths):
    """Compact valid prefixes once for all query blocks; keep dense collective shapes."""
    if lengths is None:
        return key, value, None
    batch, _, width, _ = key.shape
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device=key.device, dtype=torch.int32)
    total = sum(lengths)
    starts = torch.arange(batch, device=key.device) * width - cu[:-1]
    indices = torch.repeat_interleave(starts, cu.diff(), output_size=total) + torch.arange(total, device=key.device)
    key, value = (x.transpose(1, 2).flatten(0, 1).index_select(0, indices) for x in (key, value))
    return key, value, _KeyLayout(cu, max(lengths), indices)


def _flash(query, key, value, scale, layout, *, use_fa3=False):
    if use_fa3:
        fa3_fwd, _ = _load_fa3_ops()
        if layout is None:
            out, lse, *_ = fa3_fwd(
                {
                    "q": query.transpose(1, 2),
                    "k": key.transpose(1, 2),
                    "v": value.transpose(1, 2),
                    "cu_seqlens_q": None,
                    "cu_seqlens_k": None,
                    "max_seqlen_q": None,
                    "max_seqlen_k": None,
                    "softmax_scale": scale,
                    "causal": False,
                }
            )
            return _FlashResult(out.transpose(1, 2), lse, None, None, query.size(2), key.size(2), None, None)
        batch, heads, width, _ = query.shape
        cu_k, max_k, _ = layout
        cu_q = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * width
        out, lse, *_ = fa3_fwd(
            {
                "q": query.transpose(1, 2).flatten(0, 1),
                "k": key,
                "v": value,
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": width,
                "max_seqlen_k": max_k,
                "softmax_scale": scale,
                "causal": False,
            }
        )
        return _FlashResult(
            out.unflatten(0, (batch, width)).transpose(1, 2),
            lse.reshape(heads, batch, width).transpose(0, 1),
            cu_q,
            cu_k,
            width,
            max_k,
            None,
            None,
        )
    if layout is None:
        return _FlashResult(*torch.ops.aten._scaled_dot_product_flash_attention(query, key, value, scale=scale)[:-1])
    batch, heads, width, _ = query.shape
    cu_k, max_k, _ = layout
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * width
    out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
        query.transpose(1, 2).flatten(0, 1), key, value, cu_q, cu_k, width, max_k, 0.0, False, False, scale=scale
    )
    return _FlashResult(
        out.unflatten(0, (batch, width)).transpose(1, 2),
        lse.reshape(heads, batch, width).transpose(0, 1),
        cu_q,
        cu_k,
        width,
        max_k,
        seed,
        offset,
    )


def _flash_backward(
    grad,
    q,
    key,
    value,
    out,
    lse,
    cu_q,
    cu_k,
    max_q,
    max_k,
    seed,
    offset,
    *,
    scale,
    varlen: bool,
    use_fa3: bool,
):
    if use_fa3:
        _, fa3_bwd = _load_fa3_ops()
        if not varlen:
            q_bshd = q.transpose(1, 2)
            k_bshd = key.transpose(1, 2)
            v_bshd = value.transpose(1, 2)
            dq_bshd = torch.empty(q_bshd.shape, dtype=q.dtype, device=q.device)
            dk_bshd = torch.empty(k_bshd.shape, dtype=key.dtype, device=key.device)
            dv_bshd = torch.empty(v_bshd.shape, dtype=value.dtype, device=value.device)
            fa3_bwd(
                {
                    "dout": grad.transpose(1, 2),
                    "q": q_bshd,
                    "k": k_bshd,
                    "v": v_bshd,
                    "out": out.transpose(1, 2),
                    "softmax_lse": lse.contiguous(),
                    "cu_seqlens_q": None,
                    "cu_seqlens_k": None,
                    "max_seqlen_q": None,
                    "max_seqlen_k": None,
                    "dq": dq_bshd,
                    "dk": dk_bshd,
                    "dv": dv_bshd,
                    "softmax_scale": scale,
                    "causal": False,
                }
            )
            return dq_bshd.transpose(1, 2), dk_bshd.transpose(1, 2), dv_bshd.transpose(1, 2)
        batch, heads, width, _ = q.shape
        grad_flat, q_flat, out_flat = (x.transpose(1, 2).flatten(0, 1) for x in (grad, q, out))
        dq_flat = torch.empty_like(q_flat)
        delta_k = torch.empty_like(key)
        delta_v = torch.empty_like(value)
        fa3_bwd(
            {
                "dout": grad_flat,
                "q": q_flat,
                "k": key,
                "v": value,
                "out": out_flat,
                "softmax_lse": lse.transpose(0, 1).reshape(heads, -1).contiguous(),
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": max_q,
                "max_seqlen_k": max_k,
                "dq": dq_flat,
                "dk": delta_k,
                "dv": delta_v,
                "softmax_scale": scale,
                "causal": False,
            }
        )
        return dq_flat.unflatten(0, (batch, width)).transpose(1, 2), delta_k, delta_v

    if not varlen:
        return torch.ops.aten._scaled_dot_product_flash_attention_backward(
            grad, q, key, value, out, lse, cu_q, cu_k, max_q, max_k, 0.0, False, seed, offset, scale=scale
        )
    batch, heads, width, _ = q.shape
    grad_flat, q_flat, out_flat = (x.transpose(1, 2).flatten(0, 1) for x in (grad, q, out))
    dq_flat, delta_k, delta_v = torch.ops.aten._flash_attention_backward(
        grad_flat,
        q_flat,
        key,
        value,
        out_flat,
        lse.transpose(0, 1).reshape(heads, -1).contiguous(),
        cu_q,
        cu_k,
        max_q,
        max_k,
        0.0,
        False,
        seed,
        offset,
        scale=scale,
    )
    return dq_flat.unflatten(0, (batch, width)).transpose(1, 2), delta_k, delta_v


def _subtract_shard(tensor, start, end):
    return torch.cat((tensor[:, :, :start], tensor[:, :, end:]), dim=2)


def _flash_varlen_flat_fwd(q_flat, k_flat, v_flat, cu_q, cu_k, max_q, max_k, scale, *, use_fa3=False):
    if q_flat.size(0) == 0:
        empty_lse = q_flat.new_zeros((q_flat.size(1), 0), dtype=torch.float32)
        return q_flat.new_zeros(q_flat.shape), empty_lse, None, None
    if use_fa3:
        fa3_fwd, _ = _load_fa3_ops()
        out, lse, *_ = fa3_fwd(
            {
                "q": q_flat,
                "k": k_flat,
                "v": v_flat,
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": max_q,
                "max_seqlen_k": max_k,
                "softmax_scale": scale,
                "causal": False,
            }
        )
        return out, lse, None, None
    out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
        q_flat, k_flat, v_flat, cu_q, cu_k, max_q, max_k, 0.0, False, False, scale=scale
    )
    return out, lse, seed, offset


def _flash_varlen_flat_bwd(
    grad_flat, q_flat, k_flat, v_flat, out_flat, lse, cu_q, cu_k, max_q, max_k, seed, offset, *, scale, use_fa3=False
):
    if q_flat.size(0) == 0:
        return (
            grad_flat.new_zeros(q_flat.shape),
            k_flat.new_zeros(k_flat.shape),
            v_flat.new_zeros(v_flat.shape),
        )
    if use_fa3:
        _, fa3_bwd = _load_fa3_ops()
        dq_flat = torch.empty_like(q_flat)
        dk_flat = torch.empty_like(k_flat)
        dv_flat = torch.empty_like(v_flat)
        fa3_bwd(
            {
                "dout": grad_flat,
                "q": q_flat,
                "k": k_flat,
                "v": v_flat,
                "out": out_flat,
                "softmax_lse": lse.contiguous(),
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": max_q,
                "max_seqlen_k": max_k,
                "dq": dq_flat,
                "dk": dk_flat,
                "dv": dv_flat,
                "softmax_scale": scale,
                "causal": False,
            }
        )
        return dq_flat, dk_flat, dv_flat
    return torch.ops.aten._flash_attention_backward(
        grad_flat,
        q_flat,
        k_flat,
        v_flat,
        out_flat,
        lse.contiguous(),
        cu_q,
        cu_k,
        max_q,
        max_k,
        0.0,
        False,
        seed,
        offset,
        scale=scale,
    )


def _merge_attention(local, remote):
    lse = torch.logaddexp(local.lse, remote.lse)
    local_weight = (local.lse - lse).exp().unsqueeze(-1)
    remote_weight = (remote.lse - lse).exp().unsqueeze(-1)
    output = local.output.float() * local_weight + remote.output.float() * remote_weight
    return output.to(local.output.dtype), lse


class _KVF(torch.autograd.Function):
    """Run a row pipeline and save FlashAttention statistics for backward."""

    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        key_wait,
        value_wait,
        length,
        blocks,
        group,
        scale,
        rows,
        lengths,
        packed_lengths,
        use_fa3,
    ):
        """Exchange query blocks, run attention, and return sequence shards."""
        ctx.group = group
        ctx.rows = rows
        ctx.scale = scale
        ctx.use_fa3 = use_fa3
        ctx.local_length = query.size(1)
        ctx.blocks = min(blocks, ctx.local_length)
        world_size = dist.get_world_size(group)
        padded_length = ctx.local_length * world_size
        ctx.padding = padded_length - length
        ctx.packed_varlen = packed_lengths is not None and len(packed_lengths) > 1
        query_blocks = query.tensor_split(ctx.blocks, dim=1)

        if ctx.packed_varlen:
            block_sizes = [blk.size(1) for blk in query_blocks]
            block_starts = list(accumulate(block_sizes, initial=0))
            cu_k_i64 = torch.tensor(list(accumulate(packed_lengths, initial=0)), device=query.device, dtype=torch.int64)
            cu_k = cu_k_i64.to(torch.int32)
            max_k = max(packed_lengths)
            rank_offsets = torch.arange(world_size, device=query.device, dtype=torch.int64)[:, None] * ctx.local_length
            full_key = full_value = None
            states = []
            flash_sizes = []

            def compute_packed(index, wait):
                nonlocal full_key, full_value
                if index == 0:
                    full_key = key_wait()[0, :length].contiguous()
                    full_value = value_wait()[0, :length].contiguous()
                q_raw = wait()
                rows_i = block_sizes[index]
                offs = block_starts[index] + torch.arange(rows_i, device=q_raw.device, dtype=torch.int64)[None, :]
                global_idx = (rank_offsets + offs).reshape(-1)
                valid_pos = torch.nonzero(global_idx < length, as_tuple=False).squeeze(-1)
                g_valid = global_idx.index_select(0, valid_pos)
                order = torch.argsort(g_valid, stable=True)
                perm = valid_pos.index_select(0, order)
                g_sorted = g_valid.index_select(0, order)
                cu_q = torch.searchsorted(g_sorted, cu_k_i64).to(torch.int32)
                max_q = int(cu_q.diff().max().item()) if perm.numel() > 0 else 0
                q_valid = q_raw[0].index_select(0, perm).contiguous()
                out_valid, lse, seed, offset = _flash_varlen_flat_fwd(
                    q_valid, full_key, full_value, cu_q, cu_k, max_q, max_k, scale, use_fa3=use_fa3
                )
                out_raw = q_raw.new_zeros(q_raw.shape)
                if perm.numel() > 0:
                    out_raw[0].index_copy_(0, perm, out_valid)
                states.append((q_valid, out_valid, lse, cu_q, cu_k, perm, seed, offset))
                flash_sizes.append((max_q, max_k))
                return out_raw

            output = _process_blocks(
                query_blocks,
                rows,
                compute_packed,
                partial(rows, reverse=True),
            )
            ctx.flash_sizes = flash_sizes
            ctx.save_for_backward(
                full_key,
                full_value,
                *(tensor for state_tuple in states for tensor in state_tuple),
            )
            return output

        rank = dist.get_rank(group)
        heads_per_rank = query.size(2) // world_size
        heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
        kv_start = rank * ctx.local_length
        kv_end = min(kv_start + ctx.local_length, length)
        full_key = full_value = None
        states = []
        layout = None
        if lengths is not None:
            local_lengths = tuple(max(0, min(n, kv_end) - kv_start) for n in lengths)
            remote_lengths = tuple(n - local for n, local in zip(lengths, local_lengths, strict=True))
        else:
            local_lengths = remote_lengths = None
        # A partial softmax needs keys on both sides for each row.
        can_split = 0 < kv_end - kv_start < length and (
            lengths is None or (min(local_lengths) > 0 and min(remote_lengths) > 0)
        )

        def compute(index, wait):
            nonlocal full_key, full_value, layout
            partial = None
            if index == 0:
                # Start with the local query rows and local KV while the early
                # K/V exchange and the next query block are in flight.
                if can_split:
                    local_q = query_blocks[0][:, :, heads].transpose(1, 2)
                    local_k = key[:, : kv_end - kv_start, heads].transpose(1, 2)
                    local_v = value[:, : kv_end - kv_start, heads].transpose(1, 2)
                    local_k, local_v, local_layout = _select_keys(local_k, local_v, local_lengths)
                    partial = _flash(local_q, local_k, local_v, scale, local_layout, use_fa3=use_fa3)
                full_key = key_wait()[:, :length].transpose(1, 2)
                full_value = value_wait()[:, :length].transpose(1, 2)
                if partial is not None:
                    remote_k, remote_v, remote_layout = _select_keys(
                        _subtract_shard(full_key, kv_start, kv_end),
                        _subtract_shard(full_value, kv_start, kv_end),
                        remote_lengths,
                    )
                full_key, full_value, layout = _select_keys(full_key, full_value, lengths)

            q = wait().transpose(1, 2)
            if partial is None:
                state = _flash(q, full_key, full_value, scale, layout, use_fa3=use_fa3)
            else:
                rows = query_blocks[0].size(1)
                start, end = rank * rows, (rank + 1) * rows
                remote_q = _flash(_subtract_shard(q, start, end), full_key, full_value, scale, layout, use_fa3=use_fa3)
                remote_kv = _flash(q[:, :, start:end], remote_k, remote_v, scale, remote_layout, use_fa3=use_fa3)
                local_output, local_lse = _merge_attention(partial, remote_kv)
                out = torch.cat((remote_q.output[:, :, :start], local_output, remote_q.output[:, :, start:]), dim=2)
                lse = torch.cat((remote_q.lse[..., :start], local_lse, remote_q.lse[..., start:]), dim=-1)
                cu_q = remote_q.cu_q
                if layout is not None:
                    cu_q = torch.arange(q.size(0) + 1, device=q.device, dtype=torch.int32) * q.size(2)
                state = remote_q._replace(output=out, lse=lse, max_q=q.size(2), cu_q=cu_q)
            states.append((q, state))
            return state.output.transpose(1, 2)

        output = _process_blocks(
            query_blocks,
            rows,
            compute,
            partial(rows, reverse=True),
        )
        ctx.flash_sizes = [(state.max_q, state.max_k) for _, state in states]
        ctx.save_for_backward(
            full_key,
            full_value,
            layout.indices if layout is not None else None,
            *(
                tensor
                for q, state in states
                for tensor in (q, state.output, state.lse, state.cu_q, state.cu_k, state.seed, state.offset)
            ),
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Pipeline dO/dQ and reduce the K/V gradients across query blocks."""
        if ctx.packed_varlen:
            key, value, *states = ctx.saved_tensors
            dk = torch.zeros_like(key, dtype=torch.float32)
            dv = torch.zeros_like(value, dtype=torch.float32)
            group = ctx.group

            def compute_packed(index, wait):
                q_valid, out_valid, lse, cu_q, cu_k, perm, seed, offset = states[8 * index : 8 * (index + 1)]
                max_q, max_k = ctx.flash_sizes[index]
                grad_raw = wait()
                grad_valid = grad_raw[0].index_select(0, perm).contiguous()
                dq_valid, delta_k, delta_v = _flash_varlen_flat_bwd(
                    grad_valid,
                    q_valid,
                    key,
                    value,
                    out_valid,
                    lse,
                    cu_q,
                    cu_k,
                    max_q,
                    max_k,
                    seed,
                    offset,
                    scale=ctx.scale,
                    use_fa3=ctx.use_fa3,
                )
                dk.add_(delta_k)
                dv.add_(delta_v)
                dq_raw = grad_raw.new_zeros(grad_raw.shape)
                if perm.numel() > 0:
                    dq_raw[0].index_copy_(0, perm, dq_valid)
                return dq_raw

            dq = _process_blocks(
                grad_output.tensor_split(ctx.blocks, dim=1),
                ctx.rows,
                compute_packed,
                partial(ctx.rows, reverse=True),
            )
            dk_padded = F.pad(dk.to(key.dtype).unsqueeze(0), (0, 0, 0, 0, 0, ctx.padding))
            dv_padded = F.pad(dv.to(value.dtype).unsqueeze(0), (0, 0, 0, 0, 0, ctx.padding))
            dk_wait = start_ulysses_exchange(dk_padded, group, reverse=True)
            dv_wait = start_ulysses_exchange(dv_padded, group, reverse=True)
            return dq, dk_wait(), dv_wait(), None, None, None, None, None, None, None, None, None, None

        key, value, indices, *states = ctx.saved_tensors
        dk = torch.zeros_like(key, dtype=torch.float32)
        dv = torch.zeros_like(value, dtype=torch.float32)
        group = ctx.group

        def compute(index, wait):
            q, out, lse, cu_q, cu_k, seed, offset = states[7 * index : 7 * (index + 1)]
            max_q, max_k = ctx.flash_sizes[index]
            grad = wait().transpose(1, 2)
            dq, delta_k, delta_v = _flash_backward(
                grad,
                q,
                key,
                value,
                out,
                lse,
                cu_q,
                cu_k,
                max_q,
                max_k,
                seed,
                offset,
                scale=ctx.scale,
                varlen=indices is not None,
                use_fa3=ctx.use_fa3,
            )
            dk.add_(delta_k)
            dv.add_(delta_v)
            return dq.transpose(1, 2)

        dq = _process_blocks(
            grad_output.tensor_split(ctx.blocks, dim=1),
            ctx.rows,
            compute,
            partial(ctx.rows, reverse=True),
        )
        if indices is not None:
            padded = ctx.local_length * dist.get_world_size(group)
            # FlashAttention compacted valid prefixes before the SP alignment padding.
            padded_indices = indices + (indices // (padded - ctx.padding)) * ctx.padding

        def reverse_gradient(delta):
            if indices is None:
                dense = F.pad(delta.to(key.dtype), (0, 0, 0, ctx.padding)).transpose(1, 2)
            else:
                dense = key.new_zeros((grad_output.size(0), padded, *key.shape[1:]))
                dense.flatten(0, 1).index_copy_(0, padded_indices, delta.to(key.dtype))
            return start_ulysses_exchange(dense, group, reverse=True)

        dk_wait = reverse_gradient(dk)
        dv_wait = reverse_gradient(dv)
        return dq, dk_wait(), dv_wait(), None, None, None, None, None, None, None, None, None, None


class _VarlenFlash(torch.autograd.Function):
    """Run zero-padding varlen FlashAttention-3 (Hopper) or ATen FlashAttention-2 (Ampere) on [1, S, H, D]."""

    @staticmethod
    def forward(ctx, query, key, value, cu_q, cu_k, max_q, max_k, scale, use_fa3):
        q_flat = query.squeeze(0).contiguous()
        k_flat = key.squeeze(0).contiguous()
        v_flat = value.squeeze(0).contiguous()
        out_flat, lse, seed, offset = _flash_varlen_flat_fwd(
            q_flat, k_flat, v_flat, cu_q, cu_k, max_q, max_k, scale, use_fa3=use_fa3
        )
        ctx.scale = scale
        ctx.use_fa3 = use_fa3
        ctx.flash_sizes = (max_q, max_k)
        ctx.save_for_backward(q_flat, k_flat, v_flat, out_flat, lse, cu_q, cu_k, seed, offset)
        return out_flat.unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        q_flat, k_flat, v_flat, out_flat, lse, cu_q, cu_k, seed, offset = ctx.saved_tensors
        max_q, max_k = ctx.flash_sizes
        grad_flat = grad_output.squeeze(0).contiguous()
        dq_flat, dk_flat, dv_flat = _flash_varlen_flat_bwd(
            grad_flat,
            q_flat,
            k_flat,
            v_flat,
            out_flat,
            lse,
            cu_q,
            cu_k,
            max_q,
            max_k,
            seed,
            offset,
            scale=ctx.scale,
            use_fa3=ctx.use_fa3,
        )
        return dq_flat.unsqueeze(0), dk_flat.unsqueeze(0), dv_flat.unsqueeze(0), None, None, None, None, None, None


class _DenseFlash(torch.autograd.Function):
    """Run FlashAttention-3 (Hopper) or ATen FlashAttention-2 (Ampere) on [B, S, H, D] tensors."""

    @staticmethod
    def forward(ctx, query, key, value, scale, lengths, use_fa3):
        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        k_compact, v_compact, layout = _select_keys(k, v, lengths)
        state = _flash(q, k_compact, v_compact, scale, layout, use_fa3=use_fa3)
        ctx.scale = scale
        ctx.use_fa3 = use_fa3
        ctx.flash_sizes = (state.max_q, state.max_k)
        ctx.save_for_backward(
            q,
            k_compact,
            v_compact,
            layout.indices if layout is not None else None,
            state.output,
            state.lse,
            state.cu_q,
            state.cu_k,
            state.seed,
            state.offset,
        )
        return state.output.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_output):
        q, k_compact, v_compact, indices, out, lse, cu_q, cu_k, seed, offset = ctx.saved_tensors
        max_q, max_k = ctx.flash_sizes
        grad = grad_output.transpose(1, 2).contiguous()
        dq, delta_k, delta_v = _flash_backward(
            grad,
            q,
            k_compact,
            v_compact,
            out,
            lse,
            cu_q,
            cu_k,
            max_q,
            max_k,
            seed,
            offset,
            scale=ctx.scale,
            varlen=indices is not None,
            use_fa3=ctx.use_fa3,
        )
        if indices is None:
            return dq.transpose(1, 2), delta_k.transpose(1, 2), delta_v.transpose(1, 2), None, None, None

        batch, _, width, _ = q.shape
        dk = k_compact.new_zeros((batch * width, *k_compact.shape[1:]))
        dv = v_compact.new_zeros((batch * width, *v_compact.shape[1:]))
        dk.index_copy_(0, indices, delta_k)
        dv.index_copy_(0, indices, delta_v)
        return dq.transpose(1, 2), dk.unflatten(0, (batch, width)), dv.unflatten(0, (batch, width)), None, None, None


def can_use_wan_flash_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Check whether inputs satisfy the SM80+ ATen FlashAttention requirements."""
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if query.dtype not in (torch.float16, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        return False
    if query.shape[2:] != key.shape[2:] or key.shape[1:] != value.shape[1:]:
        return False
    head_dim = query.size(-1)
    if not 0 < head_dim <= 256 or min(query.size(1), key.size(1)) < 1:
        return False
    major, _ = torch.cuda.get_device_capability(query.device)
    return major >= 8


def varlen_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Run zero-padding varlen FlashAttention-3 (SM90+) or ATen FlashAttention-2 (SM80+) on [1, S, H, D] inputs."""
    if query.size(0) != 1 or key.size(0) != 1 or value.size(0) != 1:
        raise ValueError("Varlen FlashAttention expects packed [1, total_tokens, heads, head_dim] tensors.")
    head_dim = query.size(-1)
    if not 0 < head_dim <= 256:
        raise ValueError("The FlashAttention backend supports head dimensions from 1 to 256.")
    use_fa3 = should_use_wan_fa3(query.device)
    scale = head_dim**-0.5
    padding = padded_wan_head_dim(head_dim, use_fa3=use_fa3) - head_dim
    if not padding:
        return _VarlenFlash.apply(
            query, key, value, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, use_fa3
        )
    padded = [F.pad(x, (0, padding)) for x in (query, key, value)]
    return _VarlenFlash.apply(
        *padded, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, use_fa3
    )[..., :head_dim]


def dense_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    lengths: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Run exact FlashAttention-3 (SM90+) or ATen FlashAttention-2 (SM80+) on [B, S, H, D] inputs."""
    head_dim = query.size(-1)
    if not 0 < head_dim <= 256:
        raise ValueError("The FlashAttention backend supports head dimensions from 1 to 256.")
    if lengths is not None and (
        len(lengths) != query.size(0) or min(lengths) < 1 or max(lengths) != key.size(1) or query.size(1) != key.size(1)
    ):
        raise ValueError("Ragged dense FlashAttention needs one valid key length per row matching key width.")
    use_fa3 = should_use_wan_fa3(query.device)
    scale = head_dim**-0.5
    padding = padded_wan_head_dim(head_dim, use_fa3=use_fa3) - head_dim
    if not padding:
        return _DenseFlash.apply(query, key, value, scale, lengths, use_fa3)
    padded = [F.pad(x, (0, padding)) for x in (query, key, value)]
    return _DenseFlash.apply(*padded, scale, lengths, use_fa3)[..., :head_dim]


def kvf_attention(
    query,
    key,
    value,
    *,
    key_wait,
    value_wait,
    length,
    blocks,
    group,
    lengths=None,
    packed_lengths=None,
    use_nvshmem=False,
):
    """Apply bidirectional KVF to matching sequence-sharded [B, S, H, D] inputs."""
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Ulysses KVF requires matching Q/K/V shapes [batch, local_sequence, heads, head_dim].")
    world_size = dist.get_world_size(group)
    if not 0 < length <= query.size(1) * world_size or blocks < 1 or query.size(2) % world_size:
        raise ValueError(
            "Ulysses KVF requires a valid sequence length, positive block count, and heads divisible by SP."
        )

    if lengths is not None and packed_lengths is not None:
        raise ValueError("Choose either dense row lengths or concatenated packed_lengths in KVF.")
    if lengths is not None and (len(lengths) != query.size(0) or min(lengths) < 1 or max(lengths) != length):
        raise ValueError("Dense KVF needs one valid key length per video and the common padded width.")
    if packed_lengths is not None and (
        query.size(0) != 1 or min(packed_lengths) < 1 or sum(packed_lengths) != length
    ):
        raise ValueError("Packed varlen KVF requires batch=1 and positive segment lengths summing to length.")

    head_dim = query.size(-1)
    if not 0 < head_dim <= 256:
        raise ValueError("The FlashAttention backend for Ulysses KVF supports head dimensions from 1 to 256.")
    use_fa3 = should_use_wan_fa3(query.device)
    scale = head_dim**-0.5
    rows = partial(start_ulysses_exchange, group=group)
    if use_nvshmem:
        block_bytes = kvf_block_bytes(*query.shape, blocks, query.element_size(), use_fa3=use_fa3)
        rows = prepare_nvshmem_kvf(group, query.device, block_bytes).start
    padding = padded_wan_head_dim(head_dim, use_fa3=use_fa3) - head_dim
    if not padding:
        return _KVF.apply(
            query, key, value, key_wait, value_wait, length, blocks, group, scale, rows, lengths, packed_lengths, use_fa3
        )

    def pad(tensor):
        return F.pad(tensor, (0, padding))

    # K/V exchanges were launched before Q was ready. Pad their results
    # after the wait, and let autograd crop the gradients through input padding.
    output = _KVF.apply(
        pad(query),
        pad(key),
        pad(value),
        lambda: pad(key_wait()),
        lambda: pad(value_wait()),
        length,
        blocks,
        group,
        scale,
        rows,
        lengths,
        packed_lengths,
        use_fa3,
    )
    return output[..., :head_dim]


register_op(
    "attention",
    "ulysses_kvf",
    "nccl",
    wrapper=kvf_attention,
    default=True,
    description="KV-first bidirectional Ulysses with pipelined NCCL exchanges and FlashAttention",
    requirement=GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=80),)),
)


register_op(
    "attention",
    "ulysses_kvf",
    "nvshmem",
    wrapper=partial(kvf_attention, use_nvshmem=True),
    description="KV-first Ulysses with NCCL K/V and NVSHMEM Q/O row exchanges",
    requires=("nvshmem", "cuda.core"),
    requirement=GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=80),)),
)
