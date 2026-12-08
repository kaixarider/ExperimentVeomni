"""Adapted from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_wan.py"""

from __future__ import annotations

import copy
import os
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import WanTransformer3DModel as _WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    WanAttnProcessor,
    WanTransformerBlock,
    _get_added_kv_projections,
    _get_qkv_projections,
)
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.ops import VeomniOp
from veomni.ops.kernels.attention.kvf import (
    can_use_wan_flash_attention,
    dense_flash_attention,
    varlen_flash_attention,
)
from veomni.ops.kernels.rms_norm.standard import eager as _eager_rms_norm
from veomni.ops.registry import OpEntry, SavedState

from .....distributed.parallel_state import get_parallel_state
from .....distributed.sequence_parallel import (
    gather_heads_scatter_seq,
    gather_outputs,
    gather_seq_scatter_heads,
    slice_input_tensor,
)
from .....distributed.sequence_parallel.ulysses import start_ulysses_exchange
from .....utils import logging
from .....utils.device import IS_NPU_AVAILABLE, get_device_type
from .configuration_wan_transformer import WanTransformer3DModelConfig


try:
    import torch_npu
except ImportError:
    torch_npu = None


logger = logging.get_logger(__name__)


@dataclass(frozen=True)
class _DenseVideoMask:
    keys: torch.Tensor
    lengths: tuple[int, ...]


@dataclass(frozen=True)
class _PackedVideoLayout:
    lengths: tuple[int, ...]
    context_lengths: tuple[int, ...]
    total_length: int
    cu_seqlens: torch.Tensor
    max_seqlen: int
    cu_local_q: torch.Tensor
    max_local_q: int
    valid_local_q: int
    cu_context_k: torch.Tensor
    max_context_k: int
    local_sample_ids: torch.Tensor | None = None
    local_q_bounds: tuple[int, ...] = ()
    context_bounds: tuple[int, ...] = ()


_DENSE_VIDEO_MASK: ContextVar[_DenseVideoMask | None] = ContextVar("wan_dense_video_mask", default=None)
_PACKED_VIDEO_LAYOUT: ContextVar[_PackedVideoLayout | None] = ContextVar("wan_packed_video_layout", default=None)


class WanAttentionKernelModule:
    def __init__(self, config: SimpleNamespace, attn: WanAttention):
        target_dtype = _get_weight_dtype(attn.to_q)
        if target_dtype == torch.float32:
            target_dtype = torch.bfloat16
        self.config = SimpleNamespace(
            _attn_implementation=config._attn_implementation,
            _pre_quantization_dtype=target_dtype,
        )
        self.is_causal = False
        self.layer_idx = getattr(attn, "layer_idx", None)
        self._attn = attn

    def modules(self):
        return self._attn.modules()


def _get_wan_full_sequence_varlen_kwargs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_length: int | None = None,
    key_length: int | None = None,
) -> dict[str, torch.Tensor | int]:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Wan flash-attention expects Q/K/V tensors with shape (batch, seq, heads, head_dim).")
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        raise ValueError(
            "Wan flash-attention expects matching Q/K/V batch sizes; "
            f"got {query.shape[0]}/{key.shape[0]}/{value.shape[0]}."
        )

    batch_size = query.shape[0]
    query_length = query.shape[1] if query_length is None else query_length
    key_length = key.shape[1] if key_length is None else key_length
    _q_device = "cpu" if get_device_type() == "npu" else query.device
    _k_device = "cpu" if get_device_type() == "npu" else key.device
    cu_seq_lens_q = torch.arange(
        0,
        (batch_size + 1) * query_length,
        query_length,
        device=_q_device,
        dtype=torch.int32,
    )
    cu_seq_lens_k = torch.arange(
        0,
        (batch_size + 1) * key_length,
        key_length,
        device=_k_device,
        dtype=torch.int32,
    )
    return {
        "cu_seq_lens_q": cu_seq_lens_q,
        "cu_seq_lens_k": cu_seq_lens_k,
        "max_length_q": query_length,
        "max_length_k": key_length,
    }


_WAN_FLASH_IMPLS = frozenset({"flash_attention_2", "veomni_flash_attention_2", "veomni_flash_attention_aiter"})


def _get_weight_dtype(module):
    if hasattr(module, "weight"):
        return module.weight.dtype
    if hasattr(module, "base_layer"):
        return module.base_layer.weight.dtype
    raise AttributeError(f"Cannot determine weight dtype for {type(module)}")


def _assert_wan_flash_attention_bf16(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn: WanAttention,
) -> None:
    tensor_dtypes = {
        "query": query.dtype,
        "key": key.dtype,
        "value": value.dtype,
    }
    weight_dtypes = {
        "to_q.weight": _get_weight_dtype(attn.to_q),
        "to_k.weight": _get_weight_dtype(attn.to_k),
        "to_v.weight": _get_weight_dtype(attn.to_v),
    }
    assert all(dtype == torch.bfloat16 for dtype in tensor_dtypes.values()), (
        f"Wan flash-attention expects bf16 Q/K/V tensors, got {tensor_dtypes}."
    )
    assert all(dtype == torch.bfloat16 for dtype in weight_dtypes.values()), (
        f"Wan flash-attention expects bf16 projection weights, got {weight_dtypes}."
    )


def _wan_apply_rotary(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
):
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


def _wan_rms_norm_forward(x: torch.Tensor, weight: torch.Tensor, *, eps: float) -> tuple[torch.Tensor, SavedState]:
    """Match torch.nn.RMSNorm's fused ATen CUDA kernel inside async_ulysses_qkv."""
    if not x.is_cuda or x.numel() == 0:
        return _eager_rms_norm.forward(x, weight, eps=eps)
    norm_shape = (weight.numel(),)
    x_contig = x.contiguous()
    w_contig = weight.contiguous()
    out, rstd = torch.ops.aten._fused_rms_norm(x_contig, norm_shape, w_contig, eps)
    return out, SavedState((x_contig, w_contig, rstd), norm_shape)


def _wan_rms_norm_backward(grad_output: torch.Tensor, saved: SavedState) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(saved.metadata, tuple):
        return _eager_rms_norm.backward(grad_output, saved)
    x, weight, rstd = saved.tensors
    dx, dw = torch.ops.aten._fused_rms_norm_backward(
        grad_output.contiguous(), x, saved.metadata, rstd, weight, (True, True)
    )
    return dx, dw


_WAN_ATEN_RMS_NORM = OpEntry(
    op="rms_norm",
    variant="standard",
    impl="aten_fused",
    description="Fused ATen RMSNorm matching torch.nn.RMSNorm",
    forward=_wan_rms_norm_forward,
    backward=_wan_rms_norm_backward,
    wrapper=None,
)


class WanSPAttnProcessor(WanAttnProcessor):
    """Video self-attn / text cross-attn through the interned ``attention`` kernel."""

    def __init__(self, config=None):
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
        self.veomni_attn = VeomniOp("attention", "standard", impl)
        self._use_flash = impl in _WAN_FLASH_IMPLS
        self.kvf_query_blocks = getattr(config, "kvf_query_blocks", 0)
        self.kvf = (
            VeomniOp("attention", "ulysses_kvf", config.ops_config.wan_kvf_implementation)
            if self.kvf_query_blocks
            else None
        )
        self.async_qkv = VeomniOp("async_ulysses_qkv", "dit", "eager")
        self.async_out = VeomniOp("async_ulysses_o", "dit", "eager")
        self.config = SimpleNamespace(_attn_implementation=impl)
        super().__init__()

    def _run_attention(
        self,
        module: WanAttentionKernelModule,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        skip_ulysses: bool,
        query_length: int | None = None,
        key_length: int | None = None,
        video_self_attention: bool = False,
    ) -> torch.Tensor:
        packed = _PACKED_VIDEO_LAYOUT.get() if video_self_attention else None
        if (
            packed is not None
            and skip_ulysses
            and attention_mask is None
            and isinstance(self.veomni_attn, VeomniOp)
            and self.veomni_attn.impl
            in (
                "veomni_sdpa",
                "sdpa",
                "veomni_flash_attention_2",
                "flash_attention_2",
                "veomni_flash_attention_3",
                "flash_attention_3",
            )
            and can_use_wan_flash_attention(query, key, value)
        ):
            return varlen_flash_attention(
                query,
                key,
                value,
                cu_seqlens_q=packed.cu_seqlens,
                cu_seqlens_k=packed.cu_seqlens,
                max_seqlen_q=packed.max_seqlen,
                max_seqlen_k=packed.max_seqlen,
            )
        dense = _DENSE_VIDEO_MASK.get() if video_self_attention else None
        if (
            skip_ulysses
            and attention_mask is None
            and isinstance(self.veomni_attn, VeomniOp)
            and self.veomni_attn.impl
            in (
                "veomni_sdpa",
                "sdpa",
                "veomni_flash_attention_2",
                "flash_attention_2",
                "veomni_flash_attention_3",
                "flash_attention_3",
            )
            and can_use_wan_flash_attention(query, key, value)
        ):
            return dense_flash_attention(query, key, value, lengths=dense.lengths if dense is not None else None)
        bucket_mask = dense.keys if dense is not None else None
        if bucket_mask is not None:
            # FA2 unpads a (batch, tokens) mask. SDPA broadcasts over heads and queries.
            attention_mask = bucket_mask if self._use_flash else bucket_mask[:, None, None, :]
        kwargs = {}
        if self._use_flash and bucket_mask is None:
            kwargs = _get_wan_full_sequence_varlen_kwargs(
                query, key, value, query_length=query_length, key_length=key_length
            )
        return self.veomni_attn(
            module,
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attention_mask=attention_mask,
            dropout=0.0,
            is_causal=False,
            skip_ulysses=skip_ulysses,
            **kwargs,
        )[0]

    def _async_ulysses_forward(self, attn, hidden_states, rotary_emb):
        parallel = get_parallel_state()
        group = parallel.ulysses_group
        if rotary_emb is None or attn.heads % parallel.ulysses_size:
            raise ValueError("Wan async Ulysses requires rotary positions and heads divisible by ulysses_size.")
        projections = (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])
        if getattr(attn, "fused_projections", False) or not all(
            isinstance(proj, torch.nn.Linear) for proj in projections
        ):
            raise ValueError("Wan async Ulysses requires separate linear projections without adapters.")

        length = rotary_emb[0].size(1)
        query, key, value = self.async_qkv(
            hidden_states,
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
        heads_per_rank = attn.heads // parallel.ulysses_size
        query, key, value = (tensor.unflatten(-1, (heads_per_rank, -1)) for tensor in (query, key, value))
        query = _wan_apply_rotary(query, *rotary_emb)
        key = _wan_apply_rotary(key, *rotary_emb)
        if self._use_flash:
            _assert_wan_flash_attention_bf16(query, key, value, attn)
        module = WanAttentionKernelModule(self.config, attn)
        output = self._run_attention(module, query, key, value, skip_ulysses=True, video_self_attention=True)
        output = self.async_out(
            output.flatten(2, 3).to(attn.to_out[0].weight.dtype),
            attn.to_out[0].weight,
            attn.to_out[0].bias,
            seq_dimension=1,
            head_dimension=2,
            unpadded_dim_size=length,
            group=group,
        )
        return attn.to_out[1](output)

    def _kvf_forward(self, attn, hidden_states, rotary_emb):
        parallel = get_parallel_state()
        group = parallel.ulysses_group
        if not parallel.ulysses_enabled or hidden_states.device.type != "cuda":
            raise ValueError("Wan KVF requires CUDA and ulysses_size > 1.")
        if rotary_emb is None or attn.heads % parallel.ulysses_size:
            raise ValueError("Wan KVF requires rotary positions and heads divisible by ulysses_size.")
        if getattr(attn, "fused_projections", False):
            raise ValueError("Wan KVF requires separate Q/K/V projections.")

        length = rotary_emb[0].size(1)
        shard_length = hidden_states.size(1)
        start = parallel.ulysses_rank * shard_length
        valid = max(0, min(length - start, shard_length))
        rotary_shard = tuple(
            F.pad(freq[:, start : start + valid], (0, 0, 0, 0, 0, shard_length - valid)) for freq in rotary_emb
        )
        value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
        value_wait = start_ulysses_exchange(value, group)
        key = _wan_apply_rotary(attn.norm_k(attn.to_k(hidden_states)).unflatten(2, (attn.heads, -1)), *rotary_shard)
        key_wait = start_ulysses_exchange(key, group)
        query = _wan_apply_rotary(attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1)), *rotary_shard)
        dense = _DENSE_VIDEO_MASK.get()
        packed = _PACKED_VIDEO_LAYOUT.get()
        output = self.kvf(
            query,
            key,
            value,
            key_wait=key_wait,
            value_wait=value_wait,
            length=length,
            blocks=self.kvf_query_blocks,
            lengths=dense.lengths if dense is not None else None,
            packed_lengths=packed.lengths if packed is not None else None,
            group=group,
        )
        output = output.flatten(2, 3).to(_get_weight_dtype(attn.to_out[0]))
        return attn.to_out[1](attn.to_out[0](output))

    def _packed_cross_attention(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        packed: _PackedVideoLayout,
    ) -> torch.Tensor:
        encoder_hidden_states_img = None
        cu_img_k = None
        max_img_k = 0
        cu_txt_k = packed.cu_context_k
        max_txt_k = packed.max_context_k
        if attn.add_k_proj is not None:
            chunks = encoder_hidden_states.split(packed.context_lengths, dim=1)
            img_chunks = [chunk[:, :-512] for chunk in chunks]
            txt_chunks = [chunk[:, -512:] for chunk in chunks]
            img_lens = [chunk.size(1) for chunk in img_chunks]
            encoder_hidden_states_img = torch.cat(img_chunks, dim=1)
            encoder_hidden_states = torch.cat(txt_chunks, dim=1)
            cu_img_k = torch.tensor(list(accumulate(img_lens, initial=0)), device=hidden_states.device, dtype=torch.int32)
            max_img_k = max(img_lens)
            cu_txt_k = (
                torch.arange(len(txt_chunks) + 1, device=hidden_states.device, dtype=torch.int32) * 512
            )
            max_txt_k = 512

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        if self._use_flash:
            _assert_wan_flash_attention_bf16(query, key, value, attn)

        valid_q = packed.valid_local_q
        q_valid = query[:, :valid_q]
        tail_pad = query.size(1) - valid_q

        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img).unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            img_out = varlen_flash_attention(
                q_valid,
                key_img,
                value_img,
                cu_seqlens_q=packed.cu_local_q,
                cu_seqlens_k=cu_img_k,
                max_seqlen_q=packed.max_local_q,
                max_seqlen_k=max_img_k,
            )
            if tail_pad:
                img_out = F.pad(img_out, (0, 0, 0, 0, 0, tail_pad))
            hidden_states_img = img_out.flatten(2, 3).type_as(query)

        out = varlen_flash_attention(
            q_valid,
            key,
            value,
            cu_seqlens_q=packed.cu_local_q,
            cu_seqlens_k=cu_txt_k,
            max_seqlen_q=packed.max_local_q,
            max_seqlen_k=max_txt_k,
        )
        if tail_pad:
            out = F.pad(out, (0, 0, 0, 0, 0, tail_pad))
        hidden_states_out = out.flatten(2, 3).type_as(query)
        if hidden_states_img is not None:
            hidden_states_out = hidden_states_out + hidden_states_img
        hidden_states_out = hidden_states_out.to(_get_weight_dtype(attn.to_out[0]))
        return attn.to_out[1](attn.to_out[0](hidden_states_out))

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run Wan attention across packed or single video sequences."""
        packed = _PACKED_VIDEO_LAYOUT.get()
        if packed is None:
            return self._forward_sample(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)

        use_fused_varlen = (
            attention_mask is None
            and isinstance(self.veomni_attn, VeomniOp)
            and self.veomni_attn.impl
            in (
                "veomni_sdpa",
                "sdpa",
                "veomni_flash_attention_2",
                "flash_attention_2",
                "veomni_flash_attention_3",
                "flash_attention_3",
            )
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and torch.cuda.get_device_capability(hidden_states.device)[0] >= 8
        )
        if use_fused_varlen:
            if encoder_hidden_states is not None:
                return self._packed_cross_attention(attn, hidden_states, encoder_hidden_states, packed)
            return self._forward_sample(attn, hidden_states, None, attention_mask, rotary_emb)

        if get_parallel_state().sp_enabled:
            raise RuntimeError("Packed Wan sequence parallelism requires CUDA SM80+ bf16/fp16 FlashAttention.")
        contexts = (
            encoder_hidden_states.split(packed.context_lengths, dim=1)
            if encoder_hidden_states is not None
            else None
        )
        rotary_parts = (
            tuple( zip(*(freq.split(packed.lengths, dim=1) for freq in rotary_emb)) )
            if rotary_emb is not None
            else None
        )
        return torch.cat(
            [
                self._forward_sample(
                    attn,
                    shard,
                    contexts[index] if contexts is not None else None,
                    attention_mask,
                    rotary_parts[index] if rotary_parts is not None else None,
                )
                for index, shard in enumerate(hidden_states.split(packed.lengths, dim=1))
            ],
            dim=1,
        )

    def _forward_sample(self, attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb):
        """Project, rope, then run the interned kernel. Cross-attn and image tokens skip Ulysses."""
        is_cross_attention = encoder_hidden_states is not None

        if self.kvf is not None and not is_cross_attention:
            if attention_mask is not None:
                raise ValueError("Wan KVF requires unmasked bidirectional self-attention.")
            return self._kvf_forward(attn, hidden_states, rotary_emb)

        parallel = get_parallel_state()
        if not is_cross_attention and parallel.ulysses_enabled and parallel.async_enabled:
            if attention_mask is not None:
                raise ValueError("Wan async Ulysses requires unmasked bidirectional self-attention.")
            return self._async_ulysses_forward(attn, hidden_states, rotary_emb)

        # I2V: the first part of encoder_hidden_states holds image context.
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]
        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        if IS_NPU_AVAILABLE and torch_npu is not None and query.device.type == "npu":
            query = torch_npu.npu_rms_norm(query, attn.norm_q.weight, epsilon=attn.norm_q.eps)[0]
            key = torch_npu.npu_rms_norm(key, attn.norm_k.weight, epsilon=attn.norm_k.eps)[0]
        else:
            query = attn.norm_q(query)
            key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        use_sp = get_parallel_state().sp_enabled and not is_cross_attention
        padded_seq_len = None
        if use_sp:
            group = get_parallel_state().ulysses_group
            # Put sequence/heads first to use the existing all_to_all_single
            # path, which also works on Gloo builds without list all-to-all.
            query, key, value = (
                gather_seq_scatter_heads(tensor.movedim(0, 2), seq_dim=0, head_dim=1, group=group).movedim(2, 0)
                for tensor in (query, key, value)
            )
            if rotary_emb is None:
                raise ValueError("Wan sequence parallel self-attention requires full rotary position tables.")
            sequence_length = rotary_emb[0].shape[1]
            padded_seq_len = query.shape[1]
            # Padding is only for communication; it must not enter softmax.
            query, key, value = (tensor[:, :sequence_length] for tensor in (query, key, value))

        if rotary_emb is not None:

            def apply_rotary_emb_npu(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                cos = freqs_cos[..., 0::2].to(torch.float32).repeat_interleave(2, dim=-1).contiguous()
                sin = freqs_sin[..., 1::2].to(torch.float32).repeat_interleave(2, dim=-1).contiguous()
                x_float = hidden_states.to(torch.float32)
                x_out = torch_npu.npu_rotary_mul(x_float, cos, sin, rotary_mode="interleave")
                return x_out.to(hidden_states.dtype)

            _apply_rope = (
                apply_rotary_emb_npu
                if IS_NPU_AVAILABLE and torch_npu is not None and query.device.type == "npu"
                else _wan_apply_rotary
            )
            query = _apply_rope(query, *rotary_emb)
            key = _apply_rope(key, *rotary_emb)

        if self._use_flash:
            _assert_wan_flash_attention_bf16(query, key, value, attn)

        kernel_module = WanAttentionKernelModule(self.config, attn)

        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            if self._use_flash:
                assert key_img.dtype == torch.bfloat16 and value_img.dtype == torch.bfloat16, (
                    "Wan image flash-attention expects bf16 added K/V tensors, "
                    f"got key={key_img.dtype}, value={value_img.dtype}."
                )
            hidden_states_img = (
                self._run_attention(
                    kernel_module,
                    query,
                    key_img,
                    value_img,
                    skip_ulysses=True,
                )
                .flatten(2, 3)
                .type_as(query)
            )

        hidden_states_out = self._run_attention(
            kernel_module,
            query,
            key,
            value,
            attention_mask=attention_mask,
            skip_ulysses=True,
            video_self_attention=not is_cross_attention,
        )
        if use_sp:
            hidden_states_out = F.pad(hidden_states_out, (0, 0, 0, 0, 0, padded_seq_len - hidden_states_out.shape[1]))
            hidden_states_out = gather_heads_scatter_seq(
                hidden_states_out.movedim(0, 2), head_dim=1, seq_dim=0, group=get_parallel_state().ulysses_group
            ).movedim(2, 0)
        hidden_states_out = hidden_states_out.flatten(2, 3)
        hidden_states_out = hidden_states_out.type_as(query)

        if hidden_states_img is not None:
            hidden_states_out = hidden_states_out + hidden_states_img

        hidden_states_out = hidden_states_out.to(_get_weight_dtype(attn.to_out[0]))
        hidden_states_out = attn.to_out[0](hidden_states_out)
        hidden_states_out = attn.to_out[1](hidden_states_out)
        return hidden_states_out


_BLOCK_CHUNK_TOKENS = 16384
_BLOCK_TILE_THRESHOLD_TOKENS = 65536
_GPU_CKPT_BOUNDARY_BUDGET_BYTES = 10 * (1024**3)
_OFFLOAD_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_offload_copy_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _OFFLOAD_COPY_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _OFFLOAD_COPY_STREAMS[idx] = stream
    return stream


def _available_host_bytes_per_rank() -> int:
    local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    try:
        with open("/proc/meminfo", encoding="utf-8") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    kib = int(line.split()[1])
                    return (kib * 1024) // local_world
    except OSError:
        pass
    return 32 * (1024**3)


class _BoundaryHolder:
    """Manage async D2H/H2D staging of an inter-block checkpoint boundary activation."""

    def __init__(self, tensor: torch.Tensor, copy_stream: torch.cuda.Stream, *, pin_memory: bool):
        self.device = tensor.device
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self._initial_gpu: torch.Tensor | None = tensor
        self.grad_h: torch.Tensor | None = None
        self.cpu_buf: torch.Tensor | None = torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=pin_memory
        )
        self.copy_done: torch.cuda.Event | None = None
        if pin_memory:
            event = torch.cuda.Event()
            cur_stream = torch.cuda.current_stream(tensor.device)
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_stream(cur_stream)
                self.cpu_buf.copy_(tensor.detach(), non_blocking=True)
                event.record(copy_stream)
            tensor.record_stream(copy_stream)
            self.copy_done = event
        else:
            self.cpu_buf.copy_(tensor.detach(), non_blocking=False)

    def pop_initial_gpu(self) -> torch.Tensor | None:
        ref = self._initial_gpu
        self._initial_gpu = None
        return ref

    def materialize_from_cpu(self) -> torch.Tensor:
        if self.copy_done is not None:
            self.copy_done.synchronize()
            self.copy_done = None
        assert self.cpu_buf is not None, "Boundary activation buffer was already consumed."
        out = self.cpu_buf.to(self.device, non_blocking=self.cpu_buf.is_pinned())
        self.cpu_buf = None
        return out

    def pop_grad(self) -> torch.Tensor:
        grad = self.grad_h
        self.grad_h = None
        assert grad is not None, "Missing gradient for offloaded boundary activation."
        return grad


class _BoundaryOffloadIn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, holder: _BoundaryHolder) -> torch.Tensor:
        ctx.holder = holder
        return hidden_states.new_zeros((1,))

    @staticmethod
    def backward(ctx, _grad_anchor: torch.Tensor):
        return ctx.holder.pop_grad(), None


class _BoundaryOffloadOut(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor: torch.Tensor, holder: _BoundaryHolder) -> torch.Tensor:
        ctx.holder = holder
        initial = holder.pop_initial_gpu()
        if initial is not None:
            return initial.detach()
        return holder.materialize_from_cpu()

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        ctx.holder.grad_h = grad_h
        return grad_h.new_zeros((1,)), None


def _wan_block_forward_indexed_untiled(
    block,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb,
    local_sample_ids: torch.Tensor,
) -> torch.Tensor:
    """1-pass un-tiled block execution for packed shards <= 65,536 local tokens (zero extra recompute vs baseline)."""
    sample_table_mods = block.scale_shift_table + temb.float()
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        sample_table_mods.index_select(0, local_sample_ids).unsqueeze(0).unbind(dim=2)
    )

    norm_hidden_states = (block.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
    attn_output = block.attn1(norm_hidden_states, None, None, rotary_emb)
    hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

    norm_hidden_states = block.norm2(hidden_states.float()).type_as(hidden_states)
    attn_output = block.attn2(norm_hidden_states, encoder_hidden_states, None, None)
    hidden_states = hidden_states + attn_output

    norm_hidden_states = (block.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(hidden_states)
    ff_output = block.ffn(norm_hidden_states)
    hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)
    return hidden_states


def _slice_packed_cross_attn_tile(
    packed: _PackedVideoLayout,
    encoder_hidden_states: torch.Tensor,
    start: int,
    end: int,
    device: torch.device,
) -> tuple[_PackedVideoLayout | None, torch.Tensor | None]:
    """Build a contiguous sub-layout and context slice for query tile [start, end)."""
    valid_end = min(end, packed.valid_local_q)
    valid_tile_q = max(0, valid_end - start)
    if valid_tile_q == 0:
        return None, None
    q_bounds = packed.local_q_bounds or tuple(int(v) for v in packed.cu_local_q.tolist())
    ctx_bounds = packed.context_bounds or tuple(int(v) for v in packed.cu_context_k.tolist())
    i0 = None
    i1 = 0
    tile_q_lens: list[int] = []
    for idx in range(len(packed.lengths)):
        seg_s = max(q_bounds[idx], start)
        seg_e = min(q_bounds[idx + 1], valid_end)
        if seg_e > seg_s:
            if i0 is None:
                i0 = idx
            i1 = idx + 1
            tile_q_lens.append(seg_e - seg_s)
    assert i0 is not None and tile_q_lens, "Expected at least one overlapping sample in valid query tile."
    tile_ctx_lens = packed.context_lengths[i0:i1]
    enc_slice = encoder_hidden_states[:, ctx_bounds[i0] : ctx_bounds[i1]]
    tile_q_bounds = tuple(accumulate(tile_q_lens, initial=0))
    tile_ctx_bounds = tuple(accumulate(tile_ctx_lens, initial=0))
    sub_layout = _PackedVideoLayout(
        lengths=packed.lengths[i0:i1],
        context_lengths=tile_ctx_lens,
        total_length=valid_tile_q,
        cu_seqlens=packed.cu_seqlens,
        max_seqlen=packed.max_seqlen,
        cu_local_q=torch.tensor(tile_q_bounds, device=device, dtype=torch.int32),
        max_local_q=max(tile_q_lens),
        valid_local_q=valid_tile_q,
        cu_context_k=torch.tensor(tile_ctx_bounds, device=device, dtype=torch.int32),
        max_context_k=max(tile_ctx_lens),
        local_sample_ids=None,
        local_q_bounds=tile_q_bounds,
        context_bounds=tile_ctx_bounds,
    )
    return sub_layout, enc_slice


def _run_attn2_tile(
    block,
    n2_tile: torch.Tensor,
    enc_slice: torch.Tensor | None,
    sub_packed: _PackedVideoLayout | None,
    *,
    is_packed_tail_only: bool,
) -> torch.Tensor:
    if is_packed_tail_only:
        out_in_dim = block.attn2.to_out[0].in_features
        zeros = n2_tile.new_zeros((n2_tile.size(0), n2_tile.size(1), out_in_dim), dtype=_get_weight_dtype(block.attn2.to_out[0]))
        return block.attn2.to_out[1](block.attn2.to_out[0](zeros))
    if sub_packed is None:
        return block.attn2(n2_tile, enc_slice, None, None)
    token = _PACKED_VIDEO_LAYOUT.set(sub_packed)
    try:
        return block.attn2(n2_tile, enc_slice, None, None)
    finally:
        _PACKED_VIDEO_LAYOUT.reset(token)


def _wan_block_forward_chunked(
    block,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb,
    local_sample_ids: torch.Tensor | None = None,
    packed_layout: _PackedVideoLayout | None = None,
) -> torch.Tensor:
    """Execute WanTransformerBlock with token-tiled norms/cross-attn/FFN when B * L_local > 65,536 across all strategies."""
    batch_size, seq_len, _ = hidden_states.shape
    chunk_seq = max(1, _BLOCK_CHUNK_TOKENS // max(1, batch_size))
    use_tile_ckpt = torch.is_grad_enabled()

    static_mods = None
    sample_table_mods = None
    if local_sample_ids is not None:
        sample_table_mods = block.scale_shift_table + temb.float()
    elif temb.ndim == 3:
        static_mods = (block.scale_shift_table + temb.float()).chunk(6, dim=1)

    # 1. Self-attention pre-norm (tiled & checkpointed to avoid retaining FP32 LayerNorm inputs across all tiles)
    def _norm1_static(h_in: torch.Tensor, s_m: torch.Tensor, sc_m: torch.Tensor):
        return (block.norm1(h_in.float()) * (1 + sc_m) + s_m).type_as(h_in)

    def _norm1_indexed(h_in: torch.Tensor, table_mods: torch.Tensor, ids: torch.Tensor):
        s_m = table_mods[:, 0].index_select(0, ids).unsqueeze(0)
        sc_m = table_mods[:, 1].index_select(0, ids).unsqueeze(0)
        return (block.norm1(h_in.float()) * (1 + sc_m) + s_m).type_as(h_in)

    def _norm1_4d(h_in: torch.Tensor, temb_tile: torch.Tensor, sst_head: torch.Tensor):
        s_m, sc_m = (sst_head.unsqueeze(0) + temb_tile.float()).unbind(dim=2)
        return (block.norm1(h_in.float()) * (1 + sc_m) + s_m).type_as(h_in)

    norm1_tiles = []
    for start in range(0, seq_len, chunk_seq):
        end = min(start + chunk_seq, seq_len)
        h_tile = hidden_states[:, start:end]
        if static_mods is not None:
            fn_args = (_norm1_static, h_tile, static_mods[0], static_mods[1])
        elif sample_table_mods is not None:
            fn_args = (_norm1_indexed, h_tile, sample_table_mods, local_sample_ids[start:end])
        else:
            fn_args = (_norm1_4d, h_tile, temb[:, start:end, 0:2], block.scale_shift_table[:, 0:2])
        norm1_tiles.append(checkpoint(*fn_args, use_reentrant=False) if use_tile_ckpt else fn_args[0](*fn_args[1:]))
    norm_hidden_states = torch.cat(norm1_tiles, dim=1)
    del norm1_tiles

    attn_output = block.attn1(norm_hidden_states, None, None, rotary_emb)
    del norm_hidden_states

    # 2. Residual 1 + Cross-attention pre-norm + Query-tiled Cross-attention + Residual 2
    # Fusing this token-independent stage per query tile avoids materializing full-sequence
    # norm2/attn2 intermediate buffers (~16.8 GiB saved at 35s 1080p T2V-A14B).
    def _res1_attn2_static(
        h_in: torch.Tensor,
        a_in: torch.Tensor,
        g_m: torch.Tensor,
        enc_in: torch.Tensor | None,
        sub_p: _PackedVideoLayout | None,
        tail_only: bool,
    ):
        h_next = (h_in.float() + a_in * g_m).type_as(h_in)
        n2 = block.norm2(h_next.float()).type_as(h_next)
        return h_next + _run_attn2_tile(block, n2, enc_in, sub_p, is_packed_tail_only=tail_only)

    def _res1_attn2_indexed(
        h_in: torch.Tensor,
        a_in: torch.Tensor,
        table_mods: torch.Tensor,
        ids: torch.Tensor,
        enc_in: torch.Tensor | None,
        sub_p: _PackedVideoLayout | None,
        tail_only: bool,
    ):
        g_m = table_mods[:, 2].index_select(0, ids).unsqueeze(0)
        h_next = (h_in.float() + a_in * g_m).type_as(h_in)
        n2 = block.norm2(h_next.float()).type_as(h_next)
        return h_next + _run_attn2_tile(block, n2, enc_in, sub_p, is_packed_tail_only=tail_only)

    def _res1_attn2_4d(
        h_in: torch.Tensor,
        a_in: torch.Tensor,
        temb_g: torch.Tensor,
        sst_g: torch.Tensor,
        enc_in: torch.Tensor | None,
        sub_p: _PackedVideoLayout | None,
        tail_only: bool,
    ):
        g_m = sst_g.unsqueeze(0) + temb_g.float()
        h_next = (h_in.float() + a_in * g_m).type_as(h_in)
        n2 = block.norm2(h_next.float()).type_as(h_next)
        return h_next + _run_attn2_tile(block, n2, enc_in, sub_p, is_packed_tail_only=tail_only)

    h2_tiles = []
    for start in range(0, seq_len, chunk_seq):
        end = min(start + chunk_seq, seq_len)
        h_tile = hidden_states[:, start:end]
        a_tile = attn_output[:, start:end]
        if packed_layout is not None:
            sub_p, enc_in = _slice_packed_cross_attn_tile(
                packed_layout, encoder_hidden_states, start, end, hidden_states.device
            )
            tail_only = sub_p is None
        else:
            sub_p = None
            enc_in = encoder_hidden_states
            tail_only = False
        if static_mods is not None:
            fn_args = (_res1_attn2_static, h_tile, a_tile, static_mods[2], enc_in, sub_p, tail_only)
        elif sample_table_mods is not None:
            fn_args = (
                _res1_attn2_indexed,
                h_tile,
                a_tile,
                sample_table_mods,
                local_sample_ids[start:end],
                enc_in,
                sub_p,
                tail_only,
            )
        else:
            fn_args = (
                _res1_attn2_4d,
                h_tile,
                a_tile,
                temb[:, start:end, 2],
                block.scale_shift_table[:, 2],
                enc_in,
                sub_p,
                tail_only,
            )
        h2_tiles.append(checkpoint(*fn_args, use_reentrant=False) if use_tile_ckpt else fn_args[0](*fn_args[1:]))
    del hidden_states, attn_output
    hidden_states = torch.cat(h2_tiles, dim=1)
    del h2_tiles

    # 3. Pre-FFN norm + FFN + Residual 3 (tiled & checkpointed per chunk)
    def _ffn_tile_static(h_in: torch.Tensor, c_shift: torch.Tensor, c_scale: torch.Tensor, c_gate: torch.Tensor):
        norm3_h = (block.norm3(h_in.float()) * (1 + c_scale) + c_shift).type_as(h_in)
        ff_out = block.ffn(norm3_h)
        return (h_in.float() + ff_out.float() * c_gate).type_as(h_in)

    def _ffn_tile_indexed(h_in: torch.Tensor, table_mods: torch.Tensor, ids: torch.Tensor):
        c_shift = table_mods[:, 3].index_select(0, ids).unsqueeze(0)
        c_scale = table_mods[:, 4].index_select(0, ids).unsqueeze(0)
        c_gate = table_mods[:, 5].index_select(0, ids).unsqueeze(0)
        norm3_h = (block.norm3(h_in.float()) * (1 + c_scale) + c_shift).type_as(h_in)
        ff_out = block.ffn(norm3_h)
        return (h_in.float() + ff_out.float() * c_gate).type_as(h_in)

    def _ffn_tile_4d(h_in: torch.Tensor, temb_tile: torch.Tensor, sst_tail: torch.Tensor):
        c_shift, c_scale, c_gate = (sst_tail.unsqueeze(0) + temb_tile.float()).unbind(dim=2)
        norm3_h = (block.norm3(h_in.float()) * (1 + c_scale) + c_shift).type_as(h_in)
        ff_out = block.ffn(norm3_h)
        return (h_in.float() + ff_out.float() * c_gate).type_as(h_in)

    out_tiles = []
    for start in range(0, seq_len, chunk_seq):
        end = min(start + chunk_seq, seq_len)
        h_tile = hidden_states[:, start:end]
        if static_mods is not None:
            fn_args = (_ffn_tile_static, h_tile, static_mods[3], static_mods[4], static_mods[5])
        elif sample_table_mods is not None:
            fn_args = (_ffn_tile_indexed, h_tile, sample_table_mods, local_sample_ids[start:end])
        else:
            fn_args = (_ffn_tile_4d, h_tile, temb[:, start:end, 3:6], block.scale_shift_table[:, 3:6])
        out_tiles.append(checkpoint(*fn_args, use_reentrant=False) if use_tile_ckpt else fn_args[0](*fn_args[1:]))
    return torch.cat(out_tiles, dim=1)


_ORIG_WAN_BLOCK_FORWARD = WanTransformerBlock.forward


def WanTransformerBlock_forward(
    self: WanTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb,
) -> torch.Tensor:
    packed_layout = _PACKED_VIDEO_LAYOUT.get()
    sample_ids = packed_layout.local_sample_ids if packed_layout is not None else None
    # Strictly uniform threshold across all scheduling & attention strategies:
    # tile/recompute token-wise ops ONLY when local shard exceeds _BLOCK_TILE_THRESHOLD_TOKENS.
    if hidden_states.size(0) * hidden_states.size(1) > _BLOCK_TILE_THRESHOLD_TOKENS:
        return _wan_block_forward_chunked(
            self,
            hidden_states,
            encoder_hidden_states,
            temb,
            rotary_emb,
            local_sample_ids=sample_ids,
            packed_layout=packed_layout,
        )
    if sample_ids is not None:
        return _wan_block_forward_indexed_untiled(
            self, hidden_states, encoder_hidden_states, temb, rotary_emb, sample_ids
        )
    return _ORIG_WAN_BLOCK_FORWARD(self, hidden_states, encoder_hidden_states, temb, rotary_emb)


def _wan_block_ckpt_wrapper(block, packed_layout: _PackedVideoLayout | None = None, bucket_mask=None):
    """Return a callable compatible with VeOmni's gradient checkpointing.

    Always invokes ``block(...)`` (``nn.Module.__call__``) so FSDP2's pre/post
    forward and backward unshard/reshard hooks execute properly.
    """

    def custom_forward(*args, early_stop=None, **kwargs):
        if packed_layout is None and bucket_mask is None:
            return block(*args, **kwargs)
        state = _PACKED_VIDEO_LAYOUT if packed_layout is not None else _DENSE_VIDEO_MASK
        token = state.set(packed_layout if packed_layout is not None else bucket_mask)
        try:
            return block(*args, **kwargs)
        finally:
            state.reset(token)

    return custom_forward


def _prepare_wan_sample(
    self: _WanTransformer3DModel,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None = None,
    image_latents: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    slice_sp: bool = True,
):
    parallel_state = get_parallel_state()
    if parallel_state.cp_enabled:
        raise NotImplementedError(
            "WanTransformer3DModel supports Ulysses sequence parallelism, but not context parallelism; "
            "set model.accelerator.cp_size=1."
        )

    batch_size, num_channels, num_frames, height, width = hidden_states.shape

    if num_channels != self.config.in_channels:
        mask_channels = self.config.in_channels - 2 * num_channels
        if num_channels != self.config.out_channels or mask_channels <= 0:
            raise ValueError("Wan noisy latent channels do not match the transformer configuration.")
        if image_latents is None or mask is None:
            raise ValueError("Wan I2V requires full image_latents and mask from the condition model.")
        if image_latents.shape != hidden_states.shape:
            raise ValueError(
                "Wan I2V image_latents must match the full noisy video shape; first-frame repetition is invalid."
            )
        expected_mask = (batch_size, mask_channels, num_frames, height, width)
        if tuple(mask.shape) != expected_mask:
            raise ValueError(f"Wan I2V mask shape must be {expected_mask}, got {tuple(mask.shape)}.")
        # Match WanImageToVideoPipeline: noisy latents, temporal mask, VAE condition.
        hidden_states = torch.cat([hidden_states, mask.to(hidden_states), image_latents.to(hidden_states)], dim=1)
        num_channels = hidden_states.shape[1]

    p_t, p_h, p_w = self.config.patch_size
    if num_frames % p_t or height % p_h or width % p_w:
        raise ValueError(
            f"Wan latent dimensions must be divisible by patch_size {self.config.patch_size}, "
            f"got {(num_frames, height, width)}."
        )
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    # 1. Rotary position embeddings for the full sequence
    rotary_emb = self.rope(hidden_states)
    # 2. Patch embedding: (B, C, F, H, W) → (B, seq, inner_dim)
    hidden_states = self.patch_embedding(hidden_states)
    if IS_NPU_AVAILABLE and torch_npu is not None and hidden_states.device.type == "npu":
        B, C = hidden_states.shape[:2]
        S = hidden_states.shape[2:].numel()
        hidden_states = torch_npu.npu_confusion_transpose(hidden_states, [0, 2, 1], [B, C, S], transpose_first=False)
    else:
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

    # 3. Condition embedding
    if timestep.ndim == 2:
        ts_seq_len = timestep.shape[1]
        timestep = timestep.flatten()
    else:
        ts_seq_len = None

    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
        timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
    )
    if ts_seq_len is not None:
        timestep_proj = timestep_proj.unflatten(2, (6, -1))
    else:
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    if slice_sp and parallel_state.sp_enabled:
        hidden_states = slice_input_tensor(hidden_states, dim=1, group=parallel_state.sp_group)

        if ts_seq_len is not None:
            timestep_proj = slice_input_tensor(timestep_proj, dim=1, group=parallel_state.sp_group)

        # Keep full positions: self-attention gathers the sequence and discards
        # communication padding before applying RoPE and computing attention.

    # Cast rotary_emb to compute dtype for checkpoint dtype consistency.
    # WanRotaryPosEmbed stores frequencies in float64/float32, but FSDP2
    # cast_forward_inputs casts checkpoint args to param_dtype during the
    # first forward while recomputation uses the original high-precision
    # tensors, causing CheckpointError with use_reentrant=False.
    rotary_emb = tuple(f.to(hidden_states.dtype) for f in rotary_emb)

    grid = (post_patch_num_frames, post_patch_height, post_patch_width)
    return hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, temb, grid


def _run_wan_blocks(
    self,
    hidden_states,
    encoder_hidden_states,
    timestep_proj,
    rotary_emb,
    packed_layout: _PackedVideoLayout | None = None,
    bucket_mask=None,
):
    checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
    num_blocks = len(self.blocks)
    per_block_bytes = hidden_states.numel() * hidden_states.element_size()
    offload_count = 0
    pin_limit_blocks = 0
    copy_stream = None
    if checkpointing and hidden_states.is_cuda and num_blocks * per_block_bytes > _GPU_CKPT_BOUNDARY_BUDGET_BYTES:
        gpu_budget = 2 * per_block_bytes if per_block_bytes >= (1024**3) else _GPU_CKPT_BOUNDARY_BUDGET_BYTES
        keep_on_gpu = max(2, gpu_budget // max(1, per_block_bytes))
        if num_blocks > keep_on_gpu:
            avail_host = _available_host_bytes_per_rank()
            max_host_blocks = max(0, int(0.75 * avail_host) // max(1, per_block_bytes))
            pin_limit_blocks = max(0, int(0.35 * avail_host) // max(1, per_block_bytes))
            offload_count = min(num_blocks - keep_on_gpu, max_host_blocks)
            if offload_count > 0:
                copy_stream = _get_offload_copy_stream(hidden_states.device)

    for idx, block in enumerate(self.blocks):
        forward = (
            _wan_block_ckpt_wrapper(block, packed_layout, bucket_mask)
            if checkpointing or packed_layout is not None or bucket_mask is not None
            else block
        )
        if checkpointing:
            if idx < offload_count and copy_stream is not None:
                holder = _BoundaryHolder(hidden_states, copy_stream, pin_memory=(idx < pin_limit_blocks))
                anchor = _BoundaryOffloadIn.apply(hidden_states, holder)
                del hidden_states

                def _offloaded_forward(
                    anchor_t, enc_states, t_proj, rot_emb, early_stop=None, _fn=forward, _holder=holder
                ):
                    h_reloaded = _BoundaryOffloadOut.apply(anchor_t, _holder)
                    return _fn(h_reloaded, enc_states, t_proj, rot_emb, early_stop=early_stop)

                hidden_states = self._gradient_checkpointing_func(
                    _offloaded_forward, anchor, encoder_hidden_states, timestep_proj, rotary_emb
                )
            else:
                hidden_states = self._gradient_checkpointing_func(
                    forward, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            hidden_states = forward(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

    return hidden_states


_OUTPUT_HEAD_CHUNK_TOKENS = 16384


def _project_wan_output_shard(
    self,
    hidden_states: torch.Tensor,
    temb: torch.Tensor,
    *,
    local_sample_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply token-wise norm_out + AdaLN scale/shift + proj_out on a local sequence shard."""
    batch_size, seq_len, _ = hidden_states.shape
    chunk_seq = max(1, _OUTPUT_HEAD_CHUNK_TOKENS // max(1, batch_size))

    static_shift = static_scale = None
    sample_table_out = None
    if local_sample_ids is not None:
        sample_table_out = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).to(hidden_states.device)
    elif temb.ndim == 2:
        static_shift, static_scale = (
            self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)
        ).chunk(2, dim=1)
        static_shift = static_shift.to(hidden_states.device)
        static_scale = static_scale.to(hidden_states.device)

    if batch_size * seq_len <= _BLOCK_TILE_THRESHOLD_TOKENS:
        if static_shift is not None:
            normed = (self.norm_out(hidden_states.float()) * (1 + static_scale) + static_shift).type_as(hidden_states)
            return self.proj_out(normed)
        if sample_table_out is not None:
            c_shift, c_scale = sample_table_out.index_select(0, local_sample_ids).unsqueeze(0).unbind(dim=2)
            normed = (self.norm_out(hidden_states.float()) * (1 + c_scale) + c_shift).type_as(hidden_states)
            return self.proj_out(normed)
        c_shift, c_scale = (
            self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)
        ).unbind(dim=2)
        normed = (
            self.norm_out(hidden_states.float()) * (1 + c_scale.to(hidden_states.device))
            + c_shift.to(hidden_states.device)
        ).type_as(hidden_states)
        return self.proj_out(normed)

    use_ckpt = torch.is_grad_enabled() and self.gradient_checkpointing

    def _project_chunk_static(chunk_h, chunk_scale, chunk_shift):
        normed = (self.norm_out(chunk_h.float()) * (1 + chunk_scale) + chunk_shift).type_as(chunk_h)
        return self.proj_out(normed)

    def _project_chunk_indexed(chunk_h, table_out, ids):
        c_shift = table_out[:, 0].index_select(0, ids).unsqueeze(0)
        c_scale = table_out[:, 1].index_select(0, ids).unsqueeze(0)
        normed = (self.norm_out(chunk_h.float()) * (1 + c_scale) + c_shift).type_as(chunk_h)
        return self.proj_out(normed)

    def _project_chunk_3d(chunk_h, t_slice):
        c_shift, c_scale = (
            self.scale_shift_table.unsqueeze(0).to(t_slice.device) + t_slice.unsqueeze(2)
        ).unbind(dim=2)
        normed = (
            self.norm_out(chunk_h.float()) * (1 + c_scale.to(chunk_h.device)) + c_shift.to(chunk_h.device)
        ).type_as(chunk_h)
        return self.proj_out(normed)

    projected = []
    for start in range(0, seq_len, chunk_seq):
        end = min(start + chunk_seq, seq_len)
        chunk_h = hidden_states[:, start:end]
        if static_shift is not None:
            if use_ckpt:
                projected.append(
                    checkpoint(_project_chunk_static, chunk_h, static_scale, static_shift, use_reentrant=False)
                )
            else:
                projected.append(_project_chunk_static(chunk_h, static_scale, static_shift))
        elif sample_table_out is not None:
            ids_tile = local_sample_ids[start:end]
            if use_ckpt:
                projected.append(
                    checkpoint(_project_chunk_indexed, chunk_h, sample_table_out, ids_tile, use_reentrant=False)
                )
            else:
                projected.append(_project_chunk_indexed(chunk_h, sample_table_out, ids_tile))
        else:
            t_tile = temb[:, start:end]
            if use_ckpt:
                projected.append(checkpoint(_project_chunk_3d, chunk_h, t_tile, use_reentrant=False))
            else:
                projected.append(_project_chunk_3d(chunk_h, t_tile))
    return torch.cat(projected, dim=1)


def _unpatchify_wan_output(projected: torch.Tensor, grid: tuple[int, int, int], patch_size: tuple[int, int, int]):
    batch_size = projected.size(0)
    post_patch_num_frames, post_patch_height, post_patch_width = grid
    p_t, p_h, p_w = patch_size
    out = projected.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    out = out.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return out.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def _finish_wan_sample(self, hidden_states, temb, grid, *, already_gathered: bool = False):
    parallel_state = get_parallel_state()
    post_patch_num_frames, post_patch_height, post_patch_width = grid
    total_tokens = post_patch_num_frames * post_patch_height * post_patch_width

    if parallel_state.sp_enabled and not already_gathered:
        if temb.ndim == 3:
            temb = slice_input_tensor(temb, dim=1, group=parallel_state.sp_group)
        projected_local = _project_wan_output_shard(self, hidden_states, temb)
        projected = gather_outputs(
            projected_local,
            gather_dim=1,
            padding_dim=1,
            unpad_dim_size=total_tokens,
            group=parallel_state.sp_group,
        )
    else:
        projected = _project_wan_output_shard(self, hidden_states, temb)

    return _unpatchify_wan_output(projected, grid, self.config.patch_size)


def WanTransformer3DModel_forward(
    self: _WanTransformer3DModel,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None = None,
    image_latents: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    **kwargs,
):
    hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, temb, grid = _prepare_wan_sample(
        self, hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, image_latents, mask
    )
    hidden_states = _run_wan_blocks(self, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
    return _finish_wan_sample(self, hidden_states, temb, grid)


def _forward_wan_bucket(self, samples):
    # Pad only time. Each clip occupies one dense batch row and all spatial
    # grids and conditioning shapes within a bucket are identical.
    if len(samples) == 1:
        return [_WanTransformer3DModel.forward(self, *samples[0])]
    videos, timesteps, contexts, image_contexts, image_latents, masks = zip(*samples)
    frames = [x.size(2) for x in videos]
    longest = max(frames)
    pt, ph, pw = self.config.patch_size
    if any(x.size(0) != 1 or x.shape[3:] != videos[0].shape[3:] or x.size(2) % pt for x in videos):
        raise ValueError("A bucket requires one patch-aligned clip per row and a common spatial grid.")
    spatial = (videos[0].size(3) // ph) * (videos[0].size(4) // pw)
    lengths = [f // pt * spatial for f in frames]

    def video_batch(tensors):
        if tensors[0] is None:
            return None
        return torch.cat(
            [F.pad(x, (0, 0, 0, 0, 0, longest - f)) if f != longest else x for x, f in zip(tensors, frames)]
        )

    max_tokens = max(lengths)
    timestep = torch.cat(
        [F.pad(t, (0, max_tokens - n)) if t.ndim == 2 and n != max_tokens else t for t, n in zip(timesteps, lengths)]
    )
    image_context = torch.cat(image_contexts) if image_contexts[0] is not None else None
    hidden, context, projection, positions, temb, grid = _prepare_wan_sample(
        self,
        video_batch(videos),
        timestep,
        torch.cat(contexts),
        image_context,
        video_batch(image_latents),
        video_batch(masks),
    )
    bucket_mask = None
    if min(lengths) != max_tokens:
        # Aligned backing storage also enables memory-efficient CUDA SDPA for
        # a key length that is not itself a multiple of eight.
        valid = (
            torch.arange((max_tokens + 7) // 8 * 8, device=hidden.device)
            < torch.tensor(lengths, device=hidden.device)[:, None]
        )
        bucket_mask = _DenseVideoMask(valid[:, :max_tokens], tuple(lengths))
    hidden = _run_wan_blocks(self, hidden, context, projection, positions, bucket_mask=bucket_mask)
    output = _finish_wan_sample(self, hidden, temb, grid)
    return [output[i : i + 1, :, :f] for i, f in enumerate(frames)]


def _forward_wan_pack(self, samples):
    if len(samples) == 1:
        return [_WanTransformer3DModel.forward(self, *samples[0])]
    parallel_state = get_parallel_state()
    p_t, p_h, p_w = self.config.patch_size
    lengths = tuple(
        (sample[0].size(2) // p_t) * (sample[0].size(3) // p_h) * (sample[0].size(4) // p_w) for sample in samples
    )
    total_length = sum(lengths)
    cu_bounds = list(accumulate(lengths, initial=0))
    if parallel_state.sp_enabled:
        sp_world = dist.get_world_size(parallel_state.sp_group)
        sp_rank = dist.get_rank(parallel_state.sp_group)
        local_length = (total_length + sp_world - 1) // sp_world
        rank_start = sp_rank * local_length
        rank_end = min(total_length, rank_start + local_length)
    else:
        local_length = total_length
        rank_start = 0
        rank_end = total_length

    hidden_shards = []
    contexts = []
    time_projections = []
    cos_list = []
    sin_list = []
    tembs = []
    grids = []
    all_tproj_3d = True
    all_temb_2d = True

    for idx, sample in enumerate(samples):
        h_i, ctx_i, tproj_i, pos_i, temb_i, grid_i = _prepare_wan_sample(self, *sample, slice_sp=False)
        seg_start = cu_bounds[idx]
        seg_end = cu_bounds[idx + 1]
        local_s = max(0, rank_start - seg_start)
        local_e = max(local_s, min(seg_end, rank_end) - seg_start)
        hidden_shards.append(h_i[:, local_s:local_e].contiguous())
        del h_i
        contexts.append(ctx_i)
        cos_list.append(pos_i[0])
        sin_list.append(pos_i[1])
        grids.append(grid_i)
        if tproj_i.ndim == 4:
            all_tproj_3d = False
        time_projections.append((tproj_i, local_s, local_e))
        if temb_i.ndim == 3:
            all_temb_2d = False
            tembs.append(temb_i[:, local_s:local_e].contiguous())
        else:
            tembs.append(temb_i)
        del temb_i

    hidden_cat = torch.cat(hidden_shards, dim=1)
    del hidden_shards
    valid_local_q = hidden_cat.size(1)
    tail_pad = local_length - valid_local_q
    if tail_pad > 0:
        hidden_cat = F.pad(hidden_cat, (0, 0, 0, tail_pad))

    device = hidden_cat.device
    context_lengths = tuple(ctx.size(1) for ctx in contexts)
    context_cat = torch.cat(contexts, dim=1)
    rotary_cat = (torch.cat(cos_list, dim=1), torch.cat(sin_list, dim=1))
    del contexts, cos_list, sin_list

    local_q_lens = [
        max(0, min(rank_end, cu_bounds[idx + 1]) - max(rank_start, cu_bounds[idx])) for idx in range(len(lengths))
    ]
    local_sample_ids = None
    if all_tproj_3d:
        tproj_cat = torch.cat([tp for tp, _, _ in time_projections], dim=0)
        counts_t = torch.tensor(local_q_lens, device=device, dtype=torch.int64)
        sample_ids_valid = torch.repeat_interleave(
            torch.arange(len(lengths), device=device, dtype=torch.int64),
            counts_t,
            output_size=valid_local_q,
        )
        if tail_pad > 0:
            pad_id = sample_ids_valid[-1].item() if valid_local_q > 0 else 0
            local_sample_ids = F.pad(sample_ids_valid, (0, tail_pad), value=pad_id)
        else:
            local_sample_ids = sample_ids_valid
    else:
        tproj_shards = [
            tp[:, s:e].contiguous() if tp.ndim == 4 else tp.unsqueeze(1).expand(-1, e - s, -1, -1).contiguous()
            for tp, s, e in time_projections
        ]
        tproj_cat = torch.cat(tproj_shards, dim=1)
        del tproj_shards
        if tail_pad > 0:
            tproj_cat = F.pad(tproj_cat, (0, 0, 0, 0, 0, tail_pad))
    del time_projections

    local_q_bounds = tuple(accumulate(local_q_lens, initial=0))
    context_bounds = tuple(accumulate(context_lengths, initial=0))
    cu_seqlens = torch.tensor(cu_bounds, device=device, dtype=torch.int32)
    cu_local_q = torch.tensor(local_q_bounds, device=device, dtype=torch.int32)
    cu_context_k = torch.tensor(context_bounds, device=device, dtype=torch.int32)
    packed_layout = _PackedVideoLayout(
        lengths=lengths,
        context_lengths=context_lengths,
        total_length=total_length,
        cu_seqlens=cu_seqlens,
        max_seqlen=max(lengths),
        cu_local_q=cu_local_q,
        max_local_q=max(local_q_lens) if local_q_lens else 0,
        valid_local_q=valid_local_q,
        cu_context_k=cu_context_k,
        max_context_k=max(context_lengths),
        local_sample_ids=local_sample_ids,
        local_q_bounds=local_q_bounds,
        context_bounds=context_bounds,
    )

    output = _run_wan_blocks(self, hidden_cat, context_cat, tproj_cat, rotary_cat, packed_layout=packed_layout)

    if all_temb_2d:
        temb_pack = torch.cat(tembs, dim=0)
        if local_sample_ids is None:
            counts_t = torch.tensor(local_q_lens, device=device, dtype=torch.int64)
            ids_v = torch.repeat_interleave(
                torch.arange(len(lengths), device=device, dtype=torch.int64), counts_t, output_size=valid_local_q
            )
            out_sample_ids = F.pad(ids_v, (0, tail_pad), value=0) if tail_pad > 0 else ids_v
        else:
            out_sample_ids = local_sample_ids
        projected_local = _project_wan_output_shard(self, output, temb_pack, local_sample_ids=out_sample_ids)
    else:
        temb_shards = [
            tb if tb.ndim == 3 else tb.unsqueeze(1).expand(-1, q_len, -1).contiguous()
            for tb, q_len in zip(tembs, local_q_lens)
        ]
        temb_local = torch.cat(temb_shards, dim=1)
        if tail_pad > 0:
            temb_local = F.pad(temb_local, (0, 0, 0, tail_pad))
        projected_local = _project_wan_output_shard(self, output, temb_local)
    del output, tembs

    if parallel_state.sp_enabled:
        projected_full = gather_outputs(
            projected_local,
            gather_dim=1,
            padding_dim=1,
            unpad_dim_size=total_length,
            group=parallel_state.sp_group,
        )
    else:
        projected_full = projected_local

    return [
        _unpatchify_wan_output(shard, grid, self.config.patch_size)
        for shard, grid in zip(projected_full.split(lengths, dim=1), grids)
    ]


@dataclass
class WanModelOutput(ModelOutput):
    loss: dict[str, torch.FloatTensor] | None = None
    predictions: list[torch.FloatTensor] | None = None


class _WanTransformerInitShim(_WanTransformer3DModel):
    """Breaks the init chain from PreTrainedModel to diffusers WanTransformer3DModel.

    When PreTrainedModel.__init__ calls super().__init__(), the MRO would normally
    invoke diffusers WanTransformer3DModel.__init__() with no arguments (default
    config), building a large default model that wastes memory. This shim intercepts
    that call and only runs nn.Module.__init__(), so the actual model is built once
    in WanTransformer3DModel.__init__ with the correct config.
    """

    def __init__(self, *args, **kwargs):
        torch.nn.Module.__init__(self)


class WanTransformer3DModel(PreTrainedModel, _WanTransformerInitShim):
    config_class = WanTransformer3DModelConfig
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _no_split_modules = ["WanTransformerBlock"]

    def __init__(self, config: WanTransformer3DModelConfig, **kwargs):
        attn_implementation = kwargs.pop("attn_implementation", None)
        if attn_implementation is not None:
            config._attn_implementation = attn_implementation
        PreTrainedModel.__init__(self, config, **kwargs)
        del self._internal_dict
        # Remove VeOmni-specific kwargs before passing to the diffusers init.
        kwargs.pop("torch_dtype", None)
        _WanTransformer3DModel.__init__(self, **config.to_diffuser_dict())
        self.config: WanTransformer3DModelConfig = config
        self.config.tie_word_embeddings = False
        # Diffusers' constructor bypasses Transformers' post_init bookkeeping.
        self.all_tied_weights_keys = {}

        sp_processor = WanSPAttnProcessor(config)
        for block in self.blocks:
            block.attn1.set_processor(sp_processor)
            block.attn2.set_processor(sp_processor)

    def _init_weights(self, module):
        super()._init_weights(module)
        # FSDP2 materialization discards the values created in the Diffusers constructors.
        table = getattr(module, "scale_shift_table", None)
        if table is not None:
            torch.nn.init.normal_(table, std=table.shape[-1] ** -0.5)

    @property
    def config(self):
        return self._internal_dict

    @config.setter
    def config(self, value):
        self._internal_dict = value

    def forward(
        self,
        latents: torch.Tensor | list[torch.Tensor],
        hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.Tensor | list[torch.Tensor],
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        training_target: torch.Tensor | list[torch.Tensor],
        encoder_hidden_states_image: torch.Tensor | None = None,
        image_latents: torch.Tensor | list[torch.Tensor] | None = None,
        mask: torch.Tensor | list[torch.Tensor] | None = None,
        loss_start_frame: int | list[int] = 0,
        pack_samples: bool = False,
        batch_videos: bool = False,
    ):
        if not isinstance(hidden_states, list):
            latents = [latents]
            hidden_states = [hidden_states]
            timestep = [timestep]
            encoder_hidden_states = [encoder_hidden_states]
            training_target = [training_target]
            if image_latents is not None:
                image_latents = [image_latents]
            if mask is not None:
                mask = [mask]

        if not isinstance(loss_start_frame, list):
            loss_start_frame = [loss_start_frame] * len(hidden_states)
        if len(loss_start_frame) != len(hidden_states):
            raise ValueError("loss_start_frame must have one value per sample.")

        samples = [
            (
                hs,
                ts,
                enc_hs,
                encoder_hidden_states_image,
                image_latents[i] if image_latents is not None else None,
                mask[i] if mask is not None else None,
            )
            for i, (hs, ts, enc_hs) in enumerate(zip(hidden_states, timestep, encoder_hidden_states))
        ]
        if batch_videos and pack_samples:
            raise ValueError("Choose one layout per microbatch: dense video rows or sequence packing.")
        if batch_videos:
            predictions = _forward_wan_bucket(self, samples)
        elif pack_samples and len(samples) > 1:
            predictions = _forward_wan_pack(self, samples)
        else:
            predictions = [_WanTransformer3DModel.forward(self, *sample) for sample in samples]

        per_sample_losses = []
        for i, (prediction, target) in enumerate(zip(predictions, training_target)):
            if prediction.shape != target.shape:
                raise ValueError(
                    f"Wan prediction and target shapes must match, got {prediction.shape} and {target.shape}."
                )

            start = loss_start_frame[i]
            if not 0 <= start < prediction.shape[2]:
                raise ValueError("loss_start_frame must leave at least one target frame.")
            per_sample_loss = F.mse_loss(
                prediction[:, :, start:].float(), target[:, :, start:].float(), reduction="none"
            )
            per_sample_loss = per_sample_loss.reshape(per_sample_loss.shape[0], -1).mean(dim=1)
            per_sample_losses.append(per_sample_loss)

        loss = torch.cat(per_sample_losses).mean()
        return WanModelOutput(loss={"mse_loss": loss}, predictions=predictions)

    def save_pretrained(self, path, **kwargs):
        hf_config = copy.deepcopy(self.config)
        self.config = {
            **self.config.to_diffuser_dict(),
            "kvf_query_blocks": self.config.kvf_query_blocks,
            "ops_implementation": dict(self.config.ops_implementation),
        }
        try:
            _WanTransformer3DModel.save_pretrained(self, path, **kwargs)
        finally:
            self.config = hf_config

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return _WanTransformer3DModel.from_pretrained(path, **kwargs)


def apply_veomni_wan_transformer_patch() -> None:
    """Monkey-patch ``_WanTransformer3DModel.forward`` with Ulysses SP support.

    The patch is structurally identical to the original diffusers forward but
    inserts two SP operations:

    1. **Sequence slice** (with gradient scaling) after patchification – each SP
       rank processes a contiguous chunk of video tokens.
    2. **Sequence gather** before the output head – all ranks see the full output
       so that the loss is identical across SP ranks.

    Slicing only takes effect when ``sp_enabled``. Self-attn gathers inside the
    interned attention kernel. Cross-attn and image tokens pass ``skip_ulysses``.
    """
    _WanTransformer3DModel.forward = WanTransformer3DModel_forward
    WanTransformerBlock.forward = WanTransformerBlock_forward
    _WanTransformer3DModel._supports_flash_attn = True
    _WanTransformer3DModel._supports_flash_attn_2 = True
    logger.info_rank0("Applied VeOmni SP patch to WanTransformer3DModel.forward.")
