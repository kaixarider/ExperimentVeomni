"""Compare the KVF row pipeline against dense attention on two NVIDIA GPUs."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.models.tiny_configs import tiny_wan_t2v_config
from veomni.distributed.sequence_parallel.ulysses import start_ulysses_exchange
from veomni.models import get_model_class
from veomni.ops import VeomniOp
from veomni.ops.kernels.attention.kvf import dense_flash_attention
from veomni.ops.kernels.attention.kvf_nvshmem import close_nvshmem_kvf
from veomni.utils.import_utils import is_package_available


def _check_kvf(rank, store, backend):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=store, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        op = VeomniOp("attention", "ulysses_kvf", backend)
        for batch, length, heads, head_dim, blocks, dtype, lengths in (
            (2, 32, 4, 64, 1, torch.bfloat16, None),
            (2, 29, 4, 64, 3, torch.bfloat16, None),
            (1, 1, 4, 64, 4, torch.bfloat16, None),
            (3, 17, 6, 7, 2, torch.float16, None),
            (2, 31, 4, 97, 3, torch.bfloat16, None),
            (1, 13, 2, 255, 3, torch.float16, None),
            # Mixed rows exercise the first-block local/remote merge and a shard with no valid keys.
            (2, 29, 4, 64, 3, torch.bfloat16, (25, 29)),
            (3, 17, 6, 7, 2, torch.float16, (2, 13, 17)),
        ):
            shard_size = (length + 1) // 2
            start = rank * shard_size
            torch.manual_seed(72)
            reference = [
                torch.randn(batch, length, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
                for _ in range(3)
            ]
            inputs = [
                F.pad(x.detach(), (0, 0, 0, 0, 0, 2 * shard_size - length))[:, start : start + shard_size]
                .contiguous()
                .requires_grad_()
                for x in reference
            ]
            doutput = torch.randn_like(reference[0])
            local_grad = F.pad(doutput, (0, 0, 0, 0, 0, 2 * shard_size - length))[:, start : start + shard_size]
            query, key, value = inputs
            output = op(
                query,
                key,
                value,
                key_wait=start_ulysses_exchange(key, group),
                value_wait=start_ulysses_exchange(value, group),
                length=length,
                lengths=lengths,
                blocks=blocks,
                group=group,
            )
            mask = None
            if lengths is not None:
                mask = torch.arange(length, device=device) < torch.tensor(lengths, device=device)[:, None]
                mask = mask[:, None, None, :]
            expected = F.scaled_dot_product_attention(
                *(x.transpose(1, 2).float() for x in reference), attn_mask=mask
            ).transpose(1, 2)
            expected.backward(doutput.float())
            output.backward(local_grad)
            stop = min(start + shard_size, length)
            torch.testing.assert_close(
                output[:, : stop - start].float(), expected[:, start:stop], atol=0.012, rtol=0.025
            )
            for actual_input, ref_input in zip(inputs, reference):
                padded = F.pad(ref_input.grad, (0, 0, 0, 0, 0, 2 * shard_size - length))
                torch.testing.assert_close(
                    actual_input.grad, padded[:, start : start + shard_size], atol=0.025, rtol=0.04
                )
        close_nvshmem_kvf()
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2))
@pytest.mark.skipif(
    torch.version.hip is not None or runner_device_count() < 2 or not dist.is_nccl_available(),
    reason="KVF requires two NCCL-enabled NVIDIA GPUs",
)
@pytest.mark.parametrize("backend", ("nccl", "nvshmem"))
def test_kvf_output_and_qkv_gradient_parity(tmp_path, backend):
    if backend == "nvshmem" and not all(is_package_available(name) for name in ("nvshmem", "cuda.core")):
        pytest.skip("Hybrid KVF requires NVSHMEM4Py and CUDA Python.")
    if torch.cuda.device_count() < 2 or any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(2)):
        pytest.skip("Requires 2 visible NVIDIA SM80+ GPUs.")
    mp.spawn(_check_kvf, args=((tmp_path / backend).as_uri(), backend), nprocs=2)


def _check_kvf_single_head_per_rank(rank, store, backend):
    """Exercise CP_SIZE == HEAD_SIZE (1 head/rank) with prime length and non-divisible Q-block counts."""
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=store, rank=rank, world_size=4)
    try:
        group = dist.group.WORLD
        op = VeomniOp("attention", "ulysses_kvf", backend)
        for batch, length, heads, head_dim, blocks, lengths in (
            (2, 23, 4, 64, 5, None),
            (2, 23, 4, 64, 7, None),
            (3, 23, 4, 48, 5, (5, 14, 23)),
        ):
            shard_size = (length + 3) // 4
            start = rank * shard_size
            torch.manual_seed(107 + blocks)
            reference = [
                torch.randn(batch, length, heads, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
                for _ in range(3)
            ]
            inputs = [
                F.pad(x.detach(), (0, 0, 0, 0, 0, 4 * shard_size - length))[:, start : start + shard_size]
                .contiguous()
                .requires_grad_()
                for x in reference
            ]
            doutput = torch.randn_like(reference[0])
            local_grad = F.pad(doutput, (0, 0, 0, 0, 0, 4 * shard_size - length))[:, start : start + shard_size]
            query, key, value = inputs
            output = op(
                query,
                key,
                value,
                key_wait=start_ulysses_exchange(key, group),
                value_wait=start_ulysses_exchange(value, group),
                length=length,
                lengths=lengths,
                blocks=blocks,
                group=group,
            )
            mask = None
            if lengths is not None:
                mask = (torch.arange(length, device=device) < torch.tensor(lengths, device=device)[:, None])[
                    :, None, None, :
                ]
            expected = F.scaled_dot_product_attention(
                *(x.transpose(1, 2).float() for x in reference), attn_mask=mask
            ).transpose(1, 2)
            expected.backward(doutput.float())
            output.backward(local_grad)
            stop = min(start + shard_size, length)
            if stop > start:
                torch.testing.assert_close(
                    output[:, : stop - start].float(), expected[:, start:stop], atol=0.012, rtol=0.025
                )
            for actual_input, ref_input in zip(inputs, reference, strict=True):
                padded = F.pad(ref_input.grad, (0, 0, 0, 0, 0, 4 * shard_size - length))
                torch.testing.assert_close(
                    actual_input.grad, padded[:, start : start + shard_size], atol=0.025, rtol=0.04
                )
        close_nvshmem_kvf()
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4))
@pytest.mark.skipif(
    torch.version.hip is not None or runner_device_count() < 4 or not dist.is_nccl_available(),
    reason="4-rank CP==HEAD_SIZE KVF check requires four NCCL-enabled NVIDIA GPUs",
)
@pytest.mark.parametrize("backend", ("nccl", "nvshmem"))
def test_kvf_arbitrary_blocks_when_cp_equals_head_count(tmp_path, backend):
    if backend == "nvshmem" and not all(is_package_available(name) for name in ("nvshmem", "cuda.core")):
        pytest.skip("Hybrid KVF requires NVSHMEM4Py and CUDA Python.")
    if torch.cuda.device_count() < 4 or any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(4)):
        pytest.skip("Requires 4 visible NVIDIA SM80+ GPUs.")
    mp.spawn(_check_kvf_single_head_per_rank, args=((tmp_path / f"cp4_{backend}").as_uri(), backend), nprocs=4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8,
    reason="ATen FlashAttention requires an NVIDIA SM80+ GPU",
)
def test_dense_flash_attention_parity_and_kernel_dispatch():
    device = torch.device("cuda", 0)
    for batch, width, heads, head_dim, dtype, lengths in (
        (2, 24, 4, 64, torch.bfloat16, None),
        (3, 19, 4, 64, torch.bfloat16, (7, 13, 19)),
        (2, 17, 4, 37, torch.float16, (9, 17)),
    ):
        torch.manual_seed(19)
        ref = [torch.randn(batch, width, heads, head_dim, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
        inp = [x.detach().clone().requires_grad_() for x in ref]
        dout = torch.randn_like(ref[0])
        actual = dense_flash_attention(*inp, lengths=lengths)
        actual.backward(dout)

        mask = None
        if lengths is not None:
            mask = (torch.arange(width, device=device) < torch.tensor(lengths, device=device)[:, None])[:, None, None, :]
        expected = F.scaled_dot_product_attention(*(x.transpose(1, 2).float() for x in ref), attn_mask=mask).transpose(1, 2)
        expected.backward(dout.float())

        if lengths is None:
            torch.testing.assert_close(actual.float(), expected, atol=0.012, rtol=0.025)
        else:
            for row, valid in enumerate(lengths):
                torch.testing.assert_close(actual[row, :valid].float(), expected[row, :valid], atol=0.012, rtol=0.025)
        for a, r in zip(inp, ref, strict=True):
            if lengths is None:
                torch.testing.assert_close(a.grad.float(), r.grad.float(), atol=0.025, rtol=0.04)
            else:
                for row, valid in enumerate(lengths):
                    torch.testing.assert_close(a.grad[row, :valid].float(), r.grad[row, :valid].float(), atol=0.025, rtol=0.04)

    config = tiny_wan_t2v_config(num_layers=1, attention_head_dim=32, kvf_query_blocks=0)
    config._set_ops_implementation({"attn_implementation": "veomni_sdpa"})
    model = get_model_class(config)(config).to(device, torch.bfloat16)
    samples = [
        (
            torch.randn(1, 4, frames, 2, 4, device=device, dtype=torch.bfloat16),
            torch.tensor([10], device=device),
            torch.randn(1, 5, 32, device=device, dtype=torch.bfloat16),
            torch.randn(1, 4, frames, 2, 4, device=device, dtype=torch.bfloat16),
        )
        for frames in (3, 1)
    ]
    hidden, steps, ctx, targets = map(list, zip(*samples, strict=True))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        out = model(
            latents=None,
            hidden_states=hidden,
            timestep=steps,
            encoder_hidden_states=ctx,
            training_target=targets,
            batch_videos=True,
        )
        out.loss["mse_loss"].backward()
    kernels = [event.key.lower() for event in prof.key_averages()]
    assert any("flash_fwd_kernel" in name for name in kernels)
    assert any("flash_bwd" in name for name in kernels)
    assert not any("fmha_cutlass" in name for name in kernels)
