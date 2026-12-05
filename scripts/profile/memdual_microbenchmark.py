"""Measure NCCL and native NVSHMEM on identical P2P and All-to-All traffic."""

import argparse
import json
import os
import socket
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist


MESSAGE_MIB = (32, 64)
WARMUPS, TRIALS, EXCHANGES = 2, 5, 10


def traffic_groups(link, local_size, world, dp):
    if link == "ib":
        if world != 2 * local_size or local_size % dp:
            raise ValueError("IB calibration needs two equal nodes and evenly placed CP groups.")
        width = local_size // dp
        return [
            [node * local_size + replica * width + i for node in range(2) for i in range(width)]
            for replica in range(dp)
        ]
    if local_size < 2:
        raise ValueError("Intra-node calibration requires at least two GPUs per node.")
    return [list(range(base, base + local_size)) for base in range(0, world, local_size)]


def timed(exchange, outgoing):
    samples = []
    for trial in range(WARMUPS + TRIALS):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(EXCHANGES):
            exchange()
        end.record()
        end.synchronize()
        elapsed = torch.tensor(start.elapsed_time(end), device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if trial >= WARMUPS:
            samples.append(8 * EXCHANGES * outgoing / (elapsed.item() * 1e6))
    return {"outgoing_bytes_per_gpu": outgoing, "trials_Gbit_s": samples, "median_Gbit_s": median(samples)}


def nccl_operations(send, recv, group, dest, source):
    ops = [dist.P2POp(dist.isend, send, dest, group), dist.P2POp(dist.irecv, recv, source, group)]

    def exchange():
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    return {"p2p": exchange, "alltoall": partial(dist.all_to_all_single, recv, send, group=group)}


def nvshmem_operations(send, recv, signal, dest, chunk):
    from nvshmem import bindings, core

    stream = torch.cuda.current_stream().cuda_stream
    sequence = 0

    def exchange():
        nonlocal sequence
        sequence += 1
        bindings.putmem_signal_on_stream(
            recv.data_ptr(),
            send.data_ptr(),
            send.numel(),
            signal.data_ptr(),
            sequence,
            int(core.SignalOp.SIGNAL_SET),
            dest,
            stream,
        )
        bindings.signal_wait_until_on_stream(signal.data_ptr(), int(core.ComparisonType.CMP_GE), sequence, stream)
        bindings.quiet_on_stream(stream)

    def alltoall():
        status = bindings.uint8_alltoall_on_stream(
            bindings.Team_id.TEAM_WORLD, recv.data_ptr(), send.data_ptr(), chunk, stream
        )
        if status:
            raise RuntimeError(f"NVSHMEM All-to-All returned {status}")

    return {"p2p": exchange, "alltoall": alltoall}


def symmetric_buffer(buffers, interop, elements, dtype):
    tensor = interop.tensor((elements,), dtype=dtype)
    buffers.callback(interop.free_tensor, tensor)
    return tensor


def measure(link, dp, output):
    # NVSHMEM collectives can delegate to NCCL. This experiment needs independent implementations.
    os.environ["NVSHMEM_DISABLE_NCCL"] = "1"
    import nvshmem
    from cuda import core as cuda_core
    from nvshmem import core
    from nvshmem.core.interop import torch as interop

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        rank = dist.get_rank()
        local_size = int(os.environ["LOCAL_WORLD_SIZE"])
        groups = traffic_groups(link, local_size, dist.get_world_size(), dp)
        for ranks in groups:
            subgroup = dist.new_group(ranks, timeout=timedelta(seconds=90))
            if rank in ranks:
                group, members = subgroup, ranks
        pe, count = members.index(rank), len(members)
        hop = count // 2 if link == "ib" else 1
        dest, source = (pe + hop) % count, (pe - hop) % count
        device_type = getattr(cuda_core, "Device", None)
        if device_type is None:
            from cuda.core.experimental import Device as device_type
        nv_device = device_type(device.index)
        nv_device.set_current()
        uid = [core.get_unique_id() if pe == 0 else None]
        dist.broadcast_object_list(uid, src=members[0], group=group)
        core.init(device=nv_device, uid=uid[0], rank=pe, nranks=count, initializer_method="uid")
        cleanup.callback(core.finalize)
        results = {}
        for mib in MESSAGE_MIB:
            chunk = (mib * 1024**2) // count
            nbytes = chunk * count
            for library in ("nccl", "nvshmem"):
                with ExitStack() as buffers:
                    if library == "nccl":
                        send = torch.empty(nbytes, dtype=torch.uint8, device=device)
                        recv = torch.empty_like(send)
                        ops = nccl_operations(send, recv, group, members[dest], members[source])
                    else:
                        send = symmetric_buffer(buffers, interop, nbytes, torch.uint8)
                        recv = symmetric_buffer(buffers, interop, nbytes, torch.uint8)
                        signal = symmetric_buffer(buffers, interop, 1, torch.int64)
                        signal.zero_()
                        ops = nvshmem_operations(send, recv, signal, dest, chunk)

                    for op, exchange in ops.items():
                        for i, block in enumerate(send.view(count, chunk)):
                            block.fill_((pe * count + i) % 251)
                        recv.fill_(255)
                        torch.cuda.synchronize()
                        dist.barrier()

                        exchange()
                        # Verify the complete received message before timing it.
                        expected = [
                            (source * count + i if op == "p2p" else i * count + pe) % 251 for i in range(count)
                        ]
                        expected = torch.tensor(expected, dtype=torch.uint8, device=device)[:, None]
                        correct = (recv.view(count, chunk) == expected).all().int()
                        dist.all_reduce(correct, op=dist.ReduceOp.MIN)
                        if not correct.item():
                            raise RuntimeError(f"{library} {op} payload verification failed")
                        outgoing = nbytes if op == "p2p" else chunk * (count // 2 if link == "ib" else count - 1)
                        result = timed(exchange, outgoing)
                        results.setdefault(f"{op}_{mib}MiB", {})[library] = result
                        if rank == 0:
                            print(f"{link} {op} {mib} MiB {library}: {result}", flush=True)
        placement = [None] * dist.get_world_size()
        dist.all_gather_object(
            placement,
            dict(
                host=socket.gethostname(),
                gpu=torch.cuda.get_device_name(),
                device=str(torch.cuda.get_device_properties(device).uuid),
                nccl_hca=os.getenv("NCCL_IB_HCA"),
                nvshmem_hca=os.getenv("NVSHMEM_HCA_LIST"),
            ),
        )
        if rank == 0:
            payload = dict(
                link=link,
                rank_groups=groups,
                rank_placement=placement,
                torch=torch.__version__,
                nccl_version=torch.cuda.nccl.version(),
                nvshmem4py=nvshmem.__version__,
                cuda=torch.version.cuda,
                nvshmem_disable_nccl=True,
                warmups=WARMUPS,
                trials=TRIALS,
                exchanges_per_trial=EXCHANGES,
                measurements=results,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link", choices=("local", "nvlink", "ib"), required=True)
    parser.add_argument("--dp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.link, args.dp, args.output)
