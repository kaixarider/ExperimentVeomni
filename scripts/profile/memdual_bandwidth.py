"""Calibrate and run the conditional NVLink and InfiniBand MemDual appendix."""

import csv
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from statistics import median
from uuid import uuid4


def ib_ports():
    ports = []
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        if (port / "link_layer").read_text().strip() == "InfiniBand" and (port / "state").read_text().startswith("4:"):
            ports.append(f"{port.parents[1].name}:{port.name}")
    return ports


def smi(*args):
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20)
        if result.returncode == 0:
            return result.stdout
    return None


def nvlink_mode():
    match = re.search(r"bandwidth mode:\s*(FULL|3QUARTER|HALF|MIN|OFF)\b", smi("nvlink", "-gBwMode") or "", re.I)
    return match[1].upper() if match else None


def idle_mode():
    if smi("--query-compute-apps=pid", "--format=csv,noheader") in ("", "\n"):
        return nvlink_mode()
    return None


def probe(gpus):
    # A system-wide mode applies to every GPU. Only use idle, fully NVLink-connected nodes.
    topology = re.sub(r"\x1b\[[0-9;]*m", "", smi("topo", "-m") or "")
    rows = [line.split() for line in topology.splitlines() if re.match(r"^GPU\d+\s", line)]
    nvlink = len(rows) >= gpus and all(
        cell == "X" or re.fullmatch(r"NV\d+", cell) for row in rows for cell in row[1 : 1 + len(rows)]
    )
    return {"nvlink_mode": idle_mode() if nvlink else None, "ib_ports": ib_ports()}


def host_command(peer, *args):
    command = [sys.executable, str(Path(__file__).resolve()), *args]
    if peer:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", peer, shlex.join(command)]
    return subprocess.check_output(command, text=True, timeout=40).strip()


def discover(nodes, peer, gpus):
    hosts = [None, peer] if peer else [None]
    if nodes == 2 and not peer:
        print("SKIP bandwidth appendix: two-node sweeps require --peer to coordinate controls on both hosts.")
        return {}
    try:
        inventory = [probe(gpus)]
        if peer:
            inventory.append(json.loads(host_command(peer, "probe", str(gpus))))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"SKIP bandwidth appendix: host capability query failed ({exc}).")
        return {}
    fabrics = {}
    if all(host["nvlink_mode"] == "FULL" for host in inventory):
        fabrics["nvlink"] = (hosts, ["FULL", "3QUARTER", "HALF"])
    else:
        print("SKIP NVLink: need idle NVLink-connected nodes with a readable FULL bandwidth mode.")
    rails = min(len(host["ib_ports"]) for host in inventory)
    if nodes == 2 and rails >= 2:
        fabrics["ib"] = (hosts, list(dict.fromkeys([rails, (rails + 1) // 2, 1])))
    else:
        print("SKIP IB: need two nodes with at least two active InfiniBand ports each.")
    return fabrics


def set_nvlink(peer, mode):
    return host_command(peer, "set", mode) == mode


def restore_nvlink(peer):
    if not set_nvlink(peer, "FULL"):
        raise RuntimeError(f"Could not restore FULL NVLink mode on {peer or 'localhost'}.")


@contextmanager
def level_options(link, hosts, level):
    if link == "ib":
        yield ["--ib-rails", str(level)]
        return
    with ExitStack() as cleanup:
        for host in hosts:
            if host_command(host, "mode") != "FULL":
                print(f"SKIP NVLink {level}: initial FULL mode is unavailable on {host or 'localhost'}.")
                yield None
                return
            if level != "FULL":
                # Register before the mutation so a failed readback also triggers recovery.
                cleanup.callback(restore_nvlink, host)
                if not set_nvlink(host, level):
                    print(f"SKIP NVLink {level}: driver did not apply the mode on {host or 'localhost'}.")
                    yield None
                    return
        yield []


def measure(link, output):
    import torch
    import torch.distributed as dist

    rank, local, size, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local), timeout=timedelta(seconds=90))
    try:
        # Simultaneous node-local all-to-alls or one cross-node exchange per local rank.
        groups = (
            [list(range(i, i + size)) for i in range(0, world, size)]
            if link == "nvlink"
            else [[i, i + size] for i in range(size)]
        )
        for ranks in groups:
            subgroup = dist.new_group(ranks, timeout=timedelta(seconds=90))
            if rank in ranks:
                group = subgroup
                peers = len(ranks)
        payload_bytes = (64 * 1024**2 // peers) * peers
        send = torch.zeros(payload_bytes, dtype=torch.uint8, device="cuda")
        recv = torch.empty_like(send)
        samples = []
        for trial in range(7):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                dist.all_to_all_single(recv, send, group=group)
            end.record()
            end.synchronize()
            elapsed = torch.tensor(start.elapsed_time(end), device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if trial >= 2:
                samples.append(10 * payload_bytes * (peers - 1) / peers / (elapsed.item() * 1e6))
        bindings = [None] * world
        dist.all_gather_object(
            bindings, (os.uname().nodename, os.environ.get("NCCL_IB_HCA"), os.environ.get("NVSHMEM_HCA_LIST"))
        )
        if rank == 0:
            output.write_text(
                json.dumps(
                    dict(
                        link=link,
                        host_port_filters=sorted(set(bindings)),
                        gpus_per_node=size,
                        payload_bytes=payload_bytes,
                        trials_GBps=samples,
                        median_GBps=median(samples),
                    ),
                    indent=2,
                )
                + "\n"
            )
    finally:
        dist.destroy_process_group()


def save_curves(root, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (root / "curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    workloads = defaultdict(lambda: defaultdict(list))
    for row in rows:
        case, _, budget = row["workload"].partition("/fixed_target/")
        label = f"{row['mode']} {budget}".strip()
        workloads[row["link"], case][label].append(row)
    for (link, case), series in workloads.items():
        if len({p["level"] for points in series.values() for p in points}) < 2:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for label, points in series.items():
            by_rate = defaultdict(list)
            for point in points:
                by_rate[point["effective_GBps"]].append(point)
            rates = sorted(by_rate)
            for ax, metric in zip(axes, ("e2e_ms_per_step", "samples_per_second")):
                values = [[p[metric] for p in by_rate[rate]] for rate in rates]
                centers = [median(v) for v in values]
                spread = ([c - min(v) for c, v in zip(centers, values)], [max(v) - c for c, v in zip(centers, values)])
                ax.errorbar(rates, centers, yerr=spread, fmt="o-", capsize=3, label=label)
        for ax, unit in zip(axes, ("Step time (ms)", "Throughput (samples/s)")):
            ax.set(xlabel=f"Effective {link} payload bandwidth (GB/s per GPU)", ylabel=unit)
        axes[1].legend(fontsize="small")
        fig.suptitle(case)
        fig.savefig(root / f"{link}-{case.replace('/', '-')}.png", dpi=160)
        plt.close(fig)


def calibrate(args, case, link, hosts, levels, root, launch):
    trials = {}
    config, _, cp, dp = case
    for level in levels:
        directory = root / link / str(level)
        with level_options(link, hosts, level) as options:
            if options is None:
                continue
            probe_dir = directory / f"calibration-cp{cp}-dp{dp}"
            try:
                launch(
                    args,
                    [(config, ("baseline",), cp, dp)],
                    probe_dir,
                    [*options, "--calibrate-link", link],
                )
            except subprocess.CalledProcessError as exc:
                print(f"SKIP {link} {level} CP{cp}/DP{dp}: calibration failed (exit {exc.returncode}).")
                continue
            result = probe_dir / config.parent.relative_to(args.out_dir) / "calibration.json"
            trials[level] = sorted(json.loads(result.read_text())["trials_GBps"])

    rates = {}
    last = None
    for level in levels:
        if level not in trials:
            continue
        values = trials[level]
        rate = median(values)
        # Require a 5% median drop and disjoint central three of the five trials.
        if last is None or (rate < 0.95 * rates[last] and values[-2] < trials[last][1]):
            rates[level] = rate
            last = level
    if levels[0] not in rates or len(rates) < 2:
        print(f"SKIP {link} CP{cp}/DP{dp}: insufficient distinct calibrated points {trials}.")
        return {}
    print(f"{link} CP{cp}/DP{dp} effective GB/s per GPU: {rates}", flush=True)
    return rates


def new_run_directory(parent):
    root = parent / f"bandwidth-{uuid4().hex[:12]}"
    root.mkdir(parents=True)
    return root


def run_sweep(args, configs, fabrics, launch):
    if not fabrics:
        return
    root = args.out_dir.parent if args.bandwidth_only else new_run_directory(args.out_dir)
    print(f"Bandwidth calibration and runs: {root}", flush=True)
    # Each distinct rank placement gets its own calibration, including the extra CP runs.
    placements = defaultdict(list)
    for config in configs:
        placements[config[2:]].append(config)
    rows = []

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for link, (hosts, levels) in fabrics.items():
            for (cp, dp), cases in placements.items():
                rates = calibrate(args, cases[0], link, hosts, levels, root, launch)
                for repeat in range(1, args.bandwidth_repeats + 1):
                    for level in rates if repeat % 2 else reversed(rates):
                        directory = root / link / str(level) / f"repeat-{repeat}"
                        with level_options(link, hosts, level) as options:
                            if options is None:
                                continue
                            launch(args, cases, directory, options)
                        for config, modes, _, _ in cases:
                            workload = config.parent.relative_to(args.out_dir)
                            for mode in modes:
                                result = json.loads((directory / workload / f"{mode}.json").read_text())
                                rows.append(
                                    dict(
                                        link=link,
                                        repeat=repeat,
                                        level=level,
                                        effective_GBps=rates[level],
                                        cp=cp,
                                        dp=dp,
                                        workload=str(workload),
                                        mode=mode,
                                        e2e_ms_per_step=result["e2e_ms_per_step"],
                                        samples_per_second=result["samples_per_second"],
                                    )
                                )
        if rows:
            save_curves(root, rows)
            print(f"Bandwidth curves: {root}")
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    action, *values = sys.argv[1:]
    if action == "probe":
        print(json.dumps(probe(int(values[0]))))
    elif action == "verify-nvlink":
        if probe(int(values[0]))["nvlink_mode"] not in ("FULL", "3QUARTER", "HALF"):
            sys.exit("NVLink calibration requires an active NVLink fabric and a verified bandwidth mode.")
    elif action == "ports":
        count = int(values[0])
        ports = ib_ports()
        if not 1 <= count <= len(ports):
            sys.exit(f"Cannot select {count} active InfiniBand ports from {ports}")
        print(",".join(ports[:count]))
    elif action == "measure":
        measure(values[0], Path(values[1]))
    elif action == "mode":
        print(idle_mode())
    elif action == "set":
        if nvlink_mode() != values[0]:
            smi("nvlink", "-sBwMode", values[0])
        print(nvlink_mode())
