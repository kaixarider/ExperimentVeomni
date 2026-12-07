"""Calibrate and run the conditional NVLink and InfiniBand MemDual appendix."""

import csv
import json
import math
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager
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
        fabrics["ib"] = (hosts, list(dict.fromkeys(["all", (rails + 1) // 2, 1])))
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
        label = f"Fixed Target ({budget})" if budget else row["mode"]
        workloads[row["link"], case][label].append(row)
    for (link, case), series in workloads.items():
        if len({p["level"] for points in series.values() for p in points}) < 2:
            continue
        cohorts = {(p.get("workload_digest"), p.get("samples")) for points in series.values() for p in points}
        full = any(digest is not None for digest, _ in cohorts)
        if full and (
            len(cohorts) != 1 or any(p.get("makespan_seconds") is None for points in series.values() for p in points)
        ):
            raise ValueError(f"Inconsistent makespan workloads for {link}/{case}.")
        metric = ("makespan_seconds", "Makespan (s)") if full else ("e2e_ms_per_step", "Step time (ms)")
        metrics = (metric, ("samples_per_second", "Throughput (samples/s)"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for label, points in series.items():
            by_level = defaultdict(list)
            for point in points:
                by_level[point["level"]].append(point)
            buckets = sorted(by_level.values(), key=lambda bucket: median(p["effective_GBps"] for p in bucket))
            rates = [median(p["effective_GBps"] for p in bucket) for bucket in buckets]
            for ax, (key, _) in zip(axes, metrics):
                values = [[p[key] for p in bucket] for bucket in buckets]
                centers = [median(v) for v in values]
                spread = ([c - min(v) for c, v in zip(centers, values)], [max(v) - c for c, v in zip(centers, values)])
                ax.errorbar(rates, centers, yerr=spread, fmt="o-", capsize=3, label=label)
        for ax, (_, unit) in zip(axes, metrics):
            ax.set(xlabel=f"NCCL {link} All-to-All (GB/s per GPU)", ylabel=unit)
        axes[1].legend(fontsize="small")
        fig.suptitle(case)
        fig.savefig(root / f"{link}-{case.replace('/', '-')}.png", dpi=160)
        plt.close(fig)


LIBRARIES = ("nccl", "nvshmem")
CASES = ("p2p_32MiB", "alltoall_32MiB", "p2p_64MiB", "alltoall_64MiB")
TOLERANCE = 0.10


def check_bandwidth(measurements, *, restricted, previous=None, same_level=None):
    """Return a specific rejection reason, or an empty string for a valid point."""
    for case in CASES:
        rates = []
        for library in LIBRARIES:
            samples = sorted(measurements[case][library]["trials_Gbit_s"])
            if len(samples) != 5 or not all(math.isfinite(v) and v > 0 for v in samples):
                return f"{library} {case}: invalid trial data"
            rate = median(samples)
            if max(abs(v / rate - 1) for v in samples) > TOLERANCE:
                return f"{library} {case}: unstable trials"
            if previous is not None:
                faster = sorted(previous[case][library]["trials_Gbit_s"])
                if rate >= 0.95 * median(faster) or samples[-2] >= faster[1]:
                    return f"{library} {case}: no distinct bandwidth drop"
            if same_level is not None:
                prior = same_level[case][library]["median_Gbit_s"]
                if max(rate, prior) > (1 + TOLERANCE) * min(rate, prior):
                    return f"{library} {case}: bandwidth drifted since the initial calibration"
            if restricted and case.endswith("_64MiB"):
                smaller = measurements[case.replace("64MiB", "32MiB")][library]["median_Gbit_s"]
                if max(rate, smaller) > (1 + TOLERANCE) * min(rate, smaller):
                    return f"{library} {case}: 32 and 64 MiB have not reached a common plateau"
            rates.append(rate)
        if restricted and max(rates) > (1 + TOLERANCE) * min(rates):
            return f"{case}: NCCL and NVSHMEM medians differ by more than 10%"
    return ""


def record_setting(root, link, level, cp, dp, stage, reason, measurements, artifact):
    settings = root / "experiment-settings.md"
    with settings.open("a") as stream:
        if stream.tell() == 0:
            stream.write(
                "# Effective bandwidth before and after throttling\n\n"
                "Decimal Gbit/s of outgoing fabric payload per GPU. Each cell gives the median of five "
                "trials of ten exchanges, after two warmups. Raw samples, placement, HCA filters and "
                "software versions are in the linked JSON. Native NVSHMEM collectives run with NCCL "
                "delegation disabled. Each trial must be within 10% of its median. Restricted points "
                "require matching library medians (larger/smaller ≤ 1.10) for both patterns and sizes, "
                "a 32–64 MiB plateau within the same tolerance for each pattern, "
                "and a >5% drop with disjoint middle-three trials in both libraries. Reapplied settings "
                "are checked again immediately before training.\n"
            )
        condition = "unthrottled reference" if level in ("FULL", "all") else "restricted"
        stream.write(f"\n## {link} {level}, {condition}, CP {cp}, DP {dp}, {stage}\n\n")
        if reason:
            status = f"SKIP — {reason}"
        else:
            status = "REFERENCE (native bandwidth)" if condition == "unthrottled reference" else "PASS"
        print(f"{link} {level} CP{cp}/DP{dp} {stage}: {status}", flush=True)
        stream.write(status + "\n")
        if measurements:
            stream.write(
                "\n| Operation / payload | NCCL (Gbit/s) | NVSHMEM (Gbit/s) | Larger / smaller |\n"
                "| --- | ---: | ---: | ---: |\n"
            )
            for case in CASES:
                a, b = (measurements[case][lib]["median_Gbit_s"] for lib in LIBRARIES)
                ratio = f"{max(a, b) / min(a, b):.3f}" if min(a, b) > 0 else "undefined"
                stream.write(f"| {case} | {a:.3f} | {b:.3f} | {ratio} |\n")
        if artifact:
            stream.write(f"\n[Calibration evidence]({artifact.relative_to(root)})\n")


def validate_setting(
    args, case, root, stage, link, level, options, launch, *, restricted, previous=None, same_level=None
):
    config, _, cp, dp = case
    probe_dir = root / link / str(level) / stage / f"calibration-cp{cp}-dp{dp}"
    logs = probe_dir / config.parent.relative_to(args.out_dir)
    measurements, artifact = None, None
    if options is None:
        reason = "hardware setting unavailable"
    else:
        try:
            launch(args, [(config, ("baseline",), cp, dp)], probe_dir, [*options, "--calibrate-link", link])
            artifact = logs / "calibration.json"
            measurements = json.loads(artifact.read_text())["measurements"]
            reason = check_bandwidth(measurements, restricted=restricted, previous=previous, same_level=same_level)
        except subprocess.CalledProcessError as exc:
            reason = f"microbenchmark failed (exit {exc.returncode})"
            log = logs / "calibration.node0.log"
            artifact = log if log.is_file() else None
    record_setting(root, link, level, cp, dp, stage, reason, measurements, artifact)
    return None if reason else measurements


def new_run_directory(parent):
    root = parent / f"bandwidth-{uuid4().hex[:12]}"
    root.mkdir(parents=True)
    return root


def run_sweep(args, configs, fabrics, launch, select_cases=None):
    if not fabrics:
        return
    root = args.out_dir.parent if args.bandwidth_only else new_run_directory(args.out_dir)
    print(f"Bandwidth calibration and runs: {root}", flush=True)
    # Each distinct rank placement gets its own calibration, including the extra CP runs.
    placements = defaultdict(list)
    for config in configs:
        placements[config[2:]].append(config)
    rows = []
    selected = {}

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for link, (hosts, levels) in fabrics.items():
            for (cp, dp), cases in placements.items():
                # Establish a native reference before attempting any hardware mutation on this placement.
                reference = levels[0]
                initial, faster = {}, {}
                for level in levels:
                    with level_options(link, hosts, level) as options:
                        prior = next(reversed(initial.values()), None)
                        point = validate_setting(
                            args,
                            cases[0],
                            root,
                            "preflight",
                            link,
                            level,
                            options,
                            launch,
                            restricted=level != reference,
                            previous=prior,
                        )
                    if point is not None:
                        initial[level], faster[level] = point, prior
                    elif level == reference:
                        break
                if len(initial) < 2:
                    continue

                # All link controls have been restored after preflight. For a standalone
                # appendix, tune once at native bandwidth only after a fabric qualifies.
                if select_cases is not None:
                    if (cp, dp) not in selected:
                        selected[cp, dp] = select_cases(args, cases)
                    cases = selected[cp, dp]
                for repeat in range(1, args.bandwidth_repeats + 1):
                    for level in initial if repeat % 2 else reversed(initial):
                        stage = f"repeat-{repeat}"
                        directory = root / link / str(level) / stage
                        with level_options(link, hosts, level) as options:
                            point = validate_setting(
                                args,
                                cases[0],
                                root,
                                stage,
                                link,
                                level,
                                options,
                                launch,
                                restricted=level != reference,
                                previous=faster[level],
                                same_level=initial[level],
                            )
                            if point is None:
                                continue
                            launch(args, cases, directory, options)
                        for config, modes, _, _ in cases:
                            workload = config.parent.relative_to(args.out_dir)
                            for mode in modes:
                                result = json.loads((directory / workload / f"{mode}.json").read_text())
                                if result.get("video_execution") != "dense_rows":
                                    raise ValueError(f"Expected dense video execution for {workload}/{mode}.")
                                rows.append(
                                    dict(
                                        link=link,
                                        repeat=repeat,
                                        level=level,
                                        effective_GBps=point["alltoall_64MiB"]["nccl"]["median_Gbit_s"] / 8,
                                        **{
                                            f"{lib}_{op}_Gbit_s": point[f"{op}_64MiB"][lib]["median_Gbit_s"]
                                            for lib in LIBRARIES
                                            for op in ("p2p", "alltoall")
                                        },
                                        calibration=str(
                                            (
                                                directory
                                                / f"calibration-cp{cp}-dp{dp}"
                                                / cases[0][0].parent.relative_to(args.out_dir)
                                                / "calibration.json"
                                            ).relative_to(root)
                                        ),
                                        cp=cp,
                                        dp=dp,
                                        workload=str(workload),
                                        mode=mode,
                                        video_execution=result["video_execution"],
                                        makespan_seconds=result.get("makespan_seconds"),
                                        workload_digest=result.get("workload_digest"),
                                        samples=result["samples"],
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
        ports = ib_ports()
        count = len(ports) if values[0] == "all" else int(values[0])
        if not 1 <= count <= len(ports):
            sys.exit(f"Cannot select {count} active InfiniBand ports from {ports}")
        print(",".join(ports[:count]))
    elif action == "mode":
        print(idle_mode())
    elif action == "set":
        if nvlink_mode() != values[0]:
            smi("nvlink", "-sBwMode", values[0])
        print(nvlink_mode())
