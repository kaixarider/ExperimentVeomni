"""Calibrate and run the user-space InfiniBand MemDual bandwidth sweep."""

import csv
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from uuid import uuid4


LIBRARIES = ("nccl", "nvshmem")
CASES = ("p2p_32MiB", "alltoall_32MiB", "p2p_64MiB", "alltoall_64MiB")
RAIL_TOLERANCE = 0.10
CONTENTION_TOLERANCE = 0.15
CONTENTION_BASE_PORT = 18515
MAX_GBPS_PER_STREAM = 150


@dataclass(frozen=True)
class IBLevel:
    """One user-space InfiniBand operating point (rail count + optional CPU RDMA contention)."""

    label: str
    rails: str
    contend_gbps: int = 0
    restricted: bool = True

    @property
    def tolerance(self) -> float:
        return CONTENTION_TOLERANCE if self.contend_gbps > 0 else RAIL_TOLERANCE


def _parse_rate_gbps(port_dir: Path) -> float:
    rate_file = port_dir / "rate"
    if rate_file.is_file():
        match = re.search(r"(\d+(?:\.\d+)?)\s*Gb/sec", rate_file.read_text(), re.I)
        if match:
            return float(match.group(1))
    return 200.0


def ib_port_inventory() -> list[dict]:
    ports = []
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        try:
            layer = (port / "link_layer").read_text().strip()
            state = (port / "state").read_text().strip()
        except OSError:
            continue
        if layer == "InfiniBand" and state.startswith("4:"):
            ports.append(
                {
                    "name": f"{port.parents[1].name}:{port.name}",
                    "rate_gbps": _parse_rate_gbps(port),
                }
            )
    return ports


def ib_ports() -> list[str]:
    return [entry["name"] for entry in ib_port_inventory()]


def find_ib_write_bw() -> str | None:
    extra_path = f"{os.environ.get('PATH', '')}:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/mellanox/perftest/bin"
    return shutil.which("ib_write_bw", path=extra_path)


def probe() -> dict:
    inventory = ib_port_inventory()
    contender = find_ib_write_bw()
    return {
        "ib_ports": [entry["name"] for entry in inventory],
        "ib_rates_gbps": [entry["rate_gbps"] for entry in inventory],
        "ib_write_bw": bool(contender),
        "ib_write_bw_bin": contender,
    }


def host_command(peer, *args):
    command = [sys.executable, str(Path(__file__).resolve()), *args]
    if peer:
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", peer, shlex.join(command)]
    return subprocess.check_output(command, text=True, timeout=40).strip()


def build_ib_levels(inventory: list[dict], contention_gbps: list[int] | None = None) -> list[IBLevel]:
    """Plan user-space IB levels from active rail counts and optional CPU RDMA contention."""
    rails = min(len(host["ib_ports"]) for host in inventory)
    if rails < 1:
        return []
    has_contender = all(host.get("ib_write_bw", False) for host in inventory)
    first_rate = min(host["ib_rates_gbps"][0] for host in inventory if host.get("ib_rates_gbps"))

    if contention_gbps:
        if not has_contender:
            return []
        levels = [IBLevel("1-rail", "1", 0, restricted=False)]
        for rate in sorted({int(v) for v in contention_gbps if int(v) > 0}):
            levels.append(IBLevel(f"1-rail-contend-{rate}Gbps", "1", rate, restricted=True))
        return levels

    if rails >= 4:
        half = rails // 2
        quarter = max(2, rails // 4)
        levels = [
            IBLevel("all", "all", 0, restricted=False),
            IBLevel(f"{half}-rails", str(half), 0, restricted=True),
        ]
        if quarter < half:
            levels.append(IBLevel(f"{quarter}-rails", str(quarter), 0, restricted=True))
        levels.append(IBLevel("1-rail", "1", 0, restricted=True))
        if len(levels) < 4 and has_contender:
            mid = max(10, round(0.50 * first_rate))
            levels.append(IBLevel(f"1-rail-contend-{mid}Gbps", "1", mid, restricted=True))
        return levels

    if rails == 3:
        levels = [
            IBLevel("all", "all", 0, restricted=False),
            IBLevel("2-rails", "2", 0, restricted=True),
            IBLevel("1-rail", "1", 0, restricted=True),
        ]
        if has_contender:
            mid = max(10, round(0.50 * first_rate))
            levels.append(IBLevel(f"1-rail-contend-{mid}Gbps", "1", mid, restricted=True))
        return levels

    if rails == 2:
        levels = [IBLevel("all", "all", 0, restricted=False), IBLevel("1-rail", "1", 0, restricted=True)]
        if has_contender:
            r1 = max(10, round(0.35 * first_rate))
            r2 = max(r1 + 10, round(0.65 * first_rate))
            levels.append(IBLevel(f"1-rail-contend-{r1}Gbps", "1", r1, restricted=True))
            levels.append(IBLevel(f"1-rail-contend-{r2}Gbps", "1", r2, restricted=True))
        return levels

    # Single active IB NIC per node: step down available bandwidth via 3 user-space CPU RDMA contention tiers (4 points total).
    if not has_contender:
        return []
    r1 = max(10, round(0.25 * first_rate))
    r2 = max(r1 + 10, round(0.50 * first_rate))
    r3 = max(r2 + 10, round(0.75 * first_rate))
    return [
        IBLevel("unthrottled", "1", 0, restricted=False),
        IBLevel(f"contend-{r1}Gbps", "1", r1, restricted=True),
        IBLevel(f"contend-{r2}Gbps", "1", r2, restricted=True),
        IBLevel(f"contend-{r3}Gbps", "1", r3, restricted=True),
    ]


def discover(nodes, peer, gpus=8, *, master_addr=None, contention_gbps=None):
    del gpus  # Intra-node NVLink throttling is disabled; only cross-node IB is used.
    if nodes != 2 or not peer:
        print("SKIP bandwidth appendix: IB bandwidth sweeps require a two-node launch with --peer.")
        return {}
    if not master_addr:
        print("SKIP bandwidth appendix: IB bandwidth sweeps require --master-addr.")
        return {}
    try:
        inventory = [probe(), json.loads(host_command(peer, "probe"))]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"SKIP bandwidth appendix: host capability query failed ({exc}).")
        return {}

    rails = min(len(host["ib_ports"]) for host in inventory)
    if rails < 1:
        print("SKIP IB: need two nodes with at least one active InfiniBand port each.")
        return {}
    levels = build_ib_levels(inventory, contention_gbps=contention_gbps)
    if len(levels) < 2:
        print(
            "SKIP IB: single active InfiniBand port requires user-space ib_write_bw (perftest) "
            "installed on both nodes for CPU-side RDMA bypass contention."
        )
        return {}
    return {"ib": ({"peer": peer, "master_addr": master_addr, "inventory": inventory}, levels)}


def _is_tcp_port_listening(port: int) -> bool:
    """Passively inspect /proc/net/tcp* so we never consume ib_write_bw's single handshake accept."""
    hex_port = f"{port:04X}"
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        path = Path(proc_file)
        if not path.is_file():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 4 and fields[1].endswith(f":{hex_port}") and fields[3] == "0A":
                return True
    return False


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=3)


def _kill_remote_contender(peer: str, tcp_port: int) -> None:
    pattern = f"ib_write_bw.*-p {tcp_port}\\b"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", peer, f"pkill -f {shlex.quote(pattern)} || true"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
        check=False,
    )


@contextmanager
def level_options(link: str, context: dict, level: IBLevel):
    if link != "ib":
        raise ValueError(f"Unsupported bandwidth sweep link {link!r}; only 'ib' is supported.")
    if level.contend_gbps <= 0:
        yield ["--ib-rails", level.rails]
        return

    peer = context["peer"]
    master_addr = context["master_addr"]
    local_bin = context["inventory"][0].get("ib_write_bw_bin") or find_ib_write_bw() or "ib_write_bw"
    peer_bin = context["inventory"][1].get("ib_write_bw_bin") or "ib_write_bw"
    local_hca, local_ib_port = context["inventory"][0]["ib_ports"][0].split(":")
    peer_hca, peer_ib_port = context["inventory"][1]["ib_ports"][0].split(":")
    streams = max(1, math.ceil(level.contend_gbps / MAX_GBPS_PER_STREAM))
    per_stream = max(1, round(level.contend_gbps / streams))

    with ExitStack() as cleanup:
        processes = []
        for idx in range(streams):
            tcp_port = CONTENTION_BASE_PORT + idx
            _kill_remote_contender(peer, tcp_port)
            common_flags = [
                "-p",
                str(tcp_port),
                "-q",
                "1",
                "-b",
                "-s",
                "65536",
                "--run_infinitely",
                f"--rate_limit={per_stream}",
                "--rate_limit_type=SW",
            ]
            server_cmd = [local_bin, "-d", local_hca, "-i", local_ib_port, *common_flags]
            server = subprocess.Popen(
                server_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            cleanup.callback(_stop_process, server)

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if server.poll() is not None or _is_tcp_port_listening(tcp_port):
                    break
                time.sleep(0.05)
            if server.poll() is not None or not _is_tcp_port_listening(tcp_port):
                err = (server.stderr.read() if server.stderr else "").strip()
                print(f"SKIP IB {level.label}: local ib_write_bw failed to listen ({err or 'timeout'}).")
                yield None
                return

            remote_inner = shlex.join([peer_bin, master_addr, "-d", peer_hca, "-i", peer_ib_port, *common_flags])
            client_cmd = ["ssh", "-o", "BatchMode=yes", "--", peer, remote_inner]
            cleanup.callback(_kill_remote_contender, peer, tcp_port)
            client = subprocess.Popen(
                client_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            cleanup.callback(_stop_process, client)
            processes.append((server, client))

        # Let bidirectional Host-DRAM RDMA writes reach steady state before calibrating.
        time.sleep(1.0)
        for server, client in processes:
            if server.poll() is not None or client.poll() is not None:
                s_err = (server.stderr.read() if server.stderr and server.poll() is not None else "").strip()
                c_err = (client.stderr.read() if client.stderr and client.poll() is not None else "").strip()
                print(f"SKIP IB {level.label}: ib_write_bw contender exited ({s_err or c_err or 'terminated'}).")
                yield None
                return

        yield ["--ib-rails", level.rails]


def save_curves(root, rows):
    with (root / "curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        import matplotlib
    except ImportError:
        print(f"Saved {root / 'curves.csv'}; skipping PNG plots because matplotlib is not installed.", flush=True)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    workloads = defaultdict(lambda: defaultdict(list))
    for row in rows:
        case, _, budget = row["workload"].partition("/fixed_target/")
        label = f"Fixed Target ({budget})" if budget else row["mode"]
        if budget and row.get("dp_pairing"):
            label += f" ({row['dp_pairing']})"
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
            ax.set(xlabel=f"NCCL {link.upper()} All-to-All (GB/s per GPU)", ylabel=unit)
        axes[1].legend(fontsize="small")
        fig.suptitle(case)
        fig.savefig(root / f"{link}-{case.replace('/', '-')}.png", dpi=160)
        plt.close(fig)


def check_bandwidth(measurements, *, restricted, tolerance=RAIL_TOLERANCE, previous=None, same_level=None):
    """Return a specific rejection reason, or an empty string for a valid IB operating point."""
    for case in CASES:
        rates = []
        for library in LIBRARIES:
            samples = sorted(measurements[case][library]["trials_Gbit_s"])
            if len(samples) != 5 or not all(math.isfinite(v) and v > 0 for v in samples):
                return f"{library} {case}: invalid trial data"
            rate = median(samples)
            if max(abs(v / rate - 1) for v in samples) > tolerance:
                return f"{library} {case}: unstable trials"
            if previous is not None:
                faster = sorted(previous[case][library]["trials_Gbit_s"])
                if rate >= 0.95 * median(faster) or samples[-2] >= faster[1]:
                    return f"{library} {case}: no distinct bandwidth drop"
            if same_level is not None:
                prior = same_level[case][library]["median_Gbit_s"]
                if max(rate, prior) > (1 + tolerance) * min(rate, prior):
                    return f"{library} {case}: bandwidth drifted since the initial calibration"
            if restricted and case.endswith("_64MiB"):
                smaller = measurements[case.replace("64MiB", "32MiB")][library]["median_Gbit_s"]
                if max(rate, smaller) > (1 + tolerance) * min(rate, smaller):
                    return f"{library} {case}: 32 and 64 MiB have not reached a common plateau"
            rates.append(rate)
        if restricted and max(rates) > (1 + tolerance) * min(rates):
            return f"{case}: NCCL and NVSHMEM medians differ by more than {round(100 * tolerance)}%"
    return ""


def record_setting(root, link, level: IBLevel, cp, dp, stage, reason, measurements, artifact):
    settings = root / "experiment-settings.md"
    with settings.open("a") as stream:
        if stream.tell() == 0:
            stream.write(
                "# Effective InfiniBand bandwidth before and after user-space throttling\n\n"
                "Decimal Gbit/s of outgoing cross-node IB payload per GPU. Each cell gives the median of five "
                "trials of ten exchanges, after two warmups. Raw samples, placement, HCA filters and "
                "software versions are in the linked JSON. Native NVSHMEM collectives run with NCCL "
                "delegation disabled. Multi-rail hosts step down active HCA ports via NCCL_IB_HCA and "
                "NVSHMEM_HCA_LIST; single-rail hosts inject symmetric bidirectional CPU-DRAM RDMA writes "
                "(ib_write_bw --rate_limit_type=SW) on the shared HCA without touching GPU SMs or HBM.\n"
            )
        condition = "unthrottled reference" if not level.restricted else f"restricted (rails={level.rails}, contend={level.contend_gbps}Gbps)"
        stream.write(f"\n## {link} {level.label}, {condition}, CP {cp}, DP {dp}, {stage}\n\n")
        if reason:
            status = f"SKIP — {reason}"
        else:
            status = "REFERENCE (native bandwidth)" if not level.restricted else "PASS"
        print(f"{link} {level.label} CP{cp}/DP{dp} {stage}: {status}", flush=True)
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
    args, case, root, stage, link, level: IBLevel, options, launch, *, restricted, previous=None, same_level=None
):
    config, _, cp, dp = case
    probe_dir = root / link / level.label / stage / f"calibration-cp{cp}-dp{dp}"
    logs = probe_dir / config.parent.relative_to(args.out_dir)
    measurements, artifact = None, None
    if options is None:
        reason = "IB contention or rail setting unavailable"
    else:
        try:
            launch(args, [(config, ("baseline",), cp, dp)], probe_dir, [*options, "--calibrate-link", link])
            artifact = logs / "calibration.json"
            measurements = json.loads(artifact.read_text())["measurements"]
            reason = check_bandwidth(
                measurements,
                restricted=restricted,
                tolerance=level.tolerance,
                previous=previous,
                same_level=same_level,
            )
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
    print(f"IB bandwidth calibration and runs: {root}", flush=True)
    placements = defaultdict(list)
    for config in configs:
        placements[config[2:]].append(config)
    rows = []
    selected = {}

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for link, (context, levels) in fabrics.items():
            for (cp, dp), cases in placements.items():
                reference = levels[0]
                initial, faster = {}, {}
                for level in levels:
                    with level_options(link, context, level) as options:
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

                if select_cases is not None:
                    if (cp, dp) not in selected:
                        selected[cp, dp] = select_cases(args, cases)
                    cases = selected[cp, dp]
                for repeat in range(1, args.bandwidth_repeats + 1):
                    for level in initial if repeat % 2 else reversed(initial):
                        stage = f"repeat-{repeat}"
                        directory = root / link / level.label / stage
                        with level_options(link, context, level) as options:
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
                                result_file = directory / workload / f"{mode}.json"
                                if not result_file.is_file():
                                    print(
                                        f"[WARN] Skipping missing bandwidth result {result_file} (isolated OOM/failure).",
                                        flush=True,
                                    )
                                    continue
                                result = json.loads(result_file.read_text())
                                expected_exec = (
                                    "dense_rows" if mode.partition("-")[0] == "bucketing" else "varlen_concat"
                                )
                                if result.get("video_execution") != expected_exec:
                                    raise ValueError(
                                        f"Expected {expected_exec} video execution for {workload}/{mode}."
                                    )
                                rows.append(
                                    dict(
                                        link=link,
                                        repeat=repeat,
                                        level=level.label,
                                        rails=level.rails,
                                        contend_gbps=level.contend_gbps,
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
                                        dp_pairing=result.get("dp_pairing"),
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
            print(f"IB bandwidth curves: {root}")
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    action, *values = sys.argv[1:]
    if action == "probe":
        print(json.dumps(probe()))
    elif action == "ports":
        ports = ib_ports()
        count = len(ports) if values[0] == "all" else int(values[0])
        if not 1 <= count <= len(ports):
            sys.exit(f"Cannot select {count} active InfiniBand ports from {ports}")
        print(",".join(ports[:count]))
    else:
        sys.exit(f"Unknown memdual_bandwidth action: {action!r}")
