"""Out-of-process, allocation-scoped Tier 1 telemetry."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MB = 1024**2


def parse_cuda_visible_devices(value: str | None) -> list[int | str] | None:
    """None means unrestricted. Stop at invalid tokens, never widen a mask."""
    if value is None:
        return None
    devices: list[int | str] = []
    for token in value.split(","):
        token = token.strip()
        if re.fullmatch(r"[0-9]+", token):
            device: int | str = int(token)
        elif re.fullmatch(r"(GPU|MIG)-[A-Za-z0-9/-]+", token):
            device = token
        else:
            break
        if device in devices:
            break
        devices.append(device)
    return devices


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def parse_cgroup_cpu_max(value: str, period: str | None = None) -> float | None:
    """v2 cpu.max or v1 quota and period (microseconds)."""
    try:
        quota, ticks = map(int, value.split() if period is None else (value, period))
        return quota / ticks if quota > 0 and ticks > 0 else None
    except ValueError:
        return None


def parse_cgroup_memory_max(value: str) -> float | None:
    """Return MiB, ignoring v2 max and v1's page-aligned LONG_MAX sentinel."""
    try:
        size = int(value)
        return size / _MB if 0 < size < 2**60 else None
    except ValueError:
        return None


def _cgroups(root: Path, membership: str, controller: str) -> Iterator[Path]:
    # A job's effective limit can belong to a parent slice. Also check mount
    # roots for containers with cgroup namespaces or remapped mount points.
    paths = [root, root / controller]
    if controller == "cpu":
        paths.extend([root / "cpu,cpuacct", root / "cpuacct,cpu"])
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, names, relative = fields
        if names and controller not in names.split(","):
            continue
        parts = Path(relative.lstrip("/")).parts
        if ".." in parts:
            continue
        for base in paths[1:] if names else paths[:1]:
            for depth in range(len(parts), 0, -1):
                yield base.joinpath(*parts[:depth])
    yield from paths


def _positive(value: str | None) -> float | None:
    if value and value.isdecimal() and int(value) > 0:
        return float(value)
    return None


def allocated_resources(
    env: Mapping[str, str] | None = None,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    membership: str | None = None,
) -> tuple[float, float | None]:
    """Allocated cores (possibly fractional) and memory limit in MiB."""
    env = os.environ if env is None else env
    if membership is None:
        membership = _read(Path("/proc/self/cgroup"))
    cores = _positive(env.get("SLURM_CPUS_PER_TASK")) or _positive(env.get("SLURM_CPUS_ON_NODE"))
    if cores is None:
        quotas = []
        for path in _cgroups(cgroup_root, membership, "cpu"):
            quota = parse_cgroup_cpu_max(_read(path / "cpu.max")) or parse_cgroup_cpu_max(
                _read(path / "cpu.cfs_quota_us"), _read(path / "cpu.cfs_period_us")
            )
            if quota:
                quotas.append(quota)
        if quotas:
            cores = min(quotas)
        else:
            try:
                cores = float(len(os.sched_getaffinity(0)))
            except (AttributeError, OSError):
                cores = float(os.cpu_count() or 1)

    memory = _positive(env.get("SLURM_MEM_PER_NODE"))
    if memory is None and (per_cpu := _positive(env.get("SLURM_MEM_PER_CPU"))):
        memory = per_cpu * cores
    if memory is None:
        limits = (
            parse_cgroup_memory_max(_read(path / name))
            for path in _cgroups(cgroup_root, membership, "memory")
            for name in ("memory.max", "memory.limit_in_bytes")
        )
        memory = min((limit for limit in limits if limit), default=None)
    return cores, memory


@dataclass(frozen=True, slots=True)
class ProcessStats:
    ppid: int
    cpu_s: float
    rss_bytes: int
    wait_s: float = 0
    read_bytes: int = 0
    write_bytes: int = 0
    rchar: int = 0
    wchar: int = 0


def parse_proc_stat_io(
    stat: str, io: str = "", *, ticks: int = 100, page_size: int = 4096
) -> ProcessStats:
    # The comm field can contain spaces and ')' characters. Fields after it
    # start at 3 (state). Include CPU of reaped children as /proc/pid/io does.
    fields = stat.rsplit(")", 1)[1].split()
    counters = {}
    for line in io.splitlines():
        key, _, value = line.partition(":")
        if value.strip().isdigit():
            counters[key] = int(value)
    return ProcessStats(
        ppid=int(fields[1]),
        cpu_s=sum(map(int, fields[11:15])) / ticks,
        rss_bytes=int(fields[21]) * page_size,
        wait_s=int(fields[39]) / ticks if len(fields) > 39 else 0,
        read_bytes=counters.get("read_bytes", 0),
        write_bytes=counters.get("write_bytes", 0),
        rchar=counters.get("rchar", 0),
        wchar=counters.get("wchar", 0),
    )


def _tree(root: int, table: dict[int, ProcessStats]) -> dict[int, ProcessStats]:
    children = defaultdict(list)
    for pid, stats in table.items():
        children[stats.ppid].append(pid)
    pending = [root]
    result = {}
    while pending:
        pid = pending.pop()
        if pid in table and pid not in result:
            result[pid] = table[pid]
            pending.extend(children[pid])
    return result


def _linux_tree(root: int, proc: Path) -> dict[int, ProcessStats]:
    ticks, page_size = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")

    def read_pid(pid: int, include_io: bool = True) -> ProcessStats:
        path = proc / str(pid)
        return parse_proc_stat_io(
            _read(path / "stat"),
            _read(path / "io") if include_io else "",
            ticks=ticks,
            page_size=page_size,
        )

    table = {}
    if not (proc / str(root)).exists():
        return table
    # Avoid scanning every process on a busy node. A worker may be spawned
    # by any thread, so inspect every task's children file.
    if (proc / str(root) / "task" / str(root) / "children").exists():
        pending = [root]
        while pending:
            pid = pending.pop()
            if pid in table:
                continue
            with suppress(OSError, ValueError, IndexError):
                table[pid] = read_pid(pid)
                for task in (proc / str(pid) / "task").iterdir():
                    pending.extend(map(int, _read(task / "children").split()))
        return table

    # Some kernels omit CONFIG_PROC_CHILDREN.
    for path in proc.iterdir():
        if path.name.isdecimal():
            with suppress(ValueError, IndexError):
                table[int(path.name)] = read_pid(int(path.name), False)
    result = _tree(root, table)
    for pid in result:
        with suppress(ValueError, IndexError):
            result[pid] = read_pid(pid)
    return result


def _ps_tree(root: int) -> dict[int, ProcessStats]:
    output = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,time=,rss="],
        text=True,
        timeout=2,
        env={**os.environ, "LC_ALL": "C"},
    )
    table = {}
    for line in output.splitlines():
        with suppress(ValueError):
            pid, ppid, elapsed, rss = line.split()
            days, _, clock = elapsed.rpartition("-")
            seconds = 0.0
            for part in clock.split(":"):
                seconds = seconds * 60 + float(part)
            table[int(pid)] = ProcessStats(
                int(ppid), seconds + int(days or 0) * 86400, int(rss) * 1024
            )
    return _tree(root, table)


def _process_tree(root: int) -> dict[int, ProcessStats]:
    if Path("/proc/self/stat").exists():
        return _linux_tree(root, Path("/proc"))
    try:
        import psutil
    except (ImportError, OSError):
        return _ps_tree(root)
    table = {}
    with suppress(psutil.Error):
        parent = psutil.Process(root)
        for process in [parent, *parent.children(recursive=True)]:
            with suppress(psutil.Error):
                cpu = process.cpu_times()
                io = None
                with suppress(AttributeError, psutil.Error):
                    io = process.io_counters()
                table[process.pid] = ProcessStats(
                    process.ppid(),
                    cpu.user + cpu.system,
                    process.memory_info().rss,
                    getattr(cpu, "iowait", 0),
                    getattr(io, "read_bytes", 0),
                    getattr(io, "write_bytes", 0),
                )
    return table


def _nvml_call(nvml: Any, name: str, *args: Any) -> Any:
    # Driver, GPU generation and MIG mode each affect supported queries.
    try:
        return getattr(nvml, "nvmlDeviceGet" + name)(*args)
    except Exception:
        return None


@contextmanager
def visible_gpus() -> Iterator[tuple[Any, dict[int, Any]]]:
    mask = parse_cuda_visible_devices(os.getenv("CUDA_VISIBLE_DEVICES"))
    if mask == []:
        yield None, {}
        return
    try:
        import pynvml as nvml

        nvml.nvmlInit()
    except Exception:
        yield None, {}
        return
    try:
        if mask is None:
            mask = list(range(_nvml_call(nvml, "Count") or 0))
        devices = {}
        for ordinal, device in enumerate(mask):
            if isinstance(device, int):
                handle = _nvml_call(nvml, "HandleByIndex", device)
                index = device
            else:
                handle = _nvml_call(nvml, "HandleByUUID", device)
                index = _nvml_call(nvml, "Index", handle) if handle is not None else None
                if index is None:
                    index = ordinal
            if handle is None:
                break
            devices[index] = handle
        yield nvml, devices
    finally:
        with suppress(Exception):
            nvml.nvmlShutdown()


def _gpu_metrics(
    nvml: Any, handle: Any, pids: set[int], previous_links: dict[str, tuple[int, int]]
) -> dict[str, float]:
    def query(name: str, *args: Any) -> Any:
        return _nvml_call(nvml, name, handle, *args)

    values = {}
    util = query("UtilizationRates")
    if util is not None:
        values.update(sm_util=util.gpu, mem_bw_util=util.memory)
    memory = query("MemoryInfo")
    if memory is not None:
        values.update(vram_used_mb=memory.used / _MB, vram_total_mb=memory.total / _MB)
    used = {}
    available = False
    for kind in ("Compute", "Graphics"):
        processes = query(kind + "RunningProcesses")
        if processes is not None:
            available = True
            for process in processes:
                size = process.usedGpuMemory
                if process.pid in pids and size is not None and 0 <= size < 2**63:
                    # A PID can own both a graphics and a compute context.
                    used[process.pid] = max(used.get(process.pid, 0), size)
    if available:
        values["vram_proc_mb"] = sum(used.values()) / _MB
    for key, name, scale, args in (
        ("power_w", "PowerUsage", 1000, ()),
        ("power_limit_w", "PowerManagementLimit", 1000, ()),
        ("temp_c", "Temperature", 1, (getattr(nvml, "NVML_TEMPERATURE_GPU", 0),)),
        ("throttle_mask", "CurrentClocksThrottleReasons", 1, ()),
        ("pcie_tx_mb_s", "PcieThroughput", 1024, (getattr(nvml, "NVML_PCIE_UTIL_TX_BYTES", 0),)),
        ("pcie_rx_mb_s", "PcieThroughput", 1024, (getattr(nvml, "NVML_PCIE_UTIL_RX_BYTES", 1),)),
    ):
        value = query(name, *args)
        if value is not None:
            values[key] = value / scale if scale != 1 else value

    # NVML field values are cumulative KiB with microsecond timestamps.
    for direction in ("TX", "RX"):
        field = getattr(nvml, f"NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_{direction}", None)
        if field is None:
            continue
        fields = query("FieldValues", [(field, 0xFFFFFFFF)])
        if fields and fields[0].nvmlReturn == 0:
            reading = fields[0]
            now, count = reading.timestamp, reading.value.ullVal
            then, old = previous_links.get(direction, (now, count))
            if now > then and count >= old:
                values[f"nvlink_{direction.lower()}_mb_s"] = (
                    (count - old) * 1e6 / (now - then) / 1024
                )
            previous_links[direction] = now, count
    return values


class ProcessTreeProfiler:
    def __init__(
        self, root_pid: int, on_sample: Callable[[dict[str, float]], None], interval_s: float = 2.0
    ):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.root_pid = root_pid
        self.on_sample = on_sample
        self.interval_s = interval_s
        self.cores, self.limit = allocated_resources()
        self._peak = 0.0
        self._previous: tuple[float, ProcessStats] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="wald-profiler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _host_metrics(self, tree: dict[int, ProcessStats], now: float) -> dict[str, float]:
        total = ProcessStats(
            0,
            sum(p.cpu_s for p in tree.values()),
            sum(p.rss_bytes for p in tree.values()),
            sum(p.wait_s for p in tree.values()),
            sum(p.read_bytes for p in tree.values()),
            sum(p.write_bytes for p in tree.values()),
            sum(p.rchar for p in tree.values()),
            sum(p.wchar for p in tree.values()),
        )
        then, old = self._previous or (now, total)
        elapsed = max(now - then, 1e-9)
        self._previous = now, total
        self._peak = max(self._peak, total.rss_bytes / _MB)
        # NFS may advance only the logical counters. They also include cached
        # and pipe I/O, so use them only for intervals without block activity.
        read = (total.read_bytes - old.read_bytes) or (total.rchar - old.rchar)
        written = (total.write_bytes - old.write_bytes) or (total.wchar - old.wchar)
        values = {
            "sys/cpu/allocated_cores": self.cores,
            "sys/cpu/util_pct": max(0, total.cpu_s - old.cpu_s) * 100 / elapsed / self.cores,
            "sys/mem/rss_mb": total.rss_bytes / _MB,
            "sys/mem/peak_rss_mb": self._peak,
            "sys/io/read_mb_s": max(0, read) / elapsed / _MB,
            "sys/io/write_mb_s": max(0, written) / elapsed / _MB,
            "sys/io/iowait_pct": max(0, total.wait_s - old.wait_s) * 100 / elapsed / self.cores,
        }
        if self.limit is not None:
            values["sys/mem/limit_mb"] = self.limit
        return values

    def _run(self) -> None:
        links = defaultdict(dict)
        with visible_gpus() as (nvml, devices):
            while True:
                start = time.monotonic()
                try:
                    tree = _process_tree(self.root_pid)
                except (OSError, subprocess.SubprocessError):
                    tree = {}
                values = self._host_metrics(tree, start)
                for idx, handle in devices.items():
                    metrics = _gpu_metrics(nvml, handle, set(tree), links[idx])
                    values.update({f"sys/gpu/{idx}/{key}": val for key, val in metrics.items()})
                self.on_sample(values)
                if self._stop.wait(max(0, self.interval_s - (time.monotonic() - start))):
                    return
