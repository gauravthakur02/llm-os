"""Hardware discovery: what compute and memory does this machine have?

Everything the planner decides (quantization, layer placement, thread count)
starts from the facts gathered here. Detection never raises: missing tools or
unusual platforms degrade to conservative defaults.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field

GiB = 1024**3

# Rough peak memory bandwidth (GB/s) for common GPUs. Decode speed of an LLM is
# bounded by how fast weights stream from memory, so this is what matters most.
_GPU_BANDWIDTH_GBS = [
    ("H200", 4800), ("H100", 3350), ("A100", 1935), ("L40", 864), ("A10", 600),
    ("V100", 900), ("T4", 320), ("L4", 300),
    ("5090", 1792), ("5080", 960), ("4090", 1008), ("4080", 717), ("4070 Ti", 504),
    ("4070", 504), ("4060 Ti", 288), ("4060", 272), ("3090", 936), ("3080", 760),
    ("3070", 448), ("3060 Ti", 448), ("3060", 360), ("2080", 448), ("2070", 448),
    ("2060", 336), ("1080", 320), ("MI300", 5300), ("MI250", 3200), ("7900", 960),
]
_DEFAULT_GPU_BW = 300.0


@dataclass
class CPUInfo:
    name: str
    physical_cores: int
    logical_cores: int
    flags: set[str] = field(default_factory=set)
    ram_total: int = 0
    ram_available: int = 0
    bandwidth_gbs: float | None = None  # measured (if requested) or estimated
    bandwidth_measured: bool = False

    @property
    def simd(self) -> str:
        for f in ("avx512f", "avx2", "avx", "neon", "asimd", "sse4_2"):
            if f in self.flags:
                return {"asimd": "neon"}.get(f, f)
        return "scalar"


@dataclass
class GPUInfo:
    index: int
    name: str
    backend: str  # "cuda" | "rocm" | "mps"
    vram_total: int
    vram_free: int
    bandwidth_gbs: float
    usable: bool  # True when an engine (PyTorch) can actually drive it
    note: str = ""

    @property
    def device(self) -> str:
        return "mps" if self.backend == "mps" else f"cuda:{self.index}"


@dataclass
class Hardware:
    os: str
    arch: str
    cpu: CPUInfo
    gpus: list[GPUInfo]

    @property
    def usable_gpus(self) -> list[GPUInfo]:
        return [g for g in self.gpus if g.usable]


# --------------------------------------------------------------------------- CPU


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                              timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_cpu() -> CPUInfo:
    logical = os.cpu_count() or 1
    name, flags, physical = platform.processor() or platform.machine(), set(), 0
    ram_total = ram_avail = 0

    if platform.system() == "Linux":
        info = _read("/proc/cpuinfo")
        m = re.search(r"^(model name|Hardware|cpu model)\s*:\s*(.+)$", info, re.M)
        if m:
            name = m.group(2).strip()
        m = re.search(r"^(flags|Features)\s*:\s*(.+)$", info, re.M)
        if m:
            flags = set(m.group(2).split())
        cores = set()
        phys_id = "0"
        for line in info.splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":")[1].strip()
            elif line.startswith("core id"):
                cores.add((phys_id, line.split(":")[1].strip()))
        physical = len(cores)
        mem = _read("/proc/meminfo")
        for key, attr in (("MemTotal", "total"), ("MemAvailable", "avail")):
            m = re.search(rf"^{key}:\s+(\d+) kB", mem, re.M)
            if m:
                val = int(m.group(1)) * 1024
                if attr == "total":
                    ram_total = val
                else:
                    ram_avail = val
        # Respect cgroup (container) memory limits.
        limit = _read("/sys/fs/cgroup/memory.max").strip()
        if limit.isdigit() and 0 < int(limit) < ram_total:
            ram_total = int(limit)
            used = _read("/sys/fs/cgroup/memory.current").strip()
            ram_avail = min(ram_avail, ram_total - int(used)) if used.isdigit() else ram_avail
    elif platform.system() == "Darwin":
        name = _sysctl("machdep.cpu.brand_string") or name
        physical = int(_sysctl("hw.physicalcpu") or 0)
        ram_total = int(_sysctl("hw.memsize") or 0)
        ram_avail = int(ram_total * 0.7)  # macOS has no cheap "available" number
        if platform.machine() == "arm64":
            flags = {"neon"}
        else:
            flags = {f.lower().replace(".", "_") for f in
                     (_sysctl("machdep.cpu.features") + " " +
                      _sysctl("machdep.cpu.leaf7_features")).split()}

    if not ram_total:
        try:
            ram_total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            ram_total = 8 * GiB
    if not ram_avail:
        ram_avail = int(ram_total * 0.7)

    try:  # container CPU affinity may be narrower than os.cpu_count()
        logical = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    physical = min(physical or logical, logical)

    return CPUInfo(name=name, physical_cores=physical, logical_cores=logical, flags=flags,
                   ram_total=ram_total, ram_available=ram_avail,
                   bandwidth_gbs=_estimate_cpu_bandwidth(name, physical))


def _estimate_cpu_bandwidth(name: str, cores: int) -> float:
    """A conservative guess when we haven't measured: dual-channel DDR4/DDR5."""
    n = name.lower()
    if "apple m" in n:
        if "ultra" in n:
            return 800.0
        if "max" in n:
            return 400.0
        if "pro" in n:
            return 200.0
        return 100.0
    if any(k in n for k in ("epyc", "xeon", "threadripper")):
        return 100.0
    return 40.0 if cores >= 4 else 20.0


def measure_cpu_bandwidth(size_mb: int = 512, repeats: int = 3) -> float:
    """Measure sustained multi-core memory read bandwidth in GB/s.

    One thread per physical core sums its own slice of a large array (NumPy
    releases the GIL inside reductions), which is how decoding reads weights.
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    n = max(1, _detect_cpu_cores())
    a = np.ones(size_mb * 1024 * 1024 // 8, dtype=np.float64)
    parts = np.array_split(a, n)
    best = float("inf")
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(np.sum, parts))  # fault pages in, warm threads
        for _ in range(repeats):
            t = time.perf_counter()
            list(ex.map(np.sum, parts))
            best = min(best, time.perf_counter() - t)
    return a.nbytes / best / 1e9


def _detect_cpu_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# --------------------------------------------------------------------------- GPU


def _gpu_bandwidth(name: str) -> float:
    for key, bw in _GPU_BANDWIDTH_GBS:
        if key.lower() in name.lower():
            return float(bw)
    return _DEFAULT_GPU_BW


def _detect_gpus_torch() -> list[GPUInfo] | None:
    try:
        import torch  # noqa: F401
    except Exception:
        return None
    import torch

    gpus: list[GPUInfo] = []
    if torch.cuda.is_available():
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            try:
                free, total = torch.cuda.mem_get_info(i)
            except Exception:
                free, total = props.total_memory, props.total_memory
            gpus.append(GPUInfo(i, props.name, backend, total, free,
                                _gpu_bandwidth(props.name), usable=True))
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        total = int(_sysctl("hw.memsize") or 0)
        # Unified memory: Metal can use roughly 2/3-3/4 of system RAM.
        gpus.append(GPUInfo(0, "Apple GPU (Metal)", "mps", int(total * 0.7),
                            int(total * 0.6), _estimate_cpu_bandwidth(
                                _sysctl("machdep.cpu.brand_string"), 8), usable=True))
    return gpus


def _detect_gpus_smi() -> list[GPUInfo]:
    """Discover NVIDIA GPUs without PyTorch (reported, but not usable)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            gpus.append(GPUInfo(int(parts[0]), parts[1], "cuda", int(parts[2]) * 1024**2,
                                int(parts[3]) * 1024**2, _gpu_bandwidth(parts[1]),
                                usable=False,
                                note="install PyTorch with CUDA to use this GPU"))
    return gpus


# --------------------------------------------------------------------------- API

_cached: Hardware | None = None


def detect(measure: bool = False, refresh: bool = False) -> Hardware:
    """Detect hardware. With ``measure=True`` CPU memory bandwidth is benchmarked."""
    global _cached
    if _cached is None or refresh:
        cpu = _detect_cpu()
        gpus = _detect_gpus_torch()
        if not gpus:
            gpus = (gpus or []) + _detect_gpus_smi()
        _cached = Hardware(os=platform.system(), arch=platform.machine(), cpu=cpu, gpus=gpus)
    if measure and not _cached.cpu.bandwidth_measured:
        _cached.cpu.bandwidth_gbs = measure_cpu_bandwidth()
        _cached.cpu.bandwidth_measured = True
    return _cached


def describe(hw: Hardware) -> str:
    c = hw.cpu
    bw = f"{c.bandwidth_gbs:.0f} GB/s ({'measured' if c.bandwidth_measured else 'estimated'})"
    lines = [
        f"OS        : {hw.os} ({hw.arch})",
        f"CPU       : {c.name}",
        f"Cores     : {c.physical_cores} physical / {c.logical_cores} logical, SIMD={c.simd}",
        f"RAM       : {c.ram_total / GiB:.1f} GiB total, {c.ram_available / GiB:.1f} GiB available",
        f"Mem BW    : {bw}",
    ]
    if not hw.gpus:
        lines.append("GPU       : none detected (CPU-only mode)")
    for g in hw.gpus:
        status = "ready" if g.usable else f"not usable: {g.note}"
        lines.append(f"GPU {g.index}     : {g.name} [{g.backend}] {g.vram_total / GiB:.1f} GiB "
                     f"({g.vram_free / GiB:.1f} free), ~{g.bandwidth_gbs:.0f} GB/s, {status}")
    return "\n".join(lines)
