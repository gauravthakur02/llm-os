"""OS-level tuning done from inside the process.

These are the knobs an operating system controls that matter for LLM speed:
which cores run the math, how weight pages are faulted in and kept resident,
and how many threads the math libraries spawn. Machine-wide settings (CPU
governor, hugepages, swappiness) live in ``system/tune-linux.sh``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os

_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def set_thread_env(n: int) -> None:
    """Must run before NumPy/BLAS is imported to take effect for BLAS pools."""
    for k in _THREAD_ENV:
        os.environ[k] = str(n)


def apply_threads(n: int) -> None:
    """Set thread counts for already-loaded libraries (native kernels, BLAS)."""
    from . import kernels
    kernels.set_threads(n)
    try:
        from threadpoolctl import threadpool_limits  # optional dependency
        threadpool_limits(n)
    except ImportError:
        pass


def physical_core_cpus() -> list[int]:
    """One logical CPU per physical core (Linux). Hyperthread siblings share the
    same execution units and memory port, so for bandwidth-bound decoding they
    add contention, not speed."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return []
    chosen, seen = [], set()
    for cpu in allowed:
        path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        try:
            with open(path) as f:
                siblings = f.read().strip()
        except OSError:
            return allowed
        if siblings not in seen:
            seen.add(siblings)
            chosen.append(cpu)
    return chosen


def pin_to_physical_cores(n: int | None = None) -> list[int]:
    cpus = physical_core_cpus()
    if n:
        cpus = cpus[:n]
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except (AttributeError, OSError):
            return []
    return cpus


def advise(mm: mmap.mmap, advice: str) -> None:
    """Tell the kernel how weight pages will be used.

    ``willneed``: prefetch the whole file now (model fits in RAM).
    ``random``:   don't read ahead (model larger than RAM, streamed per layer).
    """
    flag = {"willneed": "MADV_WILLNEED", "random": "MADV_RANDOM",
            "sequential": "MADV_SEQUENTIAL"}.get(advice)
    if flag and hasattr(mm, "madvise") and hasattr(mmap, flag):
        try:
            mm.madvise(getattr(mmap, flag))
        except OSError:
            pass


def lock_memory() -> bool:
    """mlockall(): keep the model resident so it is never swapped out mid-generation."""
    name = ctypes.util.find_library("c")
    if not name:
        return False
    try:
        libc = ctypes.CDLL(name, use_errno=True)
        MCL_CURRENT, MCL_FUTURE = 1, 2
        return libc.mlockall(MCL_CURRENT | MCL_FUTURE) == 0
    except (OSError, AttributeError):
        return False
