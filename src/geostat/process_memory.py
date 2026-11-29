"""Process memory measurements for GeoStat and its benchmarks."""

import os
import sys
from collections.abc import Callable
from functools import lru_cache


@lru_cache(maxsize=1)
def _windows_memory_reader() -> Callable[[int | None], tuple[int, int]]:
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    load_dll = vars(ctypes)["WinDLL"]
    current_process = load_dll("kernel32", use_last_error=True).GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    kernel = load_dll("kernel32", use_last_error=True)
    open_process = kernel.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    get_memory = load_dll("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_memory.restype = wintypes.BOOL

    def read(pid: int | None) -> tuple[int, int]:
        # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ.
        handle = current_process() if pid is None else open_process(0x0410, False, pid)
        if not handle:
            raise OSError("Could not open process for memory sampling")
        try:
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not get_memory(handle, ctypes.byref(counters), counters.cb):
                raise OSError("Could not read process working set")
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        finally:
            if pid is not None:
                close_handle(handle)

    return read


def peak_mib() -> float:
    if sys.platform == "win32":
        return _windows_memory_reader()(None)[1] / 1024**2

    import resource

    # Linux reports KiB and macOS reports bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def resident_bytes(pid: int | None = None) -> int:
    if sys.platform == "win32":
        return _windows_memory_reader()(pid)[0]
    if sys.platform == "linux":
        with open(f"/proc/{pid if pid is not None else 'self'}/statm", encoding="ascii") as stat:
            resident_pages = int(stat.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    raise OSError("Current process memory sampling is supported on Windows and Linux")
