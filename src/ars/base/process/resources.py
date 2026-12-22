"""Memory this process may still use: the host's, or less under the limits of the cgroups it runs in."""
import os
from pathlib import Path


def cgroups():
    """This process's cgroup v2 directory and its parents (limits apply at every level)."""
    try:
        entry = next(line for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    except (OSError, StopIteration):
        return []
    root = Path('/sys/fs/cgroup')
    here = root / entry[3:].lstrip('/')
    return [p for p in (here, *here.parents) if p == root or root in p.parents]


def free_memory():
    """Bytes this process and its children may still take: the host's available memory, or less under a cgroup limit."""
    if os.name == 'nt':
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                'total', 'available', 'total_page', 'available_page', 'total_virtual', 'available_virtual', 'extended')]
        status = Status(length=ctypes.sizeof(Status))
        if not ctypes.WinDLL('kernel32').GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return min(status.available, status.available_page)
    try:
        rows = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        free = int(rows['MemAvailable'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return 0
    for group in cgroups():
        try:
            limit = (group / 'memory.max').read_text().strip()
            if limit != 'max':
                stat = dict(line.split() for line in (group / 'memory.stat').read_text().splitlines())
                used = int((group / 'memory.current').read_text()) - int(stat.get('inactive_file', 0))
                free = min(free, int(limit) - used)
        except (OSError, ValueError):
            continue
    return max(0, free)
