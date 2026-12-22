"""Host memory of OVRTX's shader compile.

The first start compiles the ray tracing pipelines, one per task thread at a time, and OVRTX takes that many threads
from the machine (not from the allowed cores or a memory limit): about 16 GB, too much for a 16 GB laptop. Four threads
need about 12 GB, and 10 GB with trimmed_compile. OVRTX has no public option for it; the setting goes through its internal settings extension, so it is
used only with the OVRTX version it was measured with, and without it the start is as OVRTX does it.
"""
from contextlib import contextmanager
import ctypes
import logging
from pathlib import Path
import sys
import threading

from ars.base.process.resources import free_memory

FEW_THREADS = 4
FEW_BELOW_BYTES = 24 * 2**30  # free host memory (or what a cgroup leaves) under which FEW_THREADS is used
MEASURED_VERSION = '0.6.'
TRIM_S = 2.
EXTENSION = b'ovrtx.settings.apply_settings'
log = logging.getLogger(__name__)


class _Text(ctypes.Structure):
    _fields_ = [('ptr', ctypes.c_char_p), ('length', ctypes.c_size_t)]


def _apply(ovrtx, settings):
    """Hand ``settings`` (``--/path=value``) to OVRTX; False when this OVRTX does not offer that."""
    if not getattr(ovrtx, '__version__', '').startswith(MEASURED_VERSION):
        return False
    try:
        library = ctypes.CDLL(str(next(Path(ovrtx.__file__).parent.glob('bin/*ovrtx-dynamic.*'))))
        query = library.ovrtx_query_extension
    except (StopIteration, OSError, AttributeError):
        return False
    table = ctypes.c_void_p()
    if query(EXTENSION, ctypes.byref(table)) != 0 or not table.value:
        return False
    apply = ctypes.CFUNCTYPE(ctypes.c_int, _Text)(ctypes.c_void_p.from_address(table.value).value)
    text = settings.encode()
    return apply(_Text(text, len(text))) == 0


def limit_compile_threads(ovrtx, cache_root):
    """Before a renderer starts: FEW_THREADS compile threads when memory is short (OVRTX takes it with the first one).
    Returns whether it was set; an empty ``cache_root`` (the long first start) gets a log line."""
    if free_memory() >= FEW_BELOW_BYTES:
        return False
    done = _apply(ovrtx, f'--/plugins/carb.tasking.plugin/threadCount={FEW_THREADS}')
    if not any(Path(cache_root).iterdir()):
        log.warning('OVRTX: first start with less than %d GB of memory free, %s', FEW_BELOW_BYTES >> 30,
                    f'shaders compile on {FEW_THREADS} threads (takes about twice as long)' if done
                    else 'and this OVRTX has no setting for its compile threads: it may need 16 GB')
    return done


@contextmanager
def trimmed_compile():
    """Around a renderer's first step: give the memory that the compile freed back to the system. glibc holds on to it
    for the rest of the process (5 to 7 GB); when memory is short it goes back during the compile too (2 GB of the peak)."""
    if sys.platform != 'linux':
        yield
        return
    trim, done = ctypes.CDLL(None).malloc_trim, threading.Event()

    def loop():
        while not done.wait(TRIM_S):
            trim(0)
    if free_memory() < FEW_BELOW_BYTES:
        threading.Thread(target=loop, name='ovrtx-compile-trim', daemon=True).start()
    try:
        yield
    finally:
        done.set()
        trim(0)
