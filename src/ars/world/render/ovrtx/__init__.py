"""OVRTX (NVIDIA RTX) viewport renderer: registered wherever it is installed, the default ray-traced renderer when the
host and the scene allow it (``registry.host_choice`` / ``registry.choose``); ``ARS_RENDER_OVRTX=0`` turns it off.

OVRTX, ovstage and usd-core are not ARS dependencies: they live in a per-host sidecar environment overlaid onto the
main one (tools/README.md "OVRTX sidecar environment"), and this package imports them lazily, so nothing changes for workers
without them. See ``renderer`` for the backend, ``stage`` for the USD layout and ``looks`` for materials, light units
and the display transform.
"""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess

SWITCH_ENV = 'ARS_RENDER_OVRTX'  # '0': off (tests, debugging); '1': registered even when not importable; unset: when installed
OPT_IN_ENV = SWITCH_ENV  # earlier name of the switch
# OVRTX itself, ovstage (its native stage library), usd-core (stage authoring), Warp (pose kernel)
REQUIRED_MODULES = ('ovrtx', 'ovstage', 'pxr', 'warp')
MIN_VRAM_GB = 6  # default minimum GPU VRAM (decimal GB); ARS_OVRTX_MIN_VRAM_GB overrides; smaller GPUs use Nyx
# The host's shader cache root (a cold build costs minutes once per host): ARS_OVRTX_CACHE_ROOT, else `ovrtx-cache`
# beside the shared Warp kernel cache (ARS_KERNEL_CACHE_ROOT) or in ARS_ARTIFACT_ROOT; per (OVRTX, driver) a set of
# persistent slots, one per process at a time (``cache``).
CACHE_ENV = 'ARS_OVRTX_CACHE_ROOT'


SIDECAR_ENV = 'ARS_OVRTX_SIDECAR'  # the sidecar's site-packages (or env root); 'none' disables the overlay
SIDECAR_NAME = 'ovrtx-exp'          # default: <artifact root>/envs/ovrtx-exp beside the main environment on sys.path


def sidecar_site(environ=os.environ, path=None):
    """The OVRTX sidecar's site-packages directory, or None: SIDECAR_ENV (a site-packages directory, or an env root
    holding Lib/site-packages or lib/python3.X/site-packages), else the sibling ``envs/ovrtx-exp`` of an
    main environment’s site-packages directory on ``path`` (default sys.path),
    matched without case (Windows paths)."""
    import sys
    given = environ.get(SIDECAR_ENV)
    if given is not None and given.strip().lower() in ('', 'none', '0'):
        return None
    if given:
        root = Path(given)
        candidates = [root, root / 'Lib' / 'site-packages', *sorted(root.glob('lib/python3*/site-packages'))]
    else:
        candidates = []
        for entry in (sys.path if path is None else path):
            parts = Path(entry).parts
            for i in range(len(parts) - 1):
                lower = [part.lower() for part in parts]
                if lower[i] == 'envs' and lower[i + 1] == 'main' and 'site-packages' in lower[i + 2:]:
                    candidates.append(Path(*parts[:i + 1], SIDECAR_NAME, *parts[i + 2:]))
    return next((c for c in candidates if (c / 'ovrtx').is_dir()), None)


def overlay(environ=os.environ):
    """Append the sidecar (sidecar_site) to sys.path when OVRTX is not importable yet: the main environment's packages
    keep precedence, the sidecar adds ovrtx, ovstage and usd-core (pxr). Returns the directory added, or None."""
    import sys
    if switched_off(environ) or 'ovrtx' in sys.modules or importlib.util.find_spec('ovrtx') is not None:
        return None
    site = sidecar_site(environ)
    if site is None or str(site) in sys.path:
        return None
    sys.path.append(str(site))
    importlib.invalidate_caches()
    return site


def missing_modules(environ=os.environ):
    """Required modules that cannot be imported in this interpreter, with the sidecar (sidecar_site), which is only
    looked into: empty when the backend can load. sys.path is not changed: the sidecar's usd-core (pxr) brings its
    own tbb12.dll and usd_ms.dll, and once any import found it there (newton imports pxr when it can), Nyx's
    same-named DLLs no longer load in that process (ImportError: DLL load failed while importing nyx_py_renderer).
    overlay() runs only where OVRTX itself is loaded."""
    from importlib.machinery import PathFinder
    site = None if switched_off(environ) else sidecar_site(environ)
    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None
            and (site is None or PathFinder.find_spec(name, [str(site)]) is None)]


def min_vram_gb(environ=os.environ):
    """ARS_OVRTX_MIN_VRAM_GB (default MIN_VRAM_GB); 0 when the host or run prefers OVRTX
    (ARS_RENDERER_PREFERENCE=ovrtx, render.registry.PREFERENCE_ENV)."""
    if (environ.get('ARS_RENDERER_PREFERENCE') or '').strip().lower() == 'ovrtx':
        return 0.
    return float(environ.get('ARS_OVRTX_MIN_VRAM_GB', MIN_VRAM_GB))


def vram_issue(device, environ=os.environ):
    """Reason string when ``device`` has less VRAM than ``ARS_OVRTX_MIN_VRAM_GB`` (default MIN_VRAM_GB), else None."""
    minimum = min_vram_gb(environ)
    total = getattr(device, 'total_memory', None)
    if isinstance(total, (int, float)) and total < minimum * 10**9:
        return f'OVRTX_VRAM_INSUFFICIENT: GPU has {total / 1e9:.1f} GB VRAM (minimum {minimum:g} GB)'
    return None


def switched_off(environ):
    return environ.get(SWITCH_ENV) == '0'


def registered(environ):
    """Whether the registry lists the OVRTX renderers: forced on with ``ARS_RENDER_OVRTX=1``, off with ``0``, else
    wherever its modules are importable."""
    value = environ.get(SWITCH_ENV)
    return value == '1' or (value != '0' and not missing_modules())


def opted_in(environ):
    """Earlier name of ``registered``."""
    return registered(environ)


NVSMI_PATHS = (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe')


def nvidia_smi():
    """nvidia-smi on PATH, else where the Windows driver installs it (NVSMI_PATHS); None when absent."""
    found = shutil.which('nvidia-smi')
    if found is None and os.name == 'nt':
        found = next((p for p in NVSMI_PATHS if Path(p).is_file()), None)
    return found


def visible_gpu(ordinal=0, environ=os.environ):
    """The nvidia-smi ``-i`` selector of CUDA device ``ordinal``: its CUDA_VISIBLE_DEVICES entry (an index or a GPU
    UUID, both accepted by nvidia-smi), else the ordinal itself."""
    visible = [v.strip() for v in (environ.get('CUDA_VISIBLE_DEVICES') or '').split(',') if v.strip()]
    return visible[ordinal] if ordinal < len(visible) else str(ordinal)


def active_cuda_gpus(ordinal):
    """OVRTX ``RendererConfig.active_cuda_gpus`` for CUDA device ``ordinal``: the ordinal itself. OVRTX numbers GPUs
    as CUDA does, so CUDA_VISIBLE_DEVICES already applies (under CUDA_VISIBLE_DEVICES=2 OVRTX 0.6 offers only index 0);
    a host index (visible_gpu, nvidia-smi numbering) names a missing or another GPU."""
    return str(int(ordinal))


@lru_cache(maxsize=None)
def gpu_facts(ordinal=0):
    """(total VRAM bytes, driver version string) of CUDA device ``ordinal`` from nvidia-smi (nvidia_smi), selected
    through CUDA_VISIBLE_DEVICES (visible_gpu); (None, None) when unknown. Cached per process."""
    smi = nvidia_smi()
    if smi is None:
        return None, None
    try:
        out = subprocess.run([smi, '--query-gpu=memory.total,driver_version', '--format=csv,noheader,nounits',
                              '-i', visible_gpu(ordinal)], capture_output=True, text=True, timeout=20, check=True).stdout
        memory, driver = (part.strip() for part in out.strip().splitlines()[0].split(','))
        return int(float(memory)) * 2**20, driver
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


def driver_tuple(driver):
    """'581.42' -> (581, 42); None for an unknown or unparsable version."""
    numbers = re.findall(r'\d+', driver or '')
    return tuple(int(n) for n in numbers[:2]) if numbers else None


def shared_cache_root(environ=os.environ):
    """The host-wide OVRTX cache root: CACHE_ENV, else `ovrtx-cache` beside ARS_KERNEL_CACHE_ROOT, else under
    ARS_ARTIFACT_ROOT (the launchers set it); None when none is set."""
    if environ.get(CACHE_ENV):
        return Path(environ[CACHE_ENV])
    if environ.get('ARS_KERNEL_CACHE_ROOT'):
        return Path(environ['ARS_KERNEL_CACHE_ROOT']).parent / 'ovrtx-cache'
    if environ.get('ARS_ARTIFACT_ROOT'):
        return Path(environ['ARS_ARTIFACT_ROOT']) / 'ovrtx-cache'
    return None


def cache_key(version, driver):
    """Shader cache subdirectory of an OVRTX version and a GPU driver: an upgrade of either starts a new cache."""
    clean = lambda text: re.sub(r'[^0-9A-Za-z.]+', '_', str(text or 'unknown'))  # noqa: E731
    return f'ovrtx-{clean(version)}-driver-{clean(driver)}'


def process_cache(ordinal=0, environ=os.environ, *, number=None):
    """shader_cache of the installed OVRTX (imported here for its version)."""
    overlay()
    import ovrtx
    return shader_cache(getattr(ovrtx, '__version__', None), ordinal, environ, number=number)


def shader_cache(version, ordinal=0, environ=os.environ, *, number=None):
    """This process's OVRTX shader/texture cache (cache.Slot): a slot of the host's (version, driver) key under
    shared_cache_root, held until the process ends (``number``: wait for that slot; prewarm takes 0), or a temporary
    one without a shared root."""
    from ars.world.render.ovrtx import cache
    return cache.acquire(shared_cache_root(environ), cache_key(version, gpu_facts(ordinal)[1]), environ, number=number)
