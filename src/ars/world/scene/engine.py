"""Warp initialization for compile_scene: kernel cache directory, wp.init and the device lock."""
from contextlib import contextmanager
import os
import sys


_cuda_libraries = None


def _retain_cuda_libraries():
    """Keep the Windows CUDA driver helper mapped after a failed cuInit."""
    global _cuda_libraries
    if sys.platform != "win32" or _cuda_libraries is not None:
        return
    import ctypes
    from pathlib import Path
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
    except OSError as exc:
        if exc.winerror != 126:
            raise
        _cuda_libraries = []  # CPU-only Windows hosts need no NVIDIA driver.
        return
    _cuda_libraries = [driver]
    version = ctypes.c_int()
    driver.cuDriverGetVersion(ctypes.byref(version))
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    module = kernel32.GetModuleHandleW("nvcuda64.dll")
    if module:
        path = ctypes.create_unicode_buffer(32768)
        if not kernel32.GetModuleFileNameW(module, path, len(path)):
            raise ctypes.WinError(ctypes.get_last_error())
        helper = Path(path.value).with_name("nvdxgdmal64.dll")
        if helper.is_file():
            _cuda_libraries.append(ctypes.WinDLL(str(helper)))


def preferred_device():
    import warp as wp
    _retain_cuda_libraries()
    return wp.get_preferred_device().alias


def compile_forward_only():
    """Build Warp kernels without their gradient (adjoint) code, which nothing in ARS launches; Newton's own modules
    then compile and load faster (MuJoCo-Warp's already leave it out). Warp copies the setting into a module when it is
    created, so it is also set on the modules that exist already. Kernels that name ``enable_backward`` themselves keep their own choice."""
    import warp as wp
    from warp._src.context import user_modules
    wp.config.enable_backward = False
    for module in list(user_modules.values()):
        if wp.get_module_options(module).get("enable_backward"):
            wp.set_module_options({"enable_backward": False}, module)


@contextmanager
def warp_initialized(cache):
    """Hold ``world.physics.core.execution.execution.device_lock`` with Warp initialized on the compile's kernel cache.

    ``cache`` is an already checked cache root. Kernels compile into ``<cache>/warp/<warp-lang version>`` unless
    ARS_SHARED_KERNEL_CACHE=1 (opt-in) selects the machine-wide shared cache (seeded from ARS_KERNEL_CACHE_SEED when
    that names a cache this process may only read: artifacts.seed_kernel_cache). The lock stays held
    for the body of the ``with`` block (the whole model build), exactly as compile_scene held it.
    app/runtime/prewarm.py selects the same shared directory but sets it before wp.init(); it is kept
    separate on purpose, so its Warp version subdirectory handling does not change.
    """
    from pathlib import Path
    from ars.base.records.artifacts import dependency_version, seed_kernel_cache, shared_kernel_cache_dir, shared_kernel_cache_enabled
    from ars.world.physics.core.execution.execution import device_lock
    import newton
    import warp as wp
    compile_forward_only()
    shared_kernels = None
    if shared_kernel_cache_enabled():
        import sys
        shared_kernels = shared_kernel_cache_dir(warp_version=dependency_version('warp-lang', wp.config.version),
                                                 newton_version=dependency_version('newton', newton.__version__))
        print(f'ARS kernel cache: shared {shared_kernels}', file=sys.stderr, flush=True)
    with device_lock:
        wp.config.kernel_cache_dir = str(Path(cache) / "warp") if shared_kernels is None else str(shared_kernels)
        _retain_cuda_libraries()
        wp.init()
        if shared_kernels is not None and wp.config.kernel_cache_dir == str(shared_kernels):
            # Warp was already initialized in this process, so init() did not add its version
            # directory; add it here so every shared-cache compile lands under <key>/<warp version>.
            versioned = shared_kernels / wp.config.version
            versioned.mkdir(parents=True, exist_ok=True)
            wp.config.kernel_cache_dir = str(versioned)
        if shared_kernels is not None:
            seed_kernel_cache(shared_kernels / wp.config.version)
        else:
            # One directory per installed Warp build: Warp keys its cached libmathdx LTO-IR (<dir>/lto) only by
            # operation and arch, so a CUDA 13 build of the same version (warp-lang 1.19.0 vs 1.19.0+cu12) sharing
            # the directory leaves LTO-IR the cu12 nvJitLink cannot link (nvJitLink error 6).
            wp.config.kernel_cache_dir = str(Path(cache) / "warp" / dependency_version('warp-lang', getattr(wp.config, 'version', None)))
        wrapper = None
        if os.environ.get("ARS_ADAPTIVE_BLOCK_DIM", "1") != "0":
            from ars.world.scene.adaptive_launch import install_adaptive_launch
            wrapper = install_adaptive_launch()
        completed = False
        try:
            yield
            completed = True
        finally:
            if wrapper is not None and not (completed and wrapper.selected):
                wp.launch = wrapper.__wrapped__
