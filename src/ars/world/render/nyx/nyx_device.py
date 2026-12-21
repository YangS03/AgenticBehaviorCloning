"""Match Nyx's Vulkan adapter order to the CUDA device that will import its memory."""
import atexit
import ctypes as ct
from functools import cache
import os
from pathlib import Path
import sys
from uuid import UUID

from ars.base.records.artifacts import artifact_home


class _ApplicationInfo(ct.Structure):
    _fields_ = [('sType', ct.c_uint32), ('pNext', ct.c_void_p), ('applicationName', ct.c_char_p),
                ('applicationVersion', ct.c_uint32), ('engineName', ct.c_char_p),
                ('engineVersion', ct.c_uint32), ('apiVersion', ct.c_uint32)]


class _InstanceCreateInfo(ct.Structure):
    _fields_ = [('sType', ct.c_uint32), ('pNext', ct.c_void_p), ('flags', ct.c_uint32),
                ('applicationInfo', ct.POINTER(_ApplicationInfo)), ('layerCount', ct.c_uint32),
                ('layerNames', ct.c_void_p), ('extensionCount', ct.c_uint32), ('extensionNames', ct.c_void_p)]


class _DeviceIDProperties(ct.Structure):
    _fields_ = [('sType', ct.c_uint32), ('pNext', ct.c_void_p), ('deviceUUID', ct.c_ubyte * 16),
                ('driverUUID', ct.c_ubyte * 16), ('deviceLUID', ct.c_ubyte * 8),
                ('deviceNodeMask', ct.c_uint32), ('deviceLUIDValid', ct.c_uint32)]


class _PhysicalDeviceProperties2(ct.Structure):
    # VkPhysicalDeviceProperties occupies 824 bytes on the supported x86-64 platforms.
    _fields_ = [('sType', ct.c_uint32), ('pNext', ct.POINTER(_DeviceIDProperties)),
                ('properties', ct.c_uint64 * 103)]


def _check(result, operation):
    if result:
        raise RuntimeError(f'NYX_VULKAN_ENUMERATION_FAILED: {operation} returned VkResult {result}')


def driver_shader_cache():
    """Give the NVIDIA driver a place for the shaders it compiles; call before Vulkan is loaded. The driver keeps them
    in __GL_SHADER_DISK_CACHE_PATH, XDG_CACHE_HOME or ~/.cache but creates none of them: without the directory, or with a
    read-only one, it says nothing and compiles every shader again at each start (Nyx: 7 s instead of 0.5 s). ARS's own
    cache stands in for those."""
    if sys.platform == 'win32':
        return
    home = os.environ.get('HOME')
    usual = (os.environ.get('__GL_SHADER_DISK_CACHE_PATH') or os.environ.get('XDG_CACHE_HOME')
             or (home and os.path.join(home, '.cache')))
    if usual:
        try:
            os.makedirs(usual, exist_ok=True)
        except OSError:  # no home, or a read-only one: not writable below
            pass
        if os.access(usual, os.W_OK):
            return
    own = Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache') / 'vulkan-driver'
    own.mkdir(parents=True, exist_ok=True)
    os.environ['__GL_SHADER_DISK_CACHE_PATH'] = str(own)


@cache
def _vulkan_uuids():
    driver_shader_cache()
    vk = ct.WinDLL('vulkan-1.dll') if sys.platform == 'win32' else ct.CDLL('libvulkan.so.1')
    app = _ApplicationInfo(apiVersion=(1 << 22) | (1 << 12))  # Vulkan 1.1
    create = _InstanceCreateInfo(sType=1, applicationInfo=ct.pointer(app))
    instance = ct.c_void_p()
    _check(vk.vkCreateInstance(ct.byref(create), None, ct.byref(instance)), 'vkCreateInstance')
    try:
        count = ct.c_uint32()
        _check(vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), None), 'vkEnumeratePhysicalDevices')
        devices = (ct.c_void_p * count.value)()
        _check(vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), devices), 'vkEnumeratePhysicalDevices')
        uuids = []
        for device in devices[:count.value]:
            identity = _DeviceIDProperties(sType=1000071004)
            properties = _PhysicalDeviceProperties2(sType=1000059001, pNext=ct.pointer(identity))
            vk.vkGetPhysicalDeviceProperties2(ct.c_void_p(device), ct.byref(properties))
            uuids.append(UUID(bytes=bytes(identity.deviceUUID)))
    except BaseException:
        vk.vkDestroyInstance(instance, None)
        raise
    # Keep the ICD loaded between renderer sessions. Reloading libnvidia-tls exhausts glibc static TLS.
    atexit.register(vk.vkDestroyInstance, instance, None)
    return tuple(uuids)


def select_adapter(cuda_uuid):
    requested = UUID(str(cuda_uuid).removeprefix('GPU-'))
    available = _vulkan_uuids()
    for index, candidate in enumerate(available):
        if candidate == requested:
            return index
    raise RuntimeError(f"NYX_GPU_UUID_MISMATCH: CUDA={requested}, Vulkan=[{', '.join(map(str, available))}]")
