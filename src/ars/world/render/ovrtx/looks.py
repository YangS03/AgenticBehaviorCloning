"""Appearance for the experimental OVRTX renderer: effective materials, light units and the display transform.

Materials use the renderer-neutral field names of ``ars.render-appearance.v2`` (glTF 2.0 names) and
are resolved by the contract's ``effective_material``, so this renderer and Nyx draw the same material
for every shape.

Colour output matches the Nyx camera model: the linear HDR render (``HdrColor``) is scaled by the
exposure ``k = 2^EV / 1.44`` (EV = ``view.exposure_ev``; ``k`` is about 0.694 at EV 0, Nyx's
default EV100 of log2(1.2)), tone mapped with the profile's operator and sRGB encoded. RTX's own tone mapper and
auto-exposure only touch ``LdrColor``, which this renderer does not use for the stream.
"""
import functools
import math

import numpy as np

from ars.base.contracts.render import appearance as contract
from ars.base.contracts.render.appearance import DEFAULTS, LM_PER_W, TEXTURE_SLOTS  # noqa: F401  (re-exported)

# Scale factors from contract units to RTX inputs, measured against Nyx RefPathTracer with
# OVRTX 0.6.0 (grey Lambert scene, tone mapper Off): RTX reads
# UsdPreviewSurface emission close to nits, while UsdLux intensities sit about 1100x lower.
CALIBRATION = dict(
    hdr_per_nit=.9935,     # HdrColor value per nit of scene radiance (emissive reference)
    distant_per_lux=352.,  # UsdLux DistantLight intensity per lux of illuminance
    sphere_per_cd=1052.,   # UsdLux SphereLight intensity * pi r^2 per candela
    emissive_per_nit=1.,   # UsdPreviewSurface emissiveColor per nit
    dome_per_unit=1115.,   # DomeLight intensity per environment multiplier (texel values are nits)
    sky_nits=.492,         # Nyx's implicit uniform sky without an environment map, emulated by a plain dome
)
EV100_DEFAULT = math.log2(1.2)  # Nyx camera profile defaults (N=4, t=1/24 s, ISO 32000)
KEY_LIGHT = dict(type='directional', direction=(-1., 1., -1.), color=(1., 1., 1.), intensity_lux=3.)


def effective(appearance, label, shape_color, mesh=None):
    """The material drawn for one shape: the contract's ``effective_material`` for the first matching rule."""
    return contract.effective_material(contract.material_for(appearance, label), shape_color, mesh)


def view_settings(appearance):
    """(tone mapper, exposure EV) of a validated profile (``view``); Neutral and EV 0 without a profile."""
    view = (appearance or {}).get('view') or {}
    return view.get('tone_mapper', 'Neutral'), float(view.get('exposure_ev', 0.))




def lights(appearance):
    """Key light (unless disabled) followed by the profile's lights, in contract units."""
    appearance = appearance or {}
    return ([dict(KEY_LIGHT)] if appearance.get('key_light', True) else []) + list(appearance.get('lights', ()))


def exposure(ev=0.):
    """Linear scale from nits to display-referred values: 1 / (1.2 * 2^(EV100 - ev))."""
    return 1. / (1.2 * 2. ** (EV100_DEFAULT - ev))


_ACES_IN = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]])
_ACES_OUT = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]])


def _aces(x):
    # Stephen Hill's fit of the ACES 1.x RRT + sRGB ODT; Nyx's exact ACES_1_3 curve is not published.
    v = x @ _ACES_IN.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    return v @ _ACES_OUT.T


def _neutral(x):
    # Khronos PBR Neutral tone mapper.
    start, desaturation = .76, .15
    low = x.min(axis=-1, keepdims=True)
    x = x - np.where(low < .08, low - 6.25 * low * low, .04)
    peak = x.max(axis=-1, keepdims=True)
    d = 1. - start
    new_peak = 1. - d * d / (peak + d - start)
    compressed = x * (new_peak / np.maximum(peak, 1e-12))
    g = 1. - 1. / (desaturation * (peak - new_peak) + 1.)
    compressed = compressed * (1. - g) + new_peak * g
    return np.where(peak < start, x, compressed)


TONE = dict(Reinhard=lambda x: x / (1. + x), ACES_1_3=_aces, Neutral=_neutral, Off=lambda x: x)
_TONE_IDS = dict(Off=0, Reinhard=1, ACES_1_3=2, Neutral=3)


def display(hdr, tone_mapper='Reinhard', ev=0., hdr_per_nit=None):
    """RGB8 from a linear HDR ``[H, W, >=3]`` render: exposure, tone mapping, sRGB encoding."""
    scale = exposure(ev) / (CALIBRATION['hdr_per_nit'] if hdr_per_nit is None else hdr_per_nit)
    x = np.nan_to_num(np.asarray(hdr[..., :3], dtype=np.float32), nan=0., posinf=0., neginf=0.)
    x = np.clip(TONE[tone_mapper](np.maximum(x * np.float32(scale), 0.)), 0., 1.)
    srgb = np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(x, 1. / 2.4) - .055)
    return (srgb * 255. + .5).astype(np.uint8)


@functools.cache
def _display_kernel():
    """Warp twin of :func:`display` (same exposure, operators and sRGB encoding) for on-device HDR."""
    from typing import Any

    import warp as wp
    a_in = wp.mat33(*_ACES_IN.ravel().tolist())
    a_out = wp.mat33(*_ACES_OUT.ravel().tolist())

    @wp.func
    def finite(x: float):
        if wp.isnan(x) or wp.isinf(x):
            return 0.
        return x

    @wp.func
    def srgb8(x: float):
        x = wp.clamp(x, 0., 1.)
        s = 12.92 * x
        if x > .0031308:
            s = 1.055 * wp.pow(x, 1. / 2.4) - .055
        return wp.uint8(int(s * 255. + .5))

    @wp.func
    def neutral(x: wp.vec3):
        start = .76
        desaturation = .15
        low = wp.min(x[0], wp.min(x[1], x[2]))
        offset = .04
        if low < .08:
            offset = low - 6.25 * low * low
        x = x - wp.vec3(offset, offset, offset)
        peak = wp.max(x[0], wp.max(x[1], x[2]))
        if peak < start:
            return x
        d = 1. - start
        new_peak = 1. - d * d / (peak + d - start)
        compressed = x * (new_peak / wp.max(peak, 1e-12))
        g = 1. - 1. / (desaturation * (peak - new_peak) + 1.)
        return compressed * (1. - g) + wp.vec3(new_peak, new_peak, new_peak) * g

    @wp.kernel
    def display_hdr(hdr: wp.array3d(dtype=Any), scale: float, tone: int, out: wp.array3d(dtype=wp.uint8)):
        i, j = wp.tid()
        x = wp.vec3(wp.max(finite(float(hdr[i, j, 0])) * scale, 0.), wp.max(finite(float(hdr[i, j, 1])) * scale, 0.),
                    wp.max(finite(float(hdr[i, j, 2])) * scale, 0.))
        if tone == 1:
            x = wp.cw_div(x, x + wp.vec3(1., 1., 1.))
        elif tone == 2:
            v = a_in * x
            v = wp.vec3((v[0] * (v[0] + .0245786) - .000090537) / (v[0] * (.983729 * v[0] + .4329510) + .238081),
                        (v[1] * (v[1] + .0245786) - .000090537) / (v[1] * (.983729 * v[1] + .4329510) + .238081),
                        (v[2] * (v[2] + .0245786) - .000090537) / (v[2] * (.983729 * v[2] + .4329510) + .238081))
            x = a_out * v
        elif tone == 3:
            x = neutral(x)
        for c in range(3):
            out[i, j, c] = srgb8(x[c])

    return display_hdr


def display_device(hdr, tone_mapper='Reinhard', ev=0., hdr_per_nit=None, stream=None):
    """:func:`display` on the GPU: ``hdr`` is a Warp ``[H, W, >=3]`` float16/float32 array; returns a Warp uint8 array.

    Only the RGB8 image crosses to the host: the HDR buffer stays on the device."""
    import warp as wp
    scale = exposure(ev) / (CALIBRATION['hdr_per_nit'] if hdr_per_nit is None else hdr_per_nit)
    out = wp.empty((hdr.shape[0], hdr.shape[1], 3), dtype=wp.uint8, device=hdr.device)
    wp.launch(_display_kernel(), dim=(hdr.shape[0], hdr.shape[1]), device=hdr.device, stream=stream,
              inputs=[hdr, float(scale), _TONE_IDS[tone_mapper], out])
    return out
