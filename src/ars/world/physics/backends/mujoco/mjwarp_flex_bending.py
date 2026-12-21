"""Opt-in, fingerprinted float32 fix for the MuJoCo-Warp 2D flex bending force (shells: straps, sheets).

MuJoCo-Warp 4.1 applies the 4-vertex bending stencil of an edge to absolute world positions, f_i = -sum_j B_ij x_j.
In exact arithmetic the rows of B sum to zero, so only position differences matter. In float32 they do not: the
coefficients reach 5e6-1e7 N/m on thin triangles (a tapered strap tip), their rounded rows sum to about 2e-3 N/m, and
every product |B| |x| is about 2e6 N at 0.4 m from the origin, rounded to 0.1-0.2 N. What is left after the
cancellation is a net force on the flex: 3.7 mN on a 0.475 g cable tie (its weight is 4.7 mN), so a resting tie slid
250 mm in 0.5 s. MuJoCo C (float64) has no such force.

install() rebuilds the same kernel with f_i = -sum_j B_ij (x_j - x_0), x_0 being the first vertex of the stencil, and
the bending damper with v_j - v_0. These are the same forces when the rows sum to zero; the products now scale with the
element size (millimetres) instead of the distance to the world origin. Nothing else changes.
Call it before the first mujoco_warp step of the process; it is idempotent. The installed package is not modified and
the upstream source is fingerprinted, so a MuJoCo-Warp upgrade fails here loudly instead of being patched blindly.
"""
import hashlib
import inspect
import linecache
import threading

PATCH_ID = 'ars.mjwarp-flex-bending-relative.v1'
SOURCE_SHA256 = '3fda91dcccf23bac7e475fd89868e2af1025ffaa0307a48bb9218847123afe08'   # mujoco_warp 4.1.0, passive._flex_bending
_EDITS = (('acc_spring += coeff * vpos[j]', 'acc_spring += coeff * (vpos[j] - vpos[0])'),
          ('acc_damper += coeff * vel[j]', 'acc_damper += coeff * (vel[j] - vel[0])'))
_FILENAME = '<ars.mjwarp_flex_bending>'
_lock = threading.Lock()


def installed():
    from mujoco_warp._src import passive
    return getattr(passive, '_ars_flex_bending_patch', None) == PATCH_ID


def install():
    """Replace mujoco_warp's flex bending kernel factory by the relative-coordinate one (process-wide)."""
    from mujoco_warp._src import passive, warp_util
    with _lock:
        if installed():
            return
        source = inspect.getsource(inspect.unwrap(passive._flex_bending))
        if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256 or any(source.count(old) != 1 for old, _ in _EDITS):
            raise RuntimeError('mujoco_warp flex bending source fingerprint mismatch: re-check ' + PATCH_ID)
        for old, new in _EDITS:
            source = source.replace(old, new)
        linecache.cache[_FILENAME] = (len(source), None, source.splitlines(True), _FILENAME)   # Warp reads kernel source through inspect
        exec(compile(source, _FILENAME, 'exec'), passive.__dict__)
        for key in [k for k in warp_util._KERNEL_CACHE if k[-2:] == (passive.__name__, '_flex_bending')]:
            del warp_util._KERNEL_CACHE[key]              # a kernel built before install() must not be reused
        passive._ars_flex_bending_patch = PATCH_ID
