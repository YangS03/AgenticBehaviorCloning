"""Fingerprinted backport of the MuJoCo-Warp 4.2.0 edge-face multiccd fix for 4.1.0.

MuJoCo-Warp 4.1.0 has two coupled bugs in ``collision_gjk.multicontact`` (fixed upstream in v4.2.0,
commit 5a396bcc0a, https://github.com/google-deepmind/mujoco_warp/pull/2167, matching MuJoCo C 4.1.0):

1. ``_aligned_face_edge`` accepted the first candidate face with ``dot(face, dir) > dir_tol``
   (where ``dir_tol = MINVAL`` on the first pass), matching faces nearly orthogonal to the true
   contact normal (e.g. a box gripper pad side face ``(+-1, 0, 0)`` when pinching a cylinder side
   with radial normal ``(0.074, -0.997, 0)``). Upstream 4.2.0 requires
   ``dot(face_i, dir) > FACE_TOL * ||dir||`` and selects the best-aligned face.
2. Cylinder edge-face multicontact clipped a segment through the witness rim point instead of the
   cylinder side line facing ``other_normal``. Upstream 4.2.0 computes the contact line with
   ``_cylinder_edge(mat, pos, size, other_normal, face_out)``.

``install()`` replaces only those fingerprinted Warp functions in memory and evicts cached
``ccd_kernel_builder`` entries so Warp compiles a separately hashed kernel. The installed package
is not modified and any unexpected upstream source fails loudly. Remove once ARS upgrades to
MuJoCo-Warp >= 4.2.0 (together with a compatible Newton and MuJoCo release).
"""
import hashlib
import inspect
import linecache
import threading

PATCH_ID = "ars.mjwarp-multiccd-edge-face.v1"
ALIGNED_FACE_EDGE_SHA256 = "3eaff926f141aa492c5d84e460e0845b71e768c89103b423d485abd4b3f08408"  # mujoco_warp 4.1.0
MULTICONTACT_SHA256 = "5cb29480e9e615047221ef13d04b75fc80bd6f7d73b6cfc4c6826b10a8ce0317"  # mujoco_warp 4.1.0
_FILENAME = "<ars.mjwarp_multiccd>"
_lock = threading.Lock()

_PATCH_HELPERS = """
@wp.func
def _aligned_face_edge(
  edge: wp.array[wp.vec3], nedge: int, face: wp.array[wp.vec3], nface: int, dir: wp.vec3, dir_tol: float
) -> Tuple[int, wp.vec2i]:
  res = wp.vec2i()
  best = wp.max(FACE_TOL * wp.norm_l2(dir), MINVAL)
  found = int(0)
  for i in range(nface):
    face_i = face[i]
    d = wp.dot(face_i, dir)
    if d <= best:
      continue
    for j in range(nedge):
      if wp.abs(wp.dot(edge[j], face_i)) < EDGE_TOL:
        best = d
        res[0] = j
        res[1] = i
        found = 1
        break
  return found, res


@wp.func
def _cylinder_edge(
  mat: wp.mat33,
  pos: wp.vec3,
  size: wp.vec3,
  other_normal: wp.vec3,
  face_out: wp.array[wp.vec3],
) -> int:
  radius = size[0]
  halflen = size[1]
  axis = mat[:, 2]
  proj = other_normal - wp.dot(other_normal, axis) * axis
  n = wp.norm_l2(proj)
  if n < MINVAL:
    return 0
  center = pos - safe_div(radius, n) * proj
  face_out[0] = center - halflen * axis
  face_out[1] = center + halflen * axis
  return 2
"""

_MULTICONTACT_EDITS = (
    (
        "  if is_edge_contact_geom1:\n    nface1 = _set_edge(v1, endvert, i, face1)",
        "  if is_edge_contact_geom1:\n"
        "    if geomtype1 == GeomType.CYLINDER:\n"
        "      nface1 = _cylinder_edge(geom1.rot, geom1.pos, geom1.size, n2[j], face1)\n"
        "      if nface1 == 0:\n"
        "        return 1, witness1, witness2, dists\n"
        "    else:\n"
        "      nface1 = _set_edge(v1, endvert, i, face1)",
    ),
    (
        "  if is_edge_contact_geom2:\n    nface2 = _set_edge(v2, endvert, i, face2)",
        "  if is_edge_contact_geom2:\n"
        "    if geomtype2 == GeomType.CYLINDER:\n"
        "      nface2 = _cylinder_edge(geom2.rot, geom2.pos, geom2.size, n1[j], face2)\n"
        "      if nface2 == 0:\n"
        "        return 1, witness1, witness2, dists\n"
        "    else:\n"
        "      nface2 = _set_edge(v2, endvert, i, face2)",
    ),
)


def installed():
    from mujoco_warp._src import collision_gjk
    return getattr(collision_gjk, "_ars_multiccd_patch", None) == PATCH_ID


def install():
    """Backport MuJoCo-Warp 4.2.0 edge-face alignment and cylinder-edge clipping into 4.1.0 (process-wide)."""
    from mujoco_warp._src import collision_convex, collision_gjk, warp_util
    with _lock:
        if installed():
            return
        afe_src = inspect.getsource(collision_gjk._aligned_face_edge.func)
        mc_src = inspect.getsource(collision_gjk.multicontact.func)
        if (
            hashlib.sha256(afe_src.encode()).hexdigest() != ALIGNED_FACE_EDGE_SHA256
            or hashlib.sha256(mc_src.encode()).hexdigest() != MULTICONTACT_SHA256
            or any(mc_src.count(old) != 1 for old, _ in _MULTICONTACT_EDITS)
        ):
            raise RuntimeError("mujoco_warp multiccd source fingerprint mismatch: re-check " + PATCH_ID)
        for old, new in _MULTICONTACT_EDITS:
            mc_src = mc_src.replace(old, new)
        source = _PATCH_HELPERS + "\n\n" + mc_src
        linecache.cache[_FILENAME] = (len(source), None, source.splitlines(True), _FILENAME)
        exec(compile(source, _FILENAME, "exec"), collision_gjk.__dict__)
        collision_convex.multicontact = collision_gjk.multicontact
        for key in [k for k in warp_util._KERNEL_CACHE if k[-2:] == (collision_convex.__name__, "ccd_kernel_builder")]:
            del warp_util._KERNEL_CACHE[key]
        collision_gjk._ars_multiccd_patch = PATCH_ID
