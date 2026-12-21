"""Pose conversions shared by every renderer: camera bases, quaternion order and per-shape world poses.

The conventions are ``base.contracts.world_frame`` (quaternions (x, y, z, w); camera poses optical camera-to-world, columns
right, down, forward); these are the array helpers that apply them. No backend writes its own.

Per-shape world poses on the physics device: one definition of ``world = body_q[shape_body[s]] * shape_transform[s]`` (world-fixed shapes, body -1, keep their
local pose), written straight into a renderer's device buffer in the layout it takes:

* ``pos_wxyz``: ``vec3`` positions and scalar-first ``vec4`` quaternions (Nyx); the reorder is
  ``WXYZ_FROM_XYZW``;
* ``usd_mat44d``: USD row-vector ``mat44d`` (OVRTX ``omni:xform``): rotation columns in the rows, translation in the
  last row, the layout of ``usd_camera_matrix``.

Inputs are device arrays borrowed for one launch (``shape_ids`` int32 [n] selects the shapes, ``shape_body`` int32
and ``shape_local`` transform [S] are per model shape, ``body_q`` transform [B]); nothing is copied to the host.
"""
from functools import cache

from ars.base.contracts.world_frame import OPTICAL_TO_BACK, WXYZ_FROM_XYZW

FORMATS = ('pos_wxyz', 'usd_mat44d')


def quat_wxyz(xyzw):
    """Scalar-first ``(w, x, y, z)`` of an ARS ``(x, y, z, w)`` quaternion (same element type: numpy rows stay arrays)."""
    import numpy as np
    return np.asarray(xyzw)[..., list(WXYZ_FROM_XYZW)]


def optical_to_back(optical):
    """Optical right/down/forward camera-to-world -> right/up/back (Newton, OpenGL, Nyx exporters)."""
    import numpy as np
    matrix = np.array(optical, dtype=np.float64)
    matrix[:3, :3] = matrix[:3, :3] @ np.diag(OPTICAL_TO_BACK)
    return matrix


def usd_camera_matrix(world_from_optical):
    """Optical (right, down, forward) camera-to-world 4x4 as the row-vector matrix a USD camera prim takes.

    USD cameras look along local -Z with +Y up, and USD composes row vectors: the basis goes in the
    rows and the translation in the last row (``optical_to_back(m).T`` with the translation moved to the last row)."""
    import numpy as np
    world = np.asarray(world_from_optical, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = (world[:3, :3] * np.asarray(OPTICAL_TO_BACK)).T  # row i = optical axis i scaled into the back basis
    m[3, :3] = world[:3, 3]
    return m


@cache
def _kernels():
    import warp as wp

    @wp.func
    def shape_world(shape: int, body_ids: wp.array(dtype=wp.int32), local: wp.array(dtype=wp.transform),
                    bodies: wp.array(dtype=wp.transform)):
        world = local[shape]
        body = body_ids[shape]
        if body >= 0:
            world = bodies[body] * world
        return world

    @wp.kernel
    def pos_wxyz(shape_ids: wp.array(dtype=wp.int32), body_ids: wp.array(dtype=wp.int32),
                 local: wp.array(dtype=wp.transform), bodies: wp.array(dtype=wp.transform),
                 pos: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.vec4)):
        i = wp.tid()
        world = shape_world(shape_ids[i], body_ids, local, bodies)
        q = wp.transform_get_rotation(world)
        pos[i] = wp.transform_get_translation(world)
        rot[i] = wp.vec4(q[3], q[0], q[1], q[2])  # world_frame.WXYZ_FROM_XYZW

    @wp.kernel
    def usd_mat44d(shape_ids: wp.array(dtype=wp.int32), body_ids: wp.array(dtype=wp.int32),
                   local: wp.array(dtype=wp.transform), bodies: wp.array(dtype=wp.transform),
                   out: wp.array(dtype=wp.mat44d)):
        i = wp.tid()
        world = shape_world(shape_ids[i], body_ids, local, bodies)
        r = wp.quat_to_matrix(wp.transform_get_rotation(world))
        p = wp.transform_get_translation(world)
        zero, one = wp.float64(0.), wp.float64(1.)
        # USD row-vector convention: rotation columns become rows, translation is the last row.
        out[i] = wp.mat44d(wp.float64(r[0, 0]), wp.float64(r[1, 0]), wp.float64(r[2, 0]), zero,
                           wp.float64(r[0, 1]), wp.float64(r[1, 1]), wp.float64(r[2, 1]), zero,
                           wp.float64(r[0, 2]), wp.float64(r[1, 2]), wp.float64(r[2, 2]), zero,
                           wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]), one)

    return dict(pos_wxyz=pos_wxyz, usd_mat44d=usd_mat44d)


def shape_world_poses(shape_ids, shape_body, shape_local, body_q, out, fmt):
    """Write the world pose of every shape in ``shape_ids`` into ``out`` on its device (asynchronous launch).

    ``out`` is ``(pos vec3[n], rot vec4[n])`` for ``pos_wxyz`` and one ``mat44d[n]`` array for ``usd_mat44d``; the
    launch runs on the device of the first output array."""
    import warp as wp
    if fmt not in FORMATS:
        raise ValueError(f'unknown shape pose format {fmt!r}; expected one of {FORMATS}')
    outputs = list(out) if fmt == 'pos_wxyz' else [out]
    wp.launch(_kernels()[fmt], dim=shape_ids.shape[0], device=outputs[0].device,
              inputs=[shape_ids, shape_body, shape_local, body_q, *outputs])
