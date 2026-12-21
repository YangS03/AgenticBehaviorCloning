"""Keep native MuJoCo body BVHs in the current inertial frame and MuJoCo-Warp body_invweight0 as MuJoCo C has it."""
import copy

import mujoco
from newton.solvers import SolverMuJoCo  # noqa: F401  (MuJoCo 4.1 / Newton 1.9: upstream BVH refit, invweight0, deterministic records)
import numpy as np


def refresh_body_bvh(model):
    """Refit body trees from compiled geom bounds; mesh-internal trees stay intact."""
    rotation = np.empty(9)
    geom_rotation = np.empty(9)
    for body, (start, count) in enumerate(zip(model.body_bvhadr, model.body_bvhnum)):
        if count == 0:
            continue
        mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
        inverse = rotation.reshape(3, 3).T
        for node in range(int(start + count - 1), int(start - 1), -1):
            geom = int(model.bvh_nodeid[node])
            if geom >= 0:
                mujoco.mju_quat2Mat(geom_rotation, model.geom_quat[geom])
                local = inverse @ geom_rotation.reshape(3, 3)
                center, extent = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
                model.bvh_aabb[node, :3] = inverse @ (model.geom_pos[geom] - model.body_ipos[body]) + local @ center
                model.bvh_aabb[node, 3:] = np.abs(local) @ extent
            else:
                children = model.bvh_aabb[start + model.bvh_child[node]]
                lower = np.min(children[:, :3] - children[:, 3:], axis=0)
                upper = np.max(children[:, :3] + children[:, 3:], axis=0)
                model.bvh_aabb[node, :3] = (lower + upper) / 2
                model.bvh_aabb[node, 3:] = (upper - lower) / 2


# Device model fields that place body COMs and joint axes at qpos0, copied onto the host model before mj_setConst.
_SET_CONST_FIELDS = ('qpos0', 'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'body_mass', 'body_inertia',
                     'jnt_pos', 'jnt_axis', 'dof_armature')


def native_body_invweight0(mj_model, mjw_model):
    """MuJoCo C mj_setConst body_invweight0 (nbody, 2) of world 0 of the device model, on a scratch host copy."""
    model = copy.copy(mj_model)
    for name in _SET_CONST_FIELDS:
        host = getattr(model, name)
        if host.size:  # e.g. no joints: reshape(-1, 0) of an empty device array is ambiguous
            host[...] = getattr(mjw_model, name).numpy().reshape(-1, *host.shape)[0]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return np.array(model.body_invweight0)
