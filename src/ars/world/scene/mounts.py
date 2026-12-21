"""Offline TCP reach and obstacle comparisons on a native MuJoCo scene."""
import copy

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def compare_mounts(scene, *, base, site, joints, mounts, targets):
    """Compare fixed root mounts (world xyz + xyzw) and world TCP targets (xyz or xyz + xyzw) on private scene data.

    Each solve starts at the scene's current scalar joint positions. Obstacles are bodies outside the
    mounted subtree penetrating it at the best-fit pose. A result describes an endpoint, not a swept path.
    """
    mj_model = copy.copy(scene.model)
    data = mujoco.MjData(mj_model)
    data.qpos[:] = scene.data.qpos
    root = mj_model.body(base).id
    if mj_model.body_parentid[root] or mj_model.body_mocapid[root] >= 0 or mj_model.body_dofnum[root]:
        raise ValueError('mount base must be a fixed world child')
    ids = [mj_model.joint(name).id for name in joints]
    if not all(int(mj_model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) for j in ids):
        raise ValueError('mount comparison requires hinge or slide joints')
    addresses = mj_model.jnt_qposadr[ids]
    limited = mj_model.jnt_limited[ids].astype(bool)
    lo = np.where(limited, mj_model.jnt_range[ids, 0], -np.inf)
    hi = np.where(limited, mj_model.jnt_range[ids, 1], np.inf)
    start = np.clip(data.qpos[addresses], lo, hi)
    tcp = data.site(site)
    rows = []
    for i, mount in enumerate(mounts):
        mj_model.body_pos[root] = mount[:3]
        mj_model.body_quat[root] = np.asarray(mount)[[6, 3, 4, 5]]
        for k, target in enumerate(targets):
            desired = Rotation.from_quat(target[3:]) if len(target) == 7 else None

            def residual(q):
                data.qpos[addresses] = q
                mujoco.mj_kinematics(mj_model, data)
                position = tcp.xpos - target[:3]
                if desired is None:
                    return position
                rotation = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
                return np.r_[position, (desired.inv() * rotation).as_rotvec()]
            result = least_squares(residual, start, bounds=(lo, hi))
            delta = residual(result.x)
            mujoco.mj_forward(mj_model, data)
            obstacles = set()
            for contact in data.contact:
                a, b = mj_model.geom_bodyid[contact.geom]
                inside = mj_model.body_rootid[[a, b]] == root
                if contact.dist < 0 and inside[0] != inside[1]:
                    obstacles.add(mj_model.body(b if inside[0] else a).name)
            rows.append(dict(mount=i, target=k, position_error_m=float(np.linalg.norm(delta[:3])),
                             orientation_error_rad=float(np.linalg.norm(delta[3:])) if desired is not None else None,
                             obstacles=sorted(obstacles)))
    return rows
