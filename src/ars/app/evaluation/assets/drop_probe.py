"""Drop spheres independently into a stationary packed mesh in its authored coordinates."""

import mujoco
import numpy as np


def probe(entry, radius, points):
    spec = mujoco.MjSpec.from_file(str(entry))
    for joint in list(spec.joints):
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(joint)
    sphere = spec.worldbody.add_body()
    sphere.add_freejoint()
    sphere.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0])
    model = spec.compile()
    data = mujoco.MjData(model)
    address = model.jnt_qposadr[-1]
    rows = []
    for x, y, start_z, inner_z in points:
        mujoco.mj_resetData(model, data)
        position = data.qpos[address:address + 3]
        position[:] = [x, y, start_z]
        mujoco.mj_step(model, data, nstep=round(1 / model.opt.timestep))
        rows.append(dict(point=[x, y, start_z], inner_z=inner_z, center_after_1s=position.tolist(),
                         bottom_minus_inner_z=float(position[2] - radius - inner_z),
                         speed_m_s=float(np.linalg.norm(data.qvel[-6:-3]))))
    return rows
