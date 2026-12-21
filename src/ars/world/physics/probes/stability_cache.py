"""Persist a native model and rebind its independently placed scene roots."""
import json

import mujoco as mj
import numpy as np


def split_poses(scene):
    topology, poses = dict(scene), {}
    for key in ('bodies', 'objects', 'robots', 'model_robots'):
        if key not in scene:
            continue
        topology[key] = []
        for row in scene[key]:
            topology[key].append({k: v for k, v in row.items() if k not in ('position', 'quaternion')})
            poses[row['name']] = [row.get('position', [0, 0, 0]), row.get('quaternion', [0, 0, 0, 1])]
    return topology, poses


def save(folder, model, data, labels, info, poses):
    folder.mkdir()
    mj.mj_saveModel(model, str(folder/'model.mjb'), None)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, state, spec)
    np.savez(folder/'seed.npz', state=state)
    meta = dict(labels=labels, poses=poses, **info)
    (folder/'model.json').write_text(json.dumps(meta))


def _transform(pos, quat, translation, rotation, anchor):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, rotation)
    pos[:] = translation + matrix.reshape(3, 3) @ (pos - anchor)
    mj.mju_mulQuat(quat, rotation, quat.copy())


def load(folder, poses):
    meta = json.loads((folder/'model.json').read_text())
    model = mj.MjModel.from_binary_path(str(folder/'model.mjb'))
    data = mj.MjData(model)
    with np.load(folder/'seed.npz') as seed:
        mj.mj_setState(model, data, seed['state'], mj.mjtState.mjSTATE_INTEGRATION)
    for key, name in meta['names'].items():
        b = int(key)
        if model.body_parentid[b] or name not in poses or poses[name] == meta['poses'][name]:
            continue
        pos, quat = poses[name]
        old_pos, old_quat = meta['poses'][name]
        inverse = np.roll(old_quat, 1).astype(float)
        inverse[1:] *= -1
        rotation = np.empty(4)
        mj.mju_mulQuat(rotation, np.roll(quat, 1).astype(float), inverse)
        _transform(model.body_pos[b], model.body_quat[b], pos, rotation, old_pos)
        mocap = model.body_mocapid[b]
        if mocap >= 0:
            _transform(data.mocap_pos[mocap], data.mocap_quat[mocap], pos, rotation, old_pos)
        j = model.body_jntadr[b]
        if j >= 0 and model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[j]
            for q in (data.qpos, model.qpos0):
                _transform(q[adr:adr+3], q[adr+3:adr+7], pos, rotation, old_pos)
    mj.mj_setConst(model, mj.MjData(model))
    labels = {int(k): v for k, v in meta['labels'].items()}
    return model, data, labels, dict(contact_names={int(k): v for k, v in meta.get('contact_names', {}).items()},
                                    names={int(k): v for k, v in meta['names'].items()},
                                    holders=meta['holders'], links={int(k): v for k, v in meta['links'].items()},
                                    unrepresented=meta['unrepresented'])
