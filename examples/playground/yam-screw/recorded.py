"""The yam-screw expert recordings (ars.trajectory.v1 of traj.py write) as reset rows of the shared builder
(ars.app.learning.init_state.recordings.build), the lineage rl/resets.py build:

    task = ScrewRecorded(model, params, scene_sha256=...)
    build(out_dir, [recording dirs], task, every_s=.2, events=True[, stage=dict(name='bit_into_driver', dir=<stages>)])

Columns: body_q (MuJoCo order [x y z qw qx qy qz], as the lineage sets) and body_qd of every body but the world, the joint
state, ctrl, the weld flags, the logic state (filtered tip forces, engaged screws, engage times, magnet gap / lateral
offset), time (float64), the control stack's state (14 channels) and the solver warm start. keep() leaves out the drive
end (put_down, retreat, final) and states with all three screws flush: they would succeed at once.
"""
import mujoco
import numpy as np

import control as C
import logic as L
import scene as S
from ars.app.learning.init_state.recordings import Recorded, mujoco_layout

LOGIC = ('logic_f', 'screw_in', 't_engage', 'magnet')
DRIVE_END = ('put_down', 'retreat', 'final')


def all_flush(m, info, d, q, screw_in):
    """logic.Logic.flush on all three holes at joint_q q (MuJoCo C kinematics)."""
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    lg = L.Logic(m, info)
    lg.screw_in = [None if j < 0 else int(j) for j in screw_in]
    return all(lg.flush(d, i) for i in range(3))


class ScrewRecorded(Recorded):
    keys = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'ctrl', 'eq_active', 'control_state', 'qacc_warmstart',
            'device_time_s', 'phase', 'object_states')
    dtypes = dict(time=np.float64)

    def __init__(self, model, params, *, scene_sha256):
        """model: the compiled scene (scene.compile_scene of params, or its saved .mjb); scene_sha256: the manifest's."""
        self.mujoco_model, self.scene_sha256 = model, scene_sha256
        self.info = info = S.index(model, params)
        self.layout = mujoco_layout(model)
        self.control_channels = [model.actuator(a).name for a in C.channels(info)]
        self.fingers = [[int(model.jnt_bodyid[np.flatnonzero(model.jnt_qposadr == q)[0]]) for q in info[f'{a}_fq']]
                        for a in S.ARMS]
        self.objects = [int(b) for b in info['screw_body']] + [int(info['driver']), int(info['bit'])]
        self._d = mujoco.MjData(model)

    def row(self, header, z, k):
        o = z['object_states'][k]
        bq = z['body_q'][k, 1:]                  # [x y z qx qy qz qw] -> MuJoCo order [x y z qw qx qy qz]
        return dict(body_q=bq[:, [0, 1, 2, 6, 3, 4, 5]].ravel(), body_qd=z['body_qd'][k, 1:].ravel(),
                    joint_q=z['joint_q'][k], joint_qd=z['joint_qd'][k], ctrl=z['ctrl'][k], eq_active=z['eq_active'][k],
                    **{c: np.asarray(o[c]) for c in LOGIC}, time=np.array([z['device_time_s'][k]]),
                    control_state=z['control_state'][k], qacc_warmstart=z['qacc_warmstart'][k])

    def keep(self, header, z, k):
        return z['phase'][k] not in DRIVE_END and not all_flush(self.mujoco_model, self.info, self._d, z['joint_q'][k],
                                                                z['object_states'][k]['screw_in'])
