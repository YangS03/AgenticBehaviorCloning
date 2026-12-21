"""The cable tie's Recorded (ars.app.learning.init_state.recordings): reset rows of the expert recordings (raw/nom*,
ran* of the data store's cable-tie-expert-cs-v1) for init_state.recordings.build.

Row columns: the shared ones (body_q / body_qd from recordings.mujoco_bodies: MuJoCo order, quaternions w x y z),
control_state, and the tie's extra columns lock = [latched, advance, bias, pawl column j], qacc_warmstart, plastic
(backend.FlexTieBackend.write_rows restores them). Provenance: teeth latched, latched and advance in metres.

Event windows (build(..., events=True)): each arm's two finger pads over the tie head and the strap's free end (its
last flex vertex; the first sits in the head).
"""
import numpy as np

from ars.app.learning.init_state.recordings import Recorded, mujoco_bodies, mujoco_layout

ARMS = ('left', 'right')
PADS = ('left_pad', 'right_pad')


class TieRecorded(Recorded):
    """Rows of the nominal tie's recordings on ``model`` (an MjModel of the recordings' scene). scene_sha256: the
    recordings' scene digest; control_channels: the stack's channel names (flex_control.Stack.names); lead, pitch: the
    ratchet's (ratchet.Ratchet), for the teeth count."""

    keys = ('joint_q', 'joint_qd', 'ctrl', 'lock', 'lock_column', 'control_state', 'qacc_warmstart', 'plastic')
    params = dict(tie='nominal')

    def __init__(self, model, *, scene_sha256, control_channels, lead, pitch):
        self.model = self.mujoco_model = model
        self.scene_sha256 = scene_sha256
        self.layout = mujoco_layout(model)
        self.control_channels = list(control_channels)
        self.lead, self.pitch = float(lead), float(pitch)
        names = [model.body(i).name for i in range(model.nbody)]
        strap = sorted((n for n in names if n.startswith('tie_strap_')), key=lambda n: int(n.rsplit('_', 1)[1]))
        self.fingers = [[names.index(f'{arm}__{pad}') for pad in PADS] for arm in ARMS]
        self.objects = [names.index('tie'), names.index(strap[-1])]

    def row(self, header, z, k):
        q, qd, ctrl = z['joint_q'][k], z['joint_qd'][k], z['ctrl'][k]
        body_q, body_qd = mujoco_bodies(self.model, q, qd, ctrl)
        return dict(body_q=body_q.ravel(), body_qd=body_qd.ravel(), joint_q=q, joint_qd=qd, ctrl=ctrl,
                    lock=np.array([*z['lock'][k][:3], z['lock_column'][k]], float), control_state=z['control_state'][k],
                    qacc_warmstart=z['qacc_warmstart'][k], plastic=z['plastic'][k])

    def teeth(self, latched):
        return int(round(max(latched - self.lead, 0.) / self.pitch)) if latched > 0 else 0

    def provenance(self, header, z, k, row):
        lat, adv = (float(x) for x in z['lock'][k][:2])
        return dict(tie='nominal', teeth=self.teeth(lat), latched_m=round(lat, 6), advance_m=round(adv, 6))

    def penetration(self, row):
        import mujoco
        d = mujoco.MjData(self.model)
        d.qpos[:], d.qvel[:], d.ctrl[:] = row['joint_q'], row['joint_qd'], row['ctrl']
        mujoco.mj_forward(self.model, d)
        return float(max([-d.contact[i].dist for i in range(d.ncon)] + [0.]))

    def report(self, rows):
        return dict(teeth_hist=np.bincount([p['teeth'] for _, p in rows]).tolist())
