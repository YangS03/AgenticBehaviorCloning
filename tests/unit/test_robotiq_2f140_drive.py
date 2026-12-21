"""Robotiq 2F-140 drive against the product sheet: full closure, width-independent grip force, rated-payload hold.

Plain MuJoCo on CPU with the ARS solver options (5 ms, implicitfast, elliptic, impratio 10). Holds come from contact
and friction only; nothing is welded to the fingers.
"""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.world.robots.parts.compose import prepare_pack

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'content/robots/grippers/robotiq-2f140'
ACT, BASE = 'finger_joint_motor', 'robotiq_140_base_link'
PADS = ('left_inner_finger_pad_collision_0', 'right_inner_finger_pad_collision_0')
RATED_N, TOLERANCE = 125., .15  # product sheet 10-125 N; IDEC lists +-15 % force accuracy


def spec_of(xml):
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.option.timestep = .005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.
    spec.option.gravity = [0, 0, 0]
    return spec


def start(m):
    d = mujoco.MjData(m)
    if m.nkey: mujoco.mj_resetDataKeyframe(m, d, 0)
    a = m.actuator(ACT).id
    d.ctrl[a] = m.actuator_ctrlrange[a, 0]
    for _ in range(100): mujoco.mj_step(m, d)
    d.ctrl[a] = m.actuator_ctrlrange[a, 1]
    return d


def pinch(m, d):
    """inner pad-face gap (m), pinch axis (left->right), face midpoint, finger axis (base->tips)."""
    faces = []
    for i, name in enumerate(PADS):
        g = m.geom(name).id
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
        faces.append(corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    axis = faces[1].mean(0) - faces[0].mean(0); axis /= np.linalg.norm(axis)
    lp, rp = faces[0] @ axis, faces[1] @ axis
    mid = (faces[0][lp > lp.max() - 1e-6].mean(0) + faces[1][rp < rp.min() + 1e-6].mean(0)) / 2
    fa = mid - d.xpos[m.body(BASE).id]; fa -= axis * (fa @ axis)
    return float(rp.min() - lp.max()), axis, mid, fa / np.linalg.norm(fa)


def closing_track(spec, seconds=3.):
    """free closure from fully open: [(t, gap, axis, mid, finger axis)] every step."""
    m = spec.compile(); d = start(m); track = []
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d); track.append((d.time, *pinch(m, d)))
    return track


def at_width(track, w):
    row = min(track, key=lambda row: abs(row[1] - w))
    assert abs(row[1] - w) < .001, f'the free closure never passes a {w * 1e3:.0f} mm gap'
    return row


def frame(axis, fa):
    third = np.cross(fa, axis)
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, np.column_stack([axis, third, fa]).ravel())
    return quat


def squeeze(spec, track, w, seconds=3.):
    """normal force per side (N) on a frictionless, world-fixed block of width w between the pads."""
    _, gap, axis, mid, fa = at_width(track, w)
    body = spec.worldbody.add_body(name='fixture', pos=mid.tolist(), quat=frame(axis, fa).tolist())
    body.add_geom(name='load_cell', type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, .008, .010], friction=[0, 0, 0], condim=1)
    m = spec.compile(); d = start(m); cell = m.geom('load_cell').id
    for _ in range(int(round(seconds / m.opt.timestep))): mujoco.mj_step(m, d)
    sides, f6 = np.zeros(2), np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if cell not in (c.geom1, c.geom2): continue
        mujoco.mj_contactForce(m, d, i, f6)
        sides[int((c.pos - mid) @ axis > 0)] += f6[0]
    return sides


def hold_slip(spec, track, half=(.025, .025, .025), mass=2.5, g=2 * 9.81, seconds=1.):
    """free box closed on at zero gravity, then g along the finger axis (out of the grasp); slip in mm."""
    w = 2 * half[0]
    _, gap, axis, mid, fa = at_width(track, w + .004)
    body = spec.worldbody.add_body(name='obj', pos=mid.tolist(), quat=frame(axis, fa).tolist())
    body.add_freejoint(name='obj_free')
    body.add_geom(name='o', type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), mass=mass, friction=[.5, .005, .0001])
    m = spec.compile(); d = start(m); b = m.body('obj').id
    for _ in range(500): mujoco.mj_step(m, d)  # 2.5 s: even a slow drive has closed
    x0 = d.xpos[b].copy()
    m.opt.gravity[:] = g * fa
    for _ in range(int(round(seconds / m.opt.timestep))): mujoco.mj_step(m, d)
    return float(np.linalg.norm(d.xpos[b] - x0) * 1e3)


class Robotiq2F140Drive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = RunContext.create(task_id='robotiq-2f140-drive', candidate_commit='0' * 40)
        cls.xml = prepare_pack(PACK, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=ctx.cache, reference_assets=True).xml
        cls.track = closing_track(spec_of(cls.xml))

    def spec(self):
        return spec_of(self.xml)

    def test_full_closure(self):
        t0, open_gap = self.track[0][:2]
        self.assertGreater(open_gap, .135, 'opens to the 140 mm stroke')
        t90 = next(t for t, gap, *_ in self.track if gap < .1 * open_gap) - t0
        self.assertLess(t90, .8, '140 mm at the 250 mm/s sheet speed closes 90 % in about 0.6 s')
        gap_1s = next(gap for t, gap, *_ in self.track if t - t0 >= 1.)
        self.assertLess(abs(gap_1s), .001, 'pads meet within 1 s when nothing is between them')

    def test_grip_force_width_independent(self):
        for w in (.010, .050):
            with self.subTest(width_mm=w * 1e3):
                sides = squeeze(self.spec(), self.track, w)
                self.assertLess(abs(sides.sum() - RATED_N), TOLERANCE * RATED_N, f'total {sides.sum():.1f} N')
                self.assertLess(abs(sides[0] - sides[1]), .05 * sides.sum(), f'sides {sides.round(1)} N')

    def test_rated_payload_hold(self):
        self.assertLess(hold_slip(self.spec(), self.track), 1., '2.5 kg at 2 g along the fingers, friction only')

    def test_declared_limits(self):
        part = json.loads((PACK / 'part.json').read_text(encoding='utf-8'))
        limits = part['actuator_limits'][ACT]
        self.assertEqual((limits['max_effort']['value'], limits['max_speed']['value']), (125, 250))
        m = self.spec().compile(); a = m.actuator(ACT).id
        self.assertEqual(m.actuator_trntype[a], mujoco.mjtTrn.mjTRN_TENDON)
        t = m.actuator_trnid[a, 0]
        joints = {m.joint(int(m.wrap_objid[m.tendon_adr[t] + k])).name for k in range(m.tendon_num[t])}
        self.assertEqual(joints, {'finger_joint', 'right_outer_knuckle_joint'}, 'both outer knuckles are driven')


if __name__ == '__main__':
    unittest.main()
