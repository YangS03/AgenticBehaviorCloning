"""Rope behaviour on the VBD rod path (capability 3.2.3.1, ars.world.physics.core.builders.rope:build_rods)."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
SPAN = ROOT / 'examples/soft-goods/deformables/span/scene.json'


def segment_ends(body_q, length):
    """Both end points of every capsule (local z axis) from body poses (position, quaternion xyzw)."""
    c, (x, y, z, w) = body_q[:, :3], body_q[:, 3:7].T
    axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
    return c - axis * length / 2, c + axis * length / 2


def joint_gaps(body_q, length):
    """Distance between the touching ends of neighbouring segments: 0 for an unstretched rope."""
    a, b = segment_ends(body_q, length)
    pairs = [np.linalg.norm(b[:-1] - a[1:], axis=1), np.linalg.norm(a[:-1] - b[1:], axis=1)]
    return np.minimum(*pairs)


def rope(name, **changes):
    data = json.loads(SPAN.read_text(encoding='utf-8'))
    data['rods'][0].update(name=name, **changes)
    return SceneConfig.from_dict(data), data['rods'][0]


def measure(device, cache):
    """Rope measurements used by the tests (also run by hand to re-derive the bands)."""
    out = {}
    config, rod = rope('span')
    seg = rod['length'] / rod['segments']
    ex = compile_scene(config, device=device, use_cuda_graph=False, cache=cache)
    try:
        q0 = ex.state_0.body_q.numpy().copy()
        ex.step(50)
        q, qd = ex.state_0.body_q.numpy(), ex.state_0.body_qd.numpy()
        a, b = segment_ends(q, seg)
        a0, b0 = segment_ends(q0, seg)
        mid = len(q) // 2
        out['span'] = dict(
            finite=bool(np.isfinite(q).all()),
            sag_mm=float((rod['start'][2] - (b[mid - 1, 2] + a[mid, 2]) / 2) * 1000),
            gap_mm=float(joint_gaps(q, seg).max() * 1000),
            anchor_drift_mm=float(max(np.linalg.norm(a[0] - a0[0]), np.linalg.norm(b[-1] - b0[-1])) * 1000),
            asymmetry_mm=float(np.abs(q[:, 2] - q[::-1, 2]).max() * 1000),
            speed_max=float(np.abs(qd).max()))
    finally:
        ex.close()
    config, rod = rope('hang', start=[0., 0., .6], anchors=['start'])
    ex = compile_scene(config, device=device, use_cuda_graph=False, cache=cache)
    try:
        gaps = []
        for _ in range(30):
            ex.step(10)
            q = ex.state_0.body_q.numpy()
            gaps.append(joint_gaps(q, seg).max())
        a, b = segment_ends(q, seg)
        tip = min(a[-1], b[-1], key=lambda p: p[2])
        out['hang'] = dict(finite=bool(np.isfinite(q).all()), tip_z=float(tip[2]),
                           expected_tip_z=rod['start'][2] - (rod['length'] - seg),
                           gap_max_mm=float(max(gaps) * 1000))
    finally:
        ex.close()
    return out


class RopeBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = RunContext.create(task_id='rope-behaviour', candidate_commit='0' * 40, repository=ROOT)
        cls.m = measure(DEVICE, context.cache)

    def test_anchored_rope_sags_and_rests(self):
        s = self.m['span']
        self.assertTrue(s['finite'], s)
        # Mid-span sag measured 11.05 mm on CPU and CUDA; +-20 % band.
        self.assertGreater(s['sag_mm'], 8.8, s)
        self.assertLess(s['sag_mm'], 13.3, s)
        # Measured asymmetry 0.155 mm, anchor drift 0.046 mm, speed < 5e-4 after 1 s; limits 0.5 mm, 0.5 mm, 0.01.
        self.assertLess(s['asymmetry_mm'], .5, s)
        self.assertLess(s['anchor_drift_mm'], .5, s)
        self.assertLess(s['speed_max'], .01, s)

    def test_rope_does_not_stretch(self):
        # Largest joint gap measured 0.153 mm (span at rest) and 0.069 mm (hang, over the whole swing); a stretch
        # blow-up shows as centimetres. Limit 0.5 mm = 1 % of a segment.
        self.assertLess(self.m['span']['gap_mm'], .5, self.m)
        self.assertLess(self.m['hang']['gap_max_mm'], .5, self.m)

    def test_free_end_hangs_below_anchor(self):
        h = self.m['hang']
        self.assertTrue(h['finite'], h)
        # Measured tip 0.2513 m vs 0.25 m expected (anchor 0.6 m minus 0.35 m of free rope) after 6 s, still swinging
        # by a few mm; +-5 mm.
        self.assertAlmostEqual(h['tip_z'], h['expected_tip_z'], delta=.005, msg=h)


CANTILEVER = ROOT / 'examples/soft-goods/deformables/cantilever/scene.json'
# A soft cord: shear modulus G [Pa] and the cantilever's 8 mm radius give GJ; tau [N·m] about the tip axis.
G, TAU = 1.5e5, 1e-3


def cantilever(**rod):
    data = json.loads(CANTILEVER.read_text(encoding='utf-8'))
    data['rods'][0].update(rod)
    return data


def twist_profile(body_q):
    """Twist [rad] of every segment about its own axis (local z) relative to the clamped segment 0."""
    ax, ay, az, aw = -body_q[0, 3], -body_q[0, 4], -body_q[0, 5], body_q[0, 6]
    bx, by, bz, bw = body_q[:, 3:7].T
    return 2 * np.arctan2(aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def twist_measure(data, cache, steps=50):
    """Tip torque TAU about the last segment's axis (a follower torque) until rest; the twist profile and bend.
    twist_kd stays unset (0): in Newton VBD at 32 iterations twist damping biases the static twist (kd 1e-3: +9 %)."""
    import warp as wp

    @wp.kernel
    def tip_torque(body: int, tau: float, body_q: wp.array(dtype=wp.transform),
                   body_f: wp.array(dtype=wp.spatial_vector)):
        axis = wp.quat_rotate(wp.transform_get_rotation(body_q[body]), wp.vec3(0., 0., 1.))
        body_f[body] = body_f[body] + wp.spatial_vector(wp.vec3(0.), axis * tau)

    data = {**data, 'gravity': 0.}
    ex = compile_scene(SceneConfig.from_dict(data), device=DEVICE, use_cuda_graph=False, cache=cache)
    try:
        tip = ex.model.body_count - 1
        ex._before_forces_hooks = (lambda state, dt: wp.launch(tip_torque, dim=1, inputs=[tip, TAU, state.body_q,
                                                                                      state.body_f], device=ex.model.device),)
        ex.step(steps)
        q = ex.state_0.body_q.numpy().astype(np.float64)
        return dict(twist=twist_profile(q), lateral_mm=float(np.abs(q[:, 1:3] - q[0, 1:3]).max() * 1000),
                    speed_max=float(np.abs(ex.state_0.body_qd.numpy()).max()))
    finally:
        ex.close()


class RodTwist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = RunContext.create(task_id='rod-twist', candidate_commit='0' * 40, repository=ROOT)
        rod = json.loads(CANTILEVER.read_text(encoding='utf-8'))['rods'][0]
        h = rod['length'] / rod['segments']
        cls.gj = G * np.pi * rod['radius'] ** 4 / 2
        cls.shaft = (rod['segments'] - 1) * h
        cls.twisted = twist_measure(cantilever(twist_ke=cls.gj / h), context.cache)
        # Bending under gravity with the fields absent and with Newton's own defaults written out.
        cls.sag = []
        for data in (cantilever(), cantilever(shear_ke=rod['stretch_ke'], shear_kd=rod['stretch_kd'],
                                                      twist_ke=rod['bend_ke'], twist_kd=rod['bend_kd'])):
            ex = compile_scene(SceneConfig.from_dict(data), device=DEVICE, use_cuda_graph=False, cache=context.cache)
            try:
                ex.step(50)
                cls.sag.append(ex.state_0.body_q.numpy().copy())
            finally:
                ex.close()

    def test_clamped_rod_twists_as_gj_over_l(self):
        m = self.twisted
        expected = TAU * self.shaft / self.gj
        self.assertAlmostEqual(m['twist'][-1] / expected, 1., delta=.02, msg=m)
        # Uniform shaft: every joint carries the same twist, measured within 0.006 % of the mean; limit 2 %.
        steps = np.diff(m['twist'])
        self.assertLess(np.abs(steps / steps.mean() - 1).max(), .02, m)
        # Pure torsion does not bend: centres stay on the axis (measured 0.03 mm CPU, 0.09 mm CUDA; limit 0.5 mm) and
        # the rod is at rest (speed 1.1e-3; limit 0.01).
        self.assertLess(m['lateral_mm'], .5, m)
        self.assertLess(m['speed_max'], .01, m)

    def test_bend_unchanged_when_fields_absent(self):
        absent, explicit = self.sag
        # The rod sags under gravity (measured tip drop is centimetres), identically with Newton's defaults written
        # out (shear = stretch, twist = bend): absent fields build the same rod as before they existed.
        self.assertGreater(absent[0, 2] - absent[-1, 2], .01)
        self.assertLess(np.abs(absent - explicit).max(), 1e-6)


if __name__ == '__main__':
    unittest.main()
