"""Parallel-gripper fingertip frames (semantics `gripper_tips`) and the live jaw opening they define."""
import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import jaw_opening
from ars.world.robots.validation import channel_kind

REPO = Path(__file__).resolve().parents[2]
ROOTS = ('content/robots',)
# Gripper channels without tip frames: the pad derivation (largest-stroke collision pair, ray-cast contact patch, swept
# opening checked against the pad gap) does not hold for these models. They need hand-annotated pads.
UNANNOTATED = {
    'content/robots/arms/dlr-edan-surrogate': 'hand-like hinged fingers (~120 deg)',
    'content/robots/arms/boston-dynamics-spot-arm-fixed': 'hinged jaw (pads rotate ~90 deg over the stroke)',
    'content/robots/arms/google-robot-fixed': 'hinged fingers (pads rotate ~107 deg)',
    'content/robots/arms/hello-robot-stretch-3-fixed': 'compliant hinged fingers (pads rotate ~30 deg)',
    'content/robots/arms/kinova-jaco2-j2n6s200': 'hinged fingers (pads rotate ~118 deg)',
    'content/robots/arms/koch-v1-1': 'hinged jaw (~81 deg)',
    'content/robots/arms/low-cost-robot-arm': 'hinged jaw (~92 deg)',
    'content/robots/arms/robotis-omx': 'hinged jaw, closed jaws interpenetrate ~20 mm',
    'content/robots/arms/seeed-rebot-devarm': 'pads slide past each other when closed: tip opening -2.4 mm while the pads under the tips are 2.3 mm apart',
    'content/robots/arms/so-arm100': 'hinged jaw (~108 deg)',
    'content/robots/arms/so101': 'hinged jaw (~108 deg)',
    'content/robots/arms/trlc-dk1-follower': 'fingers interpenetrate ~8 mm when closed and stay in contact over the sweep',
    'content/robots/arms/unitree-z1-gripper': 'single moving jaw with a 4 mm stroke in the model; pending its own grasp work',
    'content/robots/grippers/rethink-electric-gripper': 'pad contact surface not resolved (patch 7 mm off the pad gap)',
    'content/robots/assemblies/sawyer-rethink-electric': 'pad contact surface not resolved (patch 7 mm off the pad gap)',
}
TOL = 0.002  # m: opening vs collision gap of the two finger bodies


def gripper_packs():
    for root in ROOTS:
        for manifest in sorted((REPO / root).rglob('manifest.json')):
            sem = json.loads((manifest.parent / 'semantics.json').read_text(encoding='utf-8'))
            names = [n for n, c in sem.get('channels', {}).items() if channel_kind(n, c) == 'gripper']
            if names:
                yield manifest.parent.relative_to(REPO).as_posix(), sem, names


class GripperTipsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory(prefix='ars-tips-')

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def test_every_gripper_channel_declares_both_tips(self):
        for pack, sem, names in gripper_packs():
            with self.subTest(pack=pack):
                tips = sem.get('gripper_tips', {})
                if pack in UNANNOTATED:
                    self.assertFalse(tips, 'listed as unannotated but declares tips')
                    continue
                self.assertEqual(set(tips), set(names))
                for pair in tips.values():
                    self.assertEqual(set(pair), {'left_tip', 'right_tip'})

    def test_jaw_opening_is_the_signed_pad_distance_along_the_left_normal(self):
        # left pad at the origin facing +y; right pad 30 mm along +y facing -y, both on identity bodies
        body_q = [[0, 0, 0, 0, 0, 0, 1], [0, 0.02, 0, 0, 0, 0, 1]]
        s = 0.5 ** 0.5
        tips = {'left_tip': dict(body_index=0, local_pose=[0, 0, 0, -s, 0, 0, s]),   # +z -> +y
                'right_tip': dict(body_index=1, local_pose=[0.004, 0.01, 0, s, 0, 0, s])}  # +z -> -y
        self.assertAlmostEqual(jaw_opening(body_q, tips), 0.03)
        body_q[1][1] = -0.035  # pressed through each other
        self.assertAlmostEqual(jaw_opening(body_q, tips), -0.025)

    def test_tips_sit_on_the_pads_and_follow_the_fingers(self):
        for pack, sem, names in gripper_packs():
            if pack in UNANNOTATED:
                continue
            with self.subTest(pack=pack):
                self._check_pack(pack, names)

    def _check_pack(self, pack, names):
        pdir = REPO / pack
        manifest = json.loads((pdir / 'manifest.json').read_text(encoding='utf-8'))
        source = REPO / 'third_party/mujoco_menagerie' if manifest['source'] == 'mujoco_menagerie' else pdir
        prepared = RobotManager(source, self.cache.name).prepare(pdir / 'manifest.json')
        sem = prepared.ir.semantics
        m = mujoco.MjModel.from_xml_path(str(prepared.xml))
        m.opt.gravity[:] = 0
        d = mujoco.MjData(m)
        home = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, sem['home'])
        for name in names:
            sites = {side: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tip['site'])
                     for side, tip in sem['gripper_tips'][name].items()}
            self.assertTrue(all(i >= 0 for i in sites.values()), sites)
            bodies = {side: int(m.site_bodyid[i]) for side, i in sites.items()}
            tips = {side: dict(body_index=bodies[side], local_pose=[*m.site_pos[i], *m.site_quat[i][1:], m.site_quat[i][0]])
                    for side, i in sites.items()}
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in sem['channels'][name]['actuators']]
            lo, hi = m.actuator_ctrlrange[ids, 0], m.actuator_ctrlrange[ids, 1]
            mujoco.mj_resetDataKeyframe(m, d, home) if home >= 0 else mujoco.mj_resetData(m, d)
            states = []
            for f in (0.0, 0.25, 0.5, 1.0):
                d.ctrl[ids] = lo + f * (hi - lo)
                for _ in range(int(0.5 / m.opt.timestep)):
                    mujoco.mj_step(m, d)
                body_q = np.c_[d.xpos, d.xquat[:, 1:], d.xquat[:, :1]].tolist()
                states.append((jaw_opening(body_q, tips), self._gap(m, d, sites), d.qpos.copy(),
                               d.xmat[bodies['left_tip']].reshape(3, 3) @ self._z(tips['left_tip'])))
            openings = [o for o, *_ in states]
            self.assertGreater(max(openings) - min(openings), 0.003, 'tips do not follow the fingers')
            closed = min(states, key=lambda s: s[0])
            self.assertLess(abs(closed[0] - closed[1]), TOL, ('closed jaws: tip opening is not the pad gap', closed[:2]))
            for opening, gap, *_ in states:
                if gap > 0.001:
                    self.assertLess(abs(opening - gap), TOL, (opening, gap))
            self._check_prismatic(m, d, bodies, states)

    @staticmethod
    def _z(tip):
        R = np.zeros(9)
        q = tip['local_pose'][3:]
        mujoco.mju_quat2Mat(R, [q[3], *q[:3]])
        return R.reshape(3, 3)[:, 2]

    @staticmethod
    def _gap(m, d, sites):
        """Pad gap: closest distance between the collision geoms that form each tip's contact surface (first hits of a
        few rays cast back onto the tip body around the site)."""
        pads = {}
        for side, i in sites.items():
            R = d.site_xmat[i].reshape(3, 3)
            pads[side] = set()
            for a in (0, -0.003, 0.003):  # a patch centre can sit over a groove: sample around it
                for b in (0, -0.003, 0.003):
                    start = d.site_xpos[i] + a * R[:, 0] + b * R[:, 1] + 0.02 * R[:, 2]
                    hits = {}
                    for g in range(m.ngeom):
                        if m.geom_bodyid[g] == m.site_bodyid[i] and (m.geom_contype[g] or m.geom_conaffinity[g]):
                            t = (mujoco.mj_rayMesh(m, d, g, start, -R[:, 2]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else
                                 mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], start, -R[:, 2], m.geom_type[g]))
                            if t >= 0:
                                hits[g] = t
                    if hits and min(hits.values()) < 0.026:
                        pads[side].add(min(hits, key=hits.get))
            if not pads[side]:  # thin or open pad meshes the rays slip through: every collision geom of the finger
                pads[side] = {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.site_bodyid[i] and (m.geom_contype[g] or m.geom_conaffinity[g])}
        return min(mujoco.mj_geomDistance(m, d, x, y, 0.5, np.zeros(6)) for x in pads['left_tip'] for y in pads['right_tip'])

    def _check_prismatic(self, m, d, bodies, states):
        """Slide-only fingers: the opening change equals the joint travel projected on the pad normal."""
        chains = {side: [] for side in bodies}
        for side, b in bodies.items():
            while b:
                chains[side] += [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
                b = m.body_parentid[b]
        (o0, _, q0, n), (o1, _, q1, _) = states[0], states[-1]
        moving = {side: [j for j in js if abs(q1[m.jnt_qposadr[j]] - q0[m.jnt_qposadr[j]]) > 1e-6] for side, js in chains.items()}
        shared = set(moving['left_tip']) & set(moving['right_tip'])
        joints = [j for js in moving.values() for j in js if j not in shared]
        if not joints or any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE for j in joints):
            return
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)

        def travel(side, sign):
            return sum(sign * (q1[m.jnt_qposadr[j]] - q0[m.jnt_qposadr[j]]) * float(np.dot(d.xaxis[j], n))
                       for j in moving[side] if j not in shared)
        self.assertAlmostEqual(o1 - o0, travel('right_tip', 1) + travel('left_tip', -1), delta=5e-4)


if __name__ == '__main__':
    unittest.main()
