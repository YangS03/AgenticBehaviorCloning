"""Scene cables (MuJoCo 1-D flex rods, base.contracts.scene.cables) on a table: drape over the edge and a Franka
lifting one end by contact (never attached to the fingers).

Drape reference: an elastic beam resting on a rigid table with overhang L lifts off behind the edge over sqrt(2) L,
so its free end drops (sqrt(2)/12 + 1/8) w L^4 / EI = 0.2428 w L^4 / EI (a clamped cantilever: 0.125 w L^4 / EI).
Penetration: a vertex over the table must not sit below top + radius by more than PENETRATION_TOLERANCE.
"""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
MENAGERIE = ROOT/'third_party/mujoco_menagerie'
TOP = .75                       # table top
EDGE = .3                       # table half extent in x and y
RADIUS, MASS, YOUNG = .005, .05, 2e7
SAG_TOLERANCE = .15             # relative to the rigid-table beam reference (CPU: -6.5 % drape, +9.7 % lift scene)
PENETRATION_TOLERANCE = .001    # m below top + radius (CPU: 0.07 mm at most)
LIFT = .15                      # m the hand rises after the grasp
SLIP_TOLERANCE = .01            # m the grasped vertex moves relative to the fingers in the lift (CPU: 0.35 mm)


def table():
    return dict(name='table', kind='box', position=[0., 0., TOP / 2], half_extents=[EDGE, EDGE, TOP / 2],
                friction=.5)


def cable(start_x, length, segments):
    return dict(name='cable', start=[start_x, 0., TOP + RADIUS], direction=[1., 0., 0.], length=length,
                segments=segments, radius=RADIUS, mass=MASS, young=YOUNG)


def overhang_sag(length, overhang):
    w = MASS / length * 9.81
    return (math.sqrt(2) / 12 + 1 / 8) * w * overhang ** 4 / (YOUNG * math.pi * RADIUS ** 4 / 4)


def compile_at(root, raw, device, cache):
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    root.mkdir(parents=True, exist_ok=True)
    path = root/'scene.json'
    path.write_text(json.dumps(raw))
    return compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=cache)


def span(execution):
    (name, start, end), = execution.particle_spans
    return start, end


class CableAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='mujoco-cable', candidate_commit='0' * 40)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def test_drape_over_table_edge(self):
        length, overhang = .6, .2
        raw = dict(schema_version=1, bodies=[], solver='mujoco', mujoco_integrator='discrete', control_hz=50,
                   substeps=10, solver_iterations=50, ground_height=0., statics=[table()],
                   cables=[cable(EDGE + overhang - length, length, 30)])
        e = compile_at(self.tmp/'drape', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        start, end = span(e)
        e.step(150)
        q = e.state_0.particle_q.numpy()[start:end].copy()
        self.assertTrue(np.isfinite(q).all())
        on = (np.abs(q[:, :2]) < EDGE).all(axis=1)
        self.assertGreater(q[on, 2].min(), TOP + RADIUS - PENETRATION_TOLERANCE, 'cable sank into the table')
        sag, reference = TOP + RADIUS - q[-1, 2], overhang_sag(length, overhang)
        self.assertLess(abs(sag / reference - 1), SAG_TOLERANCE, f'sag {sag:.4f} m vs {reference:.4f} m')
        stretch = np.linalg.norm(np.diff(q, axis=0), axis=1).max() / (length / 30) - 1
        self.assertLess(stretch, .001)

    @unittest.skipUnless((MENAGERIE/'franka_emika_panda').is_dir(), 'menagerie submodule missing')
    def test_drape_and_lift_one_end(self):
        result = self.lift()
        self.assertTrue(result['finite'])
        self.assertLess(abs(result['sag'] / result['reference'] - 1), SAG_TOLERANCE, result)
        self.assertGreater(result['clearance'], -PENETRATION_TOLERANCE, result)
        self.assertGreater(result['end_rise'], LIFT - SLIP_TOLERANCE, result)
        self.assertLess(result['slip'], SLIP_TOLERANCE, result)

    def lift(self):
        from scipy.spatial.transform import Rotation
        from ars.base.contracts.scene.rules import resolve
        from ars.world.robots.tcp import TcpSolver
        manifest = ROOT/'content/robots/arms/franka-panda/manifest.json'
        robot = dict(name='arm', pack=str(manifest), source_root=str(MENAGERIE),
                     position=[-.3, .55, .55], speed_fraction=1.)
        length, overhang, grip = .88, .2, .06
        x0 = EDGE + overhang - length                          # the start vertex overhangs the far edge by 8 cm
        end = np.array([x0 + grip / 2, 0., TOP + RADIUS])   # grasp 5 cm past the edge: fingers clear the table
        hand = np.stack([[-1., 0, 0], [0, 1., 0], [0, 0, -1.]], 1)   # hand x, y (closing), z (approach) in world
        quaternion = Rotation.from_matrix(hand).as_quat().tolist()
        targets = dict(pre=end + [0, 0, .1], grasp=end, up=end + [0, 0, LIFT])
        seed = compile_at(self.tmp/'ik', dict(schema_version=1, bodies=[], solver='mujoco', robots=[robot],
                                              control_hz=120, substeps=4, ground_height=0.), 'cpu', self.ctx.cache)
        try:
            ik = TcpSolver(seed, 'arm')
            q, previous = {}, None
            for k, p in targets.items():     # each warm-started from the last: one IK branch, no swing in between
                q[k] = previous = ik.solve([*p, *quaternion], previous=previous)['inputs']
            joints = dict(zip(ik.local.problem.joints, ik.local.problem.actuators))
        finally:
            seed.close()
        robot['initial_joints'] = {j: float(q['pre'][a]) for j, a in joints.items()}
        robot['initial_joints'].update(finger_joint1=.04, finger_joint2=.04)
        raw = dict(schema_version=1, bodies=[], robots=[robot], solver='mujoco', mujoco_integrator='discrete',
                   control_hz=120, substeps=4, solver_iterations=100, ground_height=0., statics=[table()],
                   cables=[cable(x0, length, 44)])
        e = compile_at(self.tmp/'lift', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        start, stop = span(e)
        labels = list(e.model.body_label)
        fingers = [resolve(labels, 'arm/left_finger'), resolve(labels, 'arm/right_finger')]
        arm = list(joints.values())
        clearance, finite = [np.inf], [True]

        def points():
            x = e.state_0.particle_q.numpy()[start:stop].copy()   # numpy() aliases the CPU state buffer
            finite[0] &= bool(np.isfinite(x).all())
            on = (np.abs(x[:, :2]) < EDGE).all(axis=1)
            clearance[0] = min(clearance[0], float((x[on, 2] - TOP - RADIUS).min()) if on.any() else np.inf)
            return x

        def drive(a, b, grip, steps):
            for k in range(steps):
                t = min(1., (k + 1) / steps)
                t = t * t * (3 - 2 * t)
                command = {n: float(q[a][n] + (q[b][n] - q[a][n]) * t) for n in arm}
                e.robots.set_actuator_controls('arm', {**command, 'actuator8': float(grip(k / steps))})
                e.step()
                if k % 6 == 5:
                    points()
        drive('pre', 'pre', lambda s: 255., 240)            # 2 s: the cable settles over the edge
        draped = points()
        drive('pre', 'grasp', lambda s: 255., 84)
        drive('grasp', 'grasp', lambda s: 255. * max(0., 1 - s * 10), 360)   # close in 0.3 s; fingers settle ~2 s
        def held():
            x = points()
            return x, x[1] - e.state_0.body_q.numpy()[fingers, :3].mean(axis=0)   # vertex 1 is 1 cm from the grasp
        before, offset = held()
        drive('grasp', 'up', lambda s: 0., 144)
        drive('up', 'up', lambda s: 0., 60)
        x, moved = held()
        return dict(finite=finite[0], sag=float(TOP + RADIUS - draped[-1, 2]),
                    reference=overhang_sag(length, overhang), clearance=clearance[0],
                    end_rise=float(x[1, 2] - before[1, 2]), slip=float(np.linalg.norm(moved - offset)),
                    far_end_z=float(x[-1, 2]))


if __name__ == '__main__':
    unittest.main()
