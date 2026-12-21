"""native_scene (ars.world.scene.native_scene): the plain MuJoCo copy starts where ARS starts, uses the solver options ARS's
MuJoCo C solver uses, and sync() of an ARS state (published state or ars_state shape) reproduces every ARS body pose.

Scenes: a small one (Franka Panda + free box) and a run-2-like one (two Pandas, the lathe-carriage special object with
its behaviour coupling, the pusher and a free box). ARS runs on CPU (MuJoCo C); the menagerie submodule is required."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / 'examples' / 'articulated' / 'special-objects'
PANDA = dict(pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'), source_root=str(ROOT / 'third_party/mujoco_menagerie'))
BOX = dict(name='box', position=[.5, .3, .03], half_extents=[.03, .03, .03], quaternion=[0, 0, .3826834, .9238795], density=500., friction=.6)
POSITION_M, ANGLE_RAD = 1e-4, 1e-3  # float32 ARS state vs float64 native kinematics
ARM_TARGETS = {'actuator1': .4, 'actuator2': .3, 'actuator4': -2., 'actuator6': 1.9, 'actuator8': 120.}  # 8: fingers


def angle(xyzw, wxyz):
    a = np.array([xyzw[3], -xyzw[0], -xyzw[1], -xyzw[2]])  # conjugate, wxyz
    b = np.asarray(wxyz)
    w = a[0] * b[0] - a[1:] @ b[1:]
    v = a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])
    return 2 * np.arctan2(np.linalg.norm(v), abs(w))


@unittest.skipUnless((ROOT / 'third_party/mujoco_menagerie/franka_emika_panda').is_dir(), 'menagerie submodule missing')
class NativeSceneTest(unittest.TestCase):
    def setUp(self):
        from ars.base.records.artifacts import RunContext
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.ctx = RunContext.create(task_id='native-scene', candidate_commit='0' * 40)

    def compile(self, scene):
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        config, _ = load_project(scene)
        e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        return config, e

    def state(self, e):
        from ars.app.runtime.control.articulation import describe_articulations
        return {**e.snapshot(), 'articulations': describe_articulations(e)}

    def assert_poses(self, ns, state):
        d = ns.data
        for name, q in zip(state['body_names'], state['body_q']):
            b = ns.body(name)
            self.assertIsNotNone(b, name)
            self.assertLess(np.linalg.norm(d.xpos[b] - q[:3]), POSITION_M, name)
            self.assertLess(angle(q[3:], d.xquat[b]), ANGLE_RAD, name)

    def check(self, scene, robots):
        from ars.app.evaluation.robots.free_block import SCENE_OPTIONS
        from ars.world.scene.native_scene import native_scene
        config, e = self.compile(scene)
        ns = native_scene(scene, cache=self.ctx.cache)
        for field in SCENE_OPTIONS:
            np.testing.assert_allclose(getattr(ns.model.opt, field), getattr(e.solver.mj_model.opt, field), err_msg=field)
        self.assertEqual(ns.substeps, config.substeps)
        self.assert_poses(ns, self.state(e))  # initial state without sync
        for robot in robots:
            names = next(b.actuators for b in e.model_bindings if b.instance == robot)
            e.robots.set_actuator_controls(robot, {n: v for n, v in ARM_TARGETS.items() if n in names})
        e.step(60)
        state = self.state(e)
        done = ns.sync(state)
        self.assertEqual(done['unmatched'], [])
        self.assertGreater(done['free_bodies'], 0)
        self.assert_poses(ns, state)
        # ars_state result shape: entity joints, robot joints, inputs and free bodies, merged from several calls
        fresh = native_scene(scene, cache=self.ctx.cache)
        q = state['joint_q']
        entities = {x['entity_id']: {j['label']: q[j['q_start']] for j in x['joints'] if j['q_count'] == 1}
                    for x in state['articulations']['entities']}
        robot_joints = {r['instance']: {k: q[i] for k, i in r['coordinates'].items()} for r in state['model_robots']}
        free = {n: {'pose': p} for n, p in zip(state['body_names'], state['body_q']) if fresh.body(n) in fresh._free}
        done = fresh.sync(dict(joints=entities, robots=[dict(instance=r['instance'], inputs=r['inputs']) for r in state['model_robots']]),
                          dict(joints=robot_joints), dict(free_bodies=free))
        self.assertEqual(done['unmatched'], [])
        self.assert_poses(fresh, state)
        np.testing.assert_allclose(fresh.data.ctrl, ns.data.ctrl)
        return ns

    def test_small_scene(self):
        scene = self.tmp / 'scene.json'
        scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                                         ground_height=0, contact_gap=0, bodies=[BOX], robots=[dict(name='arm', **PANDA)])), encoding='utf-8')
        self.check(scene, ['arm'])

    def test_run2_like_scene(self):
        sys.path.insert(0, str(EXAMPLES))
        try:
            import special_objects
        finally:
            sys.path.remove(str(EXAMPLES))
        scene = special_objects.build('lathe-carriage', self.tmp / 'lathe')
        data = json.loads(scene.read_text(encoding='utf-8'))
        data['robots'] = [dict(name='robot_1', position=[-.6, -.5, 0], quaternion=[0, 0, .7071068, .7071068], **PANDA),
                          dict(name='robot_2', position=[.6, -.5, 0], quaternion=[0, 0, .7071068, .7071068], **PANDA)]
        data['bodies'] = [BOX]
        scene.write_text(json.dumps(data), encoding='utf-8')
        ns = self.check(scene, ['robot_1', 'robot_2'])
        self.assertGreaterEqual(ns.model.neq, 1)  # the behaviour coupling
        self.assertIn('behaviour script (object states and scripted forces)', ns.skipped)



class GuideLinkTest(unittest.TestCase):
    def test_motion_ref_tells_the_agent_how_to_plan_natively(self):
        from ars.agent_workflows_verified import blocks
        text = blocks.render('refs/motion.md#native-mujoco-planning')
        self.assertIn('native_scene', text)
        self.assertIn('Never accept a grasp, Goal, or trial from native MuJoCo', text)


if __name__ == '__main__':
    unittest.main()
