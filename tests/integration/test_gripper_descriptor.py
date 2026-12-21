"""TCP descriptors publish gripper finger facts read from the compiled model (no assumed axis)."""
from pathlib import Path
import unittest
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.robots.tcp import descriptors

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


class GripperDescriptor(unittest.TestCase):
    def build(self, fixture):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='gripper-descriptor', candidate_commit=HEAD, repository=ROOT)
        e = compile_scene(load_project(ROOT / fixture)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e.close)
        return e

    def setUp(self):
        self.e = self.build('tests/fixtures/franka-panda.json')

    def test_panda_fingers_follow_the_tendon_and_servo(self):
        d = descriptors(self.e)[0]
        g = d['gripper']
        self.assertEqual(g['actuators'], d['channels']['gripper']['actuators'])
        labels = [self.e.model.body_label[f['body_index']].rsplit('/', 1)[-1] for f in g['fingers']]
        self.assertEqual(sorted(labels), ['left_finger', 'right_finger'])
        for f in g['fingers']:
            self.assertEqual(f['kind'], 'prismatic')
            self.assertEqual(f['mapping'], 'position_servo')
            self.assertAlmostEqual(sum(v * v for v in f['axis']), 1.0, places=6)
        # The servo equilibrium predicts the settled finger joint from the home control (within the joint limit).
        binding = self.e.model_bindings[0]
        for _ in range(200):
            self.e.step()
        with self.e.read_state() as state:
            q = state.joint_q.numpy()
        model = self.e.model
        starts = model.joint_q_start.numpy(); children = model.joint_child.numpy()
        for f in g['fingers']:
            joint = next(j for j in range(model.joint_count) if int(children[j]) == f['body_index'])
            predicted = min(max(f['q_at_zero'] + f['dq_dctrl'] * binding.initial_controls[f['actuator']], f['limit'][0]), f['limit'][1])
            self.assertAlmostEqual(float(q[int(starts[joint])]), predicted, delta=2e-3)

    def test_mirrored_finger_follows_the_joint_equality(self):
        # YAM: the actuator drives left_finger; right_finger is coupled by an equality, not by the actuator.
        e = self.build('tests/fixtures/yam-linear-4310.json')
        g = descriptors(e)[0]['gripper']
        by_body = {e.model.body_label[f['body_index']].rsplit('/', 1)[-1]: f for f in g['fingers']}
        self.assertEqual(sorted(by_body), ['left_finger', 'right_finger'])
        self.assertEqual(by_body['left_finger']['mapping'], 'position_servo')
        self.assertEqual(by_body['right_finger']['mapping'], 'joint_equality')
        native = e.model.mujoco
        c0, c1 = (float(v) for v in native.equality_constraint_polycoef.numpy()[0][:2])
        self.assertAlmostEqual(by_body['right_finger']['dq_dctrl'], by_body['left_finger']['dq_dctrl'] / c1)
        # The published relation matches the simulated fingers.
        for _ in range(200):
            e.step()
        with e.read_state() as state:
            q = state.joint_q.numpy()
        starts = e.model.joint_q_start.numpy(); children = e.model.joint_child.numpy()
        value = lambda f: float(q[int(starts[next(j for j in range(e.model.joint_count) if int(children[j]) == f['body_index'])])])
        self.assertAlmostEqual(value(by_body['left_finger']), c0 + c1 * value(by_body['right_finger']), delta=2e-3)


    def test_library_gripper_with_passive_stiffness_matches_native_mujoco(self):
        # UMI (menagerie): tendon split over two slide fingers with stiffness=100; kp=1000 servo. The static balance
        # must include the springs (q = 0.833*ctrl), checked against native MuJoCo at mid and full control.
        import types
        import mujoco
        import newton
        from ars.world.robots.tcp import gripper_motion
        xml = str(ROOT / 'third_party/mujoco_menagerie/umi_gripper/umi_gripper.xml')
        builder = newton.ModelBuilder(); newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(xml, parse_mujoco_options=False, ctrl_direct=True, convert_mjc_equality_constraints=False, parse_sites=True,
                         collapse_fixed_joints=False, ignore_inertial_definitions=False)
        model = builder.finalize(device='cpu')
        labels = [str(label).split('/')[-1] for label in model.mujoco.actuator_label]
        facts = gripper_motion(model, types.SimpleNamespace(actuators={n: i for i, n in enumerate(labels)}), ['fingers_actuator'])
        self.assertEqual(len(facts['fingers']), 2)
        native = mujoco.MjModel.from_xml_path(xml); data = mujoco.MjData(native); act = native.actuator('fingers_actuator').id
        children = model.joint_child.numpy()
        for ctrl in (.025, .05):
            mujoco.mj_resetData(native, data); data.ctrl[act] = ctrl
            for _ in range(4000):
                mujoco.mj_step(native, data)
            for f in facts['fingers']:
                joint = next(j for j in range(model.joint_count) if int(children[j]) == f['body_index'])
                name = str(model.joint_label[joint]).split('/')[-1]
                self.assertAlmostEqual(data.qpos[native.joint(name).qposadr[0]], f['q_at_zero'] + f['dq_dctrl'] * ctrl, delta=5e-4)

if __name__ == '__main__':
    unittest.main()
