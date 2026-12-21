"""Extreme composition cases. Case 1: arm on arm, UR10e carrying a
Piper (accepted) and a UR5e (payload overrun warned, refused because no carrying pose holds it). Specs live in examples/mobile-robots/robot-composition."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from ars.base.project.loading import load_project
from ars.world.robots.parts.checks import CARRY_TORQUE_MARGIN, torque_checks
from ars.world.robots.parts.compose import compose_tree
from ars.base.contracts.robots.acceptance import REST_DEG, REST_M
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / 'examples/mobile-robots/robot-composition'
ARM_JOINTS = [f'{n}_joint' for n in ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')] + [f'piper__joint{i}' for i in range(1, 7)]


def compose(name, folder):
    spec = json.loads((SPECS / f'{name}.json').read_text(encoding='utf-8'))
    return compose_tree(spec, Path(folder) / name, repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=Path(folder) / 'cache')


def cuda_available():
    import warp as wp
    wp.init()
    return wp.get_cuda_device_count() > 0


class ArmOnArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.result = compose('ur10e-piper-stacked', cls.folder.name)
        cls.manifest = Path(cls.result['manifest'])

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_payload_torque_and_frames(self):
        ports = self.result['edges'][0]['ports']
        self.assertEqual(ports['adapter'], 'generated')
        self.assertEqual(ports['adapter_rule'], 'bolt circles')
        diameter = (70 * np.sqrt(2) + 20) / 1000
        self.assertAlmostEqual(ports['adapter_diameter_m'], diameter)
        self.assertAlmostEqual(ports['adapter_mass_kg'], 2700 * np.pi * (diameter / 2) ** 2 * 0.010)
        (row,) = self.result['tree_load']
        self.assertEqual(row['check'], 'payload.base_arm/flange')
        self.assertTrue(row['passed'])
        self.assertAlmostEqual(row['value'], 2.37 + ports['adapter_mass_kg'] + 1.5, delta=0.3)
        self.assertEqual(row['threshold'], 12.5)
        self.assertEqual(row['info']['rated_mass_kg'], {'piper': 4.2})
        rows = torque_checks(self.manifest)
        torque = {r['check'][len('torque.'):]: r for r in rows if r['check'].startswith('torque.')}
        rated = [r for r in rows if r['check'].startswith('torque_rated.')]
        self.assertEqual(len(rated), len(torque))
        self.assertTrue(all(r['passed'] is None for r in rated))
        carry = self.result['carry_pose']['base_arm']
        self.assertGreaterEqual(carry['targets_reached'], 1)
        self.assertLessEqual(carry['torque_max'], CARRY_TORQUE_MARGIN)
        import mujoco
        manifest = json.loads(self.manifest.read_text())
        model = mujoco.MjModel.from_xml_path(str(self.manifest.parent / manifest['entry']))
        key = model.key('assembly_home')
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, key.id); mujoco.mj_forward(model, data)
        self.assertFalse(any(c.dist < 0 for c in data.contact[:data.ncon]))
        for name, q in carry['joints'].items():
            joint = model.joint(name).id
            self.assertAlmostEqual(key.qpos[model.jnt_qposadr[joint]], q)
            for a in range(model.nu):
                if model.actuator_trnid[a, 0] == joint:
                    self.assertAlmostEqual(key.ctrl[a], q)
        self.assertLessEqual(set(ARM_JOINTS), set(torque))
        worst = max(torque.values(), key=lambda r: r['value'])
        print('worst torque row:', worst['check'], round(worst['value'], 3), 'of', worst['threshold'], worst['formula'])
        self.assertEqual([k for k, r in torque.items() if not r['passed']], [])
        frames = json.loads((self.manifest.parent / 'semantics.json').read_text(encoding='utf-8'))['tcp_frames']
        self.assertEqual(len(frames['piper']['joints']), 6)
        self.assertEqual(frames['chain']['joints'], ARM_JOINTS)
        self.assertEqual((frames['chain']['site'], frames['chain']['gripper']), (frames['piper']['site'], frames['piper']['gripper']))
        self.assertEqual(frames['default']['gripper'], [])  # the base arm's own frame keeps its own (empty) gripper

    def test_ik_reaches_seeded_targets(self):
        from ars.world.robots.tcp import TcpSolver
        scene = Path(self.folder.name) / 'scene.json'
        scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[], ground_height=-10, robots=[dict(
            name='robot', pack=str(self.manifest), source_root=str(self.manifest.parent), position=[0, 0, 0])])))
        execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=Path(self.folder.name) / 'cache')
        self.addCleanup(execution.close)
        rng = np.random.default_rng(0)
        for tcp, dof in (('piper', 6), ('chain', 12)):
            local = TcpSolver(execution, 'robot', tcp).local
            lower, upper = np.array(local.problem.lower), np.array(local.problem.upper)
            self.assertEqual(len(lower), dof)
            for _ in range(5):
                q = lower + rng.random(dof) * (upper - lower)
                target = local.read_kinematics('robot_fk', {'q': q.tolist()})['pose']
                solved = local.read_kinematics('robot_ik', {'seed': None, 'target_pose_in_base': target})
                self.assertLess(solved['residual']['position_error_m'], 1e-3, (tcp, q))
                self.assertLess(solved['residual']['orientation_error_rad'], np.radians(0.5), (tcp, q))

    def test_ur5e_on_ur10e_overruns_payload_and_is_refused_by_carry_pose(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'refused by carry pose: base_arm: no candidate passes the carrying filters'):
                compose('ur10e-ur5e-negative', folder)
            provenance = json.loads((Path(folder) / 'ur10e-ur5e-negative/provenance.json').read_text(encoding='utf-8'))
        (row,) = [c for c in provenance['edges'][0]['checks'] if c['check'] == 'payload']
        plate = 2700 * np.pi * 0.076 ** 2 * 0.010  # max(50, 132) + 20 mm; UR5e mounting figure
        self.assertIs(row['passed'], False)
        self.assertAlmostEqual(row['value'], 20.99 + plate + 5.0, delta=0.5)
        self.assertEqual(row['threshold'], 12.5)
        self.assertAlmostEqual(row['margin'], 12.5 - row['value'], delta=1e-9)

    def test_spec_shape(self):
        from ars.base.contracts.robots.parts import COMPOSER, assembly_id, validate_composition
        spec = json.loads((SPECS / 'ur10e-piper-stacked.json').read_text(encoding='utf-8'))
        self.assertEqual(assembly_id(spec), assembly_id({**spec, 'composer': 'ars-compose-tree-1'}))  # v1 accepted, lowered by v2
        self.assertEqual(json.loads(Path(self.result['provenance']).read_text())['composer'], COMPOSER)
        for bad, text in (({**spec, 'semantics': {'base': {'mode': 'fixed'}}}, r'robots\[i\]\.base'),
                          ({**spec, 'root': {**spec['root'], 'attach_to': 'table'}}, r'robots\[i\]\.placement'),
                          ({**spec, 'semantics': {'tcp_frames': {'x': {'frame': 'piper', 'through': ['piper', 'base_arm']}}}}, 'root -> tip')):
            with self.assertRaisesRegex(ValueError, text):
                validate_composition(bad)

    def playtests(self):
        """sweep + hold through the generic playtest, on CPU and on CUDA when a device exists (run once per class)."""
        if not hasattr(ArmOnArm, 'results'):
            from ars.app.evaluation.robots.playtest import run
            shutil.copyfile(SPECS / 'ur10e-piper-stacked.playtest.json', self.manifest.with_name('playtest.json'))
            ArmOnArm.results = {device: run(self.manifest, Path(self.folder.name) / f'playtest-{device}', device=device,
                                            scenarios=['sweep', 'hold'], render=False)
                                for device in (('cpu', 'cuda') if cuda_available() else ('cpu',))}
            for device, result in ArmOnArm.results.items():
                hold = result['scenarios']['hold']
                print(device, 'hold drift:', {k: hold.get(k) for k in ('home', 'stretched')})
        return ArmOnArm.results

    def test_playtest_sweep_and_home_hold(self):
        for device, result in self.playtests().items():
            with self.subTest(device=device):
                self.assertTrue(result['scenarios']['sweep']['passed'])
                home = result['scenarios']['hold']['home']
                self.assertLess(home['displacement_m'], REST_M)
                self.assertLess(home['rotation_deg'], REST_DEG)

    # Known gap KG-ROB-007 (docs/known-gaps/piper-wrist-servo-stretched-hold.md), threshold unchanged: the Piper's own
    # wrist servos (joint5/6: kp 10, kv 1.5) are still converging when the 5 s window starts; the UR10e joints do not
    # move, and the Piper alone fails the same window. Owner: robot pack lane.
    @unittest.expectedFailure
    def test_playtest_stretched_hold(self):
        for device, result in self.playtests().items():
            with self.subTest(device=device):
                stretched = result['scenarios']['hold']['stretched']
                self.assertLess(stretched['displacement_m'], REST_M)
                self.assertLess(stretched['rotation_deg'], REST_DEG)


if __name__ == '__main__':
    unittest.main()
