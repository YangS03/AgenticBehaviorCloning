"""Playground mobile-manipulator-assembly (examples/mobile-robots/mobile-manipulator-assembly): compose AgileX Ranger +
reviewed Gen3 pedestal + Kinova Gen3 + Robotiq 2F-85 from the catalogue, run the composition checks, then drive to the
table, grasp the box by IK and lift it by contact only. CPU physics, no video (several minutes: the composer's physics
verification runs once per fresh cache)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

EXAMPLE = Path(__file__).resolve().parents[2] / 'examples/mobile-robots/mobile-manipulator-assembly'


def load():
    spec = importlib.util.spec_from_file_location('mobile_manipulator_assembly', EXAMPLE / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MobileAssemblyTests(unittest.TestCase):
    def test_compose_check_drive_grasp_lift(self):
        example = load()
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            report = example.run(Path(tmp) / 'run', device='cpu')
            provenance = json.loads((Path(tmp) / 'run/pack/provenance.json').read_bytes())
            scene = json.loads((Path(tmp) / 'run/scene.json').read_bytes())
        edge = provenance['edges'][0]['ports']
        self.assertEqual((edge['adapter'], edge['adapter_id']), ('reviewed', 'agilex-ranger-kinova-gen3'))
        self.assertEqual(edge['adapter_values']['height_m'], .2)
        composition = report['composition']
        self.assertTrue(composition['tipping_passed'])
        self.assertTrue(composition['reach_passed'])
        self.assertTrue(composition['home_contacts_passed'])
        self.assertTrue(all(load <= limit for _, load, limit in composition['tree_load']))
        self.assertTrue(composition['verification']['kinova-gen3.robotiq-2f85.grasp'])
        # Statistical worst case over random poses, reported (README): the run's own poses are what the grasp uses.
        self.assertIn('torque.arm__joint_2', {r['check'] for r in report['checks']})
        # Contact only: the scene has no constraints or rules, the box is a free body.
        self.assertFalse(scene.get('constraints') or scene.get('rules'))
        run = report['run']
        self.assertEqual(run['base_move']['status'], 'reached')
        self.assertLess(run['base_arrival_error_m'], .02)
        self.assertTrue(all(v['ik_position_error_m'] < .005 for v in run['ik'].values()))
        self.assertTrue(run['lifted_by_contact'], {k: v for k, v in run.items() if k != 'trace'})
        self.assertGreater(run['grip_held']['normal_N'], 0)
        self.assertEqual(run['grip_held']['support_N'], 0)


if __name__ == '__main__':
    unittest.main()
