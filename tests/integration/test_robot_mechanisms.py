"""Robot mechanisms example (examples/articulated/robot-mechanisms) on CPU: the composed UR5e + 2F-85 runs the scripted
expert of each task through the ordinary Execution, the behaviour sidecar and script, and reaches the task Goal."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'examples' / 'articulated' / 'robot-mechanisms'


def load(name):
    """The example module `name`; its sibling imports (build, mechanisms) stay bound to it, not in sys.modules."""
    saved = {n: sys.modules.get(n) for n in (p.stem for p in HERE.glob('*.py'))}
    sys.path.insert(0, str(HERE))
    try:
        spec = importlib.util.spec_from_file_location(f'robot_mechanisms_{name}', HERE / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(HERE))
        for n, old in saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


class RobotMechanismsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_module = load('run')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / 'scene'
        cls.scene, cls.tasks = cls.run_module.scene_build.build(cls.out)
        cls.head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def trial(self, name):
        result = self.run_module.trial(self.out, self.scene, self.tasks[name], name, device='cpu', head=self.head)
        self.assertTrue(result['success'], (result['reason'], result['trace']))
        return {row['phase']: row for row in result['trace']}

    def test_drawer_rail_runs_out_first_then_the_drawer_stage(self):
        trace = self.trial('drawer')
        mech = self.run_module.mech
        self.assertGreater(trace['hold']['outer'], mech.STAGE_TRAVEL_M - mech.SEQUENCE_MARGIN_M)
        self.assertAlmostEqual(trace['hold']['outer'] + trace['hold']['inner'], self.run_module.scene_build.DRAWER_TARGET_M, delta=.012)
        self.assertLess(trace['sequence']['inner_before_rail_stop'], .005)

    def test_tape_locks_at_length_then_retracts(self):
        trace = self.trial('tape')
        self.assertEqual(trace['lock']['tape_locked'], 1)
        self.assertAlmostEqual(trace['held']['tape_out_mm'], 250., delta=5.)       # the brake holds it after letting go
        self.assertEqual((trace['retracted']['tape_locked'], trace['retracted']['tape_out_mm'] <= 2.), (0, True))

    def test_keypad_code_is_submitted(self):
        trace = self.trial('keypad')
        self.assertEqual(trace['retreat']['submitted'], 1234)
        self.assertEqual(trace['retreat']['key_presses'], 5)


if __name__ == '__main__':
    unittest.main()
