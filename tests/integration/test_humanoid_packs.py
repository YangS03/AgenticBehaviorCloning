"""Whole humanoid packs (fixed pelvis): preparation and channel coverage."""
from pathlib import Path
import tempfile
import unittest
from ars.world.robots.manager import RobotManager

ROOT = Path(__file__).resolve().parents[2]
G1 = {'left_arm': 7, 'right_arm': 7, 'waist': 3, 'left_leg': 6, 'right_leg': 6}
PACKS = {
    'unitree-g1-dex3': {**G1, 'left_hand': 7, 'right_hand': 7},
    'unitree-g1-inspire-ftp': {**G1, 'left_hand': 6, 'right_hand': 6},
    'unitree-g1-brainco': {**G1, 'left_hand': 6, 'right_hand': 6},
    'unitree-h1-inspire': {'left_arm': 5, 'right_arm': 5, 'waist': 1, 'left_leg': 5, 'right_leg': 5, 'left_hand': 6, 'right_hand': 6},
}


class HumanoidPackTests(unittest.TestCase):
    def test_prepare_and_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, counts in PACKS.items():
                with self.subTest(pack=name):
                    pack = ROOT / 'content/robots/humanoids' / name
                    ir = RobotManager(pack, Path(directory) / 'cache').prepare(pack / 'manifest.json').ir
                    channels = ir.semantics['channels']
                    self.assertEqual({key: len(value['actuators']) for key, value in channels.items()}, counts)
                    self.assertEqual({key: len(value) for key, value in ir.semantics['joint_groups'].items()}, counts)
                    actuators = [actuator for channel in channels.values() for actuator in channel['actuators']]
                    self.assertEqual(len(actuators), len(set(actuators)))
                    self.assertEqual(set(actuators), {a['name'] for a in ir.actuators})
                    self.assertEqual(set(ir.semantics['tcp_frames']), {'left', 'right'})
