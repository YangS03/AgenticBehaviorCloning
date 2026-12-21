"""Every committed sensor part pack passes its hard pack checks and prepares as a 0-DoF local robot."""
from pathlib import Path
import tempfile
import unittest
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.sensors.checks import pack_checks

ROOT = Path(__file__).resolve().parents[2]


class SensorPacksTest(unittest.TestCase):
    def test_all_sensor_packs(self):
        packs = sorted(p.parent for p in (ROOT / 'content/robots/sensors').glob('*/sensor.json'))
        self.assertGreaterEqual(len(packs), 11)
        with tempfile.TemporaryDirectory() as cache:
            for pack in packs:
                with self.subTest(pack.name):
                    RobotManager(pack, cache).prepare(pack / 'manifest.json')
                    result = pack_checks(pack)
                    self.assertEqual(result['contract'], 'PASS', [r for r in result['rows'] if not r['passed']])


if __name__ == '__main__':
    unittest.main()
