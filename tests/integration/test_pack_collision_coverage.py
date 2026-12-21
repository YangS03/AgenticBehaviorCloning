"""Collision coverage of every robot pack (moved from unit, gate audit D9): selected when a pack, the known-gaps file or
the checked code changes; tests/unit/test_robot_collision_coverage.py keeps the single-pack and synthetic cases."""
import json
from pathlib import Path
import tempfile
import unittest

from ars.world.robots.parts.playtest.reports import pack_coverage


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / 'content/robots'


class PackCollisionCoverage(unittest.TestCase):
    def test_pack_collision_coverage(self):
        gaps = json.loads((ROOT / 'docs/known-gaps/robot-collision-coverage.json').read_bytes())['packs']
        with tempfile.TemporaryDirectory() as cache:
            for manifest in sorted(LIBRARY.rglob('manifest.json')):
                with self.subTest(pack=manifest.relative_to(ROOT)):
                    result = pack_coverage(manifest, cache)
                    known = gaps.get(manifest.parent.relative_to(ROOT).as_posix(), {})
                    for name, row in result['bodies'].items():
                        if 'pad_deviation_m' in row:
                            self.assertIsNotNone(row['pad_deviation_m'], name)
                            self.assertLessEqual(row['pad_deviation_m'], result['deviation_max_m'], name)
                        if row['passed']:
                            continue
                        self.assertIn(name, known, (name, row))
                        if row['visual_without_collision']:
                            self.assertEqual(known[name], 'missing')
                        else:
                            self.assertIsInstance(known[name], (int, float), name)
                            self.assertLessEqual(row['deviation_m'] * 1000, known[name], name)


if __name__ == '__main__':
    unittest.main()
