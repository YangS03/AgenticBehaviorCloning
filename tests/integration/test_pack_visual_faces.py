"""Every robot pack shows outward visual faces (moved from unit, gate audit D9): selected when a pack or the checked code
changes; tests/unit/test_visual_winding.py keeps the synthetic winding cases."""
from pathlib import Path
import tempfile
import unittest

from ars.world.robots.parts.visual_faces import BACK_SHARE_MAX, pack_visual_faces


ROOT = Path(__file__).resolve().parents[2]


class PackVisualFaces(unittest.TestCase):
    def test_leap_contact_pad_surfaces_are_closed(self):
        pack = ROOT / 'content/robots/hands/leap-hand-right/manifest.json'
        with tempfile.TemporaryDirectory() as cache:
            meshes = pack_visual_faces(pack, cache)['meshes']
        for pad in ('tip', 'thumb_tip'):
            self.assertEqual(meshes[pad]['boundary_edges'], 0, pad)

    def test_robot_packs_show_outward_faces(self):
        with tempfile.TemporaryDirectory() as cache:
            for root in (ROOT / 'content/robots',):
                for manifest in sorted(root.rglob('manifest.json')):
                    with self.subTest(pack=manifest.parent.relative_to(ROOT).as_posix()):
                        result = pack_visual_faces(manifest, cache)
                        worst = sorted(result['meshes'].items(), key=lambda item: -item[1]['back_share'])[:3]
                        self.assertEqual(result['extra_obj_faces'], {})
                        self.assertLessEqual(result['back_share'], BACK_SHARE_MAX, worst)


if __name__ == '__main__':
    unittest.main()
