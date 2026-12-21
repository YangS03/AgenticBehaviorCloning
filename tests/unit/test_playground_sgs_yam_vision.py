"""SGS-YAM vision playground (examples/playground/sgs-yam/vision): the camera rows and render ranges pass their
contracts, and the gap-check statistics behave on synthetic features. No rendering, no torchvision."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
VISION = ROOT / 'examples' / 'playground' / 'sgs-yam' / 'vision'


def load(name):
    spec = importlib.util.spec_from_file_location(f'sgs_yam_vision_{name}', VISION / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class SgsYamVisionTest(unittest.TestCase):
    def test_render_ranges_validate(self):
        from ars.base.contracts.learning.render_randomization import validate
        render = validate(json.loads((VISION / 'render.json').read_text()))
        look = render['cameras']['third']['look_at']
        self.assertEqual(len(look['keep_in_view']['points_m']), 4)     # every baseplate corner stays in view
        self.assertEqual((look['keep_in_view']['edge_band'], look['keep_in_view']['edge_points']), (.1, 3))  # fills the frame
        self.assertEqual(render['background']['shapes'], ['ground'])
        self.assertEqual(list(look['fov_deg']), [58., 80.])
        self.assertGreaterEqual(look['keep_out']['radius_m'], .49 + .05)   # a stand outside the YAM reach (0.49 m) + margin
        self.assertEqual(look['keep_out']['side_m'], 0.)                   # never on the robot's side of the board
        self.assertLessEqual(look['occlusion']['max_fraction'], .3)        # the arm hides at most 30 % of the board
        palettes = {tuple(map(tuple, entry['palette'])) for entry in render['colors']}
        self.assertEqual(palettes, {((.7, .21, .19), (.88, .87, .83), (.17, .17, .18))})  # red / white / black PLA

    def test_camera_rows(self):
        from ars.app.learning.cameras import camera_fields, scaled_calibration
        from ars.base.contracts.render.camera import CameraRig
        rows = {row['id']: row for row in json.loads((VISION / 'cameras.json').read_text())['cameras']}
        self.assertEqual(set(rows), {'wrist', 'third'})
        self.assertEqual(rows['wrist']['mount'], dict(kind='sensor', instance='robot', sensor='wrist_cam', stream='color'))
        third = {k: v for k, v in rows['third'].items() if k != 'size'}
        camera = CameraRig.from_dict({'schema': 'ars.camera-rig.v1', 'cameras': [third]}, ()).cameras[0]
        width, height, (fx, _, _, _) = scaled_calibration(camera, None)
        self.assertAlmostEqual(math.degrees(2 * math.atan(width / 2 / fx)), 74., places=2)  # middle of fov_deg
        self.assertEqual(camera_fields(['camera.wrist.rgb', 'camera.third.rgb', 'prev_action']),
                         {'wrist': {'rgb'}, 'third': {'rgb'}})

    def test_gap_statistics(self):
        gap = load('gap_check')
        g = torch.Generator().manual_seed(0)
        a = torch.randn(300, 16, generator=g, dtype=torch.float64)
        b = torch.randn(300, 16, generator=g, dtype=torch.float64)
        shifted = b + 1.5
        self.assertLess(abs(gap.kid(a, b, subsets=20)['mean']), 0.02)
        self.assertGreater(gap.kid(a, shifted, subsets=20)['mean'], 0.1)
        self.assertLess(gap.probe(a, b)['held_out_accuracy'], .65)
        self.assertGreater(gap.probe(a, shifted)['held_out_accuracy'], .95)
        self.assertGreater(gap.nearest(a, b)['real_nn_is_sim'], .3)
        self.assertLess(gap.nearest(a, shifted)['real_nn_is_sim'], .05)

    def test_aux_gate(self):
        gap = load('gap_check')
        rows = [dict(frame='0', pred=dict(board_xy_m=[.003, 0.], board_yaw_deg=359.), ref=dict(board_xy_m=[0., 0.], board_yaw_deg=1.)),
                dict(frame='1', pred=dict(board_xy_m=[0., .01], board_yaw_deg=0.), ref=dict(board_xy_m=[0., 0.], board_yaw_deg=0.))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'aux.json'
            path.write_text(json.dumps(rows))
            report = gap.aux(path)
        self.assertAlmostEqual(report['yaw_deg_median'], 1.)   # 359 vs 1 deg wraps to 2 deg
        self.assertEqual(report['within_gate'], .5)            # 3 mm / 2 deg passes, 10 mm fails
        self.assertAlmostEqual(report['xy_mm_median'], 6.5)


if __name__ == '__main__':
    unittest.main()
