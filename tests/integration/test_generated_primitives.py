import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/sensing-render/generated-primitives/primitives.py'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
REST_TILT_DEG = 3.       # intended face down: the authored +Z within this of world +Z
REST_SPEED_M_S = .005
SILHOUETTE_MIN = .9      # visual vs collider silhouette IoU per body and view
BOX_IOU_MIN = .9


def example():
    spec = importlib.util.spec_from_file_location('generated_primitives_example', EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeneratedPrimitivesScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'), ignore_cleanup_errors=True)
        cls.example = example()
        cls.scene = cls.example.build_scene(Path(cls.tmp.name) / 'scene', tilt_deg=8., seed=0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tilted_drop_rests_on_the_intended_face(self):
        import mujoco
        _, final, _ = self.example.run(self.scene, DEVICE, seconds=3.)
        names = [row['name'] for row in json_objects()]
        self.assertEqual(sorted(final), sorted(names))
        for name, row in final.items():
            with self.subTest(name):
                self.assertLess(row['tilt_deg'], REST_TILT_DEG, row)
                self.assertLess(row['speed_m_s'], REST_SPEED_M_S, row)
                self.assertGreater(row['height_m'], self.example.TOP_Z, row)
                # the scene compile keeps the pack's explicit <inertial> (no geom density added on top)
                native = mujoco.MjModel.from_xml_path(str(self.scene.parent / 'source' / name / f'{name}.xml'))
                self.assertAlmostEqual(row['mass_kg'], native.body(name).mass[0], delta=1e-5)

    def test_final_view_matches_the_colliders(self):
        from ars.app.runtime.media.recording import render_recording
        out = Path(self.tmp.name) / 'start.mp4'
        result = render_recording(None, out, scene=self.scene, renderer='newton_warp', cameras=['front'],
                                  size=self.example.CAMERA['size'], device=DEVICE, check_geometry=True)
        geometry = result['geometry']
        rows = {row['label'].split('/')[0]: row for row in geometry['worst']}
        self.assertEqual(geometry['flagged'], 0, geometry['warnings'])
        for name in [row['name'] for row in json_objects()]:
            with self.subTest(name):
                row = rows[name]
                self.assertEqual((row['invisible_colliders'], row['pass_through_shapes']), (0, 0))
                self.assertGreaterEqual(row['box_iou'], BOX_IOU_MIN)
                self.assertGreaterEqual(min(row['silhouette_iou'].values()), SILHOUETTE_MIN, row)


def json_objects():
    import json
    return json.loads((EXAMPLE.parent / 'shapes.json').read_text(encoding='utf-8'))['objects']


class CupGrasp(unittest.TestCase):
    """MuJoCo smoke test of the packed sector pieces under a squeeze: two position-controlled fingers close on the cup
    wall, lift it 6 cm and hold it."""

    def test_parallel_jaw_lifts_the_cup(self):
        import mujoco
        from ars.world.assets.build.pack import build
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            cup = next(row['geom'] for row in json_objects() if row['name'] == 'cup')
            report = build(Path(tmp) / 'cup', 'cup', dict(kind='primitives', geoms=[dict(cup, friction=[1., .005, .0001])]))
            entry = Path(tmp) / 'cup' / report['entry']
            document = ET.parse(entry).getroot()
            document.find('compiler').set('meshdir', str(entry.parent / 'meshes'))
            ET.SubElement(document, 'option', timestep='0.002', cone='elliptic', impratio='10')
            world = document.find('worldbody')
            world.find("body[@name='cup']").set('pos', f"0 0 {cup['height'] / 2:.4f}")
            ET.SubElement(world, 'geom', name='floor', type='plane', size='1 1 .1')
            hand = ET.SubElement(world, 'body', name='hand', pos=f"0 0 {cup['height'] / 2:.4f}")
            ET.SubElement(hand, 'joint', name='lift', type='slide', axis='0 0 1', range='-0.1 0.2', damping='50')
            ET.SubElement(hand, 'geom', name='palm', type='box', size='.01 .07 .01', pos='0 0 .06', density='1000',
                          contype='0', conaffinity='0')
            opening = cup['radius'] + .02
            for side, sign in (('left', 1), ('right', -1)):
                finger = ET.SubElement(hand, 'body', name=side, pos=f'0 {sign * opening:.4f} 0')
                ET.SubElement(finger, 'joint', name=side, type='slide', axis=f'0 {-sign} 0', range='0 0.05', damping='10')
                # stiff, heavy pads (priority: their solref and friction win): MuJoCo's default soft contact lets a
                # light pad squeezed at 10 N sink centimetres, straight through a 4 mm wall
                ET.SubElement(finger, 'geom', name=f'{side}_pad', type='box', size='.012 .004 .02', density='5000',
                              priority='1', solref='.004 1', friction='1 .005 .0001', rgba='.2 .2 .2 1')
            actuators = ET.SubElement(document, 'actuator')
            ET.SubElement(actuators, 'position', name='lift', joint='lift', kp='4000', ctrlrange='-0.1 0.2')
            for side in ('left', 'right'):
                ET.SubElement(actuators, 'position', name=side, joint=side, kp='300', ctrlrange='0 0.05',
                              forcerange='-10 10')
            model = mujoco.MjModel.from_xml_string(ET.tostring(document, encoding='unicode'))
            data = mujoco.MjData(model)
            cup_body = model.body('cup').id

            def run(seconds, lift, close):
                """Hold `close` on both fingers and ramp the lift target linearly to `lift` over `seconds`."""
                start, steps = data.ctrl[0], round(seconds / model.opt.timestep)
                for k in range(steps):
                    data.ctrl[:] = [start + (lift - start) * (k + 1) / steps, close, close]
                    mujoco.mj_step(model, data)

            run(.5, 0., 0.)
            rest = data.xpos[cup_body].copy()
            run(1., 0., .03)  # squeeze: the pads stop on the wall (0.02 m gap each side)
            run(1.5, .06, .03)
            run(1., .06, .03)
            lifted = data.xpos[cup_body] - rest
            hand_z = data.xpos[model.body('hand').id][2] - cup['height'] / 2
            up = data.xmat[cup_body].reshape(3, 3)[:, 2]
        self.assertAlmostEqual(lifted[2], .06, delta=.006)
        self.assertLess(abs(lifted[2] - hand_z), .004)
        self.assertLess(np.linalg.norm(lifted[:2]), .005)
        self.assertGreater(up[2], np.cos(np.radians(5)))


if __name__ == '__main__':
    unittest.main()
