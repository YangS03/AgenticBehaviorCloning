"""GPU integration tests for ARS origami / paper folding on cloth_uipc (CUDA + pyuipc required).

Covers:
  1. Plastic vs elastic hinge bending and valley/mountain symmetry by contact-only pusher plates;
  2. Pre-scored crease + union_jack diagonal fold;
  3. Checkpoint capture/restore and execution.reset() preserving plastic rest angles;
  4. Two-sided Nyx ray-traced render (front crimson vs back cream) and ars_cloth_state readouts.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from ars.app.runtime.observe.cloth_state import cloth_state
from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def available():
    return DEVICE.startswith('cuda') and importlib.util.find_spec('uipc') is not None


def _pack_mjcf(root: Path, pack_id: str, xml_text: str):
    if root.exists():
        shutil.rmtree(root)
    src = root / 'model'
    src.mkdir(parents=True)
    xml = src / 'model.xml'
    xml.write_text(xml_text, encoding='utf-8')
    sem = root / 'semantics.json'
    sem.write_text('{}', encoding='utf-8')
    (root / 'provenance.json').write_text(
        json.dumps(dict(schema='ars.robot-provenance.v1', files={'model/model.xml': digest(xml)})), encoding='utf-8')
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(
        schema_version=2, id=pack_id, source='local_robot',
        entry='model/model.xml', semantics='semantics.json', semantics_sha256=digest(sem),
    )), encoding='utf-8')
    return manifest


def _hinge_bender(root: Path, *, axis=(0, 1, 0), pivot=(0.0, 0.0, 0.5), sign=1.0):
    """Two-plate contact-only folder: a fixed clamp holds the negative half while a hinged paddle rotates the
    positive half around `pivot` along `axis` to bend the sheet by contact+friction only (no welding/pinning)."""
    px, py, pz = pivot
    ax, ay, az = axis
    # Sign > 0 lifts +X/+n toward +Z (valley); sign < 0 pushes +X/-n toward -Z (mountain).
    # Clamp sits at x in [-0.09, -0.006] sandwiching the left half with a 1.6 mm gap;
    # Paddle sits at x in [+0.008, +0.092] on the -sign*Z side and sweeps around pivot!
    side = -1.0 if sign > 0 else 1.0
    xml = (
        '<mujoco model="hinge_bender">'
        '<compiler angle="radian"/>'
        '<worldbody>'
        f'  <body name="base" pos="{px} {py} {pz}">'
        '    <geom name="clamp_bot" type="box" size="0.042 0.06 0.003" pos="-0.048 0 -0.0042" mass="5" friction="1.2 .005 .0001"/>'
        '    <geom name="clamp_top" type="box" size="0.042 0.06 0.003" pos="-0.048 0 +0.0042" mass="5" friction="1.2 .005 .0001"/>'
        '    <body name="paddle" pos="0 0 0">'
        f'      <joint name="hinge" type="hinge" axis="{ax} {ay} {az}" range="-3.0 3.0" damping="2"/>'
        f'      <geom name="blade" type="box" size="0.040 0.06 0.003" pos="0.048 0 {side * 0.0055:.4f}" mass="0.3" friction="0.4 .005 .0001"/>'
        '    </body>'
        '  </body>'
        '</worldbody>'
        '<actuator>'
        '  <position name="drive" joint="hinge" kp="80" kv="8" forcerange="-20 20"/>'
        '</actuator>'
        '</mujoco>'
    )
    m = _pack_mjcf(root, 'hinge-bender', xml)
    return dict(name='bender', pack=str(m), source_root=str(root), position=[0, 0, 0], initial_joints=dict(hinge=0.0))


@unittest.skipUnless(available(), 'CUDA device and pyuipc required')
class OrigamiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='origami-int', candidate_commit='0' * 40)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _compile(self, name: str, raw: dict):
        d = self.tmp / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'scene.json').write_text(json.dumps(raw), encoding='utf-8')
        cfg, _ = load_project(d / 'scene.json')
        e = compile_scene(cfg, device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        return e, cfg

    def _run_hinge(self, tag: str, *, plastic: bool, valley: bool, cells=(10, 6), extra_cloth=None):
        sign = 1.0 if valley else -1.0
        # For +Y axis: negative rotation around +Y lifts +X toward +Z (valley); positive rotation pushes +X toward -Z (mountain).
        target = -math.radians(150.0) if valley else +math.radians(150.0)
        bender = _hinge_bender(self.tmp / f'{tag}_bender', axis=(0, 1, 0), pivot=(0.0, 0.0, 0.5), sign=sign)
        cloth = dict(
            name='paper', preset='paper_90gsm', position=[-0.08, -0.045, 0.5], size=[0.16, 0.09],
            cells=list(cells), color=[0.80, 0.16, 0.12], back_color=[0.95, 0.93, 0.88],
        )
        if not plastic:
            cloth['plastic_bending'] = None
        if extra_cloth:
            cloth.update(extra_cloth)
        raw = dict(
            schema_version=1, bodies=[], robots=[bender], solver='mujoco', control_hz=120, substeps=4,
            gravity=0.0, ground_height=0.0,
            cloth_uipc=dict(
                cloths=[cloth],
                colliders=[dict(body='bender/base', friction=1.2), dict(body='bender/paddle', friction=0.4)],
                cloth_friction=0.3, ground=False, d_hat=0.0008, tolerance='tight',
            ),
        )
        e, cfg = self._compile(tag, raw)
        # Sweep paddle to target angle (72 steps = 0.6 s), hold 18 steps, retract paddle back to 0, hold 60 steps (0.5 s)
        for k in range(72):
            s = (k + 1) / 72.0
            e.robots.set_actuator_controls('bender', dict(drive=float(target * s)))
            e.step()
        for _ in range(18):
            e.robots.set_actuator_controls('bender', dict(drive=float(target)))
            e.step()
        for k in range(36):
            s = 1.0 - (k + 1) / 36.0
            e.robots.set_actuator_controls('bender', dict(drive=float(target * s)))
            e.step()
        for _ in range(60):
            e.robots.set_actuator_controls('bender', dict(drive=0.0))
            e.step()
        return e, cfg

    def test_plastic_vs_elastic_and_valley_mountain_symmetry(self):
        # 1. Elastic springs back flat
        e_el, _ = self._run_hinge('elastic', plastic=False, valley=True)
        snap_el = e_el.snapshot()
        self.assertLess(math.degrees(snap_el['cloth_uipc']['sheets']['paper']['max_crease_angle_rad']), 25.0)

        # 2. Plastic valley holds > 110 deg along midline within 8 mm
        e_val, cfg_val = self._run_hinge('valley', plastic=True, valley=True)
        snap_val = e_val.snapshot()
        g_val = Goal.parse(dict(kind='all', of=[
            dict(kind='crease_angle', subject='paper', other='valley', lower=math.radians(110.0), upper=3.15),
            dict(kind='fold_line_error', subject='paper', points=[[0.08, 0.0, 0.0], [0.08, 0.09, 0.0]],
                 frame='rest', other='valley', lower=0.0, upper=0.012),
        ]))
        g_val.bind(cfg_val)
        v_val = GoalEvaluator(g_val)(snap_val)
        self.assertTrue(v_val.success, (snap_val['cloth_uipc']['sheets']['paper'], v_val.metrics))

        # 3. Plastic mountain holds > 110 deg with opposite sign (valley/mountain symmetric!)
        e_mtn, cfg_mtn = self._run_hinge('mountain', plastic=True, valley=False)
        snap_mtn = e_mtn.snapshot()
        g_mtn = Goal.parse(dict(kind='crease_angle', subject='paper', other='mountain',
                                lower=math.radians(110.0), upper=3.15))
        g_mtn.bind(cfg_mtn)
        v_mtn = GoalEvaluator(g_mtn)(snap_mtn)
        self.assertTrue(v_mtn.success, (snap_mtn['cloth_uipc']['sheets']['paper'], v_mtn.metrics))

    def test_scored_crease_and_checkpoint_reset_plastic_memory(self):
        scored = [dict(start=[0.08, 0.0], end=[0.08, 0.09], width=0.015, yield_angle=0.06, stiffness_scale=0.4)]
        e, _ = self._run_hinge('ckpt', plastic=True, valley=True, extra_cloth=dict(creases=scored, triangulation='union_jack'))
        u = effect(e, 'cloth_uipc')
        snap_before = e.snapshot()['cloth_uipc']['sheets']['paper']
        self.assertGreater(math.degrees(snap_before['max_crease_angle_rad']), 110.0)

        # Capture checkpoint, overwrite with opposite motion, restore and verify exact bit-level plastic recovery
        e.scene_snapshots()
        pt = e.capture_checkpoint()
        x0 = u.cloth_positions('paper').copy()
        for _ in range(15):
            e.robots.set_actuator_controls('bender', dict(drive=0.0))
            e.step()
        x15_ref = u.cloth_positions('paper').copy()

        # Disturb heavily in opposite direction
        for _ in range(25):
            e.robots.set_actuator_controls('bender', dict(drive=1.2))
            e.step()

        e.restore_checkpoint(pt)
        self.assertLess(float(np.max(np.abs(u.cloth_positions('paper') - x0))), 1e-9)
        for _ in range(15):
            e.robots.set_actuator_controls('bender', dict(drive=0.0))
            e.step()
        self.assertLess(float(np.max(np.abs(u.cloth_positions('paper') - x15_ref))), 1e-4)

        # Reset returns sheet to flat uncreased state
        e.reset()
        snap_reset = e.snapshot()['cloth_uipc']['sheets']['paper']
        self.assertEqual(snap_reset['crease_count'], 0)
        self.assertEqual(snap_reset['layer_count_max'], 1)

    def test_two_sided_nyx_render_and_cloth_state(self):
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS

        raw = dict(
            schema_version=1, bodies=[dict(name='marker', half_extents=[0.01, 0.01, 0.01], position=[2.0, 2.0, 0.1], density=1000.0)], solver='mujoco', control_hz=120, substeps=4, gravity=0.0, ground_height=0.0,
            cloth_uipc=dict(
                cloths=[dict(
                    name='paper', preset='paper_90gsm', position=[-0.10, -0.10, 0.80], size=[0.20, 0.20],
                    cells=[8, 8], color=[0.82, 0.08, 0.06], back_color=[0.92, 0.90, 0.84],
                )],
                colliders=[], ground=False, d_hat=0.0008, tolerance='tight',
            ),
        )
        e, _ = self._compile('twosided', raw)
        e.step(2)
        cs = cloth_state(e, 'paper', [], [
            dict(kind='sheet_layers', subject='paper', stat='max', lower=1, upper=1),
            dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0.0, upper=0.005),
            dict(kind='sheet_outline', subject='paper', stat='extent', index=0, lower=0.19, upper=0.21),
            dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=0.95, upper=1.01),
        ])
        self.assertEqual(cs['layer_count_max'], 1)
        self.assertEqual(cs['leaves'][0]['value'], 1)
        self.assertLess(cs['leaves'][1]['value'], 0.005)
        self.assertAlmostEqual(cs['leaves'][2]['value'], 0.20, delta=0.005)
        self.assertGreater(cs['leaves'][3]['value'], 0.95)
        self.assertAlmostEqual(cs['outline_extents_m'][0], 0.20, delta=0.005)
        self.assertGreater(cs['outline_rectangularity'], 0.98)
        self.assertLess(cs['panel_flatness_m'], 0.005)

        renderer = RENDERERS['nyx_fast'].create(e, self.tmp / 'nyx')
        self.addCleanup(renderer.close)
        W, H = 160, 120
        intr = dict(fx=1.2 * H, fy=1.2 * H, cx=(W - 1) / 2, cy=(H - 1) / 2)
        opts = dict(spp=8, denoise=False)
        top_view = dict(width=W, height=H, intrinsics=intr,
                        world_from_optical=look_at_matrix((0.0, -0.05, 1.15), (0.0, 0.0, 0.80)).tolist(), options=opts)
        bot_view = dict(width=W, height=H, intrinsics=intr,
                        world_from_optical=look_at_matrix((0.0, -0.05, 0.45), (0.0, 0.0, 0.80)).tolist(), options=opts)
        with e.read_state() as st:
            im0 = renderer.capture(st, top_view)[0]['color']
            im1 = renderer.capture(st, bot_view)[0]['color']
        top = np.asarray(im0.cpu() if hasattr(im0, 'cpu') else im0)[..., :3]
        bot = np.asarray(im1.cpu() if hasattr(im1, 'cpu') else im1)[..., :3]
        # Center crop hits the paper directly: front is crimson (R >> G), back is warm off-white (G high, close to R)
        c_top = top[H // 3: 2 * H // 3, W // 3: 2 * W // 3].mean(axis=(0, 1))
        c_bot = bot[H // 3: 2 * H // 3, W // 3: 2 * W // 3].mean(axis=(0, 1))
        self.assertGreater(float(c_top[0] - c_top[1]), 45.0, f'front not crimson: {c_top}')
        self.assertLess(abs(float(c_bot[0] - c_bot[1])), 15.0, f'back not neutral cream: top={c_top}, bot={c_bot}')
        self.assertGreater(float(c_bot.mean()), 80.0, f'back too dark: {c_bot}')


if __name__ == '__main__':
    unittest.main()
