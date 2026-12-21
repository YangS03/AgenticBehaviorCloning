"""Unit tests for contact-driven writing and shared absorbent wet-surface canvas (effects/common/writing)."""
from __future__ import annotations

import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.geometry import Box, StaticShape
from ars.base.contracts.scene.writing import (
    ABSORBENT_PRESETS,
    PEN_PRESETS,
    AbsorbentResponse,
    TargetSpec,
    WritingConfig,
    WritingSurface,
    WritingTool,
    text_to_polylines,
)
from ars.base.tasks.definition import Goal
import tempfile
from pathlib import Path
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.effects.common.writing.canvas import NL_PER_ML, SurfaceCanvas
from ars.world.physics.effects.common.writing.readout import TargetMatcher, canvas_readout


class WritingCanvasTest(unittest.TestCase):
    def test_absorbent_particle_ledger_excludes_dough(self):
        from types import SimpleNamespace
        from ars.base.contracts.scene.particles import ParticleEntity, ParticleFill
        from ars.world.physics.effects.common.writing.effect import WritingEffect
        fill = ParticleFill(volume_ml=1., region=((0., 0., 0.), (.04, .04, .04)))
        particles = [ParticleEntity(name=k, material=k, spacing_m=.01, fill=fill) for k in ('water', 'dough')]
        writing = WritingEffect(SimpleNamespace(config=SimpleNamespace(writing=None, particles=particles),
            model=SimpleNamespace(particle_count=2), particle_spans=[('water', 0, 1), ('dough', 1, 2)]))
        writing.surfaces = [SimpleNamespace(spec=SimpleNamespace(absorbent=AbsorbentResponse()))]
        writing._init_particle_ledger()
        self.assertGreater(writing.particle_rem_q[0], 0)
        self.assertEqual(writing.particle_rem_q[1], 0)

    def test_revision_only_advances_for_visible_ink(self):
        canvas = SurfaceCanvas(((0., 0.), (1., 1.)), resolution=16)
        revision = canvas.revision
        canvas.deposit_stroke(.2, .2, .8, .8, .1, .00001, (0., 0., 0.))
        self.assertEqual(canvas.revision, revision)
        canvas.deposit_stroke(.2, .2, .8, .8, .1, .5, (0., 0., 0.))
        self.assertGreater(canvas.revision, revision)

    def test_target_text_matcher_iou_and_total_ink(self):
        canvas = SurfaceCanvas(((-0.10, -0.07), (0.10, 0.07)), resolution=128)
        target = TargetSpec(text='ARS', box=(0.15, 0.25, 0.85, 0.75), tolerance_m=0.008)
        matcher = TargetMatcher(canvas, target)

        blank = canvas_readout(canvas, matcher=matcher)
        self.assertEqual(blank['total_ink'], 0.0)
        self.assertEqual(blank['target_iou'], 0.0)

        # Trace wrong region -> near-zero IoU.
        canvas.deposit_stroke(-0.095, -0.065, -0.085, -0.065, 0.002, 0.8, (0.05, 0.1, 0.4))
        wrong = canvas_readout(canvas, matcher=matcher)
        self.assertGreater(wrong['total_ink'], 0.0)
        self.assertLess(wrong['target_iou'], 0.05)

        # Trace exact target polylines -> high IoU & F1.
        canvas.reset()
        (u0, v0), _ = canvas.uv_bounds
        for line in target.resolved_polylines():
            pts = [(u0 + pu * canvas.du, v0 + pv * canvas.dv) for pu, pv in line]
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                canvas.deposit_stroke(ax, ay, bx, by, 0.0022, 0.85, (0.05, 0.1, 0.4))
        traced = canvas_readout(canvas, matcher=matcher)
        self.assertGreater(traced['target_iou'], 0.75)
        self.assertGreater(traced['target_f1'], 0.85)
        self.assertGreater(traced['target_recall'], 0.90)
        self.assertGreater(traced['stroke_length_m'], 0.10)

    def test_exact_int64_nl_ledger_wicking_evaporation_and_wet_ink_bleed(self):
        canvas = SurfaceCanvas(((-0.10, -0.10), (0.10, 0.10)), resolution=96, capacity_ml_per_m2=150.0, darken=0.35)
        # Draw two identical crisp lines: left (will stay dry) and right (will be wetted).
        canvas.deposit_stroke(-0.06, -0.04, -0.06, 0.04, 0.0025, 0.95, (0.04, 0.08, 0.40))
        canvas.deposit_stroke(0.05, -0.04, 0.05, 0.04, 0.0025, 0.95, (0.04, 0.08, 0.40))
        left_dry_before = canvas.ink[:, :canvas.n // 2].copy()
        bleed_before = canvas_readout(canvas)['bleed_spread']

        # Absorb 1.5 mL (= 1_500_000 nL) onto the right line.
        want_nl = int(1.5 * NL_PER_ML)
        taken = canvas.absorb_nl(0.05, 0.0, 0.030, want_nl)
        self.assertGreater(taken, 0)
        self.assertEqual(int(canvas.absorbed_nl.sum()), int(canvas.ledger_nl[0]))
        self.assertEqual(int(canvas.ledger_nl[0]), taken)

        # Conservative wicking + wetness-gated ink bleed.
        for _ in range(30):
            canvas.diffuse(0.05, wicking_m2_s=3.0e-5, ink_bleed_m2_s=5.0e-5)
        # Exact int64 conservation across wicking (zero drift!).
        self.assertEqual(int(canvas.absorbed_nl.sum()), int(canvas.ledger_nl[0]))
        # Dry left half stays untouched; wet right half blurs and increases bleed_spread.
        np.testing.assert_array_equal(canvas.ink[:, :canvas.n // 2], left_dry_before)
        bleed_after = canvas_readout(canvas)['bleed_spread']
        self.assertGreater(bleed_after, bleed_before + 0.08)

        # Wetness darkens the rendered RGB compared to dry background.
        rgb = canvas.render_rgb()
        self.assertEqual(rgb.shape, (96, 96, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        # Dry corner vs wet region (away from stroke) -> wet region is darker.
        dry_luma = float(rgb[5, 5].mean())
        wet_luma = float(rgb[48, 82].mean())
        self.assertLess(wet_luma, dry_luma - 10.0)

        # Evaporation conserves absorbed_nl.sum() + evaporated_nl == total_absorbed_nl exactly.
        evap = canvas.evaporate(1.0, rate_s=0.5)
        self.assertGreater(evap, 0)
        self.assertEqual(int(canvas.absorbed_nl.sum()) + int(canvas.ledger_nl[1]), int(canvas.ledger_nl[0]))

    def test_presets_and_film_vs_absorbent_response(self):
        self.assertEqual(set(PEN_PRESETS), {'ballpoint', 'marker', 'fountain', 'pencil'})
        self.assertEqual(set(ABSORBENT_PRESETS), {'paper', 'tissue', 'film'})
        film = AbsorbentResponse.from_dict({'preset': 'film'})
        paper = AbsorbentResponse.from_dict({'preset': 'paper'})
        self.assertEqual(film.kind, 'film')
        self.assertEqual(film.bending_soften_min, 1.0)
        self.assertEqual(film.ink_bleed_m2_s, 0.0)
        self.assertEqual(paper.kind, 'absorbent')
        self.assertLess(paper.bending_soften_min, 0.2)
        self.assertGreater(paper.ink_bleed_m2_s, 0.0)
        self.assertGreater(len(text_to_polylines('ARS')), 3)


def _rigid_pen_scene(pen_z: float, pen_mass: float = 0.05, preset: str = 'ballpoint',
                     pen_quat=(0.0, 0.0, 0.0, 1.0), ink_capacity=None):
    """Minimal MuJoCo CPU scene: static rigid pad + rigid pen body above or resting on it."""
    pad = StaticShape(name='pad', kind='box', position=(0.0, 0.0, 0.02), half_extents=(0.12, 0.10, 0.02))
    # Pen half-height 0.05 m -> volume = 8 * 0.005 * 0.005 * 0.05 = 1e-5 m^3 -> density = pen_mass / 1e-5.
    pen = Box(name='pen', position=(0.0, 0.0, pen_z), quaternion=pen_quat,
              half_extents=(0.005, 0.005, 0.05), density=pen_mass / 1e-5)
    tool = WritingTool.from_dict(dict(
        name='nib', body='pen', tip_local=(0.0, 0.0, -0.05), axis_local=(0.0, 0.0, 1.0),
        preset=preset, tip_radius_m=0.020, ink_capacity=ink_capacity,
    ))
    surf = WritingSurface(
        name='pad_canvas', target='pad', target_kind='rigid', resolution=128,
        tools=(tool,),
        target_pattern=TargetSpec(polylines=(((0.45, 0.50), (0.55, 0.50)),), tolerance_m=0.012),
    )
    return SceneConfig(
        bodies=(pen,), statics=(pad,),
        solver='mujoco',
        control_hz=50.0,
        substeps=4,
        writing=WritingConfig(surfaces=(surf,)),
    )


class WritingUnitTest(unittest.TestCase):
    def test_deposition_only_on_contact(self):
        from ars.world.scene.compiler import compile_scene
        # Hovering pen (bottom at z=0.08, pad top at z=0.04) with zero gravity -> no contact, zero ink.
        cfg = _rigid_pen_scene(pen_z=0.13, pen_mass=0.05)
        cfg = SceneConfig(**{**cfg.__dict__, 'gravity': 0.0})
        with tempfile.TemporaryDirectory() as td:
            ex = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=Path(td), checkpoints=False)
            for _ in range(15):
                ex.step()
            snap = ex.snapshot()
            self.assertEqual(snap['surface_canvas']['pad_canvas']['total_ink'], 0.0)
            self.assertEqual(snap['surface_canvas']['pad_canvas']['inked_fraction'], 0.0)

    def test_width_and_darkness_rise_with_force(self):
        from ars.world.scene.compiler import compile_scene
        # Light pen (0.02 kg -> ~0.20 N) vs heavy pen (0.20 kg -> ~1.96 N) resting on the pad.
        with tempfile.TemporaryDirectory() as td:
            light_ex = compile_scene(_rigid_pen_scene(pen_z=0.091, pen_mass=0.02), device='cpu', use_cuda_graph=False, cache=Path(td) / 'l', checkpoints=False)
            heavy_ex = compile_scene(_rigid_pen_scene(pen_z=0.091, pen_mass=0.20), device='cpu', use_cuda_graph=False, cache=Path(td) / 'h', checkpoints=False)
            for _ in range(12):
                light_ex.step()
                heavy_ex.step()
            light_row = light_ex.snapshot()['surface_canvas']['pad_canvas']
            heavy_row = heavy_ex.snapshot()['surface_canvas']['pad_canvas']
        self.assertGreater(light_row['total_ink'], 0.0)
        self.assertGreater(heavy_row['inked_fraction'], light_row['inked_fraction'])
        self.assertGreater(heavy_row['total_ink'], light_row['total_ink'])

    def test_checkpoint_round_trip(self):
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory() as td:
            ex = compile_scene(_rigid_pen_scene(pen_z=0.091, pen_mass=0.12), device='cpu', use_cuda_graph=False, cache=Path(td), checkpoints=True)
            for _ in range(6):
                ex.step()
            ckpt = ex.capture_checkpoint()
            for _ in range(8):
                ex.step()
            after_first = ex.snapshot()['surface_canvas']['pad_canvas']
            from ars.base.contracts.physics.effects import effect
            w = effect(ex, 'writing')
            ink_first = w.canvas('pad_canvas').ink.copy()

            ex.restore_checkpoint(ckpt)
            for _ in range(8):
                ex.step()
            after_second = ex.snapshot()['surface_canvas']['pad_canvas']
            ink_second = w.canvas('pad_canvas').ink.copy()
            np.testing.assert_array_equal(ink_first, ink_second)
            self.assertEqual(after_first, after_second)

    def test_surface_canvas_goal_evaluation(self):
        from ars.world.scene.compiler import compile_scene
        cfg = _rigid_pen_scene(pen_z=0.091, pen_mass=0.12)
        goal = Goal.parse({'kind': 'surface_canvas', 'subject': 'pad_canvas', 'metric': 'total_ink', 'lower': 1e-6})
        goal.bind(cfg)
        with tempfile.TemporaryDirectory() as td:
            ex = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=Path(td), checkpoints=False)
        ev = GoalEvaluator(goal)
        self.assertFalse(ev(ex.snapshot()).success)
        for _ in range(10):
            ex.step()
        self.assertTrue(ev(ex.snapshot()).success)


if __name__ == '__main__':
    unittest.main()
