"""CUDA integration tests for contact-driven writing on cloth_uipc paper, Nyx render, checkpoint, and wet softening."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np


def _cuda_ready() -> bool:
    try:
        import warp as wp
        wp.init()
        return wp.is_cuda_available()
    except Exception:
        return False


def _paper_pen_scene(*, pen_z: float = 0.095, pen_mass: float = 0.12, with_water: bool = False,
                     gravity: float = -9.81):
    from ars.base.contracts.scene.cloth_uipc import ClothUipcConfig
    from ars.base.contracts.scene.config import SceneConfig
    from ars.base.contracts.scene.geometry import Box
    from ars.base.contracts.scene.particles import ParticleEntity, ParticleFill, ParticleOptions
    from ars.base.contracts.scene.writing import (
        AbsorbentResponse,
        TargetSpec,
        WritingConfig,
        WritingSurface,
        WritingTool,
    )

    pen = Box(name='pen', position=(0.09, 0.07, pen_z), half_extents=(0.004, 0.004, 0.05),
              density=pen_mass / 6.4e-6)
    uipc = ClothUipcConfig.from_dict(dict(
        cloths=[dict(
            name='paper',
            preset='paper_80gsm',
            position=[0.0, 0.0, 0.042],
            size=[0.18, 0.14],
            cells=[16, 12],
            triangulation='alternating',
            color=[0.96, 0.95, 0.92],
            back_color=[0.93, 0.92, 0.89],
        )],
        colliders=[dict(body='pen', friction=0.15)],
        ground=True,
        tolerance='tight',
    ))
    tool = WritingTool.from_dict(dict(
        name='nib', body='pen', tip_local=(0.0, 0.0, -0.05), axis_local=(0.0, 0.0, 1.0),
        preset='marker', tip_radius_m=0.025, min_load=0.02, reference_load=0.8,
    ))
    surf = WritingSurface(
        name='paper_canvas',
        target='paper',
        target_kind='cloth_uipc',
        resolution=128,
        base_color=(0.96, 0.95, 0.92),
        back_color=(0.93, 0.92, 0.89),
        tools=(tool,),
        absorbent=AbsorbentResponse.from_dict(dict(preset='paper', liquids=('water',))) if with_water else None,
        target_pattern=TargetSpec(polylines=(((0.45, 0.50), (0.55, 0.50)),), tolerance_m=0.015),
    )
    particles = ()
    p_opts = None
    if with_water:
        particles = (ParticleEntity(
            name='water',
            material='water',
            fill=ParticleFill(volume_ml=30.0, region=((0.03, 0.04, 0.055), (0.08, 0.10, 0.095))),
        ),)
        p_opts = ParticleOptions(coupling='two_way')
    return SceneConfig(
        bodies=(pen,),
        solver='mujoco',
        control_hz=50.0,
        substeps=4,
        gravity=gravity,
        ground_height=0.04,
        cloth_uipc=uipc,
        particles=particles,
        particle_options=p_opts,
        writing=WritingConfig(surfaces=(surf,)),
    )


@unittest.skipUnless(_cuda_ready(), 'CUDA required for cloth_uipc writing integration tests')
class WritingCudaIntegrationTest(unittest.TestCase):
    def test_changing_albedo_preserves_frozen_desk_shadow(self):
        from contextlib import ExitStack
        from ars.base.contracts.physics.effects import effect
        from ars.base.project.loading import load_project
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        from ars.world.scene.compiler import compile_scene

        config = load_project(Path(__file__).parent / 'fixtures' / 'nyx_frozen_paper' / 'scene.json')[0]
        view = dict(width=480, height=270, intrinsics=dict(fx=270., fy=270., cx=239.5, cy=134.5),
                    world_from_optical=look_at_matrix([.05, -.55, 1.25], [0., 0., .86]).tolist(),
                    options=dict(spp=24, denoise=True, transmission=True))
        with tempfile.TemporaryDirectory() as td, ExitStack() as resources:
            ex = compile_scene(config, device='cuda:0', use_cuda_graph=False, cache=Path(td), checkpoints=False)
            resources.callback(ex.close)
            for _ in range(120):
                ex.step()
            renderer = RENDERERS['nyx_fast'].create(ex, Path(td) / 'nyx')
            resources.callback(renderer.close)
            canvas = effect(ex, 'writing').canvas('letter_canvas')
            frames = []
            with ex.read_state() as state:
                for k in range(20):
                    if k >= 4 and k % 2:
                        canvas.deposit_stroke(.04, .03, .07, .04, .003, .08, (.03, .01, 0.))
                    rgb = renderer.capture(state, view)[0]['color']
                    frames.append(np.asarray(rgb) @ [.2126, .7152, .0722])
            frames = np.stack(frames[4:])
            # Frozen control p99 = 0.37 luma codes. Allow one code; reload measured 5.87.
            shadow = frames[:, 212:258, 178:260]
            self.assertLess(np.percentile(shadow.std(axis=0), 99), 1.)
            paper = frames[:, 116:153, 195:282]
            self.assertGreater((paper[0] - paper[-1]).max(), 10.)

    def test_uipc_contact_writing_follows_bent_sheet_and_checkpoint_round_trip(self):
        from ars.base.contracts.physics.effects import effect
        from ars.world.scene.compiler import compile_scene

        with tempfile.TemporaryDirectory() as td:
            # 1. Hovering pen in zero-g leaves zero ink on cloth_uipc paper.
            hover = compile_scene(_paper_pen_scene(pen_z=0.14, gravity=0.0), device='cuda:0',
                                  use_cuda_graph=False, cache=Path(td) / 'hover', checkpoints=False)
            try:
                for _ in range(5):
                    hover.step()
                self.assertEqual(hover.snapshot()['surface_canvas']['paper_canvas']['total_ink'], 0.0)
            finally:
                hover.close()

            # 2. Contacting pen deposits ink via generic ShellContactProvider, survives checkpoint/restore.
            ex = compile_scene(_paper_pen_scene(pen_z=0.095, pen_mass=0.12), device='cuda:0',
                               use_cuda_graph=False, cache=Path(td) / 'write', checkpoints=True)
            try:
                for _ in range(10):
                    ex.step()
                snap_mid = ex.snapshot()['surface_canvas']['paper_canvas']
                self.assertGreater(snap_mid['total_ink'], 0.0)
                self.assertGreater(snap_mid['target_iou'], 0.1)

                ckpt = ex.capture_checkpoint()
                w = effect(ex, 'writing')
                uipc = effect(ex, 'cloth_uipc')
                for _ in range(6):
                    ex.step()
                ink_a = w.canvas('paper_canvas').ink.copy()
                uv_before = uipc.cloth_rest_uv[0].copy()

                ex.restore_checkpoint(ckpt)
                for _ in range(6):
                    ex.step()
                ink_b = w.canvas('paper_canvas').ink.copy()
                np.testing.assert_allclose(ink_a, ink_b, atol=1e-6)
                np.testing.assert_array_equal(uv_before, uipc.cloth_rest_uv[0])

                # Both cameras draw the live picture on the sheet: a new stroke darkens it, on the stroke's side.
                from ars.world.render.registry import RENDERERS
                W, H = 160, 120
                pose = np.array([[1., 0., 0., 0.09], [0., -1., 0., 0.07], [0., 0., -1., 0.38], [0., 0., 0., 1.]])
                for name, options, y in (('nyx_fast', dict(spp=8, denoise=False), .04), ('newton_warp', {}, .1)):
                    with self.subTest(name):
                        renderer = RENDERERS[name].create(ex, Path(td) / name)
                        try:
                            view = dict(width=W, height=H, fx=1.4 * H, fy=1.4 * H, cx=(W - 1) / 2, cy=(H - 1) / 2,
                                        world_from_optical=pose, options=options)
                            img1 = renderer.render(ex.state_0, [view], ('color',))[0]['color'][..., :3].astype(float)
                            self.assertEqual(img1.shape, (H, W, 3))
                            w.canvas('paper_canvas').deposit_stroke(0.03, y, 0.15, y, 0.015, 0.95, (0.02, 0.02, 0.05))
                            img2 = renderer.render(ex.state_0, [view], ('color',))[0]['color'][..., :3].astype(float)
                            darker = (img1 - img2).mean(axis=2)
                            self.assertGreater(darker.mean(), 1.0)
                            row = (darker.clip(20.) - 20.).sum(axis=1) @ np.arange(H) / (darker.clip(20.) - 20.).sum()
                            self.assertEqual(row < H / 2, y > .07)  # image rows run against y
                        finally:
                            renderer.close()
            finally:
                ex.close()

    def test_pbf_water_soaks_paper_bleeds_ink_and_softens_bending(self):
        from ars.base.contracts.physics.effects import effect
        from ars.world.scene.compiler import compile_scene

        with tempfile.TemporaryDirectory() as td:
            ex = compile_scene(_paper_pen_scene(pen_z=0.095, pen_mass=0.10, with_water=True), device='cuda:0',
                               use_cuda_graph=False, cache=Path(td) / 'wet', checkpoints=False)
            try:
                w = effect(ex, 'writing')
                uipc = effect(ex, 'cloth_uipc')
                for _ in range(35):
                    ex.step()
                row = ex.snapshot()['surface_canvas']['paper_canvas']
                self.assertGreater(row['total_ink'], 0.0)
                self.assertGreater(row['absorbed_ml'], 0.0)
                self.assertGreater(row['wet_fraction'], 0.01)
                scales = uipc.edge_bending_scales.get('paper')
                self.assertIsNotNone(scales)
                self.assertLess(float(scales.min()), 0.85)
                c = w.canvas('paper_canvas')
                self.assertEqual(int(c.absorbed_nl.sum()) + int(c.ledger_nl[1]), int(c.ledger_nl[0]))
            finally:
                ex.close()


if __name__ == '__main__':
    unittest.main()
