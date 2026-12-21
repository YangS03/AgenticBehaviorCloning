"""GPU/CPU integration tests for 3D PBF + 2D container free-surface advection layers (surface_fluids):
latte-art heart pour goal evaluation + spout-exit share verification, pour-height float-vs-submerge causality,
mid-pour checkpoint save/restore bit-identity, and Nyx smooth surface + dynamic crema/foam texture rendering."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.tasks.definition import load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

LATTE_DIR = Path(__file__).resolve().parents[2] / 'examples' / 'fluids-granular' / 'latte-art'
PHASES_DIR = Path(__file__).resolve().parents[2] / 'examples' / 'fluids-granular' / 'surface-fluid-phases'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cuda:0')


def _import_phases():
    p = str(PHASES_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import run as phases_run
    return phases_run


def _import_pour():
    p = str(LATTE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import pour
    return pour


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA required for full 3D PBF + 2D surface_fluid integration')
class SurfaceFluidIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls._cache = Path(cls._tmp.name) / 'cache'

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_heart_pour_meets_task_goal_and_spout_exit_share(self):
        pour = _import_pour()
        res = pour.run_pour('heart', device=DEVICE, cache=self._cache, render=False)
        self.assertTrue(res['captured'])
        self.assertEqual(res['health']['nonfinite'], 0)
        self.assertEqual(res['health']['particle_pass_through'], 0)
        sf = res['surface_fluid']
        self.assertGreaterEqual(sf['heart_iou'], 0.60)
        self.assertGreaterEqual(sf['symmetry'], 0.85)
        self.assertGreaterEqual(sf['volume_ml'], 180.0)
        self.assertLessEqual(sf['volume_ml'], 200.0)
        self.assertLessEqual(res['milk_volumes_ml']['spilled'], 2.0)
        self.assertTrue(res['goal_success'])
        self.assertIsNotNone(res['goal_first_s'])
        # Spout-exit verification: >=95% of exiting milk leaves through the V-spout channel with negligible cling.
        spout = res['spout']
        self.assertGreater(spout['total_exited'], 3000)
        self.assertGreaterEqual(spout['spout_share'], 0.95)
        self.assertLessEqual(spout['cling_share'], 0.02)

    def test_high_pour_only_submerges_under_crema(self):
        pour = _import_pour()
        res_high = pour.run_pour('high_only', device=DEVICE, cache=self._cache, render=False)
        self.assertEqual(res_high['health']['nonfinite'], 0)
        self.assertGreater(res_high['surface_fluid']['volume_ml'], 175.0)
        self.assertLess(res_high['surface_fluid']['coverage'], 0.15)
        self.assertFalse(res_high['goal_success'])
        self.assertGreaterEqual(res_high['spout']['spout_share'], 0.95)

    def test_mid_pour_checkpoint_restore_is_bit_identical(self):
        pour = _import_pour()
        task = load_task(LATTE_DIR / 'task.json')
        e = compile_scene(task.scene, device=DEVICE, use_cuda_graph=True, cache=self._cache, checkpoints='boundaries')
        try:
            self.assertTrue(e.captured, e.capture_error)
            layer = effect(e, 'surface_fluid').render().layers[0]

            def drive(start, end):
                for i in range(start, end):
                    z_surf_w = pour.CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
                    spout_xyz, pitch = pour.trajectory_heart(i / 60.0, z_surf_w)
                    e.robots.set_actuator_controls('rig', pour.controls_for_spout(spout_xyz, pitch))
                    e.step()
                    if i % 5 == 0:
                        e.snapshot()

            # Pour into the active pull-through phase (step 220: both SOR velocity and plunging-jet wake active).
            drive(0, 220)
            cp = e.capture_checkpoint()
            # Continue uninterrupted to step 250.
            drive(220, 250)
            snap_ref = e.snapshot()
            foam_ref = layer.foam.numpy().copy()
            crema_ref = layer.crema.numpy().copy()
            u_ref = layer.u.numpy().copy()
            u_wake_ref = layer.u_wake.numpy().copy()
            flags_ref = e.model.particle_flags.numpy().copy()

            # Restore checkpoint at step 220 and replay steps 220..250.
            e.restore_checkpoint(cp)
            drive(220, 250)
            snap_res = e.snapshot()
            np.testing.assert_array_equal(layer.foam.numpy(), foam_ref)
            np.testing.assert_array_equal(layer.crema.numpy(), crema_ref)
            np.testing.assert_array_equal(layer.u.numpy(), u_ref)
            np.testing.assert_array_equal(layer.u_wake.numpy(), u_wake_ref)
            np.testing.assert_array_equal(e.model.particle_flags.numpy(), flags_ref)
            self.assertEqual(snap_res['surface_fluids']['latte'], snap_ref['surface_fluids']['latte'])
        finally:
            e.close()

    def test_nyx_renders_surface_fluid_and_milk_stream(self):
        from scipy.spatial.transform import Rotation
        from ars.world.render.nyx.renderer import NyxStreamRenderer
        pour = _import_pour()
        task = load_task(LATTE_DIR / 'task.json')
        nyx_dir = Path(self._tmp.name) / 'nyx'
        e = compile_scene(task.scene, device=DEVICE, use_cuda_graph=True, cache=self._cache, checkpoints=False)
        renderer = NyxStreamRenderer(e, nyx_dir, id='nyx_fast', mode='FastPathTracer',
                                     anti_aliasing='MSAA_2X', appearance=pour.cafe_appearance())
        try:
            cam = task.scene.camera_rig.cameras[1]  # top-down view of the cup surface
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = Rotation.from_quat(cam.mount.quaternion).as_matrix()
            m[:3, 3] = cam.mount.position
            fx, fy, cx, cy = cam.intrinsics
            view = dict(width=256, height=256,
                        intrinsics=dict(fx=float(fx) * 0.5, fy=float(fy) * 0.5, cx=127.5, cy=127.5),
                        world_from_optical=m, options={'spp': 8, 'denoise': True})
            img0 = renderer.capture(e.state_0, view)[0]['color']
            layer = effect(e, 'surface_fluid').render().layers[0]
            for i in range(180):
                z_surf_w = pour.CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
                spout_xyz, pitch = pour.trajectory_heart(i / 60.0, z_surf_w)
                e.robots.set_actuator_controls('rig', pour.controls_for_spout(spout_xyz, pitch))
                e.step()
                if i % 5 == 0:
                    e.snapshot()
            img1 = renderer.capture(e.state_0, view)[0]['color']
            self.assertEqual(img0.shape, (256, 256, 3))
            self.assertEqual(img1.shape, (256, 256, 3))
            # Foam appearance changes the cup surface pixels noticeably between t=0 and t=3s.
            diff = float(np.mean(np.abs(img1.astype(np.float32) - img0.astype(np.float32))))
            self.assertGreater(diff, 2.0)
        finally:
            renderer.close()
            e.close()


    def test_empty_cup_brew_to_latte_heart_and_volume_conservation(self):
        phases = _import_phases()
        res = phases.run_demo(device=DEVICE, cache=self._cache, render=False)
        self.assertTrue(res['captured'])
        self.assertEqual(res['health']['nonfinite'], 0)
        self.assertEqual(res['health']['particle_pass_through'], 0)

        # t=0 empty cup
        sf0 = res['initial_surface_fluid']
        self.assertEqual((sf0['volume_ml'], sf0['radius_m'], sf0['level_m'], sf0['max_foam']), (0.0, 0.0, 0.0, 0.0))

        # Phase 1 end: full base brewed into empty cup with zero foam and cursor-accurate emitter readout
        sf1 = res['phase1_surface_fluid']
        esp1 = res['phase1_espresso']
        emitted_ml = esp1['emitter']['emitted_ml']
        self.assertGreaterEqual(emitted_ml, 58.0)
        self.assertAlmostEqual(esp1['emitter']['remaining_ml'], 0.0, places=3)
        self.assertEqual(esp1['active'], 0)
        self.assertAlmostEqual(sf1['base_absorbed_ml'], emitted_ml, delta=0.1)
        self.assertAlmostEqual(sf1['volume_ml'], emitted_ml, delta=0.1)
        self.assertAlmostEqual(esp1['volumes_ml']['rig/cup'], emitted_ml, delta=0.1)
        self.assertEqual(sf1['max_foam'], 0.0)
        self.assertEqual(sf1['coverage'], 0.0)

        # Phase 2 end: crisp latte heart on brewed base with exact volume conservation across both phases
        sf = res['final_surface_fluid']
        self.assertGreaterEqual(sf['heart_iou'], 0.60)
        self.assertGreaterEqual(sf['symmetry'], 0.85)
        self.assertGreaterEqual(sf['volume_ml'], 180.0)
        self.assertLessEqual(sf['volume_ml'], 200.0)
        self.assertAlmostEqual(sf['volume_ml'], sf['base_absorbed_ml'] + sf['surface_absorbed_ml'], delta=0.05)
        milk_v = res['final_milk']['volumes_ml']
        total_milk = milk_v['rig/pitcher'] + milk_v['rig/cup'] + milk_v['in_flight'] + milk_v['spilled']
        self.assertAlmostEqual(total_milk, 135.0, delta=0.15)
        self.assertLessEqual(milk_v['spilled'], 2.0)
        self.assertTrue(res['goal_success'])

    def test_two_phase_checkpoint_restore_is_bit_identical(self):
        pour = _import_pour()
        phases = _import_phases()
        task = load_task(PHASES_DIR / 'task.json')
        e = compile_scene(task.scene, device=DEVICE, use_cuda_graph=True, cache=self._cache, checkpoints='boundaries')
        try:
            self.assertTrue(e.captured, e.capture_error)
            layer = effect(e, 'surface_fluid').render().layers[0]
            emitter = e.solver.pbf.measures.emitters['espresso']

            def drive(start, end):
                for i in range(start, end):
                    if i < phases.BREW_STEPS:
                        e.robots.set_actuator_controls('rig', {'move_x': 0.0, 'move_y': 0.0, 'move_z': 0.0, 'tilt': 0.0})
                    else:
                        z_surf_w = pour.CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
                        spout_xyz, pitch = pour.trajectory_heart((i - phases.BREW_STEPS) / 60.0, z_surf_w)
                        e.robots.set_actuator_controls('rig', pour.controls_for_spout(spout_xyz, pitch))
                    e.step()
                    if i % 5 == 0:
                        e.snapshot()

            # 1) Checkpoint mid-brew (Phase 1: emitter actively releasing + base absorbing into layer)
            drive(0, 60)
            cp1 = e.capture_checkpoint()
            drive(60, 90)
            snap1_ref = e.snapshot()
            crema1_ref = layer.crema.numpy().copy()
            foam1_ref = layer.foam.numpy().copy()
            scalars1_ref = layer.scalars.numpy().copy()
            flags1_ref = e.model.particle_flags.numpy().copy()
            cursor1_ref = emitter.cursor.numpy().copy()

            e.restore_checkpoint(cp1)
            drive(60, 90)
            snap1_res = e.snapshot()
            np.testing.assert_array_equal(layer.crema.numpy(), crema1_ref)
            np.testing.assert_array_equal(layer.foam.numpy(), foam1_ref)
            np.testing.assert_array_equal(layer.scalars.numpy(), scalars1_ref)
            np.testing.assert_array_equal(e.model.particle_flags.numpy(), flags1_ref)
            np.testing.assert_array_equal(emitter.cursor.numpy(), cursor1_ref)
            self.assertEqual(snap1_res['surface_fluids']['latte'], snap1_ref['surface_fluids']['latte'])
            self.assertEqual(snap1_res['particle_regions']['espresso']['emitter'],
                             snap1_ref['particle_regions']['espresso']['emitter'])

            # 2) Checkpoint mid-milk pull-through (Phase 2: SOR velocity + plunging-jet wake on brewed base)
            t_mid = phases.BREW_STEPS + 220
            drive(90, t_mid)
            cp2 = e.capture_checkpoint()
            drive(t_mid, t_mid + 30)
            snap2_ref = e.snapshot()
            foam2_ref = layer.foam.numpy().copy()
            crema2_ref = layer.crema.numpy().copy()
            u2_ref = layer.u.numpy().copy()
            uw2_ref = layer.u_wake.numpy().copy()
            flags2_ref = e.model.particle_flags.numpy().copy()

            e.restore_checkpoint(cp2)
            drive(t_mid, t_mid + 30)
            snap2_res = e.snapshot()
            np.testing.assert_array_equal(layer.foam.numpy(), foam2_ref)
            np.testing.assert_array_equal(layer.crema.numpy(), crema2_ref)
            np.testing.assert_array_equal(layer.u.numpy(), u2_ref)
            np.testing.assert_array_equal(layer.u_wake.numpy(), uw2_ref)
            np.testing.assert_array_equal(e.model.particle_flags.numpy(), flags2_ref)
            self.assertEqual(snap2_res['surface_fluids']['latte'], snap2_ref['surface_fluids']['latte'])
        finally:
            e.close()


if __name__ == '__main__':
    unittest.main()
