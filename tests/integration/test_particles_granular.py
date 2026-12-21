"""Acceptance: pour 120 mL of rice from a rim-hinged cup into a basin (examples/fluids-granular/granular-pour)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
DEMO = Path(__file__).resolve().parents[2]/'examples/fluids-granular/granular-pour/pour.py'
spec = importlib.util.spec_from_file_location('granular_pour', DEMO)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class GranularPour(unittest.TestCase):
    @unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA pour')
    def test_pour_keeps_grains_in_cups(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        config, _ = load_project(demo.SCENE)
        e = compile_scene(config, device=DEVICE, use_cuda_graph=True, checkpoints="boundaries",
                          cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)))
        self.addCleanup(e.close)
        self.assertIsNotNone(e._graph, e.capture_error)
        initial = float(e.model.particle_mass.numpy().sum())
        start = e.capture_checkpoint()
        ms = demo.pour(e)
        row = demo.measure(e, initial)
        print(json.dumps(dict(**row, ms_per_frame=ms)))
        # No grain crosses a cup or basin wall, none is lost, none goes non-finite or through the floor.
        self.assertEqual(row['pass_through'], 0)
        self.assertEqual(row['nonfinite'], 0)
        self.assertEqual(row['active'], e.model.particle_count)
        self.assertEqual(row['below_floor'], 0)
        self.assertAlmostEqual(row['mass_ratio'], 1., places=6)
        # Measured 0.85-0.89 of the rice in the basin and at most 0.002 spilled (4 and 8 substeps); the rest is still in
        # the cup or falling at 4 s. The thresholds leave margin for GPU run-to-run differences.
        self.assertGreaterEqual(row['fractions']['rig/receiver'], .75)
        self.assertLessEqual(row['fractions']['spilled'], .02)
        e.step(120)  # Dilation of separated grains used to overflow Jp during the hold.
        e.restore_checkpoint(start)
        self.assertEqual(start, e.capture_checkpoint())

    @unittest.skipUnless(DEVICE.startswith("cuda"), "CUDA pour")
    def test_violent_motion_keeps_grains_in_cups(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        self.addCleanup(tmp.cleanup)
        config, _ = load_project(demo.SCENE)
        e = compile_scene(config, device=DEVICE, use_cuda_graph=True,
                          cache=Path(os.environ.get("ARS_CACHE_ROOT", tmp.name)))
        self.addCleanup(e.close)
        initial = float(e.model.particle_mass.numpy().sum())
        shaken = [1.95 if i >= 6 and (i-6)//9 % 2 == 0 else 0. for i in range(180)]
        # The commands jump by 1.95 rad: the cup wall moves further than its own thickness within a substep.
        for name, tilts in (("slam", [0.]*3+[1.95]*177), ("shake", shaken)):
            with self.subTest(name):
                e.reset()
                for tilt in tilts:
                    e.robots.set_actuator_controls("rig", {"tilt": tilt})
                    e.step()
                row = demo.measure(e, initial)
                print(json.dumps(dict(motion=name, **row)))
                self.assertEqual(row["pass_through"], 0)
                self.assertEqual(row["below_floor"], 0)
                self.assertEqual(row["nonfinite"], 0)
                self.assertEqual(row["active"], e.model.particle_count)
