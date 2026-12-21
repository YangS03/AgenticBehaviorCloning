"""Contact slip sensing example (examples/mechanics/mujoco4-slip-sensing) and the ars_contact_forces slip fields."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import warp as wp

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('mujoco4_slip', ROOT / 'examples/mechanics/mujoco4-slip-sensing/run.py')
EXAMPLE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EXAMPLE)
FIELDS = ('slip_velocity_world_mps', 'slip_speed_mps', 'normal_velocity_mps', 'angular_velocity_world_radps')


class Slip(unittest.TestCase):
    def example(self, device):
        with tempfile.TemporaryDirectory() as tmp:
            report = EXAMPLE.run(tmp, device=device)
        stick, slide = report['boxes']['stick'], report['boxes']['slide']
        self.assertLess(stick['max_slip_speed_mps'], 1e-3)   # static friction holds: no slip
        self.assertEqual(slide['samples_without_contact'], 0)
        self.assertLess(slide['max_error_vs_analytic_mps'], .05)   # g (sin a - mu cos a) t, up to 1.2 m/s
        self.assertLess(slide['mean_error_vs_analytic_mps'], .02)
        self.assertLess(slide['max_error_vs_rigid_body_mps'], .03)   # body state is one substep later
        return report

    def fields(self, device):
        from ars.base.project.loading import load_project
        from ars.world.physics.probes.contact_forces import read_contact_forces
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = load_project(EXAMPLE.scene(Path(tmp), camera=False))
            ex = compile_scene(config, device=device, use_cuda_graph=False, cache=Path(tmp) / 'cache')
            self.addCleanup(ex.close)
            for _ in range(30):
                ex.step()
            with ex.read_state() as state:
                reading = read_contact_forces(ex, state, max_contacts=64)
        self.assertTrue(reading['sample_valid'])
        self.assertEqual(reading['units']['velocity'], 'm/s')
        self.assertTrue(reading['contacts'])
        for contact in reading['contacts']:
            for field in FIELDS:
                self.assertIn(field, contact)
            self.assertLess(abs(contact['normal_velocity_mps']), .05)   # resting contacts neither separate nor sink

    def test_cpu(self):
        self.fields('cpu')
        self.example('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, 'CUDA unavailable')
    def test_cuda(self):
        self.fields('cuda:0')
        cuda = self.example('cuda:0')['boxes']['slide']
        cpu = self.example('cpu')['boxes']['slide']
        self.assertLess(abs(cuda['final_slip_mps'] - cpu['final_slip_mps']), .02)


if __name__ == '__main__':
    unittest.main()
