import os
from dataclasses import replace
from pathlib import Path
import runpy
import unittest

import numpy as np
from ars.base.contracts.physics.effects import effect
from ars.world.scene.compiler import compile_scene

DEMO = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/squeeze-outflow/run.py'


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda'), 'libuipc requires CUDA')
class Pinch(unittest.TestCase):
    def simulate(self, material, capped=False, hz=60):
        demo = runpy.run_path(str(DEMO))
        config = demo['scene']()
        entity, = config.particles
        fill = replace(entity.fill, emitter=replace(entity.fill.emitter, capped=capped))
        config = replace(config, control_hz=hz, cloth_uipc=replace(config.cloth_uipc, max_dt=.5/hz),
                         particles=(replace(entity, material=material, fill=fill),))
        e = compile_scene(config, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=False,
                          checkpoints='boundaries', cache=Path(os.environ['ARS_CACHE_ROOT']))
        try:
            shell = effect(e, 'cloth_uipc')
            # The fixed outlet ring is planar. Close it explicitly for the reference integral.
            faces = list(shell.fabrics[0].faces)
            faces.extend([0, i+1, i] for i in range(1, 15))
            def volume():
                vertices = shell.cloth_positions('tube')
                a, b, c = vertices[faces].transpose(1, 0, 2)
                return abs(np.einsum('ij,ij->', a, np.cross(b, c))) * 1.e6/6
            def emitted():
                return e.snapshot()['particle_regions']['dose']['emitter']['emitted_ml']
            initial = volume()
            end = round(demo['PINCH_SECONDS'] * hz)
            for i in range(end//2):
                demo['pinch'](e, i)
            checkpoint = e.capture_checkpoint()
            halfway = emitted()
            for i in range(end//2, end):
                demo['pinch'](e, i)
            loss, dose = initial-volume(), emitted()
            print(f'{material=} {hz=} {capped=} loss={loss:.6f} mL dose={dose:.6f} mL', flush=True)
            self.assertGreater(loss, .5)
            if capped:
                self.assertEqual(dose, 0.)
            else:
                self.assertLess(abs(dose/loss-1), .05)
                active = e.model.particle_flags.numpy().astype(bool)
                outside = e.state_0.particle_q.numpy()[active, 2] <= shell.cloth_positions('tube')[0, 2]
                self.assertGreater(outside.mean(), .95)
            e.restore_checkpoint(checkpoint)
            self.assertEqual(emitted(), halfway)
            for i in range(end//2, end):
                demo['pinch'](e, i)
            self.assertEqual(emitted(), dose)
            e.reset()
            self.assertEqual(emitted(), 0.)
            return dose
        finally:
            e.close()

    def test_paste(self):
        self.simulate('shampoo')

    def test_water(self):
        self.simulate('water')

    def test_cap(self):
        self.simulate('shampoo', capped=True)

    def test_half_step(self):
        self.simulate('shampoo', hz=120)
