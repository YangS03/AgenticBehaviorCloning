"""A finite rice dose crosses the receiver's sink and can be replayed."""
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2]/'examples/fluids-granular/mpm-emitter/scene.json'


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda'), 'implicit MPM on CUDA')
class RiceDose(unittest.TestCase):
    def test_receiver(self):
        config, _ = load_project(SCENE)
        rice, = config.particles
        fill = replace(rice.fill, emitter=replace(rice.fill.emitter, sink_at_target=True))
        config = replace(config, particles=(replace(rice, fill=fill),))
        cache = os.environ.get('ARS_CACHE_ROOT') or self.enterContext(TemporaryDirectory())
        e = compile_scene(config, device='cuda:0', use_cuda_graph=True, checkpoints='boundaries',
                          cache=Path(cache))
        self.addCleanup(e.close)

        def advance(frames):
            for _ in range(frames):
                e.step()
            return e.snapshot()['particle_regions']['rice']['emitter']

        initial = advance(0)
        parked = e.state_0.particle_q.numpy().copy()
        self.assertEqual(advance(1)['emitted_count'], 34)
        partial = advance(14)
        # Half of the 16 mL reservoir has crossed the opening after 0.25 s.
        self.assertEqual(partial['emitted_count'], 512)
        self.assertGreater(partial['active_count'], 0)
        self.assertGreater(partial['removed_count'], 0)
        self.assertEqual(partial['emitted_count'], partial['removed_count'] + partial['active_count'])
        mask = e.model.particle_flags.numpy() != 0
        self.assertEqual(np.count_nonzero(mask), partial['active_count'])
        mass_kg = e.model.particle_mass.numpy()[mask].sum(dtype=np.float64)
        self.assertAlmostEqual(mass_kg, partial['active_ng'] * 1.e-12, places=9)
        point = e.capture_checkpoint()
        self.assertEqual(advance(15)['emitted_count'], 1024)
        final = advance(30)
        for name in ('emitted', 'removed'):
            self.assertEqual((final[name+'_count'], final[name+'_nl'], final[name+'_ng']),
                             (1024, 16_000_000, 13_600_000_000))
        self.assertEqual((final['remaining_count'], final['active_count']), (0, 0))
        e.restore_checkpoint(point)
        self.assertEqual(advance(0), partial)
        self.assertEqual(advance(45), final)
        e.reset()
        self.assertEqual(advance(0), initial)
        np.testing.assert_array_equal(e.state_0.particle_q.numpy(), parked)
        self.assertEqual(advance(15), partial)
