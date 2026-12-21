"""Two-way support, shape memory and frictional transport on CUDA."""
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.tasks.particle_goals import beanbag_shape

DEMO = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/beanbag/demo.py'
spec = importlib.util.spec_from_file_location('bag_demo', DEMO)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'CUDA MPM')
class Beanbag(unittest.TestCase):
    def build(self, mode):
        e = demo.build(mode)
        self.addCleanup(e.close)
        self.assertTrue(e.captured, e.capture_error)
        self.cloth = demo.effect(e, 'cloth_uipc')
        self.peak = np.zeros(2)
        return e

    def advance(self, e, mode, frame):
        demo.step(e, mode, frame)
        self.peak = np.maximum(self.peak, self.cloth.boundary.stats)
        self.assertEqual(self.peak[1], 0, (frame, self.peak))

    def test_drop_and_reopen_filled_shell(self):
        import json
        import tempfile
        from unittest.mock import patch
        from ars.front.cli.settle_start import bake
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = json.loads(DEMO.with_name('sack.json').read_bytes())
            raw.pop('objects')
            raw.pop('robots')
            scene = root/'scene.json'
            scene.write_text(json.dumps(raw))
            with patch.dict(os.environ, ARS_DATA_ROOT=str(root/'runs')):
                result = bake(scene, ['bag'], '0'*40, device='cuda:0', release_height=.15)
            self.assertTrue(result['stable'], result)
            self.assertLess(result['positions']['bag'][2], .15)
            final = json.loads(next((root/'runs').rglob('state.json')).read_bytes())
            ex = compile_scene(load_project(scene)[0], device='cuda:0', use_cuda_graph=False, cache=root/'cache')
            try:
                start = ex.snapshot()
                for key in ('particle_q', 'particle_qd', 'filled_shells'):
                    self.assertEqual(start[key], final[key])
            finally:
                ex.close()

    def test_seat(self):
        e = self.build('seat')
        parcel = next(i for i, label in enumerate(e.model.body_label) if 'parcel' in label)
        tops = []
        heights, loads = [], []
        for i in range(2400):
            self.advance(e, 'seat', i)
            if 96 <= i < 120:
                tops.append(self.cloth.positions[:, 2].max())
            if i >= 720:
                pose = e.state_0.body_q.numpy()[parcel]
                heights.append(pose[2]-.1)
                loads.append(self.cloth.wrench[parcel, 2])
                self.assertGreater(1-2*np.dot(pose[3:5], pose[3:5]), np.cos(np.deg2rad(10)))
                if i % 120 == 119 and len(heights) >= 240:
                    print("settling", (i+1)/240, np.mean(heights[-240:]), np.ptp(heights[-240:]), flush=True)
                    if np.ptp(heights[-240:]) < .005:
                        break
        heights, loads = heights[-240:], loads[-240:]
        top = np.mean(tops)
        print('peak penetration and leaks', self.peak)
        print('seat', top, np.mean(heights), np.ptp(heights), np.mean(loads))
        self.assertGreater(min(heights), .02)
        self.assertGreaterEqual(top-max(heights), .05)
        self.assertLess(np.ptp(heights), .005)
        self.assertAlmostEqual(np.mean(loads), 98.1, delta=5.)

    def test_drag(self):
        e = self.build('drag')
        pinched = []
        def advance(start, end):
            for i in range(start, end):
                self.advance(e, 'drag', i)
                if 125 <= i <= 205:
                    f = self.cloth.wrench[:,1]
                    pinched.append(min(f[2], -f[3]))
            return e.state_0.particle_q.numpy().copy()
        def state():
            c = self.cloth
            return [c.positions.copy(), c.boundary.force.copy(), c.boundary.drag.copy(), c.wrench.copy()] + [v.numpy().copy() for v in (e.state_0.particle_q, e.state_0.particle_qd, e.state_0.body_q,
                                                e.solver.feed.impulse, *e.solver.pbf.checkpoint_arrays().values())]

        def check_restored(saved):
            for before, after in zip(saved, state(), strict=True):
                np.testing.assert_array_equal(before, after)

        initial = state()
        first = advance(0, 45)
        saved = e.capture_checkpoint()
        boundary = state()
        a = advance(45, 55)
        e.restore_checkpoint(saved)
        check_restored(boundary)
        b = advance(45, 55)
        print('max replay difference (m)', np.abs(a-b).max())
        end = advance(55, 270)
        print('travel', (end-first).mean(0))
        print('bilateral normal force median', np.median(pinched))
        self.assertGreater(np.median(pinched), 1.)
        self.assertGreaterEqual((end-first)[:, 0].mean(), .30)
        print('peak penetration and leaks', self.peak)
        e.reset()
        check_restored(initial)

    def test_fluff(self):
        e = self.build('fluff')
        samples = []
        for i in range(270):
            self.advance(e, 'fluff', i)
            if i in (20, 143, 269):
                samples.append(beanbag_shape(e.state_0.particle_q.numpy().tolist()))
        rest, pressed, final = samples
        print('fluff', samples, self.peak)
        self.assertGreater(pressed['dent'], .02)
        self.assertLess(final['dent'], .02)
        self.assertGreaterEqual(final['loft'], .95*rest['loft'])

    def test_back(self):
        e = self.build('back')
        rims = []
        for i in range(493):
            self.advance(e, 'back', i)
            if i >= 192:
                rims.append(beanbag_shape(e.state_0.particle_q.numpy().tolist())['rim'])
        print('rim', min(rims), max(rims), self.peak)
        self.assertGreater(min(rims), .05)

    def test_sack(self):
        e = self.build('sack')
        for i in range(270):
            self.advance(e, 'sack', i)
            if i == 35:
                rest = self.cloth.positions[:,2].max()
            if i == 150:
                lifted = self.cloth.positions[:,2].max()
        drape = self.cloth.boundary.readout(self.cloth.positions)['drape']
        print('corner rise, drape', lifted-rest, drape, self.peak)
        self.assertGreater(lifted-rest,.02)
        self.assertGreater(drape,.015)

    def test_pouch(self):
        e = self.build('pouch')
        for i in range(270):
            self.advance(e, 'pouch', i)
            if i == 160:
                height = self.cloth.positions[:,2].min()
        print('pouch bottom', height, self.peak)
        self.assertGreater(height,.1)
        self.assertLess(self.cloth.positions[:,2].min(),.01)
