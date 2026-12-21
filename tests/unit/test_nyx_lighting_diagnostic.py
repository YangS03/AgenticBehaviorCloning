import math
import unittest

import numpy as np

from ars.world.render.nyx.diagnostic import diagnostic
from ars.world.render.nyx.materials import LM_PER_W


class LightingDiagnostic(unittest.TestCase):
    def test_exposed_receiver_and_source_estimates(self):
        def floor(p, d, near, far):
            t = -p[2] / d[2] if d[2] else -1.
            return (t, 'floor') if near <= t <= far else None

        point = dict(type='point', color=[1., .5, .25], position=[0., 0., .005],
                     intensity_cd=.1, range=2.)
        spot = dict(point, type='spot', position=[0., 0., .5], direction=[0., 0., -1.],
                    inner_deg=.1, outer_deg=.2)
        panel = dict(type='area', shape='rectangle', size=.5, size_y=.25, position=[0., 0., 1.],
                     quaternion=[0., 0., 0., 1.], color=[1., 1., 1.], intensity_lm=30.)
        emission = [('glass', np.array([1., .2, .05]) * LM_PER_W, [[0., 0., .2]])]
        result = diagnostic(floor, [('bulb', point), ('spot', spot), ('panel', panel)], emission, 1.)
        bulb, beam, area, glass = result['lights']
        self.assertEqual(bulb['flags'], ['over_range', 'close'])
        self.assertEqual(bulb['receiver'], 'floor')
        np.testing.assert_allclose(bulb['peak_rgb'], np.array(point['color'])*.2/(1.44*math.pi*bulb['distance_m']**2))
        self.assertEqual(beam['distance_m'], .5)
        self.assertEqual(beam['flags'], [])
        self.assertAlmostEqual(area['peak_rgb'][0], 60./(1.44*math.pi*.125))
        self.assertEqual(glass['flags'], ['over_range'])
        self.assertAlmostEqual(glass['peak_rgb'][0], 2.*683./1.44)

        hidden = dict(panel, camera_visible=False, position=[0., 0., .002], intensity_lm=.5)
        row, = diagnostic(floor, [('diffuser', hidden)], [], 0.)['lights']
        self.assertEqual(row['receiver'], 'floor')
        self.assertEqual(row['flags'], ['over_range', 'close'])

    def test_embedded_light_even_below_range(self):
        def sphere(p, d, near, far):
            return (.2, 'shell') if near <= .2 <= far else None

        light = dict(type='point', position=[0., 0., 0.], color=[1., 1., 1.], intensity_cd=.01, range=1.)
        from ars.world.assets.geometry.tessellate import tessellate
        vertices, faces = tessellate('BOX', [.2, .2, .2])
        row, = diagnostic(sphere, [('point', light)], [], 0., [('shell', vertices, faces)])['lights']
        self.assertEqual(row['flags'], ['embedded'])
        self.assertEqual(row['embedded_in'], ['shell'])
