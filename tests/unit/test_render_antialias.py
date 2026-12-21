"""Every registered backend must explicitly describe RGB anti-aliasing."""
import unittest

from ars.world.render.registry import renderers


class AntiAliasing(unittest.TestCase):
    def test_registered_renderers_declare_anti_aliasing(self):
        for name, spec in renderers({'ARS_RENDER_OVRTX': '1'}).items():
            with self.subTest(renderer=name):
                self.assertIsInstance(spec.anti_aliasing, dict)
                aa = spec.anti_aliasing
                self.assertEqual(set(aa), {'method', 'effective_samples', 'default_on'})
                self.assertIn(aa['method'], {'none', 'msaa', 'supersample', 'dlss', 'path-sampling'})
                self.assertIs(type(aa['default_on']), bool)
                if aa['method'] == 'dlss':
                    self.assertIsNone(aa['effective_samples'])
                else:
                    self.assertIs(type(aa['effective_samples']), int)
                    self.assertGreaterEqual(aa['effective_samples'], 1)
