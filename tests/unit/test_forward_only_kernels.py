"""Scene builds compile Warp kernels without gradient code, whatever was imported first (no GPU required)."""
import unittest

import warp as wp

from ars.world.scene import engine


class ForwardOnlyKernels(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, wp.config, 'enable_backward', wp.config.enable_backward)

    def test_existing_and_later_modules_have_no_gradient_code(self):
        wp.config.enable_backward = True
        early = wp.get_module('ars_test_forward_only_early')
        self.assertTrue(wp.get_module_options(early)['enable_backward'])
        engine.compile_forward_only()
        self.assertFalse(wp.get_module_options(early)['enable_backward'])
        self.assertFalse(wp.get_module_options(wp.get_module('ars_test_forward_only_late'))['enable_backward'])

    def test_a_second_call_keeps_loaded_modules(self):
        module = wp.get_module('ars_test_forward_only_twice')
        engine.compile_forward_only()
        module.failed_builds['kept'] = None  # mark_modified() would clear it, as it clears the module hash
        engine.compile_forward_only()
        self.assertIn('kept', module.failed_builds)

    def test_newton_kernels_are_covered(self):
        import newton  # noqa: F401
        from newton._src.sim import articulation
        engine.compile_forward_only()
        self.assertFalse(wp.get_module_options(articulation)['enable_backward'])


if __name__ == '__main__':
    unittest.main()
