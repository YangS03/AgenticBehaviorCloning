"""Default CUDA launch selection and explicit Warp dispatch."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import warp as wp

from ars.world.scene import adaptive_launch


@wp.func
def _width():
    return wp.block_dim()


@wp.kernel
def _matrix(a: wp.array(dtype=wp.mat33)):
    i = wp.tid()
    a[i] = wp.inverse(a[i])


@wp.kernel
def _matrix_with_width(a: wp.array(dtype=wp.mat33)):
    i = wp.tid()
    a[i] = wp.inverse(a[i]) * float(_width())


class AdaptiveLaunch(unittest.TestCase):
    def test_dispatch(self):
        wp.init()
        cpu = wp.get_device('cpu')
        gpu = SimpleNamespace(is_cuda=True, sm_count=100)
        tiled = wp.launch_tiled
        ctx = adaptive_launch.context
        original = Mock()
        original._ars_adaptive = False
        with patch.object(wp, 'launch', original), patch.object(wp, 'get_cuda_device_count', return_value=1), \
             patch.object(ctx.runtime, 'get_device', side_effect=lambda device: device):
            adaptive_launch.install_adaptive_launch()
            wrapped = wp.launch
            adaptive_launch.install_adaptive_launch()
            self.assertIs(wp.launch, wrapped)
            self.assertIs(wp.launch_tiled, tiled)
            for kernel, dim, dev, options, expected in (
                (_matrix, 320, gpu, {}, 64), (_matrix, 32, gpu, {}, None),
                (_matrix, 100000, gpu, {}, None), (_matrix, 320, cpu, {}, None),
                (_matrix, 320, gpu, {'block_dim': 0}, 0), (_matrix, 320, gpu, {'block_dim': 128}, 128),
                (_matrix, 320, gpu, {'block_dim': None}, None), (_matrix, 320, gpu, {'max_blocks': 1}, None),
                (_matrix_with_width, 320, gpu, {}, None),
            ):
                with self.subTest(dim=dim, options=options, expected=expected):
                    wp.launch(kernel, dim, device=dev, **options)
                    self.assertEqual(original.call_args.args[-1], expected)
                    self.assertIs(original.call_args.args[6], dev)


if __name__ == '__main__':
    unittest.main()
