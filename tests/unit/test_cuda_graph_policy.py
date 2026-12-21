"""Which scenes request a control-step CUDA graph when the caller asks for it only where supported."""
import unittest
from types import SimpleNamespace

from ars.world.scene.compiler import cuda_graph_supported


def scene(fba=None, host=None):
    return SimpleNamespace(fba=fba, host=host, cuttables=())


class CudaGraphPolicy(unittest.TestCase):
    def test_rules(self):
        self.assertTrue(cuda_graph_supported(scene(), 'cuda:0'))
        self.assertFalse(cuda_graph_supported(scene(), 'cpu'))
        self.assertFalse(cuda_graph_supported(scene(fba=object()), 'cuda:0'))
        self.assertFalse(cuda_graph_supported(scene(host=SimpleNamespace(feedback='contact_impulse', exchange_substeps=None)), 'cuda:0'))
        self.assertTrue(cuda_graph_supported(scene(host=SimpleNamespace(feedback='contact_impulse', exchange_substeps=2)), 'cuda:0'))


if __name__ == '__main__':
    unittest.main()
