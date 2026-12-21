"""A generated row carries the complete state needed to restart the cable-tie backend."""
import unittest

import numpy as np

if __package__:
    from .tie_support import RESETS, cuda_device, forced_rows, tie_env
else:
    from tie_support import RESETS, cuda_device, forced_rows, tie_env


@unittest.skipUnless(RESETS.exists() and cuda_device(), 'requires the tie reset fixture and CUDA')
class GeneratedResetRow(unittest.TestCase):
    def test_capture_and_restore(self):
        import torch
        with forced_rows([0, 1]):
            env = tie_env([0, 1], hold_worlds=2)
            try:
                b = env.backend
                # Capture a newly simulated state, then transplant its physical columns into another world.
                b.step(3)
                row = b.reset_row(1)
                self.assertEqual(set(row), set(b.columns) | {'control_state'})
                self.assertEqual(row['control_state'].shape, (len(b.phys.stack.names), 6))
                expected_stack = b.phys.stack.state_rows()[1].T
                np.testing.assert_array_equal(row['control_state'], expected_stack)
                tensors = {key: torch.as_tensor(row[key], device=b.device)[None] for key in b.columns}
                b.write_rows(tensors, worlds=torch.tensor([0], device=b.device))
                other = b.reset_row(0)
                for key in b.columns:
                    with self.subTest(column=key):
                        np.testing.assert_array_equal(other[key], row[key])
            finally:
                env.close()
