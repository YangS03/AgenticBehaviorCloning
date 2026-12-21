import unittest
import numpy as np
import warp as wp
from ars.base.contracts.scene.robots import EffectorBinding
from ars.world.physics.core.execution.execution import stored_rounding


class StoredRange(unittest.TestCase):
    def test_limits_compare_in_the_stored_representation(self):
        b = EffectorBinding('e', (0,), (0,), (-.4,), (.4,))
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            b.validate([.4 + 1e-12])  # default: plain float comparison, unchanged
        # Whatever dtype the destination buffer has, its read-back of a bound validates again and its next
        # representable value beyond the stored bound is rejected, with the bounds printed as that dtype prints them.
        for dtype in (wp.float16, wp.float32, wp.float64):
            with self.subTest(dtype=dtype.__name__):
                stored = stored_rounding(wp.zeros(1, dtype=dtype, device='cpu'))
                for bound in (.4, -.4):
                    self.assertEqual(b.validate([stored(bound)], stored), (stored(bound),))
                    beyond = float(np.nextafter(stored.cast(bound), stored.cast(np.copysign(np.inf, bound))))
                    with self.assertRaisesRegex(ValueError, r'^joint target exceeds declared limits: target 0=') as raised:
                        b.validate([beyond], stored)
                    self.assertIn(f'not in [{stored.text(-.4)}, {stored.text(.4)}]', str(raised.exception))

    def test_stored_values_follow_the_buffer_dtype(self):
        for dtype in (wp.float16, wp.float32, wp.float64):
            with self.subTest(dtype=dtype.__name__):
                buffer = wp.zeros(1, dtype=dtype, device='cpu')
                stored = stored_rounding(buffer)
                buffer.assign([2.8973])
                self.assertEqual(stored(2.8973), float(buffer.numpy()[0]))
                self.assertEqual(stored.text(2.8973), str(buffer.numpy()[0]))


if __name__ == '__main__':
    unittest.main()
