"""Integer reservoir counters stay exact above the 32-bit volume range."""
import unittest

from ars.world.physics.core.particles.emitter_ledger import ledger


class EmitterLedger(unittest.TestCase):
    def test_partial_rice_dose(self):
        row = ledger(100_000, 80_000, 50_000, .004, 850.)
        self.assertEqual(row['emitted_nl'], 5_120_000_000)
        self.assertEqual(row['removed_ng'], 1_632_000_000_000)
        for unit in ('count', 'nl', 'ng'):
            self.assertEqual(row['emitted_'+unit], row['active_'+unit] + row['removed_'+unit])
            self.assertEqual(row['active_'+unit], 5 * row['remaining_'+unit] // 2)
