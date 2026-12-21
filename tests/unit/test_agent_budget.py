import unittest

from ars.front.agent_terminal.session.budget import Budget, BudgetExceeded, DEFAULT_CAPS


class BudgetTests(unittest.TestCase):
    def test_caps_are_cumulative_and_per_session(self):
        budget = Budget()
        budget.charge('wall_s', 100_000)
        self.assertEqual(budget.used['wall_s'], 100_000)
        for kind in DEFAULT_CAPS:
            with self.subTest(kind=kind):
                budget = Budget({kind: 2})
                other = Budget({kind: 2})
                budget.charge(kind, .5)
                budget.charge(kind, 1.5)
                with self.assertRaisesRegex(BudgetExceeded, kind) as caught:
                    budget.charge(kind, 1)
                self.assertEqual((caught.exception.used, caught.exception.cap), (2, 2))
                self.assertEqual(budget.used[kind], 2)
                other.charge(kind, 2)
                default = Budget()
                default.charge(kind, DEFAULT_CAPS[kind])
                with self.assertRaises(BudgetExceeded):
                    default.charge(kind)

    def test_invalid_charges_cannot_disable_caps(self):
        budget = Budget({'messages': 0})
        budget.charge('messages', 0)
        with self.assertRaises(BudgetExceeded):
            budget.charge('messages')
        for amount in (-1, float('nan'), float('inf')):
            with self.subTest(amount=amount):
                with self.assertRaises(ValueError):
                    budget.charge('tokens', amount)
                with self.assertRaises(ValueError):
                    Budget({'tokens': amount})
