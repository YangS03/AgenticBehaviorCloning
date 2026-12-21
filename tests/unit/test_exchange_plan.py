"""Composition of several effects' per-substep exchanges (world.physics.core.execution.exchange)."""
import unittest

from ars.base.contracts.physics.effects import Effect, EffectInfo
from ars.world.physics.core.execution.exchange import ExchangePlan


def kind(name, substeps=None, projects=False, bodies=None, graph=False, overrides=True):
    attrs = dict(info=EffectInfo(name=name, kind='stage', config_field=''), exchange_substeps=substeps,
                 exchange_projects=projects, exchange_graph=graph)
    if bodies is not None:
        attrs['exchange_bodies'] = lambda self: bodies
    if overrides:
        attrs['exchange'] = lambda self, state, dt, index, count: None
    return type(name, (Effect,), attrs)()


class ExchangePlanTest(unittest.TestCase):
    def test_single_effect_is_the_legacy_schedule(self):
        host = kind('a', 2)
        plan = ExchangePlan((host,), 8, 50.)
        self.assertEqual(plan.block, 2)
        self.assertEqual(plan.boundaries, tuple(((host, i, 4, 1./(50.*4)),) for i in range(4)))
        self.assertEqual(plan.per_step, ())

    def test_common_divisor_blocks_keep_each_interval(self):
        coarse, fine, tick = kind('coarse', 4), kind('fine', 2), kind('tick')
        plan = ExchangePlan((coarse, tick, fine), 8, 100.)
        self.assertEqual(plan.block, 2)
        calls = [[(e.info.name, index, count) for e, index, count, _ in row] for row in plan.boundaries]
        # Schedule order at a shared boundary; each effect keeps its own index, count and interval.
        self.assertEqual(calls, [[('fine', 0, 4)], [('coarse', 0, 2), ('fine', 1, 4)],
                                 [('fine', 2, 4)], [('coarse', 1, 2), ('fine', 3, 4)]])
        self.assertEqual({dt for row in plan.boundaries for e, _, _, dt in row if e is coarse}, {1./(100.*2)})
        self.assertEqual([hook.__self__ for hook in plan.per_step], [tick])
        self.assertEqual(ExchangePlan((kind('p', 3), kind('q', 2)), 6, 60.).block, 1)

    def test_projections_run_first_in_schedule_order(self):
        coupling = kind('coupling', 1, graph=True)
        a, b = kind('a', 1, projects=True, bodies=(0, 1)), kind('b', 2, projects=True, bodies=(2,))
        for effects in ((coupling, a, b), (a, coupling, b), (a, b, coupling)):
            plan = ExchangePlan(effects, 4, 10.)
            self.assertEqual([e.info.name for e, _ in plan.participants], ['a', 'b', 'coupling'])
            self.assertEqual([e.info.name for e, *_ in plan.boundaries[1]], ['a', 'b', 'coupling'])
            self.assertTrue(plan.graph)
        self.assertEqual(ExchangePlan((b, a), 4, 10.).describe()['participants'][0]['effect'], 'b')

    def test_non_composable_exchanges_are_refused(self):
        with self.assertRaisesRegex(ValueError, r'x: exchange_substeps=3 must be a positive divisor of the 8'):
            ExchangePlan((kind('x', 3),), 8, 50.)
        with self.assertRaisesRegex(ValueError, 'positive divisor'):
            ExchangePlan((kind('x', 0),), 8, 50.)
        with self.assertRaisesRegex(ValueError, 'exchange projections of a and b both write body 1'):
            ExchangePlan((kind('a', 1, projects=True, bodies=(0, 1)), kind('b', 1, projects=True, bodies=(1, 2))), 4, 10.)
        with self.assertRaisesRegex(ValueError, 'u projects an unknown body set'):
            ExchangePlan((kind('u', 1, projects=True), kind('a', 1, projects=True, bodies=(0,))), 4, 10.)
        # One projection with an undeclared body set and disjoint projections both compose.
        ExchangePlan((kind('u', 1, projects=True), kind('c', 2)), 4, 10.)
        ExchangePlan((kind('a', 1, projects=True, bodies=(0,)), kind('b', 1, projects=True, bodies=(1,))), 4, 10.)

    def test_effects_without_exchange_are_not_scheduled(self):
        plan = ExchangePlan((kind('n', overrides=False),), 4, 10.)
        self.assertIsNone(plan.block)
        self.assertEqual((plan.boundaries, plan.per_step, plan.graph), ((), (), False))


if __name__ == '__main__':
    unittest.main()
