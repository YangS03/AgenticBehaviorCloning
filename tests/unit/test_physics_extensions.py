"""Engine extension points (v1): the libuipc extension registry, MuJoCo SpecMutator composition and checkpoint owners,
and the wiring the composition root hands over. Engines never import effects (tests/unit/test_physics_layout.py)."""
import unittest

from ars.world.physics.backends.mujoco.extension import CheckpointPin, SpecMutator, checkpoint_owners, compose
from ars.world.physics.backends.uipc.extension import POINTS, Extensions, UipcExtension


class First(UipcExtension):
    name = 'first'

    def contact_gap(self, d_hat):
        return d_hat / 2

    def extra_surfaces(self):
        return ['a']

    def states(self):
        return {'x': 1}


class Second(UipcExtension):
    name = 'second'

    @classmethod
    def applies(cls, effect):
        return effect == 'scene with second'

    def contact_gap(self, d_hat):
        return d_hat - 1

    def extra_surfaces(self):
        return ['b']


class UipcExtensions(unittest.TestCase):
    def test_points_run_in_registry_order_and_skip_missing(self):
        ext = Extensions('scene with second', (First, Second))
        self.assertEqual(ext.fold('contact_gap', 8.), 3.)
        self.assertEqual(ext.concat('extra_surfaces'), ['a', 'b'])
        self.assertEqual(ext.merge('states'), {'x': 1})
        self.assertIsNone(ext.first('cloth_mesh', None))
        self.assertEqual(Extensions('plain scene', (First, Second)).concat('extra_surfaces'), ['a'])
        self.assertIs(ext.by_name['second'].effect, 'scene with second')
        with self.assertRaises(KeyError):
            ext.call('not_a_point')

    def test_every_point_names_its_group(self):
        groups = {'ConstitutionSpec', 'AnimatorSlot', 'TopologyChange', 'ShellContactProvider', 'AuxField'}
        self.assertEqual({group for group, _ in POINTS.values()}, groups)

    def test_registry_extensions_implement_only_declared_points(self):
        from ars.world.physics.core.registry import fba_extensions, uipc_extensions
        hooks = set(POINTS) | {'name', 'applies', 'changes_topology', 'effect'}
        for cls in uipc_extensions():
            public = {n for n, v in vars(cls).items() if callable(v) and not n.startswith('_')}
            readouts = {'sheet_state', 'layer_count_at', 'metrics', 'state', 'positions', 'punctures_after_step',
                        'bodies'}
            self.assertEqual(public - hooks - readouts, set(), cls.__name__)
        self.assertEqual([cls.name for cls in fba_extensions()], ['plasticity'])


class MuJoCoExtensions(unittest.TestCase):
    def test_compose_and_checkpoint_owners(self):
        class Root:
            pass

        pins = {'adhesion': CheckpointPin('adhesion', 'a', ('newton',), 3),
                'cables': CheckpointPin('cables', 'c', ('newton', 'adhesion'), 2)}

        def pinned(name):
            return SpecMutator(name, lambda model, config: config.get(name, False),
                               lambda base, model, config: type(name, (base,), {'ars_checkpoint_pin': pins[name]}))
        unpinned = SpecMutator('fluid', lambda model, config: True, lambda base, model, config: type('F', (base,), {}))
        kind = compose(Root, (pinned('adhesion'), pinned('cables')), None, {'cables': True})
        self.assertEqual([pin.name for pin, _ in checkpoint_owners(kind, Root)], ['cables'])
        both = compose(Root, (pinned('adhesion'), pinned('cables')), None, {'adhesion': True, 'cables': True})
        self.assertEqual([pin.name for pin, _ in checkpoint_owners(both, Root)], ['cables', 'adhesion'])   # rank order
        self.assertEqual(checkpoint_owners(Root, Root), [])
        with self.assertRaisesRegex(RuntimeError, 'unadapted MuJoCo checkpoint owner'):
            checkpoint_owners(compose(kind, (unpinned,), None, {}), Root)
        with self.assertRaisesRegex(RuntimeError, 'unadapted MuJoCo checkpoint owner: .*adhesion'):
            checkpoint_owners(compose(kind, (pinned('adhesion'),), None, {'adhesion': True}), Root)   # not over cables

    def test_assembly_mutator_order(self):
        from ars.world.physics.core.assembly import outer_spec_mutators, spec_mutators
        self.assertEqual([m.name for m in spec_mutators()], ['adhesion', 'plasticity', 'spools', 'cables', 'fluid'])
        self.assertEqual([m.name for m in outer_spec_mutators()], ['cut_meshes'])

    def test_effect_pins_rank_like_the_checkpoint_sources(self):
        from ars.world.physics.effects.mujoco.pins import PINS
        self.assertEqual(sorted(PINS, key=lambda name: PINS[name].rank), ['cut_meshes', 'cables', 'adhesion', 'plasticity'])


class UipcComposition(unittest.TestCase):
    def test_registry_order_and_presets(self):
        from ars.world.physics.core.registry import uipc_extensions
        classes = uipc_extensions()
        self.assertEqual([cls.name for cls in classes], ['crease', 'bags', 'elastic_loops', 'liquid', 'rind', 'films', 'embroidery'])
        self.assertEqual(set(Extensions('plain scene', ()).tolerances), set())
        merged = {name for cls in classes for name in cls.tolerances}
        from ars.base.contracts.scene.cloth_uipc import TOLERANCES
        from ars.world.physics.backends.uipc.cloth import TOLERANCES as BACKEND
        self.assertEqual(set(BACKEND) | merged, set(TOLERANCES))

    def test_insert_before_keeps_key_order(self):
        from ars.world.physics.backends.uipc.extension import insert_before
        self.assertEqual(list(insert_before({'a': 1, 'p': 2, 's': 3}, 'p', 'f', 0)), ['a', 'f', 'p', 's'])


if __name__ == '__main__':
    unittest.main()
