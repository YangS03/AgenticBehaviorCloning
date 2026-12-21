"""The EFFECTS declarations (base.contracts.physics.effects) against the effect builders, Newton and the agent tools."""
from types import SimpleNamespace
import unittest

from ars.base.contracts.physics.effects import EFFECTS, HOST, Effect


# The config values (and build_effects keywords) that turn on exactly one effect; OFF turns every one off.
OFF = dict(fba=None, contaminated_surfaces=(), cloth_uipc=(), writing=None, peeling=None, self_contact=None, host=None, substeps=1, rules=(),
           behavior=None, model_robots=(), fluid=None, cuttables=(), softs=())
ON = {
    'scene_rules': (dict(rules=(object(),)), {}),
    'particle_constraints': ({}, dict(particle_sets=[object()])),
    'host': ({}, dict(host=SimpleNamespace(info=HOST))),
    'self_contact': (dict(self_contact=object()), {}),
    'fba': (dict(fba=object()), {}),
    'cutting': (dict(cuttables=(object(),)), dict(pieces=object())),
    'cable_cutting': ({}, dict(cable_cuts=object())),
    'wiping': (dict(contaminated_surfaces=(object(),)), {}),
    'cloth_uipc': (dict(cloth_uipc=SimpleNamespace(elastic_loops=())), {}),
    'writing': (dict(writing=SimpleNamespace(surfaces=(object(),))), {}),
    'peeling': (dict(peeling=object()), {}),
    'gas': (dict(gas=object()), {}),
    'passive_force': (dict(passive_forces=object()), {}),
    'fluid': (dict(fluid=SimpleNamespace(liquids=(object(),))), {}),
    'surface_fluid': (dict(particles=(SimpleNamespace(material='milk', fill=SimpleNamespace(emitter=None)),), particle_options=SimpleNamespace(surface_fluids=(object(),))), {}),
    'porous_absorption': (dict(porous_bath=object()), {}),
    'particle_lifecycle': (dict(particles=(SimpleNamespace(material='water', max_age_s=1.0, fill=SimpleNamespace(emitter=None)),)), {}),
    "thermal": (dict(thermal=object()), {}),
    'roller_axes': ({}, dict(base_drives={'base': SimpleNamespace(mode='physics', rollers=('roller',))})),
    'control_stack': (dict(model_robots=(object(),)), {}),
    'motors': (dict(model_robots=(SimpleNamespace(motor_model={}),)), {}),
}
WITH = {'motors': ('control_stack',)}  # effects a config cannot turn on without another one


def build(*names):
    from ars.world.physics.core.registry import build_effects
    config, keywords = dict(OFF), {}
    for name in names:
        config.update(ON[name][0])
        keywords.update(ON[name][1])
    return build_effects(SimpleNamespace(**config), **keywords)


class PhysicsEffects(unittest.TestCase):
    def test_one_builder_branch_per_effect_in_schedule_order(self):
        for info in EFFECTS:
            built = build(info.name)
            self.assertEqual([factory.info.name for factory in built], [*WITH.get(info.name, ()), info.name])
            self.assertTrue(issubclass(built[-1], Effect) if isinstance(built[-1], type) else callable(built[-1]))
        self.assertEqual(tuple(factory.info for factory in build(*ON)), EFFECTS)

    def test_reads_and_writes_name_newton_fields(self):
        import newton
        model = newton.ModelBuilder().finalize(device='cpu')
        state = model.state()
        for info in EFFECTS:
            for name in info.reads + info.writes:
                self.assertTrue(hasattr(model, name) or hasattr(state, name), f'{info.name}: {name}')

    def test_writer_comes_before_reader(self):
        # A solver's step is not ordered by the list.
        hooked = [info for info in EFFECTS if info.kind != 'solver']
        for index, reader in enumerate(hooked):
            for writer in hooked[index + 1:]:
                self.assertFalse(set(reader.reads) & set(writer.writes), f'{writer.name} writes what {reader.name} read')

    def test_effect_nodes_bind_the_effect_field(self):
        # A capability-tree node an effect points at binds the SceneConfig field that turns the effect on.
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / 'content' / 'capabilities' / 'tree'
        binds = {n['id']: n.get('binds', {}).get('fields', ()) for p in root.glob('*.jsonl')
                 for n in map(json.loads, p.read_text(encoding='utf-8').splitlines()) if n}
        for info in EFFECTS:
            for node in info.captree:
                self.assertIn(f'ars.base.contracts.scene.config:SceneConfig.{info.config_field}', binds[node],
                              f'{info.name}: {node}')

    def test_checkpoint_evidence_names_existing_tests(self):
        import ast
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        for info in EFFECTS:
            self.assertTrue(info.checkpoint or not info.checkpoint_evidence, info.name)
            for test in info.checkpoint_evidence:
                path, _, name = test.partition('::')
                cls, _, method = name.partition('.')
                tree = ast.parse((root / path).read_text(encoding='utf-8'))
                found = [n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                         for n in c.body if isinstance(n, ast.FunctionDef) and n.name == method]
                self.assertTrue(found, f'{info.name}: missing evidence {test}')

    def test_tools_bind_one_of_the_effect_nodes(self):
        from ars.front.agent_terminal.tools.core import TOOL_NODES
        for info in EFFECTS:
            for tool in info.tools:
                self.assertIn(TOOL_NODES[tool], info.captree, f'{info.name}: {tool}')


if __name__ == '__main__':
    unittest.main()
