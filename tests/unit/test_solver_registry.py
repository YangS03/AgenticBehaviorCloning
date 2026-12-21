"""The solver rows (base.contracts.solvers): their scope reproduces the golden decision table, every claimed
feature names tests that exist, and the module stays pure data (no engine import)."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from ars.base.contracts import solvers
from ars.base.contracts.physics.effects import EFFECTS

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('solver_decision_table', Path(__file__).with_name('test_solver_decision_table.py'))
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def scope_messages():
    rows = (*solvers.SOLVERS.values(), *solvers.ITERATIONS.values())
    return {*solvers.REQUIREMENTS.values(), *(rule.message for row in rows for rule in row.rules.values()),
            *(row.scope_message for row in rows if row.scope_message)}


def derived(data):
    """The scene verdict of the scope checks alone, in SceneConfig's order: 'ok', 'ValueError: <message>', or None
    when the document does not parse without the contract."""
    from types import SimpleNamespace
    from ars.base.contracts.scene.config import SceneConfig
    from ars.base.contracts.scene.solver import SolverOptions
    try:
        if data.get('particles'):
            solvers.check_pbf(SimpleNamespace(**{'solver': SceneConfig.solver, **data}))
    except ValueError as exc:
        return f'ValueError: {exc}'
    try:
        with mock.patch.object(SceneConfig, '__post_init__', lambda self: None):
            raw = SceneConfig.from_dict(data)
    except Exception:  # noqa: BLE001 - parse errors are not scope decisions
        return None
    for key in ('bodies', 'robots', 'model_robots', 'objects', 'cloths', 'softs', 'rods', 'statics', 'particles'):
        object.__setattr__(raw, key, tuple(getattr(raw, key)))
    try:
        if raw.particles:
            solvers.check_pbf(raw)
        solvers.require(raw, 'model_robots')
        if raw.objects:
            solvers.check_objects(raw)
        if raw.solver_options is not None and raw.solver_options != SolverOptions():
            solvers.check_solver_options(raw)
        for row in (solvers.FBA, solvers.HOST, solvers.ONE_WAY):
            solvers.check_rules(raw, row)
        solvers.require(raw, 'statics', 'self_contact')
        if raw.cloth_uipc is not None:
            solvers.check_cloth_uipc(raw)
        solvers.check_solver(raw)
        solvers.require(raw, 'rods', 'cloths', 'softs')
        solvers.check_native(raw)
        solvers.check_iteration(raw)
        solvers.check_nedo_options(raw)
        if raw.cloth_coupling == 'net_force':
            solvers.check_cloth_coupling(raw)
    except ValueError as exc:
        return f'ValueError: {exc}'
    return 'ok'


def cells():
    """(scene document, golden scene verdict) for every cell of the decision table."""
    table = json.loads(golden.FIXTURE.read_text(encoding='utf-8'))
    verdict = lambda index: table['values'][table['outcomes'][index]['scene']]
    for key, row in table['grid'].items():
        solver, backend, coupler, self_contact, cloth_coupling = key.split('|')
        for mask, index in zip(golden.masks(), row, strict=True):
            yield golden.scene(solver, backend, coupler, self_contact.endswith('1'), mask, cloth_coupling), verdict(index)
    for key, row in table['extras'].items():
        extra, solver, backend, coupler, self_contact = key.split('|')
        for mask, index in zip(golden.EXTRA_MASKS, row, strict=True):
            yield (golden.scene(solver, backend, coupler, self_contact.endswith('1'), mask.split('+'), 'one_way', extra),
                   verdict(index))


class GoldenScope(unittest.TestCase):
    def test_scope_reproduces_the_golden_scene_verdicts(self):
        """Accepted cells pass every scope check; a cell refused with a scope message gets that message first."""
        messages = {f'ValueError: {m}' for m in scope_messages()}
        compared, mismatches = 0, []
        for data, expected in cells():
            if expected != 'ok' and expected not in messages:
                continue  # refused by a check that is not a solver scope
            compared += 1
            actual = derived(data)
            if actual != expected:
                mismatches.append((data, expected, actual))
        self.assertEqual(mismatches[:5], [])
        self.assertGreater(compared, 10000)


def evidence():
    """(row, feature or scope key, test ids): what each row cites for its features and widened scopes."""
    for row in (*solvers.SOLVERS.values(), *solvers.ITERATIONS.values(), *solvers.PARTICLE_SOLVERS.values()):
        yield from ((row, key, tests) for key, tests in (*row.features.items(), *row.scope_evidence.items()))


class Rows(unittest.TestCase):
    def test_every_feature_names_existing_tests(self):
        for row, feature, tests in evidence():
            self.assertIn(feature, (*solvers.FEATURES, *row.entities, *row.conditions, *row.rules), row.id)
            self.assertTrue(tests, f'{row.id}.{feature} claims no evidence')
            for test in tests:
                path, _, name = test.partition('::')
                cls, _, method = name.partition('.')
                tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
                found = [n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                         for n in c.body if isinstance(n, ast.FunctionDef) and n.name == method]
                self.assertTrue(found, f'{row.id}.{feature}: missing evidence {test}')

    def test_vocabulary_and_links(self):
        rows = {**solvers.SOLVERS, **{('particle_iteration', k): v for k, v in solvers.ITERATIONS.items()},
                **{('particle_solver', k): v for k, v in solvers.PARTICLE_SOLVERS.items()}}
        for row in rows.values():
            self.assertLessEqual(set(row.entities), set(solvers.ENTITY_KINDS), row.id)
            self.assertLessEqual(set(row.conditions), {*row.entities, *row.features}, row.id)
            self.assertLessEqual(set(row.scope_evidence), {*row.entities, *row.conditions, *row.rules}, row.id)
            self.assertLessEqual({*row.refused_features, *row.refusal_codes}, set(solvers.FEATURES), row.id)
            self.assertLessEqual(set(row.option_messages), set(row.option_devices), row.id)
            for entry in row.checkpoint.values():
                self.assertTrue(isinstance(entry, str) or len(entry) == 4, (row.id, entry))
        for row in solvers.SOLVERS.values():
            for other in set(row.attaches) - {'particle_iteration'}:
                self.assertIn(row.id, solvers.SOLVERS[other].attaches, (row.id, other))
        self.assertEqual({k for k, v in solvers.SOLVERS.items() if v.kind == 'solver'}, {'mujoco', 'vbd', 'xpbd', 'fba'})

    def test_vbd_checkpoint_is_refused_as_the_runtime_refuses_it(self):
        # history_patch.require_supported_versions refuses every VBD checkpoint on Newton 1.9 (KG-PHY-009).
        from ars.base.contracts.checkpoint import assess_configuration
        from ars.base.contracts.scene.config import SceneConfig
        self.assertNotIn('checkpoint', solvers.VBD.features)
        sheet = SceneConfig.from_dict(golden.scene('vbd', 'vbd', 'none', False, ('cloths',), 'one_way'))
        result = assess_configuration(sheet, device='cpu', use_cuda_graph=False, num_worlds=None)
        self.assertEqual(result['state'], 'BLOCKED')
        self.assertIn('KG-PHY-009', ' '.join(i['reason'] for i in result['issues']))

    def test_mujoco_options_are_the_whitelisted_solver_options(self):
        from dataclasses import fields
        from ars.base.contracts.scene.solver import SolverOptions
        self.assertEqual(set(solvers.MUJOCO.options), {f.name for f in fields(SolverOptions)} - {'nonfinite'})

    def test_effect_pairs_and_effect_names_resolve(self):
        names = {e.name for e in EFFECTS}
        for effect in EFFECTS:
            for member in effect.pair:
                self.assertTrue(member in solvers.SOLVERS or member in solvers.ENGINES, (effect.name, member))
        for row in (*solvers.SOLVERS.values(), *solvers.ITERATIONS.values()):
            self.assertLessEqual(set(row.effects), names, row.id)

    def test_specs_match_rows_and_restore_order(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        from ars.world.physics.core.registry import COUPLER_ORDER, ITERATION_SPECS, RESTORE_ORDER, SOLVER_SPECS
        self.assertEqual({k: s.info for k, s in SOLVER_SPECS.items()}, dict(solvers.SOLVERS))
        self.assertEqual({k: s.info for k, s in ITERATION_SPECS.items()}, dict(solvers.ITERATIONS))
        self.assertTrue(all(solvers.SOLVERS[c].kind == 'coupler' and SOLVER_SPECS[c].create for c in COUPLER_ORDER))
        with ExitStack() as stack:
            for patch in golden.patches([]):
                stack.enter_context(patch)
            for spec in SOLVER_SPECS.values():
                for particles in (0, 1) if spec.checkpoint else ():
                    for coupling in (None, object()):
                        slots = {}
                        spec.checkpoint(golden.FakeExecution(
                            config=SimpleNamespace(fba_coupling=coupling), model=SimpleNamespace(particle_count=particles),
                            solver=SimpleNamespace(rigid=None), effects=[]), slots)
                        self.assertTrue(slots and set(slots) <= set(RESTORE_ORDER), (spec.info.id, slots))

    def test_imports_no_engine(self):
        code = ('import sys, ars.base.contracts.solvers as s; s.check_rules; '
                'print(sorted(m for m in sys.modules if m.split(".")[0] in ("warp", "newton", "torch", "numpy") '
                'or m.startswith("ars.world")))')
        out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), '[]')


if __name__ == '__main__':
    unittest.main()
