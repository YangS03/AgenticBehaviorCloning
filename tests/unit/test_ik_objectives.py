"""Agent IK objectives: scene/command contracts, opt-in, loading, fail-safe fallback and replay identity.

`Objectives` covers the mink-native form (build/update); `LeastSquaresObjectives` the backend-neutral residuals form
on local_lm and the same file on both backends.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
import textwrap
import types
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.contracts.protocol.commands import Command
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.robots import ik_config
from ars.base.project.loading import load_project
from ik_support import ROOT, Arm, backend, menagerie_available, mink_available, ok

EXAMPLE = ROOT / 'examples/mobile-robots/ik-objective/elbow_up.py'
FIXTURE = ROOT / 'tests/fixtures/franka-panda.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def scene(self, ik, objective_text='API_VERSION = 1\ndef build(ctx):\n    return {}\n', name='objective.py'):
        data = json.loads(FIXTURE.read_text(encoding='utf-8'))
        robot = data['robots'][0]
        for key in ('pack', 'source_root'):
            robot[key] = str((FIXTURE.parent / robot[key]).resolve())
        robot['ik'] = ik
        (self.tmp / name).write_text(objective_text, encoding='utf-8')
        path = self.tmp / 'scene.json'; path.write_text(json.dumps(data), encoding='utf-8')
        return path

    def test_scene_ik_block_resolves_hashes_and_changes_identity(self):
        plain, _ = load_project(FIXTURE)
        self.assertNotIn('ik', plain.to_dict()['model_robots'][0])
        config, _ = load_project(self.scene({'backend': 'mink', 'objective': {'path': 'objective.py', 'params': {'k': [1, 2]}}}))
        robot = config.model_robots[0]
        self.assertEqual(robot.ik['objective']['sha256'], sha(self.tmp / 'objective.py'))
        self.assertEqual(robot.ik['objective']['path'], str((self.tmp / 'objective.py').resolve()))
        self.assertNotEqual(config.sha256, plain.sha256)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256, config.sha256)
        changed, _ = load_project(self.scene({'backend': 'mink', 'objective': {'path': 'objective.py', 'params': {'k': [1, 3]}}}))
        self.assertNotEqual(changed.sha256, config.sha256)

    def test_objective_path_hash_backend_and_params_are_checked(self):
        outside = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP'))) / 'x.py'; outside.write_text('API_VERSION = 1\n')
        cases = [({'backend': 'mink', 'objective': {'path': str(outside)}}, 'inside the scene directory'),
                 ({'backend': 'mink', 'objective': {'path': '../' + outside.parent.name + '/x.py'}}, 'inside the scene directory'),
                 ({'backend': 'mink', 'objective': {'path': 'objective.py', 'sha256': '0' * 64}}, 'SHA256 mismatch'),
                 ({'backend': 'mink', 'objective': {'path': 'objective.py', 'params': {'x': float('nan')}}}, 'non-finite'),
                 ({'backend': 'other'}, 'backend must be one of'),
                 ({'backend': 'mink', 'options': {'max_joint_jump': 'big'}}, 'finite number')]
        for ik, message in cases:
            with self.subTest(ik=ik), self.assertRaisesRegex(ValueError, message):
                load_project(self.scene(ik))

    def test_local_lm_accepts_objectives(self):
        config, _ = load_project(self.scene({'objective': {'path': 'objective.py', 'params': {'w': 1}}}))
        ik = config.model_robots[0].ik
        self.assertEqual((ik['backend'], ik['objective']['sha256']), ('local_lm', sha(self.tmp / 'objective.py')))

    def test_ik_config_normalises_defaults(self):
        self.assertEqual(ik_config({}), {'backend': 'local_lm', 'options': {}})
        self.assertEqual(ik_config({'options': {'max_joint_jump': None}})['options'], {'max_joint_jump': None})

    def test_tcp_target_params_are_json_only(self):
        base = {'schema': 'ars.command.v1', 'request_id': 'r', 'generation': 0, 'name': 'tcp_target',
                'payload': {'instance': 'arm', 'position': [0, 0, 0], 'quaternion': [0, 0, 0, 1]}}
        Command.from_dict(base)
        good = json.loads(json.dumps(base)); good['payload']['ik'] = {'params': {'elbow_min_z': 0.3, 'tags': ['a']}}
        self.assertEqual(Command.from_dict(good).to_dict()['payload']['ik']['params']['elbow_min_z'], 0.3)
        for ik in ({}, {'params': {}, 'code': 'x'}, {'params': {'x': float('inf')}}, {'params': [1]}, {'params': {'x': 'y' * 5000}}):
            bad = json.loads(json.dumps(base)); bad['payload']['ik'] = ik
            with self.subTest(ik=ik), self.assertRaises(ValueError):
                Command.from_dict(bad)
        nested = json.loads(json.dumps(base)); nested['payload']['ik'] = {'params': {'x': 1}}
        Command.from_dict({'schema': 'ars.command.v1', 'request_id': 'r', 'generation': 0, 'name': 'interaction_update',
                           'payload': {'transaction_id': 't', 'sequence': 1, 'action': {'name': 'tcp_target', 'payload': nested['payload']}}})

    def test_run_record_requires_opt_in_and_copies_file(self):
        from ars.world.robots.ik.records import record_objectives
        config, _ = load_project(self.scene({'backend': 'local_lm'}))
        context = types.SimpleNamespace(path=self.tmp, write=lambda name, value: (self.tmp / name).write_text(json.dumps(value)))
        record_objectives(config, context, allowed=False)  # no objective: nothing to gate
        for backend_name in ('local_lm', 'mink') if mink_available() else ('local_lm',):
            with self.subTest(backend=backend_name):
                config, _ = load_project(self.scene({'backend': backend_name, 'objective': {'path': 'objective.py', 'params': {'a': 1}}}))
                with self.assertRaisesRegex(ValueError, '--allow-ik-objectives'):
                    record_objectives(config, context, allowed=False)
                record_objectives(config, context, allowed=True)
                digest = sha(self.tmp / 'objective.py')
                self.assertEqual(sha(self.tmp / f'ik-objective-{digest}.py'), digest)
                record = json.loads((self.tmp / 'ik-objective-arm.json').read_text())
                self.assertEqual((record['sha256'], record['params']), (digest, {'a': 1}))
                versions = json.loads((self.tmp / 'ik-backends.json').read_text())
                self.assertEqual(versions['backends'], {'arm': backend_name})
                self.assertIn('mujoco', versions['versions'])


def write_objective(directory, body):
    path = Path(directory) / ('objective_' + hashlib.sha256(body.encode()).hexdigest()[:8] + '.py')
    path.write_text(textwrap.dedent(body), encoding='utf-8')
    return path


@unittest.skipUnless(menagerie_available() and mink_available(), 'mink optional dependencies or Menagerie missing')
class Objectives(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.events = []

    def objective(self, body, params=None):
        from ars.world.robots.ik.objective import Objective
        path = write_objective(self.tmp, body)
        return Objective(path, sha(path), params or {}, log=self.events.append)

    def arm(self, body=None, params=None, path=None):
        from ars.world.robots.ik.objective import Objective
        if path is not None:
            objective = Objective(path, sha(path), params or {}, log=self.events.append)
        else:
            objective = self.objective(body, params) if body else None
        return Arm(backend('franka-panda', 'mink', objective=objective, params=params or {}))

    def goal(self, arm):
        p, quat = arm.fk(arm.home)
        return (p + np.array([0.05, -0.05, -0.1]), quat)

    def test_example_objective_loads_and_replays_identically(self):
        first, second = self.arm(path=EXAMPLE), self.arm(path=EXAMPLE)
        p_home, q_home = first.fk(first.home)
        goals = first.line(p_home, p_home + np.array([0.1, 0.05, -0.3]), q_home, step=0.02)
        rows_a, rows_b = first.drag(goals, first.home, budget=None), second.drag(goals, second.home, budget=None)
        for (a, _), (b, _) in zip(rows_a, rows_b):
            self.assertEqual(a.q.tobytes(), b.q.tobytes())
            self.assertEqual(a.objective_sha256, sha(EXAMPLE))
            self.assertIsNone(a.fallback)
        self.assertLess(rows_a[-1][0].position_error_m, 1e-3)
        self.assertTrue(any(e['event'] == 'ik_objective_loaded' and e['sha256'] == sha(EXAMPLE) for e in self.events))

    def test_params_reach_the_objective_context(self):
        arm = self.arm('''
            API_VERSION = 1
            SEEN = []
            def build(ctx):
                SEEN.append(dict(ctx.params)); return {}
            def update(ctx, built):
                assert ctx.params['marker'] == 7 and ctx.goal_local is not None and len(ctx.joints) == len(ctx.lower)
        ''', params={'marker': 7})
        r = arm.solve(arm.home, self.goal(arm))
        self.assertIsNone(r.fallback)
        module = arm.b.objective.module
        self.assertEqual(module.SEEN, [{'marker': 7}])

    def test_failures_fall_back_to_the_default_objective(self):
        reference = self.arm()
        cases = {
            'build': 'API_VERSION = 1\ndef build(ctx):\n    raise RuntimeError("boom")\n',
            'exception': 'API_VERSION = 1\ndef build(ctx):\n    return {}\ndef update(ctx, built):\n    raise KeyError("missing")\n',
            'nonfinite': textwrap.dedent('''
                import numpy as np
                API_VERSION = 1
                def build(ctx):
                    mink = ctx.mink
                    class Broken(mink.Task):
                        def __init__(self):
                            super().__init__(cost=np.array([1.0]), gain=1.0)
                        def compute_error(self, configuration):
                            return np.array([np.nan])
                        def compute_jacobian(self, configuration):
                            return np.full((1, ctx.model.nv), np.nan)
                    return {'tasks': [Broken()]}
            '''),
        }
        expected = reference.solve(reference.home, self.goal(reference))
        for reason, body in cases.items():
            with self.subTest(reason=reason):
                arm = self.arm(body)
                r = arm.solve(arm.home, self.goal(arm))
                self.assertEqual(r.fallback['reason'], reason)
                self.assertEqual(r.objective_sha256, arm.b.objective.sha256)
                self.assertEqual(r.q.tobytes(), expected.q.tobytes())
        self.assertTrue(any(e['event'] == 'ik_objective_fallback' for e in self.events))

    def test_budget_overruns_fall_back_and_disable(self):
        arm = self.arm('API_VERSION = 1\nimport time\ndef build(ctx):\n    return {}\ndef update(ctx, built):\n    time.sleep(0.08)\n')
        reasons = [arm.solve(arm.home, self.goal(arm), budget=0.02).fallback for _ in range(6)]
        self.assertEqual([f['reason'] for f in reasons[:4]], ['budget'] * 4)
        self.assertTrue(reasons[4].get('disabled'))
        self.assertEqual(reasons[5]['reason'], 'disabled')

    def test_sha_mismatch_is_a_load_error(self):
        from ars.world.robots.ik.objective import Objective
        path = write_objective(self.tmp, 'API_VERSION = 1\ndef build(ctx):\n    return {}\n')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            Objective(path, '0' * 64)

    def test_facade_requires_opt_in(self):
        from ars.world.robots.ik.local import LocalKinematics
        from ik_support import prepared
        binding, descriptor = prepared('franka-panda')
        path = write_objective(self.tmp, 'API_VERSION = 1\ndef build(ctx):\n    return {}\n')
        ik = {'backend': 'mink', 'objective': {'path': str(path), 'sha256': sha(path), 'params': {}}}
        with self.assertRaisesRegex(ValueError, 'allow-ik-objectives'):
            LocalKinematics(None, binding, descriptor, ik=ik)
        local = LocalKinematics(None, binding, descriptor, ik=ik, allow_objectives=True)
        self.assertIsNotNone(local.objective)


@unittest.skipUnless(menagerie_available(), 'Menagerie submodule checkout required')
class LeastSquaresObjectives(unittest.TestCase):
    """`residuals(ctx, q)` on local_lm (numpy + mujoco only) and, when installed, the same file on mink."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.events = []

    def arm(self, body=None, params=None, path=None, name='local_lm'):
        from ars.world.robots.ik.objective import Objective
        objective = None
        if path is not None or body:
            path = path or write_objective(self.tmp, body)
            objective = Objective(path, sha(path), params or {}, log=self.events.append)
        return Arm(backend('franka-panda', name, objective=objective, params=(params or {}) if objective else None))

    def goal(self, arm):
        p, quat = arm.fk(arm.home)
        return (p + np.array([0.1, 0.1, -0.15]), quat)

    @staticmethod
    def posture(arm, q, blend=0.5):
        target = (1 - blend) * arm.b.home + blend * arm.b.centre
        return float(np.linalg.norm(q - target))

    def test_example_runs_on_local_lm_replays_and_keeps_tcp_priority(self):
        params = {'posture_weight': 1.0, 'centre_blend': 1.0}
        first, second, plain = self.arm(path=EXAMPLE, params=params), self.arm(path=EXAMPLE, params=params), self.arm()
        p_home, q_home = first.fk(first.home)
        goals = first.line(p_home, p_home + np.array([0.1, 0.05, -0.3]), q_home, step=0.02)
        rows_a, rows_b = first.drag(goals, first.home, budget=None), second.drag(goals, second.home, budget=None)
        rows_plain = plain.drag(goals, plain.home, budget=None)
        for (a, _), (b, _) in zip(rows_a, rows_b):
            self.assertEqual(a.q.tobytes(), b.q.tobytes())
            self.assertEqual(a.objective_sha256, sha(EXAMPLE))
            self.assertIsNone(a.fallback)
            self.assertTrue(ok(a) and a.collision_free)
        # TCP first, then the terms: the TCP stays within tolerance and the objective value drops.
        self.assertLess(self.posture(first, rows_a[-1][0].q, 1.0), self.posture(plain, rows_plain[-1][0].q, 1.0) - 1e-3)
        self.assertTrue(any(e['event'] == 'ik_objective_loaded' and e['sha256'] == sha(EXAMPLE) for e in self.events))

    def test_numeric_jacobian_matches_analytic(self):
        numeric = write_objective(self.tmp, EXAMPLE.read_text(encoding='utf-8') + textwrap.dedent('''

            _analytic = residuals


            def residuals(ctx, q):
                return [{k: v for k, v in term.items() if k != 'jacobian'} for term in _analytic(ctx, q)]
        '''))
        params = {'posture_weight': 1.0, 'centre_blend': 1.0, 'elbow_min_z': 0.7}
        analytic_arm, numeric_arm = self.arm(path=EXAMPLE, params=params), self.arm(path=numeric, params=params)
        q = analytic_arm.home + 0.1
        for arm in (analytic_arm, numeric_arm): arm.kin.pose(q)
        a = analytic_arm.b.built['residuals'].linearise(q)
        n = numeric_arm.b.built['residuals'].linearise(q)
        np.testing.assert_allclose(a[0], n[0])
        np.testing.assert_allclose(a[1], n[1], atol=1e-5)
        ra = analytic_arm.solve(analytic_arm.home, self.goal(analytic_arm))
        rn = numeric_arm.solve(numeric_arm.home, self.goal(numeric_arm))
        self.assertLess(float(np.max(np.abs(ra.q - rn.q))), 1e-3)

    def test_params_and_context_reach_residuals(self):
        arm = self.arm('''
            import numpy as np
            API_VERSION = 1
            SEEN = []
            def residuals(ctx, q):
                SEEN.append((ctx.backend, ctx.params['marker'], ctx.goal_local is not None))
                assert len(q) == len(ctx.joints) == len(ctx.lower) and ctx.data.qpos[ctx.qpos_indices].tolist() == list(q)
                return {'r': q[:1] - ctx.centre[:1], 'name': 'first_joint_centre'}
        ''', params={'marker': 7})
        r = arm.solve(arm.home, self.goal(arm))
        self.assertIsNone(r.fallback)
        seen = arm.b.objective.module.SEEN
        self.assertEqual(seen[0], ('local_lm', 7, False))  # build-time validation at home
        self.assertIn(('local_lm', 7, True), seen)

    def test_failures_fall_back_to_the_default_objective(self):
        reference = self.arm()
        expected = reference.solve(reference.home, self.goal(reference))
        # ctx.goal_local is None only during the build-time validation, so these fail inside the solve.
        cases = {
            'build': 'API_VERSION = 1\ndef build(ctx):\n    return {}\n',
            'exception': 'API_VERSION = 1\ndef residuals(ctx, q):\n    if ctx.goal_local is not None: raise KeyError("missing")\n    return {"r": [0.0]}\n',
            'nonfinite': 'API_VERSION = 1\ndef residuals(ctx, q):\n    return {"r": [float("nan") if ctx.goal_local is not None else 0.0]}\n',
        }
        for reason, body in cases.items():
            with self.subTest(reason=reason):
                arm = self.arm(body)
                r = arm.solve(arm.home, self.goal(arm))
                self.assertEqual(r.fallback['reason'], reason)
                self.assertEqual(r.objective_sha256, arm.b.objective.sha256)
                self.assertEqual(r.q.tobytes(), expected.q.tobytes())
        self.assertIn('residuals(ctx, q)', self.arm(cases['build']).solve(reference.home, self.goal(reference)).fallback['detail'])
        sizes = self.arm('API_VERSION = 1\nimport numpy as np\ndef residuals(ctx, q):\n    return {"r": np.zeros(1 if ctx.goal_local is None else 2)}\n')
        self.assertEqual(sizes.solve(sizes.home, self.goal(sizes)).fallback['reason'], 'exception')
        self.assertTrue(any(e['event'] == 'ik_objective_fallback' for e in self.events))

    def test_budget_overruns_fall_back_and_disable(self):
        arm = self.arm('API_VERSION = 1\nimport time\ndef residuals(ctx, q):\n'
                       '    if ctx.goal_local is not None: time.sleep(0.02)\n    return {"r": q - ctx.centre}\n')
        reasons = [arm.solve(arm.home, self.goal(arm), budget=0.01).fallback for _ in range(6)]
        self.assertEqual([f['reason'] for f in reasons[:4]], ['budget'] * 4)
        self.assertTrue(reasons[4].get('disabled'))
        self.assertEqual(reasons[5]['reason'], 'disabled')

    def test_unbudgeted_objective_ignores_clock(self):
        body = 'API_VERSION = 1\ndef residuals(ctx, q):\n    return {"r": q - ctx.lower, "weight": 100.0}\n'
        plain = self.arm()
        goal = plain.targets(per=3)[2][2]
        results = []
        for tick in (0., 1.):
            arm = self.arm(body)
            clock = itertools.count(step=tick)
            with patch('ars.world.robots.ik.objective.time.perf_counter', side_effect=lambda: next(clock)):
                result = arm.solve(arm.home, goal)
            self.assertIsNone(result.fallback)
            self.assertTrue(ok(result) and result.collision_free)
            results.append(result)
        self.assertEqual(results[0].q.tobytes(), results[1].q.tobytes())
        self.assertEqual((results[0].iterations, results[0].restarts), (results[1].iterations, results[1].restarts))

    def test_terms_never_cost_tcp_accuracy(self):
        # A strong term pulling every joint to its lower limit: the TCP task and self-collision freedom still win.
        arm = self.arm('API_VERSION = 1\ndef residuals(ctx, q):\n    return {"r": q - ctx.lower, "weight": 100.0}\n')
        plain = self.arm()
        for goal in [g for _, _, g in plain.targets(per=3)][:12]:
            r, d = arm.solve(arm.home, goal), plain.solve(plain.home, goal)
            self.assertIsNone(r.fallback)
            if ok(d) and d.collision_free:
                self.assertTrue(ok(r) and r.collision_free, (r.position_error_m, r.orientation_error_rad, r.contacts))

    @unittest.skipUnless(mink_available(), 'mink optional dependencies missing')
    def test_one_file_serves_both_backends(self):
        params = {'posture_weight': 1.0, 'centre_blend': 1.0}
        results = {}
        for name in ('local_lm', 'mink'):
            arm, plain = self.arm(path=EXAMPLE, params=params, name=name), self.arm(name=name)
            r, d = arm.solve(arm.home, self.goal(arm)), plain.solve(plain.home, self.goal(plain))
            self.assertIsNone(r.fallback, name)
            self.assertTrue(ok(r), name)
            self.assertLess(self.posture(arm, r.q, 1.0), self.posture(plain, d.q, 1.0), name)
            results[name] = r.q
        # Same least-squares problem: both backends land on the same null-space optimum.
        self.assertLess(float(np.max(np.abs(results['local_lm'] - results['mink']))), 0.05)


if __name__ == '__main__':
    unittest.main()
