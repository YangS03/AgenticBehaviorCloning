"""A scene without a `rules` key has no rules: SceneConfig.to_dict drops an empty list, so every reader of scene
rules (RUL-01 and the TSK-01 driver trial that runs it) takes a missing key as []."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.agent_workflows_verified.checks import task as checks
from ars.agent_workflows_verified.checks.common import Missing, guarded
from ars.base.contracts.scene.config import SceneConfig

GOAL = dict(kind='surface_clean', surface='wood_top', threshold=.12)
SCENE = {'constraints': [{'id': 'lid', 'joint': 'jar/lid', 'parent': 'jar', 'anchor': [0, 0, 0], 'axis': [0, 0, 1]}]}
RULE = {'id': 'open', 'when': {'joint': 'jar/lid', 'gte': .5}, 'then': {'release': 'lid'}}


class SceneRulesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def ctx(self, scene):
        return SimpleNamespace(scene=scene, commit='c0ffee', run_dir=self.root / 'run', th=lambda item, key: 1,
                               ws=SimpleNamespace(root=self.root, scene_json=self.root / 'scene.json', profile='video-human'))

    def test_serializer_drops_empty_rules(self):
        # The form the readers must accept: the scene writer never emits `rules: []`.
        data = json.loads((Path(__file__).resolve().parents[2] / 'examples/soft-goods/deformables/cantilever/scene.json').read_text())
        self.assertNotIn('rules', SceneConfig.from_dict(dict(data, rules=[])).to_dict())

    def test_rul01_reads_a_scene_without_rules(self):
        verdict = checks.rules_check(self.ctx({}), {})[0]
        self.assertEqual((verdict['id'], verdict['verdict']), ('RUL-01', 'pass'))
        self.assertEqual(verdict['measure'], {'rules': []})

    def test_rul01_still_judges_declared_rules(self):
        ctx = self.ctx({**SCENE, 'rules': [RULE]})
        with self.assertRaises(Missing):
            checks.rules_check(ctx, {})  # a declared rule still needs its reason
        self.assertEqual(checks.rules_check(ctx, {'rule_reasons': {'open': 'lid comes off'}})[0]['verdict'], 'pass')
        bad = dict(RULE, then={'release': 'other'})
        self.assertEqual(checks.rules_check(self.ctx({**SCENE, 'rules': [bad]}), {'rule_reasons': {'open': 'x'}})[0]
                         ['verdict'], 'fail')

    def test_tsk01_driver_trial_on_a_scene_without_rules(self):
        refs = {}
        for name, body in (('task', dict(scene_sha256='s', plan_id='p', goal=GOAL, budgets={})),
                           ('outcome', dict(schema=checks.OUTCOME_SCHEMA, episode_id='e', state='succeeded',
                                            reason='success', usage={}, coord=dict(worker_session_id='w', generation=0,
                                                                                    step=9))),
                           ('samples', None)):
            path = self.root / f'{name}.json'
            path.write_text(json.dumps(body))
            refs[name] = dict(path=path.name, sha256=name)
        binding = dict(refs, commit='c0ffee', scene_sha256='s', plan_id='p', task_sha256='task', outcome_sha256='outcome',
                       physical_identity='i')
        data = dict(driver_trial=binding, plan=dict(store='store', plan_id='p'))
        sample = dict(step=9, worker_session_id='w', generation=0, body_q=[[0.]], joint_q=[0.], body_qd=[[0.]],
                      joint_qd=[0.])
        goals = dict(steps=[dict(step_id='wipe', first_met=0, coord={}, holds_at_end=True)], within_budget=True)
        probes = {'trial_identity_matches': True, 'trial_plan': None, 'goals': goals}
        with mock.patch.object(checks, 'probe', lambda ctx, operation, **kw: probes[operation]), \
                mock.patch.object(checks, 'file_ref', lambda ctx, ref: self.root / ref['path']), \
                mock.patch.object(checks, 'read_samples', lambda path: [sample]):
            verdict = guarded('TSK-01', 'scene', 'ars', lambda: checks.driver_trial_check(
                self.ctx({}), data, dict(steps=[dict(id='wipe', done_when=GOAL)])))[0]
        self.assertEqual(verdict['verdict'], 'pass', verdict['reason'])
        self.assertEqual(verdict['measure']['completed'][0]['step_id'], 'wipe')


if __name__ == '__main__':
    unittest.main()
