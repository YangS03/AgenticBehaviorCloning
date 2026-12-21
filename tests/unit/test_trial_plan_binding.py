"""Immutable trial records can justify a content-addressed final plan."""
import copy
import json
from pathlib import Path
import unittest
import uuid

import test_r2s_video_task_checks as fixtures
from ars.agent_workflows_verified.checks import task
from ars.agent_workflows_verified.checks.common import guarded
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.base.project.bundle import evidence_identity
from ars.base.project.scene_repo import SceneRepo
from ars.base.records.samples import write_samples
from ars.world.robots.manager import RobotManager
from ars.base.project.store import ProjectStore
from ars.base.project.plan import canonical_plan, read_plan, validate_plan, validate_trial_plan


class TrialPlanBinding(unittest.TestCase):
    fixture = fixtures.Categories.fixture
    save_trial = fixtures.Categories.save_trial
    verdict = fixtures.Categories.verdict
    key_poses = fixtures.Categories.key_poses

    def setUp(self):
        self.fixture()
        self.store = ProjectStore(self.data['plan']['store'])
        self.draft = copy.deepcopy(self.raw_plan)
        self.draft['steps'][0]['key_poses'] = []
        self.initial = self.store.put_bytes(canonical_plan(self.draft))
        self.run_id = uuid.uuid4().hex
        outcome = json.loads(Path(self.trial['outcome']['path']).read_text())
        outcome['episode_id'] = self.run_id
        self.outcome = outcome
        self.trial['outcome'] = self.ref('successful-outcome.json', outcome)
        self.episode_task = dict(schema='ars.task.v2', plan_id=self.initial,
            scene_sha256=sha256_file(self.ctx.ws.scene_json), budgets=self.trial['budgets'],
            goal=self.draft['steps'][0]['done_when'])
        self.trial['task'] = self.ref('immutable-task.json', self.episode_task)
        self.historical = Path(self.trial['task']['path']).read_bytes()
        for pose in self.raw_plan['steps'][0]['key_poses']:
            pose['from_trial'] = self.run_id
        self.identity = evidence_identity(SceneRepo.open(self.ctx.ws.scene_json), self.ctx.commit, self.folder/'identity',
                                          live_sources=True, robot_manager=RobotManager)
        self.raw_plan['trial_binding'] = dict(plan_id=self.initial,
            task_sha256=self.trial['task']['sha256'], outcome_sha256=self.trial['outcome']['sha256'])
        self.save_final()

    def save_final(self):
        self.data['plan']['plan_id'] = self.store.put_bytes(canonical_plan(self.raw_plan))
        # What seal.publish_trial writes: the driver's binding of the trial and its immutable records.
        write_samples(self.folder/'episode-trial-samples.npz', self.trial['samples'])
        self.data['driver_trial'] = dict(plan_id=self.initial, task_sha256=self.trial['task']['sha256'],
            outcome_sha256=self.trial['outcome']['sha256'], scene_sha256=self.episode_task['scene_sha256'],
            commit=self.ctx.commit, tree=self.ctx.tree, physical_identity=self.identity, task=self.trial['task'],
            outcome=self.trial['outcome'], samples=self.ref('episode-trial-samples.npz'))

    def check(self):
        return guarded('TSK-01', 'scene', 'ars', lambda: task.task_check(self.ctx, self.data, 'TSK-01'))

    def test_final_version_accepts_original_trial_without_rewriting_task(self):
        self.assertNotEqual(self.initial, self.data['plan']['plan_id'])
        for item in ('TSK-01', 'TSK-02', 'TSK-03'):
            self.verdict(item, lambda: self.key_poses(lambda: task.task_check(self.ctx, self.data, item)), 'pass')
        self.verdict('TRC-01', lambda: task.trace_check(self.ctx, self.data, 'TRC-01'), 'pass')
        self.assertEqual(Path(self.trial['task']['path']).read_bytes(), self.historical)
        self.assertEqual(read_plan(self.store, self.initial), self.draft)

    def test_wrong_source_scene_goal_run_and_hash_are_rejected(self):
        original = copy.deepcopy(self.raw_plan)
        for change in ('unrelated_plan', 'step_goal', 'task', 'video', 'run', 'missing', 'task_hash', 'outcome_hash'):
            with self.subTest(change=change):
                self.raw_plan = copy.deepcopy(original)
                if change == 'unrelated_plan':
                    other = copy.deepcopy(self.draft)
                    other['task'] = 'unrelated task'
                    self.raw_plan['trial_binding']['plan_id'] = self.store.put_bytes(canonical_plan(other))
                elif change == 'step_goal':
                    self.raw_plan['steps'][0]['done_when']['lower'] = 0
                elif change == 'task': self.raw_plan['task'] = 'other task'
                elif change == 'video': self.raw_plan['video']['fps'] = 2
                elif change == 'run': self.raw_plan['steps'][0]['key_poses'][0]['from_trial'] = 'other-run'
                elif change == 'missing': del self.raw_plan['trial_binding']
                else: self.raw_plan['trial_binding'][change.replace('_hash', '_sha256')] = '0' * 64
                self.save_final()
                self.assertNotEqual(self.check()[0]['verdict'], 'pass')
        self.raw_plan = original
        self.save_final()
        original_task = copy.deepcopy(self.episode_task)
        for change in ('scene', 'goal'):
            with self.subTest(change=change):
                modified = copy.deepcopy(original_task)
                if change == 'scene': modified['scene_sha256'] = '0' * 64
                else: modified['goal']['lower'] = 0
                self.trial['task'] = self.ref('other-task.json', modified)
                # Scene rejection is independent of the record hash check.
                if change == 'scene': self.raw_plan['trial_binding']['task_sha256'] = self.trial['task']['sha256']
                self.save_final()
                self.assertNotEqual(self.check()[0]['verdict'], 'pass')
        self.assertEqual(Path(self.ref('immutable-task.json')['path']).read_bytes(), self.historical)

    def test_tampered_f1_file_is_rejected(self):
        Path(self.trial['task']['path']).write_text('{}')
        self.assertNotEqual(self.check()[0]['verdict'], 'pass')

    def test_tampered_plan_content_hashes_are_rejected(self):
        for identity in (self.initial, self.data['plan']['plan_id']):
            with self.subTest(identity=identity):
                path = self.store.path/'objects'/identity
                original = path.read_bytes()
                raw = json.loads(original)
                raw['task'] = 'tampered'
                path.write_bytes(canonical_plan(raw))
                self.assertNotEqual(self.check()[0]['verdict'], 'pass')
                path.write_bytes(original)

    def test_other_trial_and_unsuccessful_outcome_are_rejected(self):
        for changed in (dict(self.outcome, episode_id='unrelated'), dict(self.outcome, state='failed')):
            self.trial['outcome'] = self.ref('other-outcome.json', changed)
            self.raw_plan['trial_binding']['outcome_sha256'] = self.trial['outcome']['sha256']
            self.save_final()
            self.assertNotEqual(self.check()[0]['verdict'], 'pass')

    def test_key_poses_cover_every_robot(self):
        tsk03 = lambda: self.key_poses(lambda: task.task_check(self.ctx, self.data, 'TSK-03'))
        for count in (3, 2):
            with self.subTest(robots=count):
                self.ctx.scene['robots'] = self.ctx.scene['robots'][:count]
                self.raw_plan['steps'][0]['key_poses'] = self.raw_plan['steps'][0]['key_poses'][:count]
                self.key_rows = self.key_rows[:count]
                self.save_final()
                self.verdict('TSK-03', tsk03, 'pass')
                poses = self.raw_plan['steps'][0]['key_poses']
                owner = poses[1]['robot']
                poses[1]['robot'] = poses[0]['robot']
                self.save_final()
                self.verdict('TSK-03', tsk03, 'unknown')
                poses[1]['robot'] = owner

    def test_binding_is_optional_and_strict_sha256_fields(self):
        self.assertEqual(read_plan(self.store, self.initial), self.draft)
        self.assertEqual(validate_trial_plan(self.store, self.initial, self.episode_task, self.outcome,
            task_sha256=self.trial['task']['sha256'], outcome_sha256=self.trial['outcome']['sha256'],
            scene_sha256=self.episode_task['scene_sha256']), self.draft)
        for value in ({}, dict(plan_id='bad', task_sha256='0'*64, outcome_sha256='0'*64)):
            raw = dict(self.raw_plan, trial_binding=value)
            with self.assertRaises(ValueError): validate_plan(raw)


if __name__ == '__main__': unittest.main()
