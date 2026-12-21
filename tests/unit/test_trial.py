"""The worker's episode trial (app.evaluation.trial) judges and records as the editor's loop did."""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ars.base.records.samples import read_samples, write_samples
from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.trial import Trial
from ars.base.tasks.definition import Budgets, Goal

ARTICULATIONS = {'schema': 'ars.articulation.v1', 'entities': [{'entity_id': 'assembly', 'joints': [
    {'label': 'assembly/assembly/worldbody/base/lid/twist', 'type': 'REVOLUTE', 'q_start': 0},
    {'label': 'assembly/assembly/worldbody/base/drawer/slide', 'type': 'PRISMATIC', 'q_start': 1}]}]}
TWIST = dict(kind='object_joint', subject='assembly/twist', lower=.7, upper=.9)
SLIDE = dict(kind='object_joint', subject='assembly/slide', lower=.2, upper=.3)
# once with a 2-step transient, always, hold_for: the forms whose latches depend on every judged sample.
GOAL = dict(kind='all', of=[dict(kind='once', of=[TWIST]),
                            dict(kind='always', of=[dict(kind='object_joint', subject='assembly/slide', lower=0, upper=1)]),
                            dict(kind='hold_for', seconds=.05, of=[SLIDE])])
CLOCK = SimpleNamespace(monotonic=lambda: 0.)  # fixed usage: wall_s 0


def sample(step, twist=0., slide=.1, valid=True):
    return dict(worker_session_id='worker', generation=0, step=step, time_s=step/60, joint_q=[twist, slide],
                articulations=ARTICULATIONS, playback=dict(running=False), health=dict(valid=valid))


def make_trial(samples=None, *, goal=GOAL, budgets=Budgets(), max_steps=1000, agents=False, usage=None, **options):
    task = SimpleNamespace(goal=Goal.parse(goal), budgets=budgets, max_steps=max_steps)
    payload = dict(task='task.json', period_s=1/60, agents=agents, usage=usage or {},
                   samples=None if samples is None else str(samples), plan_goals={}, rollout=False, goal_evaluation=False)
    with patch('ars.app.evaluation.trial.load_task', return_value=task):
        return Trial(dict(payload, **options), 120)


class TrialEnd:
    """The worker's trial end for an Episode finished without a worker: a real Trial records `samples`."""

    def __init__(self, episode, samples, **options):
        self.trial = make_trial(episode.directory/f'episode-{episode.id}-samples.npz', **options)
        self.trial.start(samples[0])
        for value in samples[1:]:self.trial.observe(value)

    def exchange(self, kind, command=None, payload=None, timeout=None):
        return dict(status='READY', data=self.trial.end())

    def close(self):
        pass


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_verdict_samples_and_stop_step_match_the_editor_loop(self):
        states = [sample(i, twist=.8 if i in (4, 5) else 0., slide=.25 if i >= 6 else .1) for i in range(0, 40, 2)]
        trial = make_trial(self.root/'trial.npz', usage={'turns': {'1': 2}})
        self.assertEqual(trial.slice_steps, math.ceil(120/60))
        trial.start(states[0])
        for state in states[1:]:trial.observe(state)
        ended = trial.end()
        # The editor's loop: record each new step with the usage, then judge it, until done.
        evaluator, recorded = OnlineEvaluator(Goal.parse(GOAL)), []
        for state in states:
            usage = dict(turns={'1': 2}, wall_s=0., sim_steps=state['step'])
            recorded.append(dict(deepcopy(state), usage=usage))
            verdict = evaluator(state, usage=usage)
            if verdict['done']:break
        self.assertTrue(verdict['success'])
        self.assertGreater(verdict['coord']['step'], 6)
        self.assertEqual(ended['verdict'], dict(state='succeeded', reason='success', coord=verdict['coord'], usage=usage))
        self.assertEqual(ended['goal_results'], evaluator.goal_results)
        self.assertEqual(ended['sample']['step'], verdict['coord']['step'])
        write_samples(self.root/'editor.npz', recorded)
        self.assertEqual((self.root/'trial.npz').read_bytes(), (self.root/'editor.npz').read_bytes())

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_budget_fault_step_limit_and_revision(self):
        trial = make_trial(budgets=Budgets(tokens=5), usage={'tokens': {'1': 4}})
        trial.start(sample(0))
        trial.observe(sample(2))
        self.assertIsNone(trial.verdict)
        trial.pushed = {'tokens': {'1': 6}}  # the editor's usage push between publishes
        trial.check()
        self.assertEqual((trial.verdict['state'], trial.verdict['reason']), ('budget', 'budget:tokens'))
        trial = make_trial(self.root/'fault.npz')
        trial.start(sample(0))
        trial.observe(sample(2, valid=False))
        trial.observe(sample(4))
        self.assertEqual((trial.verdict['state'], trial.verdict['reason'], trial.verdict['coord']['step']),
                         ('failed', 'physics fault', 2))
        trial.end()
        self.assertEqual([s['step'] for s in read_samples(self.root/'fault.npz')], [0, 2])
        trial = make_trial(max_steps=4)
        trial.start(sample(10))
        trial.observe(sample(12))
        trial.observe(sample(14))
        self.assertEqual((trial.verdict['state'], trial.verdict['reason']), ('budget', 'budget:sim_steps'))
        trial = make_trial()
        trial.start(sample(0))
        trial.revision = 'revise'
        trial.check()
        self.assertEqual((trial.verdict['state'], trial.verdict['reason']), ('failed', 'recon revision requested: revise'))

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_a_verdict_put_off_is_the_live_one_and_leaves_the_particles_alone(self):
        def states(bad=None):
            for i in range(0, 200, 2):
                yield dict(sample(i, twist=.8 if i in (100, 102) else 0., slide=.25 if i >= 150 else .1),
                           particle_q=[[0., float(i), math.nan if i == bad else 1.]], particle_qd=[[0., 0., float(i)]])
        for bad in (None, 0, 60):
            with self.subTest(bad=bad):
                live, late = make_trial(self.root/'live.npz'), make_trial(self.root/'late.npz')
                for trial in (live, late):
                    rows = states(bad)
                    trial.start(next(rows))
                    if trial is late:
                        trial.defer()
                    for state in rows:trial.observe(state)
                self.assertIsNone(late.verdict)
                with patch('ars.base.records.samples.partial', return_value=Mock(side_effect=AssertionError('particles were read'))):
                    late.judge_recording()
                self.assertEqual({k: v for k, v in late.verdict.items() if k != 'usage'}, {k: v for k, v in live.verdict.items() if k != 'usage'})
                self.assertEqual(late.verdict['state'], 'succeeded' if bad is None else 'failed')
                self.assertEqual(late.evaluator.goal_results, live.evaluator.goal_results)

    def test_wall_time_is_a_budget_only_without_agents(self):
        for agents, verdict in ((False, ('budget', 'budget:wall_s')), (True, None)):
            clock = iter((0., 0., 0., 10., 10., 10.))
            with patch('ars.app.evaluation.trial.time', SimpleNamespace(monotonic=lambda: next(clock))):
                trial = make_trial(budgets=Budgets(wall_s=1.), agents=agents)
                trial.start(sample(0))
                trial.poll()
            self.assertEqual(verdict, trial.verdict and (trial.verdict['state'], trial.verdict['reason']))


if __name__ == '__main__':
    unittest.main()
