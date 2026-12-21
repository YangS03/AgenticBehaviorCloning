import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.agent_workflows_verified.driver import plateau
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import write
from ars.base.records.samples import write_samples
from ars.app.evaluation.online import OnlineEvaluator
from ars.base.tasks.definition import Goal
from ars.agent_workflows_verified.driver import trial as driver_trial


class PlateauTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='plateau-', dir=os.environ.get('ARS_TEST_TMP')))
        fake = SimpleNamespace(ports=SimpleNamespace(OnlineEvaluator=OnlineEvaluator, Goal=Goal))
        self.score = lambda trial: driver_trial.trial_score(fake, trial)

    def trial(self, goal, xs, name='trial'):
        """An agent trial record whose item moves through `xs` (0.1 s apart); the Goal is read from its task.json."""
        write(self.root/f'{name}-task.json', dict(goal=goal))
        write_samples(self.root/f'{name}.npz', [dict(time_s=.1*k, body_names=['item'], body_q=[[x, 0., .1, 0., 0., 0., 1.]])
                                               for k, x in enumerate(xs)])
        return dict(outcome=dict(state='failed'), task_path=str(self.root/f'{name}-task.json'),
                    samples_path=str(self.root/f'{name}.npz'))

    def test_a_single_predicate_goal_plateaus_only_when_its_gap_stops_closing(self):
        # One predicate: the reward is 0 until success, so only the gap (closest excess over the band width) shows
        # that a trial came closer. A gap closing by 30% per trial keeps progressing; a flat one counts every trial.
        goal = dict(kind='body_axis', subject='item', index=0, lower=.49, upper=.51)
        for name, excess, since in (('closing', lambda n: .19*.7**n, 0), ('flat', lambda n: .19, 11)):
            counter = plateau.Plateau()
            for n in range(12):
                score = self.score(self.trial(goal, [0., .49-excess(n), .2], f'{name}-{n}'))
                self.assertEqual(score[0], 0.)
                self.assertAlmostEqual(score[1], excess(n)/.02, places=3)
                status = counter.add(*score)
            self.assertEqual(status['trials_since_best'], since, name)
            self.assertNotIn('limit', status)
        # A higher reward restarts the count; at the best reward only a gap closed by a fifth does; bare scores
        # (records from before the gap) seed the counter.
        counter = plateau.Plateau([.4, (.5, 1.), (.5, .9)])
        self.assertEqual((counter.best_trial, counter.since, counter.best_gap), (2, 1, .9))
        self.assertEqual(counter.add(.4, .1)['trials_since_best'], 2)  # a lower reward: no progress, whatever the gap
        self.assertEqual(counter.add(.5, .72)['trials_since_best'], 0)
        self.assertTrue(plateau.Plateau([(0., 0.)]).add(0., 0.)['trials_since_best'])  # a zero gap cannot close
        self.assertFalse(hasattr(plateau, 'limit'))

    def test_rejects_bad_scores_and_gaps(self):
        with self.assertRaises(ValueError):plateau.Plateau().add(1.5)
        with self.assertRaises(ValueError):plateau.Plateau().add(.5, -1.)

    def test_trial_scores(self):
        score = self.score
        self.assertEqual(score(dict(outcome=dict(state='failed'), goal_results=dict(success=False, reward=.6))), (.6, None))
        self.assertEqual(score(dict(outcome=dict(state='succeeded'), goal_results=dict(success=True, reward=1.))), (1., None))
        self.assertEqual(score(dict(outcome=dict(state='failed'), score=.25)), (.25, None))
        # The best reward over the samples, not the final one: x is in its band at 0.1 s only; z never is (gap 8 bands).
        goal = dict(kind='all', of=[dict(kind='body_axis', subject='item', index=0, lower=.4, upper=.6),
                                    dict(kind='body_axis', subject='item', index=2, lower=.9, upper=1.)])
        self.assertEqual(score(self.trial(goal, [0., .5, .3])), (.5, 8.))
        # Diagnostics are evidence: samples the Goal cannot be read from (no surface_state) fall back to the final
        # Goal results and record why, instead of ending the stage.
        broken = dict(self.trial(dict(kind='surface_clean', surface='panel', threshold=.1), [0., .5], 'stain'),
                      goal_results=dict(success=False, reward=.4))
        self.assertEqual(score(broken), (.4, None))
        self.assertIn('KeyError', broken['diagnostics_error'])


if __name__ == '__main__':
    unittest.main()
