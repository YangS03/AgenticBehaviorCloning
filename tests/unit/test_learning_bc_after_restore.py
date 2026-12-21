"""BC warm start and resume (rl-unify S3, S2 remainder; audit #7 of the cable-tie copy, which loaded the checkpoint and
then ran bc.install, so BC pretraining overwrote the restored actor): ppo.runner.train attaches the BC term without
pretraining when it restores (pretrain_actor = no checkpoint) and restores after attaching, so the actor, the
normaliser and the BC schedule are the checkpoint's. The real rsl_rl runner on CPU (test_learning_resume_digest's toy)."""
import importlib.util
import inspect
from pathlib import Path
import tempfile
import unittest

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from .test_learning_resume_digest import bc_dataset, close, make_runner, parts
else:
    from test_learning_resume_digest import bc_dataset, close, make_runner, parts


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class BcAfterRestore(unittest.TestCase):
    def test_restore_keeps_the_checkpoint_actor_and_schedule(self):
        from ars.app.learning.ppo import bc
        from ars.app.learning.ppo.runner import restore
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = bc_dataset(root / 'bc.npz')
            first = make_runner(root, 'first', dataset=dataset, pretrain_actor=True, seed=0)
            first.learn(num_learning_iterations=2)
            path = root / 'model.pt'
            first.save(str(path))
            saved = parts(first)

            # train()'s order: attach without pretraining, then restore
            second = make_runner(root, 'second', dataset=dataset, pretrain_actor=False, seed=1)
            untouched = parts(second)
            restore(second, path)
            got = parts(second)
            for key in ('policy', 'obs_normalizer', 'bc'):
                self.assertEqual(got[key], saved[key], key)
            self.assertEqual(second.ars_bc.iteration, 2)
            self.assertEqual(second.ars_bc.weight(), first.ars_bc.weight())

            # attaching without pretraining leaves a fresh runner's actor and normaliser as they were
            third = make_runner(root, 'third', dataset=dataset, pretrain_actor=False, seed=1)
            self.assertEqual(parts(third)['policy'], untouched['policy'])
            self.assertEqual(parts(third)['obs_normalizer'], untouched['obs_normalizer'])

            # the cable-tie order (restore, then install with pretraining) loses the checkpoint actor
            fourth = make_runner(root, 'fourth', dataset=dataset, pretrain_actor=False, seed=1)
            restore(fourth, path)
            bc.install(fourth, dataset, dict(epochs=3, batch=16), pretrain_actor=True)
            self.assertNotEqual(parts(fourth)['policy'], saved['policy'])
            close(first, second, third, fourth)

    def test_train_attaches_bc_before_restoring_and_pretrains_only_fresh_runs(self):
        from ars.app.learning.ppo import runner
        source = inspect.getsource(runner.train)
        install = source.index('bc_term.install(')
        self.assertIn('pretrain_actor=checkpoint is None', source[install:install + 200])
        self.assertLess(install, source.index('restored = restore(runner, checkpoint)'))


if __name__ == '__main__':
    unittest.main()
