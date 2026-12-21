"""Periodic checkpoint evaluation into the run's TensorBoard tree (ars.app.learning.eval_watch)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec('tensorboard') and importlib.util.find_spec('torch'), 'tensorboard/torch missing')
class EvalWatchTests(unittest.TestCase):
    def test_watch_after_trainer_exit(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from ars.app.learning import eval_watch
        dead = subprocess.Popen([sys.executable, '-c', 'pass'])
        dead.wait()
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'rsl_rl').mkdir()
            for it in (0, 50, 100, 120):
                (run / 'rsl_rl' / f'model_{it}.pt').write_bytes(b'x')
            calls, broken = [], {50}

            def evaluate(model, out):
                it = int(model.stem.split('_')[1])
                calls.append(it)
                if it in broken:                     # this evaluation leaves no result
                    return
                out.write_text(json.dumps({'success_overall': 0.5 if it == 100 else 0.75,
                                           'by_bin': {'bin0': {'success': 0.0}, 'bin1': {'success': it / 100}}}))

            eval_watch.watch(run, 50, evaluate, dead.pid, poll_s=0.01)
            self.assertEqual(calls, [0, 50, 100, 120])   # every periodic checkpoint in ascending order, then the final one
            ea = EventAccumulator(str(run / 'eval'))
            ea.Reload()
            self.assertEqual([(e.step, e.value) for e in ea.Scalars('eval/sr_overall')], [(0, .75), (100, 0.5), (120, 0.75)])
            self.assertIn('eval_sr_bin/00', ea.Tags()['scalars'])
            broken.clear()
            eval_watch.watch(run, 50, evaluate, dead.pid, poll_s=0.01)
            self.assertEqual(calls, [0, 50, 100, 120, 50])   # only the one without a result is evaluated again
            eval_watch.watch(run, 50, evaluate, dead.pid, poll_s=0.01)
            self.assertEqual(calls, [0, 50, 100, 120, 50])   # results on disk are not evaluated again

    def test_overtaken_checkpoints_are_not_skipped(self):
        import os
        from ars.app.learning import eval_watch
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'rsl_rl').mkdir()
            (run / 'rsl_rl' / 'model_0.pt').write_bytes(b'x')
            calls = []

            def evaluate(model, out):            # training saves two more checkpoints while the first evaluation runs
                calls.append(int(model.stem.split('_')[1]))
                if calls == [0]:
                    for it in (50, 100):
                        (run / 'rsl_rl' / f'model_{it}.pt').write_bytes(b'x')
                    eval_watch.mark_done(run)
                out.write_text(json.dumps({'success_overall': .5, 'by_bin': {}}))

            eval_watch.watch(run, 50, evaluate, os.getpid(), poll_s=0.01, settle_s=0.)
            self.assertEqual(calls, [0, 50, 100])

    def test_once_writes_the_watch_scalars(self):
        """evaluate --once (inputs from <run>/inputs.json) writes the same TensorBoard scalars as the watcher."""
        import os
        from unittest.mock import patch
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from ars.app.learning import eval_watch
        from ars.app.learning.ppo import evaluate

        def result(model, out):
            it = int(model.stem.split('_')[1])
            out.write_text(json.dumps({'success_overall': it / 200, 'by_bin': {'bin0': {'success': .25}, 'bin3': {'success': it / 100}}}))

        class Fake:
            stages, suffix = None, ''

            def __init__(self, run, task, reset_set, cache, **options):
                seen.append((task, reset_set, cache))
            write = staticmethod(result)

            def close(self):
                pass

        def tags(path):
            ea = EventAccumulator(str(path))
            ea.Reload()
            return {tag: [(e.step, e.value) for e in ea.Scalars(tag)] for tag in ea.Tags()['scalars']}

        with tempfile.TemporaryDirectory() as tmp:
            watched, once = Path(tmp) / 'watched', Path(tmp) / 'once'
            for run in (watched, once):
                (run / 'rsl_rl').mkdir(parents=True)
                for it in (0, 50):
                    (run / 'rsl_rl' / f'model_{it}.pt').write_bytes(b'x')
            eval_watch.mark_done(watched)
            eval_watch.watch(watched, 50, result, os.getpid(), poll_s=0.01)
            (once / 'inputs.json').write_text(json.dumps(dict(task='t.json', reset_set='r.json', cache='c')))
            seen = []
            with patch.object(evaluate, 'Evaluator', Fake):
                for it in (0, 50):
                    evaluate.main([str(once), '--once', str(once / 'rsl_rl' / f'model_{it}.pt')])
            self.assertEqual(seen, [('t.json', 'r.json', 'c')] * 2)
            self.assertEqual(tags(once / 'eval'), tags(watched / 'eval'))
            self.assertIn('eval/sr_overall', tags(once / 'eval'))

    def test_watch_done_marker(self):
        import os
        from ars.app.learning import eval_watch
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'rsl_rl').mkdir()
            (run / 'rsl_rl' / 'model_7.pt').write_bytes(b'x')
            eval_watch.mark_done(run)                # trainer alive (this process) but finished
            calls = []
            eval_watch.watch(run, 50, lambda m, o: calls.append(m.name), os.getpid(), poll_s=0.01)
            self.assertEqual(calls, ['model_7.pt'])


if __name__ == '__main__':
    unittest.main()
