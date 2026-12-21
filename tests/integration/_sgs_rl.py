"""Shared body of the SGS RL smoke tests (test_playground_sgs_rl: gear; test_playground_sgs_rl_more: rod, nut)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PLAYGROUND = ROOT / 'examples' / 'playground'
LEGACY = PLAYGROUND / 'legacy' / '-'.join(('sgs', 'rl'))
CANDIDATE = '0' * 40  # any full SHA; the run records it
GUARD_TEST = 'nanpre@3:1,speed@4:2,drop@5:3,grad@2'


def script(stem, directory=None):
    """A script of the shared SGS RL directory (or of the given directory)."""
    return (directory or PLAYGROUND / '-'.join(('sgs', 'rl'))) / f'{stem}.py'


def last_json(out):
    """The JSON document a command printed last (the ars CLI prints its result indented, the scripts on one line)."""
    lines = out.rstrip().splitlines()
    start = max(i for i, line in enumerate(lines) if line.startswith('{'))
    return json.loads('\n'.join(lines[start:]))


def cuda():
    try:
        import warp as wp
        wp.init()
        return wp.get_cuda_device_count() > 0
    except Exception:
        return False




class SgsRlExample:
    """Mixin of a TestCase: self.example(name) runs the whole smoke pipeline of playground/sgs-<name>."""
    def run_py(self, *args, env=None, log=None):
        environ = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / 'src'), os.environ.get('PYTHONPATH')])),
                       PYTHONUNBUFFERED='1', **(env or {}))
        result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=environ, capture_output=True, text=True)
        if log is not None:
            log.write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, f'{args[:3]}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}')
        return result.stdout

    def example(self, name):
        here = PLAYGROUND / f'sgs-{name}'
        profile = here / 'rl' / 'profile.json'
        p = json.loads(profile.read_text())
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            tmp = Path(tmp)
            scene, runs, cache = tmp / 'scene', tmp / 'runs', tmp / 'cache'
            cpu = dict(CUDA_VISIBLE_DEVICES='')
            self.run_py(script('build', here), '--out', scene, env=cpu)
            self.run_py(script('run', here), '--out', scene, '--first', 0, '--trials', 1, env=cpu)

            # trajectory reset set: one row every 0.3 s of the expert (20-50 rows)
            spec = json.loads((here / 'rl' / 'resets-spec.json').read_text())
            spec['families']['trajectory']['stride_s'] = .3
            (scene / 'resets-spec.json').write_text(json.dumps(spec))
            builder = self.BUILDER
            # 2 workers keep the worker pool (and the reset builder's patches in spawned workers) under test; the set is
            # byte-identical for any worker count, and each extra worker only adds its own scene compile.
            out = self.run_py(*builder, 'resets', 'build', scene / 'task.json', '--spec', scene / 'resets-spec.json',
                              '--device', 'cpu', '--candidate', CANDIDATE, '--output-root', runs, '--cache-root', cache,
                              '--workers', 2, '--progress', 0, env=cpu)
            trajectory_set = Path(last_json(out)['artifact_path']) / 'reset_set.json'

            # expert-state rows: one per window
            rows = []
            for window in p['expert_rows']['windows']:
                rows.append(tmp / f'rows-{window}.npz')
                self.run_py(script('expert_rows', LEGACY), '--profile', profile, scene / 'task.json', scene / 'resets-spec.json',
                            scene / 'trajectories/trial-0/trajectory.json', cache, rows[-1], '--window', window, '--per', 1,
                            env=cpu)
            merged = tmp / 'merged'
            out = last_json(self.run_py(script('merge_rows', LEGACY), '--profile', profile, trajectory_set, merged, *rows,
                                        env=cpu))
            windows = len(p['expert_rows']['windows'])
            self.assertEqual(sum(out['added'].values()), windows)
            self.assertEqual(sum(out['per_group'].values()), out['rows'])

            # 2 iterations with injected guard faults (the spec's task.statistics: guard.jsonl)
            spec_path = here / 'rl' / 'rl-spec.json'
            common = ['train', scene / 'task.json', '--spec', spec_path, '--reset-set', merged / 'reset_set.json',
                      '--device', 'cuda:0', '--candidate', CANDIDATE, '--worlds', 16, '--output-root', runs, '--cache-root', cache]
            out = self.run_py(Path(__file__).with_name('_sgs_faults.py'), GUARD_TEST, *common, '--iterations', 2,
                              '--seed', 0, log=tmp / 'train.log')
            run = Path(last_json(out)['artifact_path'])
            guard = [json.loads(line) for line in (run / 'rsl_rl/guard.jsonl').read_text().splitlines()]
            self.assertGreaterEqual(guard[0]['diverged_worlds'], 2)   # nanpre + speed
            self.assertGreaterEqual(guard[0]['drop_events'], 1)   # a statistic: no end, no mask
            self.assertGreaterEqual(sum(g['skipped_update'] for g in guard), 1)
            self.assertGreaterEqual(guard[0]['masked_transitions'], 2)
            models = sorted((run / 'rsl_rl').glob('model_*.pt'), key=lambda m: int(m.stem.split('_')[1]))
            self.assertTrue(models)

            # deterministic evaluation at the 20 display-group centres of tau, one row each (inputs from inputs.json)
            self.run_py('-m', 'ars.app.learning.ppo.evaluate', run, '--rows', 'nearest', '--per', 1, '--once', models[-1])
            doc = json.loads((run / 'eval' / f'{models[-1].stem}.json').read_text())
            evaluated = [k for k in doc['by_bin'] if k.startswith('bin')]
            self.assertEqual(len(evaluated), 20)
            self.assertEqual([round(doc['by_bin'][f'bin{k}']['tau'], 3) for k in (0, 19)], [.025, .975])
            self.assertEqual(doc['rows'], len(evaluated))
            self.assertIn('dropped', doc['episodes'][0])
            self.assertAlmostEqual(doc['policy_dt_s'], .1)

            # resume one iteration from the last checkpoint
            out = self.run_py(script('resume_train'), models[-1], run / 'rsl_rl', *common,
                              '--iterations', 1, '--seed', 1)
            resumed = Path(last_json(out)['artifact_path'])
            check = json.loads((resumed / 'resume.json').read_text())
            self.assertTrue(check['all_match'])
            self.assertTrue(check['sampler_restored'])
