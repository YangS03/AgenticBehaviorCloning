"""ars eval on a task whose robot carries a depth camera with no saturation threshold (the D405 wrist camera of the
benchmark study tasks): the run writes strict-JSON inputs and steps."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
STUDY = REPO / 'examples/benchmark/study/coin'


def strict(text):
    def refuse(name):
        raise ValueError('non-standard JSON constant ' + name)
    return json.loads(text, parse_constant=refuse)


def depth_models(value):
    if isinstance(value, dict):
        if value.get('kind') in ('active_stereo', 'passive_stereo', 'tof') and 'saturation' in value:
            yield value
        for item in value.values():
            yield from depth_models(item)
    elif isinstance(value, list):
        for item in value:
            yield from depth_models(item)


class EvalDepthCamera(unittest.TestCase):
    def test_d405_task_writes_inputs_and_steps(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        task = json.loads((STUDY / 'task.json').read_text(encoding='utf-8'))
        self.assertIn('intel-realsense-d405', (STUDY / task['scene']).read_text(encoding='utf-8'))
        task.update(scene=str(STUDY / task['scene']), max_steps=1)
        (root / 'task.json').write_text(json.dumps(task), encoding='utf-8')
        (root / 'idle.json').write_text(json.dumps(dict(kind='idle')), encoding='utf-8')
        out = root / 'out'
        env = dict(os.environ, ARS_DATA_ROOT=str(root / 'data'), ARS_CACHE_ROOT=str(root / 'cache'))
        done = subprocess.run([sys.executable, '-B', '-m', 'ars', 'eval', str(root / 'task.json'), '--actions',
                               str(root / 'idle.json'), '--device', 'cpu', '--candidate', '0' * 40, '--eager',
                               '--output-root', str(out), '--cache-root', str(root / 'cache')],
                              capture_output=True, text=True, env=env, cwd=REPO, timeout=3600)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        inputs = sorted(out.rglob('inputs.json'))
        self.assertEqual(len(inputs), 1, sorted(p.relative_to(out) for p in out.rglob('*.json')))
        models = list(depth_models(strict(inputs[0].read_text(encoding='utf-8'))))
        self.assertTrue(models, 'the D405 depth model is part of the task inputs')
        self.assertTrue(all(model['saturation']['signal'] is None for model in models))  # no threshold: JSON null
        episode = strict(next(inputs[0].parent.glob('manifest.json')).read_text(encoding='utf-8'))
        self.assertEqual((episode['status'], episode['steps']), ('COMPLETE', 1), episode)


if __name__ == '__main__':
    unittest.main()
