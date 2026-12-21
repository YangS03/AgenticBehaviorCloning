"""Run a recorded playground policy through the CLI against a CPU worker."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import av


class EvalSuiteTests(unittest.TestCase):
    def test_reach_replay_after_bad_input(self):
        playground = Path(__file__).resolve().parents[2] / 'examples/playground/rl-reach'
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            playing = [dict(tool='ars_play', arguments={}),
                       dict(tool='ars_act', arguments=dict(delta_position=[0, 0, 0]))]
            (root/'playing.json').write_text(json.dumps(playing))
            calls = [dict(tool='ars_act', arguments=dict(delta_position=[-.1045/18, .20/18, -.2245/18]))] * 18
            calls += [dict(tool='ars_act', arguments=dict(delta_position=[0, 0, 0]))] * 200
            (root/'calls.json').write_text(json.dumps(calls))
            reach = dict(id='reach', scene=str(playground/'scene.json'), task=str(playground/'task.json'),
                         replay='calls.json', device='cpu')
            suite = dict(schema='ars.eval-suite.v1', agent=dict(adapter='codex', model='unused', effort='medium',
                         budgets=dict(tokens=1, wall_s=1800, tool_calls=300)), input_token_cap=1,
                         environments=[dict(reach, id='missing', task='absent.json'),
                                       dict(reach, id='playing', replay='playing.json'), reach])
            path = root/'suite.json'
            path.write_text(json.dumps(suite))
            out = root/'results'
            proc = subprocess.run([sys.executable, '-B', '-m', 'ars', 'eval', 'run', str(path),
                                   '--dry-run', '--output', str(out)], check=False)
            self.assertEqual(proc.returncode, 1)
            bad, running, good = json.loads((out/'summary.json').read_text())['runs']
            self.assertEqual(bad['verdict'], 'infra_failure')
            self.assertEqual(running['verdict'], 'unsolved', running)
            trace = (out/running['folder']/'tools.jsonl').read_text().splitlines()
            self.assertEqual([(r['tool'], r['status']) for r in map(json.loads, trace)],
                             [('ars_act_for', 'ok'), ('ars_finish', 'ok')])
            self.assertEqual(good['verdict'], 'success', good)
            self.assertEqual(good['fingerprint']['device'], 'cpu')
            self.assertEqual(good['usage'], dict(input=0, cached_input=0, output=0))
            self.assertTrue(all(leaf['satisfied'] for leaf in good['leaves']))
            self.assertGreater(good['first_success']['step'], 0)
            folder = out/good['folder']
            self.assertEqual(len((folder/'tools.jsonl').read_text().splitlines()), good['tool_calls'])
            with av.open(str(folder/good['video'])) as video:
                self.assertGreater(sum(1 for frame in video.decode(video=0)), 1)
