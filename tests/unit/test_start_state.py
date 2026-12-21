"""Seeded task start states: the task.json contract, deterministic draws, the reset command field and tier tags."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from ars.base.contracts.scene import start_state

ROOT = Path(__file__).resolve().parents[2]
SPEC = {'objects': [{'bodies': ['block'], 'x_m': [-.02, .02], 'y_m': [-.02, .02], 'yaw_deg': [-15, 15]}],
        'joints': [{'joint': 'fan/toggle', 'offset': [-.1, .05]}]}


class Contract(unittest.TestCase):
    def test_normalised(self):
        spec = start_state.validate(SPEC)
        self.assertEqual(spec['attempts'], start_state.ATTEMPTS)
        self.assertEqual(spec['settle_steps'], start_state.SETTLE_STEPS)
        self.assertEqual(spec['objects'][0]['pivot_m'], None)
        only_yaw = start_state.validate({'objects': [{'bodies': ['b'], 'yaw_deg': [0, 5]}]})
        self.assertEqual(only_yaw['objects'][0]['x_m'], [0., 0.])

    def test_rejects(self):
        bad = [{}, {'objects': []}, {'objects': [{'bodies': ['b']}]},
               {'objects': [{'bodies': ['b'], 'x_m': [.1, -.1]}]},
               {'objects': [{'bodies': ['b'], 'x_m': [0, 1], 'z_m': [0, 1]}]},
               {'objects': [{'bodies': ['b'], 'x_m': [0, 1]}, {'bodies': ['b'], 'y_m': [0, 1]}]},
               {'joints': [{'joint': 'a/j', 'offset': [0, float('inf')]}]},
               {'joints': [{'joint': 'a/j', 'offset': [0, 1]}, {'joint': 'a/j', 'offset': [0, 1]}]},
               {'joints': [{'joint': 'a/j', 'offset': [0, 1]}], 'attempts': 0},
               {'joints': [{'joint': 'a/j', 'offset': [0, 1]}], 'seed': 3}]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                start_state.validate(raw)

    def test_draw_deterministic(self):
        spec = start_state.validate(SPEC)
        first = start_state.draw(spec, 7, 0)
        self.assertEqual(first, start_state.draw(spec, 7, 0))
        self.assertNotEqual(first, start_state.draw(spec, 7, 1))
        self.assertNotEqual(first, start_state.draw(spec, 8, 0))
        for seed in range(50):
            values = start_state.draw(spec, seed, 0)
            dx, dy, yaw = values['objects'][0]
            self.assertTrue(-.02 <= dx <= .02 and -.02 <= dy <= .02 and abs(yaw) <= 0.2618 + 1e-9)
            self.assertTrue(-.1 <= values['joints'][0] <= .05)
        # A pinned golden: the documented SHA-256 counter stream, independent of the host.
        import hashlib
        first = (int.from_bytes(hashlib.sha256(b'ars.start-state.v1:0:0:0').digest()[:8], 'big') >> 11) / 2.**53
        self.assertAlmostEqual(start_state.draw(spec, 0, 0)['objects'][0][0], -.02 + .04 * first, places=15)
        self.assertEqual([round(v, 12) for v in start_state.draw(spec, 0, 0)['objects'][0]],
                         [round(v, 12) for v in GOLDEN])

    def test_entry_independence(self):
        # Fixing one range does not shift another entry's values: every range consumes its draw.
        spec = start_state.validate(SPEC)
        fixed = start_state.validate(dict(SPEC, joints=[{'joint': 'fan/toggle', 'offset': [0, 0]}]))
        self.assertEqual(start_state.draw(spec, 3, 0)['objects'], start_state.draw(fixed, 3, 0)['objects'])

    def test_thresholds_match_scene_acceptance(self):
        from ars.app.runtime.session.start_state import PENETRATION_M
        from ars.app.learning.init_state.reset_sets import PENETRATION_M as RESET_SET_PENETRATION, SETTLE_STEPS
        rubric = json.loads((ROOT/'src/ars/agent_workflows_verified/rubric/thresholds.json').read_bytes())
        self.assertEqual(PENETRATION_M, rubric['PHY-01']['penetration_max_m'])
        self.assertEqual(PENETRATION_M, RESET_SET_PENETRATION)
        self.assertEqual(start_state.SETTLE_STEPS, SETTLE_STEPS)


class Receipt(unittest.TestCase):
    def test_summary_names_the_episodes_that_kept_the_scene_start(self):
        from ars.front.cli.eval_results import summarize
        row = dict(folder='f', repeat=1, verdict='success', first_success=None, usage=None, wall_s=1.)
        rows = [dict(row, id='cup', seed=1, start_state={'fallback': True}), dict(row, id='pen', seed=2, start_state={'fallback': False}),
                dict(row, id='fan', seed=3, start_state=None)]
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            summarize(Path(folder), rows)
            text = (Path(folder)/'summary.md').read_text(encoding='utf-8')
        self.assertIn("the scene's own start was used: cup (seed 1, repeat 1)", text)


class TaskField(unittest.TestCase):
    def task(self, folder, extra):
        source = ROOT/'examples/articulated/powered-joint'
        shutil.copytree(source, folder, dirs_exist_ok=True)
        raw = json.loads((source/'task.json').read_bytes())
        raw.update(extra)
        (folder/'task.json').write_text(json.dumps(raw))
        from ars.base.tasks.definition import load_task
        return load_task(folder/'task.json')

    def test_task_json(self):
        from ars.base.tasks.definition import TASK_FIELD_TAGS
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            task = self.task(Path(tmp), {'start_state': SPEC})
            self.assertEqual(task.start_state, start_state.validate(SPEC))
            self.assertEqual(task.to_dict()['start_state'], task.start_state)
            self.assertIsNone(self.task(Path(tmp), {}).start_state)
            self.assertNotIn('start_state', self.task(Path(tmp), {}).to_dict())
            with self.assertRaises(ValueError):
                self.task(Path(tmp), {'start_state': {'objects': [{'bodies': ['block'], 'x_m': [1, 0]}]}})
        # The ranges and the drawn values are world state: a policy-tier reader never gets them.
        self.assertEqual(TASK_FIELD_TAGS['start_state'], 'world')
        from ars.base.contracts.agent.tags import access, filtered
        view = filtered({'start_state': SPEC, 'instructions': ['x']}, TASK_FIELD_TAGS, access('policy').tags)
        self.assertNotIn('start_state', view)

    def test_reset_command_field(self):
        from ars.base.contracts.protocol.commands import Command

        def command(payload):
            return Command.from_dict(dict(schema='ars.command.v2', generation=0, request_id='r' * 8, name='reset', payload=payload))
        command({})
        command({'history': 'clear', 'start': {'spec': SPEC, 'seed': 3}})
        for payload in ({'start': {'spec': SPEC}}, {'start': {'spec': SPEC, 'seed': -1}},
                        {'start': {'spec': SPEC, 'seed': 1, 'values': []}}, {'other': 1}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                command(payload)


GOLDEN = [-0.016087920004905207, 0.017314780177344568, -0.07233105373240468]
