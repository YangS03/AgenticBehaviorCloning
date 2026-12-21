"""Action file -> recording (app.evaluation.action_video, run_commands samples): CPU, no renderer."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.records.artifacts import RunContext

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / 'tests/fixtures'


class ActionVideoInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name, value):
        path = self.tmp / name
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def test_command_script_runs_on_the_scene_file(self):
        from ars.app.evaluation.action_video import action_commands
        scene, commands = action_commands(FIXTURES / 'commands.json', FIXTURES / 'drop.json')
        self.assertEqual(scene, FIXTURES / 'drop.json')
        self.assertEqual(commands, json.loads((FIXTURES / 'commands.json').read_text(encoding='utf-8')))

    def test_provider_on_a_task_holds_its_targets_for_max_steps(self):
        from ars.app.evaluation.action_video import action_commands
        scene, commands = action_commands(FIXTURES / 'reach-actions.json', FIXTURES / 'reach-task.json')
        self.assertEqual(scene, (FIXTURES / 'joints.json').resolve())
        self.assertEqual([(c['name'], c['payload']) for c in commands],
                         [('targets', dict(effector_id='tool_blue', values=[.25])),
                          ('targets', dict(effector_id='tool_amber', values=[-.2])),
                          ('step', dict(count=80))])

    def test_rejected_action_files(self):
        from ars.app.evaluation.action_video import action_commands
        cases = [(FIXTURES / 'reach-actions.json', FIXTURES / 'joints.json', 'ACTIONS_NEED_TASK'),
                 (self.write('empty.json', []), FIXTURES / 'drop.json', 'ACTIONS_EMPTY'),
                 (self.write('other.json', {'steps': 3}), FIXTURES / 'drop.json', 'ACTIONS_UNKNOWN')]
        for actions, scene, code in cases:
            with self.subTest(code), self.assertRaisesRegex(ValueError, code):
                action_commands(actions, scene)
        with self.assertRaisesRegex(ValueError, 'command'):  # each command is checked before anything compiles
            action_commands(self.write('bad.json', [{'name': 'step'}]), FIXTURES / 'drop.json')

    def test_run_commands_records_every_step_with_a_scene_link(self):
        from ars.app.runtime.media.recording import find_samples, resolve_scene, timeline
        from ars.app.runtime.session.commands import run_commands
        from ars.base.records.samples import read_samples
        context = RunContext.create(task_id='actions-test', candidate_commit='0' * 40, root=self.tmp, cache=self.tmp / 'cache')
        commands = json.loads((FIXTURES / 'commands.json').read_text(encoding='utf-8'))
        result = run_commands(FIXTURES / 'drop.json', commands, context, device='cpu', use_cuda_graph=False,
                              samples=context.path / 'commands-samples.npz')
        samples = read_samples(find_samples(context.path))
        # The start, 50 steps (the repeated request_id 'advance' returns its first receipt without stepping again),
        # then 50 steps of the reset's new generation (a reset is not a step: no sample of its own).
        self.assertEqual((result['status'], result['samples'], len(samples)), ('COMPLETE', 101, 101))
        self.assertEqual([s['generation'] for s in (samples[0], samples[50], samples[51])], [0, 0, 1])
        self.assertEqual([s['step'] for s in (samples[0], samples[50], samples[51], samples[-1])], [0, 50, 1, 50])
        self.assertTrue(all(len(s['body_q']) == len(samples[0]['body_names']) for s in samples))
        self.assertTrue(all(a < b for a, b in zip(timeline(samples), timeline(samples)[1:])))
        scene, provenance = resolve_scene(context.path / 'commands-samples.npz', samples[0], cache=context.cache)
        self.assertEqual((scene, provenance['used']), ((FIXTURES / 'drop.json').resolve(), 'definition'))

    def test_failed_command_keeps_the_recording_up_to_it(self):
        from ars.app.runtime.session.commands import run_commands
        from ars.base.records.samples import read_samples
        context = RunContext.create(task_id='actions-test', candidate_commit='0' * 40, root=self.tmp, cache=self.tmp / 'cache')
        commands = [dict(schema='ars.command.v1', request_id='a', generation=0, name='step', payload=dict(count=5)),
                    dict(schema='ars.command.v1', request_id='b', generation=3, name='step', payload=dict(count=5))]
        with self.assertRaises(RuntimeError):
            run_commands(FIXTURES / 'drop.json', commands, context, device='cpu', use_cuda_graph=False,
                         samples=context.path / 'commands-samples.npz')
        self.assertEqual(len(read_samples(context.path / 'commands-samples.npz')), 6)
        self.assertTrue((context.path / 'failure.json').is_file())


if __name__ == '__main__':
    unittest.main()
