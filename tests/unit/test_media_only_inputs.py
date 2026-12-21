import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import AsyncMock, patch

from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.driver import input_edit, session
from ars.agent_workflows_verified.flows.real2sim import flow as real2sim_flow
from ars.agent_workflows_verified.flows.teacher_student import rollout
from ars.world.robots.library.provision import resolve


def media(root):
    """A directory with only the task media (video, timestamps, key frames, cameras.json)."""
    root = Path(root)
    for directory in ('videos', 'timestamps', 'frames/ego'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / 'videos/ego.mp4').write_bytes(b'\x00video' * 100)
    (root / 'timestamps/ego.json').write_text('{"t_s": [0.0, 0.033]}\n', encoding='utf-8')
    (root / 'frames/ego/0.png').write_bytes(b'png0')
    (root / 'cameras.json').write_text(json.dumps(dict(frames=[dict(file='frames/ego/0.png')])), encoding='utf-8')
    return root


class MediaOnly(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='media-only-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_template_input_passes_the_check_and_routes_to_human2sim(self):
        root = media(self.root / 'in')
        result = input_edit.template(root)
        self.assertTrue(result['ok'], result['problems'])
        self.assertEqual(result['warnings'], ['no Robots line: the agent chooses the robot (as with `Robots: none given.`)'])
        text = (root / 'task.md').read_text(encoding='utf-8')
        self.assertEqual(text, input_edit.start_text())
        self.assertNotRegex(text, r'(?im)^\s*(Robots|机器人|Source)\s*[:：]')
        task = input_edit.read_task(root)
        self.assertTrue(task.robots_none())
        agent = session.from_task(text)
        self.assertEqual(profiles.route(root, agent.route_text(text)), ({'video-human'}, 'video-human'))
        with self.assertRaisesRegex(input_edit.InputError, 'already has a task.md'):
            input_edit.template(root)

    def test_template_writes_nothing_before_the_video_is_there(self):
        root = media(self.root / 'in')
        (root / 'videos/ego.mp4').rename(root / 'ego.mp4')
        before = sorted(root.rglob('*'))
        result = input_edit.template(root)
        self.assertFalse(result['ok'])
        self.assertEqual(result['problems'], [f"no .mp4/.mov/.mkv video in videos/; put it into {(root / 'videos').as_posix()}"])
        self.assertEqual(sorted(root.rglob('*')), before)
        (root / 'ego.mp4').rename(root / 'videos/ego.mp4')
        self.assertTrue(input_edit.template(root)['ok'])
        self.assertIn('no directory', input_edit.template(self.root / 'absent')['problems'][0])

    def test_check_reports_an_input_that_would_not_route(self):
        root = media(self.root / 'in')
        (root / 'task.md').write_text(input_edit.start_text(), encoding='utf-8')
        input_edit.write_manifest(root)
        with patch.object(profiles, 'route', return_value=({'video-scene'}, None)):
            result = input_edit.check(root, h2s=True)
        self.assertIn('the inputs route to video-scene, not video-human (the run would refuse to start)', result['problems'])

    def test_a_scene_only_video_still_routes_to_video_scene(self):
        root = media(self.root / 'in')
        self.assertEqual(profiles.route(root, 'Look at the room.\n'), ({'video-scene'}, None))
        self.assertEqual(profiles.route(root, 'profile: video-scene\nLook.\n'), ({'video-scene'}, 'video-scene'))

    def test_the_run_gives_no_robot_and_the_agent_draws_it(self):
        from ars.agent_workflows_verified.driver.run import Pipeline
        root = media(self.root / 'in')
        input_edit.template(root)
        proc = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=((str(self.root) + '\n').encode(), b'')))
        with patch('ars.agent_workflows_verified.driver.stage.asyncio.create_subprocess_exec', return_value=proc):
            pipeline = Pipeline(root, self.root / 'run', ports=SimpleNamespace())
        self.assertEqual((pipeline.profile['id'], pipeline.agent.id, pipeline.route_source),
                         ('video-human', 'video-human-single', 'override'))
        self.assertTrue(pipeline.task_text.endswith('\nRobots: none given.'))
        self.assertTrue(pipeline.task_text.startswith(input_edit.START_PROMPT[0]))
        self.assertTrue(resolve(pipeline.task_text, None)['open'])

    def test_real2sim_episode_text_is_the_card_statement(self):
        run = SimpleNamespace(task_text='task.md body')
        self.assertEqual(real2sim_flow.episode_text(run, dict(text=' Fold the towel. ')), 'Fold the towel.')
        self.assertEqual(real2sim_flow.episode_text(run, {}), 'task.md body')

    def test_task_load_check_reads_the_card_statement(self):
        from ars.agent_workflows_verified.checks import task as task_checks
        root = media(self.root / 'in')
        (root / 'task.md').write_text(input_edit.start_text(), encoding='utf-8')
        seen = []
        ws = SimpleNamespace(env=lambda: dict(task='t.json', trial_budgets={}), scene_json='scene.json',
                             config=dict(inputs=dict(root=str(root))))
        ctx = SimpleNamespace(ws=ws, run_dir=self.root)
        with patch.object(task_checks, 'probe', lambda ctx, op, **data: seen.append(data['text']) or dict(errors=[])):
            task_checks.task_load_errors(ctx, dict(text='Put the mouse in the drawer.'))
        self.assertEqual(seen, ['Put the mouse in the drawer.'])


class TeacherStudentText(unittest.TestCase):
    def test_teacher_and_student_get_the_card_statement(self):
        root = Path(tempfile.mkdtemp(prefix='media-only-rollout-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, root, True)
        (root / 'episode-e1-outcome.json').write_text(json.dumps(dict(state='succeeded')))
        sent = []

        async def run():
            runner = asyncio.get_running_loop().create_future()
            runner.set_result(None)
            episode = SimpleNamespace(id='e1', active=True, runner=runner, marks=[], REVISION_REASON_CHARS=200)

            async def send(who, text):
                sent.append((who, text))
                episode.active = who != 'student'

            async def start(tier):
                return {2: 'teacher', 3: 'student'}[tier]
            editor = SimpleNamespace(
                startup=SimpleNamespace(episode=episode), start=start, send=send, events=[], cwd=root, directory=root,
                stage=SimpleNamespace(check=lambda: None, outcomes=[]),
                pipeline=SimpleNamespace(task_text='GENERIC task.md text'))
            with mock.patch('ars.agent_workflows_verified.driver.editor.start_episode', AsyncMock()):
                return await rollout.recon_rollout(editor, dict(text='Close the laptop.', budgets=dict(tokens=10)))
        asyncio.run(run())
        self.assertIn('Teach the student this task: Close the laptop.', sent[0][1])
        self.assertEqual(sent[1], ('student', 'Close the laptop.'))
        self.assertNotIn('GENERIC', ''.join(text for _, text in sent))


if __name__ == '__main__':
    unittest.main()
