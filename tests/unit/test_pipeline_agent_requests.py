"""Invalid agent-written requests go back to the agent with the reason; the stage continues."""
import asyncio
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from ars.front.editor.episode import Episode
from ars.agent_workflows_verified.driver.editor import Editor
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import read, write
from ars.agent_workflows_verified.flows.teacher_student.rollout import MisnamedRequests
from ars.front.cli.main import pipeline_ports
from test_trial import TrialEnd, sample


class AgentRequests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        (root/'inputs').mkdir()
        (root/'inputs/task.md').write_text('Move the robot.\nRobots: fixture robot.', encoding='utf-8')
        self.pipeline = Pipeline(root/'inputs', root/'run', ports=pipeline_ports())

    def tearDown(self):
        self.directory.cleanup()

    def editor(self, stage, send):
        editor = Editor(self.pipeline, stage, stage.root/'scene.json', stage.root)
        editor.directory = stage.root
        editor.lease_ready.set()
        backend = SimpleNamespace(thread='recon', turn=None, usage={})
        editor.service = SimpleNamespace(sessions={1: SimpleNamespace(number=1, backend=backend)}, send=send,
            running=lambda: [], log=SimpleNamespace(listeners=set()))
        stage.services[editor.identity] = editor.service
        return editor

    async def test_too_long_revision_reason_returns_to_agent(self):
        sent = []
        async def operation(run, stage):
            async def send(text, *, session):
                sent.append(text)
                path = stage.root/f'episode-{episode.id}-revision-request.json'
                reason = 'x'*(Episode.REVISION_REASON_CHARS+1) if len(sent) == 1 else 'Door hinge blocks the rim grasp.'
                write(path, dict(episode_id=episode.id, reason=reason))
            editor = self.editor(stage, send)
            episode = Episode(None, pause=AsyncMock(), broadcast=AsyncMock(), agents=editor.service)
            episode.id, episode.directory = 'trial', stage.root
            episode.sample = dict(worker_session_id='worker', generation=0, step=3)
            async def start(task, **options):
                episode.preserve_sessions, episode.active = frozenset(options['preserve_sessions']), True
                episode.record_samples, episode.watch = True, TrialEnd(episode, [dict(sample(0), run_health=dict(step=0, time_s=0.))])
                episode.revision_reason = None
                async def run():
                    while episode.revision_reason is None:await asyncio.sleep(.01)
                    await episode.finish('failed', 'recon revision requested: '+episode.revision_reason, episode.coord(), {})
                episode.runner = asyncio.create_task(run())
            episode.start = start
            editor.startup = SimpleNamespace(episode=episode)
            return await editor.rollout({'budgets': {'tokens': 1000}}, session=1, trial_prompt=lambda _: 'Trial.')
        self.assertTrue(await self.pipeline.stage('recon', operation))
        self.assertIn('1-1000 characters', sent[0])
        self.assertEqual(len(sent), 2)
        self.assertIn('revision reason must contain 1-1000 characters, got 1001', sent[1])
        record = read(self.pipeline.out/'stages/recon.json')
        self.assertEqual(record['state'], 'succeeded')
        self.assertEqual(record['result']['outcome']['reason'], 'recon revision requested: Door hinge blocks the rim grasp.')
        rejected = Path(record['log_dir'])/'episode-trial-revision-request.rejected.json'
        self.assertEqual(len(read(rejected)['reason']), 1001)

    async def test_misnamed_revision_request_returns_to_agent(self):
        sent = []
        async def operation(run, stage):
            stale = stage.root/'episode-old-revision-request.json'  # an earlier trial's request stays where it is
            write(stale, dict(episode_id='old', reason='Earlier trial.'))
            os.utime(stale, (time.time()-60, time.time()-60))
            async def send(text, *, session):
                sent.append(text)
                name = f'trial-{episode.id}' if len(sent) == 1 else f'episode-{episode.id}'
                write(stage.root/f'{name}-revision-request.json', dict(episode_id=episode.id, reason='Leg is on the floor.'))
            editor = self.editor(stage, send)
            episode = Episode(None, pause=AsyncMock(), broadcast=AsyncMock(), agents=editor.service)
            episode.id, episode.directory = 'trial', stage.root
            episode.sample = dict(worker_session_id='worker', generation=0, step=3)
            async def start(task, **options):
                episode.preserve_sessions, episode.active = frozenset(options['preserve_sessions']), True
                episode.record_samples, episode.watch = True, TrialEnd(episode, [dict(sample(0), run_health=dict(step=0, time_s=0.))])
                episode.revision_reason = None
                async def run():
                    while episode.revision_reason is None:await asyncio.sleep(.01)
                    await episode.finish('failed', 'recon revision requested: '+episode.revision_reason, episode.coord(), {})
                episode.runner = asyncio.create_task(run())
            episode.start = start
            editor.startup = SimpleNamespace(episode=episode)
            return await editor.rollout({'budgets': {'tokens': 1000}}, session=1, trial_prompt=lambda _: 'Trial.')
        # A missed request leaves the fake trial running forever; fail instead of hanging the suite.
        self.assertTrue(await asyncio.wait_for(self.pipeline.stage('recon', operation), 30))
        self.assertEqual(len(sent), 2)
        self.assertIn('trial-trial-revision-request.json was rejected and moved aside: the driver reads a revision request '
                      'only from', sent[1])
        self.assertIn('episode-trial-revision-request.json', sent[1])
        record = read(self.pipeline.out/'stages/recon.json')
        self.assertEqual(record['result']['outcome']['reason'], 'recon revision requested: Leg is on the floor.')
        root = Path(record['log_dir'])
        self.assertTrue((root/'trial-trial-revision-request.rejected.json').is_file())
        self.assertTrue((root/'episode-old-revision-request.json').is_file())

    def test_misnamed_requests_ignore_the_wall_clock(self):
        root = Path(self.directory.name)
        expected, old = root/'episode-t-revision-request.json', root/'episode-old-revision-request.json'
        write(old, dict(episode_id='old', reason='Earlier trial.'))
        requests = MisnamedRequests(root, settled_s=2.)
        new = root/'trial-t-revision-request.json'
        write(new, dict(episode_id='t', reason='Leg is on the floor.'))
        write(expected, dict(episode_id='t', reason='Leg is on the floor.'))
        past = time.time()-60  # an mtime behind the trial start (ext4 coarse clock) still counts as new
        os.utime(new, (past, past))
        self.assertEqual(requests.settled(expected, now=0.), [])
        self.assertEqual(requests.settled(expected, now=1.), [])
        self.assertEqual(requests.settled(expected, now=2.), [new])
        write(old, dict(episode_id='old', reason='Rewritten during the trial.'))
        os.utime(old, (past+1, past+1))
        write(new, dict(episode_id='t', reason='Rewritten: the settle time starts again.'))
        self.assertEqual(requests.settled(expected, now=3.), [])
        self.assertEqual(requests.settled(expected, now=5.), [old, new])

    async def test_invalid_handoff_returns_to_agent(self):
        sent = []
        async def operation(run, stage):
            path = stage.root/'candidate-0001-ready.json'
            async def send(text, *, session):
                sent.append(text)
                if len(sent) == 1:path.write_text('{"plan_id": ', encoding='utf-8')
                elif len(sent) == 2:write(path, {'plan': 'p'})
                else:write(path, {'plan_id': 'p'})
                editor.event({'kind': 'done', 'session': session, 'status': 'completed'})
            editor = self.editor(stage, send)
            return await editor.handoff(1, 'Revise.', path, fields=('plan_id',))
        self.assertTrue(await self.pipeline.stage('recon', operation))
        self.assertEqual(len(sent), 3)
        self.assertIn('candidate-0001-ready.json was rejected and moved aside: Expecting value', sent[1])
        self.assertIn('was rejected and moved aside: missing plan_id', sent[2])
        self.assertEqual(read(self.pipeline.out/'stages/recon.json')['result'], {'plan_id': 'p'})

    async def test_review_for_another_replay_returns_to_agent(self):
        sent = []
        async def operation(run, stage):
            path = stage.root/'replay-0000-review.json'
            async def send(text, *, session):
                sent.append(text)
                write(path, dict(episode_id='old' if len(sent) == 1 else 'new', action='accept', reason='ok'))
                editor.event({'kind': 'done', 'session': session, 'status': 'completed'})
            editor = self.editor(stage, send)
            return await editor.handoff(1, 'Review.', path, expect=dict(episode_id='new'))
        self.assertTrue(await self.pipeline.stage('recon', operation))
        self.assertIn("episode_id must be 'new'", sent[1])
        self.assertEqual(read(self.pipeline.out/'stages/recon.json')['result']['episode_id'], 'new')


if __name__ == '__main__':unittest.main()
