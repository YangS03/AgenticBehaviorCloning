"""`ars agent rollout` (flows/teacher_student/entry.py): its run object carries every field the editor and the rollout
read from a pipeline run, and its environment keeps the Warp kernels in the caller's shared cache."""
import asyncio
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.agent_workflows_verified.flows.teacher_student import entry

ROOT = Path(__file__).resolve().parents[2]
VERIFIED = ROOT/'src/ars/agent_workflows_verified'


class Stop(Exception):
    pass


def fields_read():
    """Attributes the editor (driver/editor.py: Editor `self.pipeline`, open_editor `run`) and the rollout
    (flows/teacher_student/rollout.py `editor.pipeline` / `self.pipeline`) read from their run object."""
    names = set()
    for path in (VERIFIED/'driver/editor.py', VERIFIED/'flows/teacher_student/rollout.py'):
        names |= set(re.findall(r'\bpipeline\.([a-z_]+)', path.read_text(encoding='utf-8')))
    names |= set(re.findall(r'\brun\.([a-z_]+)', (VERIFIED/'driver/editor.py').read_text(encoding='utf-8')))
    return names


class RolloutRun(unittest.TestCase):
    def test_run_object_has_every_field_the_editor_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = entry.rollout_run(SimpleNamespace(), 'c'*40, 'cuda:0', ROOT, 'task', None, Path(tmp))
            missing = sorted(n for n in fields_read() if not hasattr(run, n))
            self.assertEqual(missing, [])
            self.assertIn('behaviour_scripts', run.profile)
            self.assertEqual(run.agent.editor_env().get('ARS_KNOWLEDGE_SCOPED'), '1')
            self.assertIsNone(run.run_profile)
            run.framework_bug(SimpleNamespace(name='episodes'), 'trial finalization', 'probe')
            self.assertTrue(any(Path(tmp).iterdir()), 'framework_bug wrote nothing under --out')

    def test_behaviour_scripts_as_every_verified_profile(self):
        values = {json.loads(p.read_text(encoding='utf-8')).get('behaviour_scripts')
                  for p in (VERIFIED/'profiles').glob('*.json')} - {None}
        run = entry.rollout_run(SimpleNamespace(), 'c'*40, 'cpu', ROOT, '', None, ROOT)
        self.assertEqual(values, {run.profile['behaviour_scripts']})

    def test_kernels_stay_in_the_shared_cache(self):
        seen = {}

        @asynccontextmanager
        async def editor(run, stage, scene, cwd, **_):
            seen.update(env=dict(os.environ), run=run)
            raise Stop
            yield

        ports = SimpleNamespace(read_scene_plan_id=lambda s: 'plan', read_scene_manifest=lambda s: {},
                                canonical=lambda v: b'{}')
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/'task.json').write_text(json.dumps({'text': 'pick'}), encoding='utf-8')
            shared = tmp/'shared-kernels'
            env = {'ARS_KERNEL_CACHE_ROOT': str(shared), 'ARS_SHARED_KERNEL_CACHE': ''}
            with mock.patch.dict(os.environ, env), mock.patch.object(entry, 'open_editor', editor), \
                    mock.patch.object(entry, 'checkout_identity', lambda: (tmp, 'c' * 40)), \
                    mock.patch.object(entry, 'Stage', lambda *a: SimpleNamespace(limits={})), \
                    mock.patch.object(entry, 'episode_task', lambda *a, **k: dict(budgets=dict(sim_steps=9))), \
                    mock.patch.object(entry.budgets, 'section', lambda *a: {}):
                with self.assertRaises(Stop):
                    asyncio.run(entry.collect(tmp/'scene.arsscene', tmp/'task.json', roles='teacher', episodes=1,
                                              out=tmp/'out', agent_proxy=None, ports=ports, gpu=0))
            env = seen['env']
            self.assertEqual(env['ARS_SHARED_KERNEL_CACHE'], '1')
            self.assertEqual(env['ARS_KERNEL_CACHE_ROOT'], str(shared))
            self.assertTrue(env['ARS_CACHE_ROOT'].startswith(str(tmp/'out')))
            self.assertEqual(seen['run'].device, 'cuda:0')

    def test_a_collection_reports_its_result_and_reviews_only_a_student(self):
        for roles, reviews in (('teacher', 0), ('teacher+student', 1)):
            tasks, handoffs, printed, notes = [], [], io.StringIO(), io.StringIO()

            class Editor:
                async def rollout(self, task, **_):
                    tasks.append(task)
                    run_dir = tmp/'out'/'run';run_dir.mkdir()
                    return dict(outcome=dict(state='failed', reason='episode end: stuck'), attempts=[{}, {}], run_dir=str(run_dir))

                async def start(self, tier):
                    return 1

                async def handoff(self, *a):
                    handoffs.append(a)

            @asynccontextmanager
            async def editor(*a, **_):
                value = Editor()
                value.directory = tmp
                yield value

            ports = SimpleNamespace(read_scene_plan_id=lambda s: None, read_scene_manifest=lambda s: {},
                                    canonical=lambda v: b'{}', pack_exec=lambda *a, **k: {})
            stage = SimpleNamespace(limits=entry.budgets.resolve(), usage=lambda: dict(tokens=7))
            with tempfile.TemporaryDirectory() as folder:
                tmp = Path(folder)
                (tmp/'scene.arsscene').write_bytes(b'scene')
                (tmp/'task.json').write_text(json.dumps({'text': 'pick', 'max_steps': 100}), encoding='utf-8')
                with mock.patch.object(entry, 'open_editor', editor), mock.patch.object(entry, 'Stage', lambda *a: stage), \
                        mock.patch.object(entry, 'checkout_identity', lambda: (tmp, 'c' * 40)), \
                        redirect_stdout(printed), redirect_stderr(notes):
                    asyncio.run(entry.collect(tmp/'scene.arsscene', tmp/'task.json', roles=roles, episodes=1,
                                              out=tmp/'out', agent_proxy=None, ports=ports, gpu=0))
            self.assertEqual(len(handoffs), reviews)
            self.assertEqual(json.loads(printed.getvalue()), dict(episode=0, outcome='failed', reason='episode end: stuck',
                                                                  attempts=2, tokens=7))
            self.assertIn('0 of 1 episodes succeeded', notes.getvalue())
            # The attempts run to the episode's step limit, not to the recon script's.
            self.assertEqual(tasks[0]['max_steps'], tasks[0]['budgets']['sim_steps'])
            self.assertGreater(tasks[0]['max_steps'], 100)


if __name__ == '__main__':
    unittest.main()
