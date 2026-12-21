import asyncio
import contextvars
import json
import types
import unittest
from unittest import mock

from aiohttp import web

from ars.app.runtime.session.process import current_interpreter
from ars.base.project.scene_repo import SceneRepo
from ars.base.records.artifacts import RunContext
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.session.delegate import Delegations
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from ars.front.editor.server import EditorStartup, create_app
from test_scene_reload import HEAD, ROOT, fixtures


class DelegateMergeReload(unittest.IsolatedAsyncioTestCase):
    async def test_accept_reloads_and_a_failed_reload_keeps_the_line_mergeable(self):
        ctx = RunContext.create(task_id='delegate-merge-reload', candidate_commit=HEAD, repository=ROOT)
        fx = fixtures(); f = fx.build(ctx.temporary / 'fixtures')
        root = ctx.temporary / 'scene'
        root.mkdir()
        path = root / 'scene.json'
        path.write_text(json.dumps(fx.scene(objects=[fx.instance(f, 'hinge-door', 'door')]), indent=2) + '\n', encoding='utf-8')
        from ars.base.project.scene_repo import _run
        _run(root, 'init', '-q')
        repo = SceneRepo.open(path)
        repo.prepare_agent_dir()
        repo.commit('initial scene', {'ARS-Tool': 'test'})
        lines = {}
        for wid, position in (('s1-w1-x-wedge', (.6, -.5, .2)), ('s1-w2-x-wedge2', (-.6, .5, .2)), ('s1-w3-x-wedge3', (.6, .5, .2))):
            line = lines[wid] = repo.line_add(wid)
            scene = line.scene()
            scene['objects'].append(fx.instance(f, 'mesh-wedge', wid.rsplit('-', 1)[1], position))
            line.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
            line.commit(f'add {wid}', {'ARS-Tool': 'test'})

        startup = EditorStartup(path, ctx, current_interpreter(), 'cpu', 0, use_cuda_graph=False)
        runner = web.AppRunner(create_app(ROOT / 'src/ars/front/editor/web', startup))
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        startup.port = site._server.sockets[0].getsockname()[1]
        try:
            startup.begin()
            async with asyncio.timeout(300):
                while startup.status != 'READY':
                    self.assertNotIn(startup.status, {'FAILED', 'CANCELLED'}, startup.error)
                    await asyncio.sleep(.2)
            async def control(command):
                return {}
            tools = ArsTools(WorkerBridge(startup, control), None)
            mgr = Delegations(types.SimpleNamespace(tools=tools, sessions={}))
            for wid, line in lines.items():
                mgr.workers[wid] = dict(id=wid, branch=repo.line_branch(wid), line=str(line.root), scope=None, parent=1,
                                        state='done', merged=False, last_preview=None)
            parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
            names = lambda: [o['name'] for o in json.loads(path.read_text(encoding='utf-8'))['objects']]

            # 1. Accept reloads the live scene once (it was STALE_REVISION before: the merged file's hash was sent).
            worker = startup.owner.worker
            await mgr.merge(parent, 's1-w1-x-wedge')
            made = await mgr.merge(parent, 's1-w1-x-wedge', accept=True)
            self.assertEqual((made['committed'], made['reload']), (True, 'RELOADED'))
            self.assertEqual(startup.reloader.commit, repo.head())
            self.assertIsNot(startup.owner.worker, worker)
            self.assertEqual(names(), ['door', 'wedge'])

            # 2. A failed reload reverts the merge; the line stays and a new preview applies it again.
            real_reload = startup.reloader.reload
            refused = dict(status='REJECTED', error=dict(code='EPISODE_ACTIVE', message='end the physical trial before reloading'))
            await mgr.merge(parent, 's1-w2-x-wedge2')
            with mock.patch.object(startup.reloader, 'reload', mock.AsyncMock(return_value=refused)):
                with self.assertRaisesRegex(ToolError, 'merge reload failed .*reverted by .*a new preview applies the line again'):
                    await mgr.merge(parent, 's1-w2-x-wedge2', accept=True)
            self.assertEqual(names(), ['door', 'wedge'])
            self.assertEqual(startup.reloader.commit, repo.head())  # the revert runs the same tree as the old scene
            self.assertTrue(repo.line_branch_exists('s1-w2-x-wedge2'))
            self.assertTrue(lines['s1-w2-x-wedge2'].root.is_dir())
            self.assertIs(startup.reloader.reload.__func__, real_reload.__func__)
            again = await mgr.merge(parent, 's1-w2-x-wedge2')
            self.assertEqual([a['name'] for a in again['diff']['added']], ['wedge2'])
            # 3. The coordinator commits its own edit before accepting (T30): the accept re-previews and merges.
            (root / 'notes.md').write_text('coordinator note', encoding='utf-8')
            repo.commit('coordinator note', {'ARS-Tool': 'test'})
            made = await mgr.merge(parent, 's1-w2-x-wedge2', accept=True)
            self.assertEqual((made['committed'], made['reload']), (True, 'RELOADED'))
            self.assertIn('HEAD moved since your preview', made['note'])
            self.assertEqual(names(), ['door', 'wedge', 'wedge2'])
            self.assertEqual(startup.reloader.commit, repo.head())
            self.assertFalse(repo.line_branch_exists('s1-w2-x-wedge2'))

            # 4. The coordinator writes evidence while the accept runs its physical preview (T31: Codex sends tool calls
            # in parallel): the write queues on the scene gate (as ArsTools._call takes it), lands after the merge,
            # and neither is refused; the real locks (scene gate -> repository lock -> command gate) do not deadlock.
            await mgr.merge(parent, 's1-w3-x-wedge3')
            (root / 'notes.md').write_text('coordinator note 2', encoding='utf-8')
            repo.commit('coordinator note 2', {'ARS-Tool': 'test'})  # HEAD moved: the accept runs a physical preview

            async def write():
                async with tools.scene_gate().exclusive():
                    return await tools.ars_scene_write_evidence('door', 'limitations', ['the back is occluded'])
            physical, writes = mgr._physical_preview, []

            async def physical_with_write(*args):
                writes.append(asyncio.create_task(write(), context=contextvars.Context()))  # its own request task
                await asyncio.sleep(.5)
                return await physical(*args)
            mgr._physical_preview = physical_with_write
            async with asyncio.timeout(240):
                made = await mgr.merge(parent, 's1-w3-x-wedge3', accept=True)
                wrote = await writes[0]
            self.assertEqual((made['committed'], made['reload']), (True, 'RELOADED'))
            self.assertEqual(wrote['status'], 'COMMITTED')
            self.assertEqual(repo.git('rev-parse', 'HEAD~1').strip(), made['commit'])
            self.assertEqual(names(), ['door', 'wedge', 'wedge2', 'wedge3'])
            self.assertIn('the back is occluded', (root / 'evidence/door.json').read_text(encoding='utf-8'))
        finally:
            await runner.cleanup()


if __name__ == '__main__':
    unittest.main()
