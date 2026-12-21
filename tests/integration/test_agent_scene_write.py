"""Build-tier scene writes through the real editor reload and revision revert."""
import asyncio
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import aiohttp
from aiohttp import web
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.scene import DEFERRABLE
from ars.front.agent_terminal.tools.calls import REPLY_FIELDS
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools, WorkerBridge
from ars.front.editor.server import EditorStartup, create_app
from ars.base.records.artifacts import RunContext
from ars.base.project.scene_repo import SceneRepo
from ars.world.robots.library.authoring import publish
from ars.app.runtime.session.process import current_interpreter
from test_multicamera_observation import HEAD, assets, camera_rig
from test_scene_reload import Page, ROOT

sys.path.insert(0, str(ROOT / 'tests' / 'fixtures'))
import scene_rules as rule_fixture


class SceneWriteIntegration(unittest.IsolatedAsyncioTestCase):
    @mock.patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(ROOT)})  # the scene lighting names a catalogue HDR
    async def test_build_scene_validation_reload_and_revert(self):
        ctx = RunContext.create(task_id='agent-scene-write', candidate_commit=HEAD, repository=ROOT)
        assets(ctx)
        pack = publish(ctx.temporary / 'local_robot', 'camera_robot',
                       ET.parse(ctx.temporary / 'source/camera_robot/model.xml').getroot(),
                       json.loads((ctx.temporary / 'semantics.json').read_text()), {'source': 'generated test'})
        scene = rule_fixture.build(ctx.temporary / 'rule_fixture')
        constraints, rules = scene.pop('constraints'), scene.pop('rules')
        scene['bodies'] = [dict(name='scene_anchor', position=[2, 0, .1], half_extents=[.1, .1, .1])]
        root = ctx.temporary / 'scene'
        root.mkdir()
        path = root / 'scene.json'
        path.write_text(json.dumps(scene))
        from ars.base.contracts.scene.repo import git_command
        import subprocess
        def git(*args):
            return subprocess.run([*git_command(root), *args], check=True, capture_output=True, text=True).stdout.strip()
        git('init', '--initial-branch=main')
        git('add', 'scene.json')
        git('-c', 'user.name=ARS test', '-c', 'user.email=test@invalid', 'commit', '-m', 'Initial scene')
        startup = EditorStartup(path, ctx, current_interpreter(), 'cpu', 0, use_cuda_graph=False)
        runner = web.AppRunner(create_app(ROOT / 'src/ars/front/editor/web', startup))
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = startup.port = site._server.sockets[0].getsockname()[1]
        page = None
        try:
            startup.begin()
            async with asyncio.timeout(300):
                while startup.status != 'READY':
                    self.assertNotIn(startup.status, {'FAILED', 'CANCELLED'}, startup.error)
                    await asyncio.sleep(.2)
            async with aiohttp.ClientSession() as http:
                page = await Page(http, port).open()
                self.assertEqual((await page.request('acquire'))['status'], 'ACQUIRED')
                async def control(command):
                    return {} if startup.reloader.holder() is not None else None
                tools = ArsTools(WorkerBridge(startup, control), None)
                async def switch(task):
                    nonlocal page
                    changed = asyncio.create_task(page.next(lambda m: m['type'] == 'scene_changed'))
                    done, _ = await asyncio.wait({task, changed}, return_when=asyncio.FIRST_COMPLETED)
                    if task in done and not changed.done():
                        changed.cancel()
                        await asyncio.gather(changed, return_exceptions=True)
                        self.fail(str(task.result()))
                    await changed
                    await page.ws.close()
                    page = await Page(http, port).open()
                    self.assertEqual((await page.request('acquire'))['status'], 'ACQUIRED')
                    return await task
                async def write(name, arguments, reload=True, render=False, deferred=False):
                    # Evidence sidecars are never read by the worker: such commits keep it (COMMITTED, no reload).
                    # Camera and lighting edits refresh the renderers of the running worker (render path, same worker);
                    # Other edits commit and keep the old scene running (DEFERRED) until a live-scene tool or a
                    # reload:true write reloads; this helper passes reload:true unless the edit is meant to stay pending.
                    previous, running = startup.owner.worker, startup.reloader.commit
                    if name in DEFERRABLE and not deferred and reload:
                        arguments = {**arguments, 'reload': True}
                    reload = reload and not render and not deferred
                    call = tools.call(name, arguments, tags.access(1))
                    text, failed = await (switch(asyncio.create_task(call)) if reload else call)
                    self.assertFalse(failed, text)
                    result = json.loads(text)
                    self.assertEqual(result['status'], 'DEFERRED' if deferred else 'RELOADED' if reload or render else 'COMMITTED')
                    self.assertEqual(tags.untagged(result, {**REPLY_FIELDS, **TOOLS[name].fields}), [])  # as ArsTools.shaped tags it
                    (self.assertIsNot if reload else self.assertIs)(startup.owner.worker, previous)
                    self.assertEqual(startup.reloader.commit, running if deferred else git('rev-parse', 'HEAD'))
                    self.assertEqual(result['commit'], git('rev-parse', 'HEAD'))
                    if render:
                        self.assertEqual((result['to']['commit'], result['carry']['render_only']), (result['commit'], True))
                        self.assertEqual(startup.owner.worker.process.pid, previous.process.pid)
                        self.assertIsNone(startup.owner.worker.process.poll())
                        record = json.loads((Path(previous.ready['access_file']).parent / 'config.json').read_text())
                        self.assertEqual(record['sha256'], startup.owner.revision['config_sha256'])
                        self.assertEqual(result['lease']['state'], 'kept')
                    return result
                robots = [dict(name=name, pack=pack['manifest'], base_pose=dict(position=position),
                               initial_joints={'tilt': angle})
                          for name, position, angle in [('holder', [0, 0, 0], .001), ('opener', [0, 1, 0], -.001)]]
                result = await write('ars_scene_set_robots', {'robots': robots})
                stored = json.loads(path.read_text())['robots']
                self.assertEqual([r['name'] for r in stored], ['holder', 'opener'])
                self.assertNotIn('pack_sha256', stored[0])  # scene robots name their pack; no hash is recorded
                self.assertEqual([r['initial_joints']['tilt'] for r in stored], [.001, -.001])
                cameras = camera_rig()['cameras']
                cameras[1]['mount']['instance'] = 'holder'
                await write('ars_scene_set_cameras', {'cameras': cameras}, render=True)
                await write('ars_scene_set_rules', dict(constraints=constraints, rules=rules))
                await write('ars_scene_set_ground', {'height': -.05})
                self.assertEqual(json.loads(path.read_text())['ground_height'], -.05)
                self.assertIs(json.loads(path.read_text())['implicit_ground'], True)
                text, failed = await tools.call('ars_scene_set_ground', {'height': -.05, 'implicit': False}, tags.access(1))
                self.assertTrue(failed, text)
                self.assertIn('implicit=false needs a reason', text)
                await write('ars_scene_set_ground', {'height': -.05, 'implicit': False, 'reason': 'the slab covers the room'})
                self.assertIs(json.loads(path.read_text())['implicit_ground'], False)
                self.assertIn('(no implicit ground: the slab covers the room)', git('log', '-1', '--format=%s'))
                await write('ars_scene_set_ground', {'height': -.05})
                # Deferred batch: two commits, the old scene keeps running; the next live-scene tool reloads once for both.
                await write('ars_scene_set_ground', {'height': -.04}, deferred=True)
                await write('ars_scene_set_cameras', {'cameras': cameras[:1]}, deferred=True)
                self.assertEqual(len(startup.reloader.deferred['commits']), 2)
                index, previous = startup.owner.index, startup.owner.worker
                text, failed = await switch(asyncio.create_task(tools.call('ars_state', {}, tags.access(1))))
                self.assertFalse(failed, text)
                self.assertEqual((startup.owner.index, startup.reloader.deferred), (index + 1, None))
                self.assertIsNot(startup.owner.worker, previous)
                self.assertEqual(startup.reloader.commit, git('rev-parse', 'HEAD'))  # the live tool saw the new scene
                await write('ars_scene_set_ground', {'height': -.03}, deferred=True)
                await write('ars_scene_set_ground', {'height': -.025})  # reload:true reloads the pending edit with it
                self.assertEqual(startup.owner.index, index + 2)
                stored = json.loads(path.read_text())
                self.assertEqual((stored['ground_height'], len(stored['camera_rig']['cameras'])), (-.025, 1))
                await write('ars_scene_set_cameras', {'cameras': cameras}, render=True)
                # The worker loads the written definition again; an oblique light once failed its ready identity.
                light = dict(type='directional', direction=[-.18, -.68, -1], color=[.96, .98, 1], intensity_lux=7.7)
                lighting = dict(key_light=False, lights=[light], view=dict(tone_mapper='ACES_1_3', exposure_ev=0))
                await write('ars_scene_set_lighting', {'lighting': lighting}, render=True)
                hdr = '${ARS_CATALOGUE_ROOT}/content/environments/small_empty_room_1_2k.hdr'
                await write('ars_scene_set_lighting', {'lighting': dict(lighting, environment=dict(hdr=hdr, multiplier=.35))}, render=True)
                params ={'lid.size': {'level': 'inferred', 'cue': 'frame 19', 'uncertainty_m': .01}}
                await write('ars_scene_write_evidence', dict(object='vessel', kind='params', payload=params), reload=False)
                side = root / 'evidence/vessel.json'
                self.assertEqual(json.loads(side.read_text()), {'object': 'vessel', 'params': params})
                video = dict(level='inferred', cue='video perspective', source='test')
                await write('ars_scene_write_evidence', dict(scope='scene', object='video', kind='camera_evidence', payload=video), reload=False)
                from ars.agent_workflows_verified.checks.video import evidence
                from types import SimpleNamespace
                self.assertEqual(evidence(SimpleNamespace(ws=SimpleNamespace(root=root)), 'video'), {'camera_evidence': video})
                await write('ars_scene_remove_object', {'name': 'scene_anchor'})
                self.assertEqual(json.loads(path.read_text())['bodies'], [])
                head = git('rev-parse', 'HEAD')
                bad_camera = copy.deepcopy(cameras)
                bad_camera[1]['mount']['site'] = 'unknown_link'
                for name, args, message in [
                    ('ars_scene_set_robots', {'robots': [{**robots[0], 'pack': 'missing/manifest.json'}]}, 'cannot read robot pack'),
                    ('ars_scene_set_robots', {'robots': [robots[0], robots[0]]}, 'duplicate'),
                    ('ars_scene_set_cameras', {'cameras': bad_camera}, 'unknown camera instance/site')]:
                    with self.subTest(name=name, message=message):
                        text, failed = await tools.call(name, args)
                        self.assertTrue(failed, text)
                        self.assertIn(message, text)
                        self.assertEqual(git('rev-parse', 'HEAD'), head)
                for tier in (2, 3):
                    for name in ('ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_rules', 'ars_scene_set_ground',
                                 'ars_scene_set_deformables', 'ars_scene_write_evidence'):
                        text, failed = await tools.call(name, {}, tags.access(tier))
                        self.assertTrue(failed)
                        self.assertIn("not available to this session's tier", text)
                # Scene edits use the existing append-only revision revert, not runtime control undo.
                repo = SceneRepo.open(path)
                commits = git('rev-list', result['parent'] + '..HEAD').splitlines()
                for index, commit in enumerate(commits):
                    await asyncio.to_thread(repo.revert, commit, 'test undo')
                    receipt = await switch(asyncio.create_task(startup.reloader.reload('undo-' + str(index), {}, origin='agent')))
                    self.assertEqual(receipt['status'], 'RELOADED', receipt)
                restored = json.loads(path.read_text())
                self.assertEqual(restored, scene)
                self.assertFalse(side.exists())
                soft = dict(name='pad', position=[2, 2, 0], size=[.1, .1, .02], cells=[1, 1, 1], density=60, young=8000,
                            poisson=.25, stiffness_damping=0, particle_radius=.002)
                await write('ars_scene_set_deformables', dict(softs=[soft], substeps=4))
                stored = json.loads(path.read_text())
                self.assertEqual((stored['softs'][0]['name'], stored['fba_coupling']['direction'], stored['substeps']), ('pad', 'two_way', 4))
                await write('ars_scene_set_deformables', dict(softs=[]))
                self.assertEqual(json.loads(path.read_text())['softs'], [])
                await tools.ars_asset_stage('fold.obj', text='v 0 0 0\nv .01 0 0\nv 0 .01 0\nv .01 .01 .004\nf 1 2 3\nf 2 4 3\n')
                row = dict(name='fold', surface='fold.obj', license='generated test', center=[2, 2, .1])
                receipt = await write('ars_scene_set_deformables', dict(softs=[], cloths=[row], contact_stiffness=1000.))
                surface = json.loads(path.read_text())['cloths'][0]['surface']
                self.assertEqual(receipt['cloth_report']['triangles'], 2)
                self.assertTrue(git('ls-files', '--', surface['root'] + '/' + surface['path']))
                await page.ws.close()
        finally:
            if page is not None:
                await page.ws.close()
            await runner.cleanup()


