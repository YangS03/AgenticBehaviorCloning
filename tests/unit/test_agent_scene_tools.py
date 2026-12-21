"""Build-mode agent tools on a fake editor: add / move / remove / set_params -> check -> commit -> stub reload -> receipt,
the failed-reload revert, the lease after an agent reload, approvals and the .agent/ staging limits."""
from ars.base.process.watched import RunResult
import asyncio
from contextlib import asynccontextmanager
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

from ars.base.contracts.checkpoint import CheckpointMode
from ars.front.agent_terminal.tools import scene as scene_tools
from ars.front.agent_terminal.tools.core import LEASE_TEXT, ArsTools, WorkerBridge
from ars.app.evaluation.assets import contract
from ars.world.assets.build.pack import build
from ars.base.project.scene_repo import SceneRepo
from ars.agent_workflows_verified.driver import editor as driver_editor

GIT_ENV = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@x.invalid', 'GIT_COMMITTER_NAME': 't',
           'GIT_COMMITTER_EMAIL': 't@x.invalid'}
# One camera estimate row of video `cameras` evidence: the frame by frame_id only (base.contracts.render.camera_estimates).
ESTIMATE = {'frame_id': 0, 'width': 640, 'height': 480, 'intrinsic_matrix': [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            'camera_to_world_opencv': [[1, 0, 0, 0], [0, 0, 1, -2], [0, -1, 0, 1.4], [0, 0, 0, 1]]}
BOX = {'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [0.3, 0.2, 0.4], 'pos': [0, 0, 0.4]}], 'free': False}
POT = {'kind': 'primitives', 'density': 800, 'geoms': [{'type': 'cylinder', 'size': [0.06, 0.05], 'pos': [0, 0, 0.05],
                                                        'rgba': [0.6, 0.3, 0.2, 1], 'name': 'pot_body'}]}


def git(root, *args):
    return subprocess.run(['git', '-c', f'safe.directory={Path(root).as_posix()}', '-c', 'core.longpaths=true', '-C', str(root), *args], check=True,
                          capture_output=True, text=True, env=GIT_ENV).stdout.strip()


async def in_process_assets(self, *args):
    """The worker-interpreter subprocess, in process and without the Newton load (unit scope)."""
    args = [str(a) for a in args]
    if args[0] == 'pack':
        out, name = Path(args[args.index('--out') + 1]), args[args.index('--name') + 1]
        result = build(out, name, json.loads(Path(args[1]).read_text(encoding='utf-8')))
        result['check'] = contract.check(out, result['entry'], pack=result['pack'], load=False)
        result['ok'] = result['check']['ok']
        return result
    return contract.check(args[1], args[2], pack=args[args.index('--pack') + 1], load=False,
                          initial_joints=json.loads(args[args.index('--initial-joints') + 1]) if '--initial-joints' in args else None)


class StubReloader:
    """P1b's reloader surface: reload(request_id, value, origin) -> ars.scene-reload.v1 receipt; .commit, .deferred."""
    def __init__(self, root, status='RELOADED', lease='regrant'):
        self.root, self.status, self.lease = root, status, lease
        self.calls, self.commit, self.deferred = [], None, None
        self.live = {}  # the frozen live state a write sees (carry snapshot)

    @asynccontextmanager
    async def scene_edit(self):
        yield (self.live, None, None)

    async def reload(self, request_id, value, *, origin, snapshot=None, render_only=False):
        head = git(self.root, 'rev-parse', 'HEAD')
        self.calls.append(dict(request_id=request_id, value=value, origin=origin, head=head, render_only=render_only,
                               scene=json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))))
        if self.status != 'RELOADED':
            return {'schema': 'ars.scene-reload.v1', 'request_id': request_id, 'origin': origin, 'status': self.status,
                    'error': {'code': 'WORKER_FAILED', 'message': 'candidate worker exited', 'diagnostic': None}}
        self.commit, self.deferred = head, None
        return {'schema': 'ars.scene-reload.v1', 'request_id': request_id, 'origin': origin, 'status': 'RELOADED',
                'to': {'index': 1, 'commit': head, 'dirty': False, 'config_sha256': 'c1', 'session_id': 's1'},
                'carry': {'policy': 'unchanged'}, 'timing': {'total_s': 1.5}, 'lease': {'policy': self.lease}}


class Lease:
    def __init__(self):
        self.held = True

    async def __call__(self, command):
        return None if not self.held else {}


def temp_root():
    base = os.environ.get('ARS_TEST_TMP')
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='scene-tools-', dir=base))


class SceneToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # The stub editor owns a disposable scene. Worker lifetimes are exercised in test_stability_watch.
        self.enterContext(patch('ars.base.process.stability.StabilityWatch.changed'))
        self.temp = temp_root()
        self.root = self.temp / 'scene'
        build(self.temp / 'cab', 'cab', BOX)
        self.root.mkdir()
        git(self.root, 'init', '-q')
        git(self.root, 'config', 'core.autocrlf', 'false')  # as rec scene repositories
        for relative in ('cab/cab.xml', 'packs/cab/manifest.json', 'packs/cab/semantics.json', 'evidence/cab.json'):
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_bytes((self.temp / 'cab' / relative).read_bytes())
        report = json.loads((self.temp / 'cab' / 'cab.pack-report.json').read_text(encoding='utf-8'))
        scene = {'objects': [dict(name='cab', pack='packs/cab/manifest.json', pack_sha256=report['pack_sha256'], source_root='.',
                                  position=[0, 0, 0], quaternion=[0, 0, 0, 1])]}
        (self.root / 'scene.json').write_bytes((json.dumps(scene, indent=2) + '\n').encode())
        (self.root / '.recon').mkdir()
        (self.root / '.recon' / 'workspace.json').write_text('{}', encoding='utf-8')
        (self.root / '.gitignore').write_bytes(b'.recon/\n')
        git(self.root, 'add', '-A')
        git(self.root, 'commit', '-q', '-m', 'init')
        self.reloader = StubReloader(self.root)
        self.run_dir = self.temp / 'run'
        self.startup = types.SimpleNamespace(config=self.root / 'scene.json', status='READY', interpreter='python',
                                             context=types.SimpleNamespace(path=self.run_dir, temporary=None), reloader=self.reloader,
                                             checkpoint_mode=CheckpointMode.parse(False),
                                             owner=types.SimpleNamespace(revision={'config_sha256': 'c0'}))
        self.lease = Lease()
        self.asked = []
        self.answer = True

        async def ask(tool, title, detail, arguments):
            self.asked.append((tool, title, detail))
            return self.answer
        self.tools = ArsTools(WorkerBridge(self.startup, self.lease), ask)
        self.patch = patch.object(scene_tools.SceneTools, '_assets', in_process_assets)
        self.patch.start()
        # the worker after the reload: generation, then the contact_overrides read
        self.overrides = []
        self.tools.bridge.state = AsyncMock(return_value={'generation': 3})
        self.tools.bridge.read = AsyncMock(side_effect=lambda kind, command, payload=None:
                                         {'status': 'READY'} if kind == 'render_check' else {'status': 'APPLIED', 'data': self.overrides})

    def tearDown(self):
        self.patch.stop()
        contract.remove_tree(self.temp)

    async def call(self, name, arguments):
        text, failed = await self.tools.call(name, arguments)
        return (text if failed else json.loads(text)), failed

    def log(self):
        return git(self.root, 'log', '--format=%s|%(trailers:key=ARS-Tool,valueonly)').splitlines()

    def events(self):
        path = self.root / '.recon' / 'trajectory.jsonl'
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.is_file() else []

    async def test_failed_carry_export_is_a_tool_error(self):
        from ars.app.runtime.reload.scene_reload import ReloadError
        from ars.front.agent_terminal.session.mcp import answer

        @asynccontextmanager
        async def failing():
            raise ReloadError("CARRY_FAILED", "carry export rejected: carry joint: invalid label")
            yield
        self.reloader.scene_edit = failing
        head = git(self.root, 'rev-parse', 'HEAD')
        text, failed = await self.call('ars_scene_write_records', dict(append='## Build 8\nlead merged\n'))
        self.assertTrue(failed)
        self.assertIn('CARRY_FAILED', text); self.assertIn('invalid label', text)
        reply = await answer(self.tools, {'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call',
                                          'params': {'name': 'ars_scene_write_records', 'arguments': {'append': '- T1'}}}, '')
        self.assertTrue(reply['result']['isError'])
        self.assertIn('CARRY_FAILED', reply['result']['content'][0]['text'])
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')

    async def test_update_parameter_evidence(self):
        write = dict(object='cab', kind='params')
        for args in [dict(payload={'geom.size': 2, 'slider': 1}),
                     dict(mode='update', payload={'slider': 3})]:
            receipt, failed = await self.call('ars_scene_write_evidence', dict(write, **args))
            self.assertFalse(failed, receipt)
        side = json.loads((self.root / 'evidence/cab.json').read_bytes())
        self.assertEqual(side['params'], {'geom.size': 2, 'slider': 3})
        receipt, failed = await self.call('ars_scene_write_evidence', dict(write, payload={'slider': 4}))
        self.assertFalse(failed, receipt)
        self.assertEqual(receipt['removed_keys'], 1)

    async def test_evidence_batch_single_commit_and_physical_identity(self):
        from ars.front.agent_terminal.session.session_log import CALL_RECORD
        before = (self.root / 'scene.json').read_bytes()
        record = {'receipts': []}
        token = CALL_RECORD.set(record)
        try:
            result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', entries=[
                {'kind': 'params', 'payload': {'part*.size': {'level': 'inferred'}}},
                {'kind': 'limitations', 'payload': ['occluded']}]))
            self.assertFalse(failed, result)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))), 300)
            # The first write also adds .agent/ to .gitignore (ensure_gitignore); .gitignore is worker_unread so it never reloads.
            self.assertEqual((result['status'], len(self.reloader.calls)), ('COMMITTED', 0))
            self.assertIn('.agent/', (self.root / '.gitignore').read_text(encoding='utf-8'))
            self.assertEqual((self.root / 'scene.json').read_bytes(), before)
            self.assertEqual(result['evidence']['params']['count'], 1)
            self.assertEqual(len(result['evidence']['params']['sha256_prefix']), 12)
            self.assertEqual(len(record['receipts'][-1]['evidence']['params']['sha256']), 64)
            result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', entries=[
                {'kind': 'field'+str(i), 'payload': []} for i in range(20)]))
            self.assertFalse(failed, result)  # a receipt over 300 characters lists one hash for the write
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))), 300)
            self.assertEqual(result['evidence']['kinds'], 20)
            self.assertEqual(len(self.reloader.calls), 0)
        finally:
            CALL_RECORD.reset(token)
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='params'))
        self.assertTrue(failed, result)
        from ars.base.project.bundle import evidence_identity, evidence_equivalent
        from ars.world.robots.manager import RobotManager
        repo = SceneRepo.open(self.root/'scene.json')
        initial = evidence_identity(repo, repo.head(), self.temp/'identity-before', robot_manager=RobotManager)
        tree = repo.tree()
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='params', payload={}))
        self.assertFalse(failed, result)
        self.assertEqual(initial, evidence_identity(repo, repo.head(), self.temp/'identity-after', robot_manager=RobotManager))
        self.assertTrue(evidence_equivalent(repo, tree, self.temp/'equivalence', robot_manager=RobotManager))
        model = self.root/'cab/cab.xml'
        model.write_bytes(model.read_bytes() + b'\n')
        git(self.root, 'add', 'cab/cab.xml')
        git(self.root, 'commit', '-qm', 'changed dependency')
        self.assertNotEqual(initial, evidence_identity(repo, repo.head(), self.temp/'identity-changed', robot_manager=RobotManager))
        self.assertFalse(evidence_equivalent(repo, tree, self.temp/'changed-equivalence', robot_manager=RobotManager))
        before = (self.root/'scene.json').read_bytes()
        self.reloader.commit = repo.head()
        self.reloader.status = 'FAILED'  # no reload runs, so a failing reload cannot reject a sidecar write
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='params', payload={'changed': {}}))
        self.assertFalse(failed, result)
        self.assertEqual((result['status'], result['commit'], self.reloader.commit), ('COMMITTED', repo.head(), repo.head()))
        self.assertEqual(len(self.reloader.calls), 0)
        self.assertEqual((self.root/'scene.json').read_bytes(), before)
        self.reloader.status = 'RELOADED'

        scene = json.loads((self.root/'scene.json').read_text())
        scene['objects'].append({**scene['objects'][0], 'name': 'fresh'})
        (self.root/'scene.json').write_text(json.dumps(scene))
        git(self.root, 'add', 'scene.json');git(self.root, 'commit', '-qm', 'second entity')
        initial = evidence_identity(repo, repo.head(), self.temp/'first-sidecar-before', robot_manager=RobotManager)
        side = self.root/'evidence/fresh.json'
        side.write_text(json.dumps({'object': 'fresh', 'params': {}}))
        (self.root/'evidence/video.json').write_text(json.dumps({'frames': []}))
        git(self.root, 'add', 'evidence');git(self.root, 'commit', '-qm', 'first provenance')
        self.assertEqual(initial, evidence_identity(repo, repo.head(), self.temp/'first-sidecar-after', robot_manager=RobotManager))
        for index, value in enumerate(({'params': {}}, {'object': 'other', 'params': {}})):
            side.write_text(json.dumps(value))
            git(self.root, 'add', 'evidence/fresh.json');git(self.root, 'commit', '-qm', 'invalid identity')
            with self.assertRaisesRegex(ValueError, 'identity'):
                evidence_identity(repo, repo.head(), self.temp/f'invalid-identity-{index}', robot_manager=RobotManager)
        side.write_text(json.dumps({'object': 'fresh', 'params': {}, 'unknown_field': True}))
        git(self.root, 'add', 'evidence/fresh.json');git(self.root, 'commit', '-qm', 'non provenance change')
        self.assertNotEqual(initial, evidence_identity(repo, repo.head(), self.temp/'non-provenance', robot_manager=RobotManager))

        import shutil
        ignored = self.root/'.agent/assembled'
        shutil.copytree(self.temp/'cab', ignored)
        scene = json.loads((self.root/'scene.json').read_text())
        scene['objects'][0]['pack'] = str(ignored/'packs/cab/manifest.json')
        scene['objects'][0]['source_root'] = str(ignored)
        (self.root/'scene.json').write_text(json.dumps(scene))
        git(self.root, 'add', 'scene.json');git(self.root, 'commit', '-qm', 'declared ignored source')
        self.assertTrue(git(self.root, 'check-ignore', str(ignored/'packs/cab/manifest.json')))
        # No commit holds a git-ignored source: the sealed and the live read refuse it alike, naming the field.
        with self.assertRaisesRegex(ValueError, r"objects\[0\]\.pack '.*' is not in commit"):
            evidence_identity(repo, repo.head(), self.temp/'ignored-archive', robot_manager=RobotManager)
        with self.assertRaisesRegex(ValueError, r"objects\[0\]\.pack '.*' is inside the scene repository .* git-ignored"):
            evidence_identity(repo, repo.head(), self.temp/'ignored-live', live_sources=True, robot_manager=RobotManager)
        with self.assertRaisesRegex(ValueError, 'is not in commit'):
            evidence_equivalent(repo, repo.tree(), self.temp/'ignored-history', robot_manager=RobotManager)

    async def test_records_only_commits_skip_the_reload(self):
        """Files the worker never reads (sidecars, log.md, evidence/final/, exceptions) commit without a reload; the running
        revision moves to that commit, so the next physical edit still reloads from it."""
        self.assertEqual([scene_tools.worker_unread(n) for n in (
            '.gitignore', 'log.md', 'evidence/exceptions.json', 'evidence/final/still.png', 'evidence/cab.json', 'evidence/video.json')], [True] * 6)
        self.assertEqual([scene_tools.worker_unread(n) for n in (
            'scene.json', 'evidence/look/cab.json', 'evidence/look/cab.png', 'evidence/blender/cab.py', 'cab/cab.xml',
            'packs/cab/manifest.json', 'evidence/cab.png', 'evidence.json')], [False] * 8)
        (self.root / '.gitignore').write_bytes(b'.recon/\n.agent/\n')  # as after the first write (ensure_gitignore)
        git(self.root, 'commit', '-qam', 'ignore .agent/')
        staged = SceneRepo.open(self.root / 'scene.json').prepare_agent_dir()
        (staged / 'log.md').write_text('# Reconstruction log\n', encoding='utf-8')
        (staged / 'still.png').write_bytes(b'png')
        for name, arguments in [
                ('ars_scene_write_evidence', dict(object='cab', kind='limitations', payload=['occluded'])),
                ('ars_scene_write_records', dict(files={'log.md': 'log.md', 'evidence/final/still.png': 'still.png'}))]:
            with self.subTest(name):
                base = git(self.root, 'rev-parse', 'HEAD')
                result, failed = await self.call(name, arguments)
                self.assertFalse(failed, result)
                head = git(self.root, 'rev-parse', 'HEAD')
                self.assertEqual((result['status'], result['commit'], result.get('parent', base)), ('COMMITTED', head, base))
                self.assertEqual((self.reloader.calls, self.reloader.commit), ([], head))
                if 'lease' in result:
                    self.assertEqual(result['lease'], {'policy': 'kept', 'state': 'kept'})
                self.assertEqual((self.events()[-1]['status'], self.events()[-1]['gate']['reload']), ('ok', 'not needed'))
        result, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0], 'reload': True})
        self.assertFalse(failed, result)
        self.assertEqual((result['status'], len(self.reloader.calls)), ('RELOADED', 1))

    async def test_image_save_to_paths_hashes_and_multiple_cameras(self):
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.core import McpContent
        import hashlib
        raw = b'image bytes'
        content = McpContent([{'type': 'image', 'data': base64.b64encode(raw).decode(), 'mimeType': 'image/png'}])
        args = dict(position=[1, 0, 1], target=[0, 0, 0])
        with patch.object(self.tools, '_look', new=AsyncMock(return_value=content)) as look:
            result, failed = await self.call('ars_view_render', dict(**args, save_to='shots/view.png'))
            self.assertFalse(failed, result)
            self.assertEqual(set(result), {'path', 'sha256'})
            self.assertEqual(result['sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual((self.root/'.agent'/result['path']).read_bytes(), raw)
            for bad in ('../escape.png', '/tmp/escape.png', 'C:/escape.png', 'shots/../../escape.png', '.git/x.png', '.agent/.x/y.png'):
                result, failed = await self.call('ars_view_render', dict(**args, save_to=bad))
                self.assertTrue(failed, result)
                self.assertIn('e.g. .agent/views/top.png', result)
            # packaging-clamshells-hand-r1: `.agent/...` (the write_records scratch folder) was refused as outside the
            # workspace, after a 27 s render; it is allowed, and a refused path (an existing file) costs no render.
            result, failed = await self.call('ars_view_render', dict(**args, save_to='.agent/views/top.png'))
            self.assertFalse(failed, result)
            self.assertEqual(result['path'], '.agent/views/top.png')
            self.assertEqual((self.root / '.agent/views/top.png').read_bytes(), raw)
            for taken in ('.agent/views/top.png', 'shots/view.png'):
                result, failed = await self.call('ars_view_render', dict(**args, save_to=taken))
                self.assertTrue(failed, result)
                self.assertIn('already exists', result)
            self.assertEqual(look.call_count, 2)
        rows = [dict(camera='left', raw=raw, mime='image/png'), dict(camera='right', raw=b'second', mime='image/png')]
        with patch.object(self.tools.bridge, 'manifest', return_value={'designated_cameras': ['left', 'right']}), \
             patch.object(self.tools.bridge, 'designated_cameras', new=AsyncMock(return_value=rows)):
            result, failed = await self.call('ars_camera_capture', {'save_to': 'shots/cameras.png'})
            self.assertFalse(failed, result)
            self.assertEqual([f['path'] for f in result['files']], ['shots/cameras-000.png', 'shots/cameras-001.png'])
            self.assertEqual(len({f['sha256'] for f in result['files']}), 2)

    async def test_scene_video_evidence_preserves_fields_and_object_contract(self):
        for kind, payload in [('indexes', [{'path': '.recon/video/index.json', 'sha256': 'a' * 64}]),
                              ('camera_evidence', {'level': 'inferred', 'cue': 'perspective'})]:
            result, failed = await self.call('ars_scene_write_evidence',
                                             dict(scope='scene', object='video', kind=kind, payload=payload))
            self.assertFalse(failed, result)
            self.assertEqual(result['status'], 'COMMITTED')  # .gitignore (.agent/) is worker_unread: no reload
            self.assertEqual(result['commit'], git(self.root, 'rev-parse', 'HEAD'))
        data = json.loads((self.root / 'evidence/video.json').read_text())
        self.assertEqual(set(data), {'indexes', 'camera_evidence'})
        before = json.loads((self.root / 'evidence/cab.json').read_text())
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='limitations', payload=['occluded']))
        self.assertFalse(failed, result)
        self.assertEqual(json.loads((self.root / 'evidence/cab.json').read_text()), {**before, 'limitations': ['occluded']})

    async def test_replay_refuses_frozen_video_and_mask_writes(self):
        video, mask = self.root/'evidence/video.json', self.root/'evidence/final/mask.png'
        self.tools.frozen_replay_paths = frozenset((video.resolve(), mask.resolve()))
        staged = SceneRepo.open(self.root/'scene.json').prepare_agent_dir()/'replacement.png'
        staged.write_bytes(b'new')
        before = git(self.root, 'rev-parse', 'HEAD')
        for tool, args, path in [
                ('ars_scene_write_evidence', dict(scope='scene', object='video', kind='comparisons', payload=[]), video),
                ('ars_scene_write_records', dict(files={'evidence/final/mask.png': staged.name}), mask)]:
            message, failed = await self.call(tool, args)
            self.assertTrue(failed, message)
            self.assertIn(f'{path} is frozen by a recorded replay trial', message)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), before)
        self.assertEqual(self.reloader.calls, [])

    async def test_video_scope_rejections_do_not_commit_or_reload(self):
        before = git(self.root, 'rev-parse', 'HEAD')
        for args in [dict(object='video'), dict(scope='scene', object='cab'),
                     dict(scope='scene', object='../video'), dict(scope='scene', object='video', kind='arbitrary'),
                     dict(scope='invalid', object='video'), dict(scope='scene', object='video', kind='object')]:
            result, failed = await self.call('ars_scene_write_evidence', {'kind': 'frames', 'payload': [], **args})
            self.assertTrue(failed, result)
            self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), before)
        self.assertEqual(self.reloader.calls, [])
        self.assertFalse((self.root / 'evidence/video.json').exists())

    async def test_video_entity_and_sidecar_scope_collisions(self):
        path = self.root / 'evidence/video.json'
        for scene_entity, sidecar, scope in [(False, {'object': 'video'}, 'scene'),
                                             (True, {'frames': []}, 'scene'), (True, {'frames': []}, 'object')]:
            data = json.loads((self.root / 'scene.json').read_text())
            data['bodies'] = [dict(name='video', position=[0, 0, 0], half_extents=[.1, .1, .1])] if scene_entity else []
            (self.root / 'scene.json').write_text(json.dumps(data))
            path.write_text(json.dumps(sidecar))
            git(self.root, 'add', '-A')
            git(self.root, 'commit', '--allow-empty', '-m', 'collision fixture')
            before = git(self.root, 'rev-parse', 'HEAD')
            result, failed = await self.call('ars_scene_write_evidence', dict(scope=scope, object='video', kind='frames', payload=[1]))
            self.assertTrue(failed, result)
            self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), before)
            self.assertEqual(json.loads(path.read_text()), sidecar)
        self.assertEqual(self.reloader.calls, [])

    def ignore_agent_dir(self):
        """The .gitignore line the first tool commit adds, committed beforehand so identities compare the write alone."""
        SceneRepo.open(self.root / 'scene.json').ensure_gitignore()
        git(self.root, 'commit', '-qam', 'ignore .agent/')
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')

    async def test_long_evidence_receipt_lists_one_hash(self):
        """63 failures: 'evidence receipt would exceed 300 characters' refused valid batches; the receipt now shrinks."""
        entries = [{'kind': 'indexes', 'payload': [{'path': '.recon/video/' + 'a' * 64 + '/index.json', 'sha256': 'b' * 64}]},
                   {'kind': 'cameras', 'payload': {'frames': [ESTIMATE]}},
                   {'kind': 'frames', 'payload': [{'frame': 0, 'sha256': 'd' * 64, 't_s': 0, 'usage': 'modeling',
                                                   'visible': ['cab'], 'excluded': {}}]},
                   {'kind': 'correspondences', 'payload': []},
                   {'kind': 'scale', 'payload': [{'source': 'cabinet width prior', 'known_m': .6, 'modeled_m': .6,
                                                  'level': 'inferred', 'cue': 'front edges', 'uncertainty_m': .02}]},
                   {'kind': 'camera_evidence', 'payload': {'level': 'inferred', 'cue': 'perspective', 'source': 'evt-1'}},
                   {'kind': 'embodiment', 'payload': {'human': {'excluded': True, 'cue': 'person removed'}}}]
        result, failed = await self.call('ars_scene_write_evidence', dict(object='video', scope='scene', entries=entries))
        self.assertFalse(failed, result)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))), 300)
        self.assertEqual((result['evidence']['kinds'], len(result['evidence']['sha256_prefix'])), (7, 12))
        data = json.loads((self.root / 'evidence/video.json').read_text())
        self.assertEqual(set(data), {e['kind'] for e in entries})

    async def test_video_scope_refusals_name_the_accepted_kinds(self):
        """26 failures: 'scene scope only supports documented video evidence fields' named no field; 6 more were task
        evidence sent as an entity ('unknown scene entity task')."""
        from ars.base.contracts.scene.repo import VIDEO_EVIDENCE_FIELDS
        before = git(self.root, 'rev-parse', 'HEAD')
        cases = [(dict(object='video', scope='scene', entries=[{'kind': 'scale', 'payload': []},
                                                             {'kind': 'limitations', 'payload': ['no holdout']}]),
                  "evidence/video.json has no field 'limitations'"),
                 (dict(object='task', scope='scene', entries=[{'kind': 'plan', 'payload': {'plan_id': 'x'}},
                                                            {'kind': 'rule_reasons', 'payload': {}}]),
                  "scope scene writes only object video"),
                 (dict(object='task', kind='plan', payload={'plan_id': 'x'}), "unknown scene entity 'task' (task evidence")]
        for args, problem in cases:
            message, failed = await self.call('ars_scene_write_evidence', args)
            self.assertTrue(failed, message)
            self.assertIn(problem, message)
            for text in (*VIDEO_EVIDENCE_FIELDS, '<run_dir>/inputs/task.json', 'Example: {', 'refs/scene.md#object-sidecars'):
                self.assertIn(text, message)
        self.assertIn('entities: cab', message)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), before)

    async def test_contacts_round_trip_into_the_contact_checkers(self):
        from ars.agent_workflows_verified.flows.human2sim.checks import card, contacts
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager
        repo = SceneRepo.open(self.root / 'scene.json')
        self.ignore_agent_dir()
        before = evidence_identity(repo, repo.head(), self.temp / 'identity-before', robot_manager=RobotManager)
        rows = [{'id': 'c1', 'frames': [40, 60], 'hand': 'right', 'object': 'cab', 'change': 'door opened',
                 'relation': 'other'}]
        result, failed = await self.call('ars_scene_write_evidence', dict(object='video', scope='scene', kind='contacts',
                                                                         payload=rows))
        self.assertFalse(failed, result)
        self.assertEqual(card._load(self.root)[1], rows)
        report = contacts.coverage(card._load(self.root)[1], None, json.loads((self.root / 'scene.json').read_text()))
        self.assertEqual((report['contacts'], report['missing_objects']), (1, []))
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'identity-after', robot_manager=RobotManager), before)

    async def test_identical_rewrite_is_unchanged(self):
        """3 failures: 'the edit changes nothing' for a retried write."""
        args = dict(object='cab', kind='limitations', payload=['back occluded'])
        result, failed = await self.call('ars_scene_write_evidence', args)
        self.assertFalse(failed, result)
        head = git(self.root, 'rev-parse', 'HEAD')
        result, failed = await self.call('ars_scene_write_evidence', args)
        self.assertFalse(failed, result)
        self.assertEqual((result['status'], result['commit']), ('UNCHANGED', head))
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

    async def test_write_after_a_records_only_commit_outside_the_tools(self):
        """2 failures: 'HEAD is not the running revision' after a log.md commit (rec note); physics commits still refuse."""
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        (self.root / 'log.md').write_text('# Reconstruction log\n', encoding='utf-8')
        git(self.root, 'add', 'log.md')
        git(self.root, 'commit', '-qm', 'rec note')
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='limitations', payload=['a']))
        self.assertFalse(failed, result)
        model = self.root / 'cab/cab.xml'
        model.write_bytes(model.read_bytes() + b'\n')
        git(self.root, 'commit', '-qam', 'model edit')
        message, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='limitations', payload=['b']))
        self.assertTrue(failed, message)
        self.assertIn('not the running revision', message)
        self.assertIn('nothing was written', message)

    async def test_write_waits_for_a_writer_still_reloading(self):
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        repo = SceneRepo.open(self.root / 'scene.json')
        held = repo.lock(5.)
        held.__enter__()  # the other writer: committed a model edit, its reload not done yet
        model = self.root / 'cab/cab.xml'
        model.write_bytes(model.read_bytes() + b'\n')
        git(self.root, 'commit', '-qam', 'model edit')
        async def reloaded():
            await asyncio.sleep(.3)
            self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
            held.__exit__(None, None, None)
        finishing = asyncio.create_task(reloaded())
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='limitations', payload=['a']))
        await finishing
        self.assertFalse(failed, result)

    async def test_evidence_files_outside_the_scene_are_copied_in(self):
        """GEN-06 at seal: evidence named files outside the scene or in .agent/ (absolute, ../, .agent/ paths)."""
        import hashlib
        from ars.base.contracts.scene.repo import package_errors
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager
        repo = SceneRepo.open(self.root / 'scene.json')
        self.ignore_agent_dir()
        before = evidence_identity(repo, repo.head(), self.temp / 'identity-before', robot_manager=RobotManager)
        outside = self.temp / 'checks'
        outside.mkdir()
        (outside / 'f0.png').write_bytes(b'frame')
        cameras = outside / 'recovered_cameras.json'
        cameras.write_text(json.dumps({'frames': [dict(ESTIMATE, file='f0.png'), {'frame_id': 3, 'file': 'f3.png',
                                                  'intrinsic_matrix': None, 'camera_to_world_opencv': None}]}))
        frame = {'frame': 0, 'sha256': 'd' * 64, 't_s': 0, 'usage': 'modeling', 'visible': [], 'excluded': {}}
        mask = repo.prepare_agent_dir() / 'masks' / '100166_cab.png'
        mask.parent.mkdir()
        mask.write_bytes(b'mask')
        digest = hashlib.sha256(b'mask').hexdigest()
        index = {'path': '.recon/video/' + 'a' * 64 + '/index.json', 'sha256': 'b' * 64}
        result, failed = await self.call('ars_scene_write_evidence', dict(object='video', scope='scene', entries=[
            {'kind': 'cameras', 'payload': {'path': '../checks/recovered_cameras.json'}},
            {'kind': 'frames', 'payload': [frame]},
            {'kind': 'indexes', 'payload': [index]},
            {'kind': 'comparisons', 'payload': [{'frame': 100166, 'object': 'cab', 'mask': {
                'path': str(mask), 'sha256': digest, 'level': 'inferred', 'cue': 'traced'}}]}]))
        self.assertFalse(failed, result)
        self.assertEqual(result['copied'], 2)
        data = json.loads((self.root / 'evidence/video.json').read_text())
        self.assertRegex(data['cameras']['path'], r'^evidence/files/[0-9a-f]{16}/cameras\.json$')
        stored = (self.root / data['cameras']['path']).read_bytes()
        self.assertEqual(data['cameras']['sha256'], hashlib.sha256(stored).hexdigest())
        self.assertEqual(json.loads(stored), {'frames': [ESTIMATE]})
        self.assertFalse((self.root / data['cameras']['path']).with_name('f0.png').exists())
        self.assertEqual(data['comparisons'][0]['mask']['path'], f'evidence/files/{digest[:16]}/100166_cab.png')
        self.assertEqual(data['indexes'], [index])  # seal restores .recon/video/ references by hash
        files = git(self.root, 'ls-files').splitlines()
        self.assertEqual([e for e in package_errors(self.root, repo.scene(), files) if 'evidence/video.json' in e and 'files' in e], [])
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'identity-after', robot_manager=RobotManager), before)
        head = git(self.root, 'rev-parse', 'HEAD')
        for payload, problem in [({'path': str(self.temp / 'missing.json')}, 'cannot read'),
                                 ({'path': str(cameras), 'sha256': 'e' * 64}, 'not the given ' + 'e' * 64),
                                 ({'frames': [dict(ESTIMATE, frame_id=7)]}, 'frame_ids [7] name no evidence/video.json frames row'),
                                 ({'frames': [dict(ESTIMATE, width=0)]}, 'width and height must be positive'),
                                 ({'frames': [{'frame_id': 0}]}, 'no row has an estimate')]:
            message, failed = await self.call('ars_scene_write_evidence', dict(object='video', scope='scene', kind='cameras',
                                                                              payload=payload))
            self.assertTrue(failed, message)
            self.assertIn(problem, message)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)
        # Rewriting a field removes the copy only it cited, in the same commit; copies other fields cite stay.
        old = Path(data['cameras']['path']).parent.as_posix()
        cameras.write_text(json.dumps({'frames': [dict(ESTIMATE, width=1280)]}))
        result, failed = await self.call('ars_scene_write_evidence', dict(object='video', scope='scene', kind='cameras',
                                                                          payload={'path': str(cameras)}))
        self.assertFalse(failed, result)
        files = git(self.root, 'ls-files').splitlines()
        self.assertFalse([name for name in files if name.startswith(old + '/')])
        self.assertIn(f'evidence/files/{digest[:16]}/100166_cab.png', files)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')

    async def test_records_take_absolute_sources_and_explain_destinations(self):
        """write_records: 3 failures 'paths are relative to .agent/' for absolute sources, 1 for a nested destination."""
        agent = SceneRepo.open(self.root / 'scene.json').prepare_agent_dir()
        (agent / 'still.png').write_bytes(b'still')
        render = self.temp / 'run' / 'final.mp4'
        render.parent.mkdir()
        render.write_bytes(b'video')
        result, failed = await self.call('ars_scene_write_records', dict(files={
            'evidence/final/final.mp4': str(render), 'evidence/final/still.png': str(agent / 'still.png')}))
        self.assertFalse(failed, result)
        self.assertEqual((self.root / 'evidence/final/final.mp4').read_bytes(), b'video')
        head = git(self.root, 'rev-parse', 'HEAD')
        result, failed = await self.call('ars_scene_write_records', dict(files={'evidence/final/still.png': 'still.png'}))
        self.assertEqual((failed, result['status'], result['commit']), (False, 'UNCHANGED', head))
        before = (self.root / 'log.md').read_text(encoding='utf-8') if (self.root / 'log.md').is_file() else ''
        result, failed = await self.call('ars_scene_write_records', dict(append='- T1: one line'))
        self.assertFalse(failed, result)
        self.assertTrue((self.root / 'log.md').read_text(encoding='utf-8').endswith('- T1: one line\n'))
        self.assertTrue((self.root / 'log.md').read_text(encoding='utf-8').startswith(before))
        result, failed = await self.call('ars_scene_write_records', dict(files={'evidence/final/still2.png': '.agent/still.png'}))
        self.assertFalse(failed, result)  # a source that names the .agent/ folder again
        message, failed = await self.call('ars_scene_write_records', dict(files={'evidence/final/videos/ego.mp4': str(render)}))
        self.assertTrue(failed, message)
        # A stills summary committed without its video names no uncommitted path (the seal render is the final video).
        (agent / 'look.mp4.json').write_text(json.dumps(dict(
            schema='ars.recording-video.v1', video=str(agent / 'look.mp4'), video_sha256='0' * 64,
            samples=str(render), samples_sha256='1' * 64, stills=[])), encoding='utf-8')
        result, failed = await self.call('ars_scene_write_records', dict(files={'evidence/final/look.mp4.json': 'look.mp4.json'}))
        self.assertFalse(failed, result)
        summary = json.loads((self.root / 'evidence/final/look.mp4.json').read_text(encoding='utf-8'))
        self.assertEqual((summary['video'], summary['samples'], summary['video_sha256']), (None, None, '0' * 64))
        head = git(self.root, 'rev-parse', 'HEAD')
        # The agent's rendered docs name, which ars_docs_read reads (DROID PANDA-07: a repository path was named).
        for text in ('one file name, no folders', 'Example: {"files"', 'See refs/scene.md#object-sidecars (ars_docs_read)'):
            self.assertIn(text, message)
        outside = self.temp / 'outside.mp4'
        outside.write_bytes(b'secret')
        msg, failed = await self.call('ars_scene_write_records', dict(files={'evidence/final/secret.mp4': str(outside)}))
        self.assertTrue(failed, msg)
        self.assertIn('resolves outside .agent/ and the run records directory', msg)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

    async def test_add_object_commits_reloads_and_regrants_the_lease(self):
        result, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8], 'reload': True})
        self.assertFalse(failed, result)
        self.assertEqual(result['status'], 'RELOADED')
        self.assertEqual(result['lease'], {'policy': 'regrant', 'state': 'regranted'})
        self.assertEqual(self.asked, [])
        call = self.reloader.calls[0]
        self.assertEqual((call['origin'], call['value']), ('agent', {'carry': 'unchanged', 'expected_config_sha256': 'c0'}))
        self.assertEqual(call['head'], result['commit'])  # the reload sees the committed tree
        pot = next(o for o in call['scene']['objects'] if o['name'] == 'pot')
        self.assertEqual((pot['position'], pot['source_root'], pot['pack']), ([0, 0, 0.8], '.', 'packs/pot/manifest.json'))
        tracked = set(git(self.root, 'ls-files').splitlines())
        self.assertTrue({'pot/pot.xml', 'packs/pot/manifest.json', 'packs/pot/semantics.json', 'evidence/pot.json'} <= tracked)
        self.assertFalse(any(p.startswith('.agent') or p.endswith('pack-report.json') for p in tracked))
        self.assertIn('.agent/', (self.root / '.gitignore').read_text(encoding='utf-8'))
        self.assertEqual(self.log()[0], 'ars: add object pot|ars_scene_add_object')
        trailers = git(self.root, 'log', '-1', '--format=%(trailers:only,unfold)')
        self.assertIn('ARS-Parent-Config: c0', trailers)
        self.assertIn(f"ARS-Request: {call['request_id']}", trailers)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        self.assertEqual([(e['kind'], e['status'], e['commit']) for e in self.events()], [('edit', 'ok', result['commit'])])
        # The manifest hash in scene.json matches the committed bytes (pack_sha256 contract).
        import hashlib
        self.assertEqual(pot['pack_sha256'], hashlib.sha256((self.root / 'packs/pot/manifest.json').read_bytes()).hexdigest())

    async def test_object_writes_report_contact_overrides(self):
        own = dict(condim=4, friction=[0.9, 0.02, 0.0001], solref=[0.02, 1], solimp=[0.9, 0.95, 0.001, 0.5, 2])
        pad = dict(condim=3, friction=[0.7, 0.005, 0.0001], solref=[0.004, 1], solimp=[0.9, 0.95, 0.001, 0.5, 2])
        mine = dict(shape='pot/pot/worldbody/pot/pot_body', own=own, applied=pad, by=['grip/pad (priority 1)'])
        self.overrides = [mine, dict(shape='potato/x', own=own, applied=pad, by=['grip/pad (priority 1)'])]
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8], 'reload': True})
        self.assertFalse(failed, added)
        self.assertEqual(added['contact_overrides'], [mine])
        command = self.tools.bridge.read.call_args.args[1]
        self.assertEqual((command['name'], command['generation']), ('contact_overrides', 3))
        changed, _ = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.friction': '0.9 0.02 0.0001'}, 'reload': True})
        self.assertEqual(changed['contact_overrides'], [mine])
        self.overrides = []
        moved, _ = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.size': '0.07 0.05'}, 'reload': True})
        self.assertNotIn('contact_overrides', moved)

    async def test_move_set_params_remove_and_diff(self):
        await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        moved, failed = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]})
        self.assertFalse(failed, moved)
        diff, _ = await self.call('ars_scene_diff', {})
        self.assertEqual([m['name'] for m in diff['moved']], ['pot'])
        changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.size': '0.07 0.05'}})
        self.assertFalse(failed, changed)
        diff, _ = await self.call('ars_scene_diff', {})
        self.assertEqual(diff['params'], [dict(entity='pot', param='pot_body.size', before='0.06 0.05', after='0.07 0.05')])
        side = json.loads((self.root / 'evidence' / 'pot.json').read_text(encoding='utf-8'))
        self.assertEqual(side['params']['pot_body.size']['value'], '0.07 0.05')
        removed, failed = await self.call('ars_scene_remove_object', {'name': 'pot'})
        self.assertFalse(failed, removed)
        tracked = git(self.root, 'ls-files')
        self.assertNotIn('pot/', tracked)
        self.assertNotIn('packs/pot', tracked)
        self.assertNotIn('evidence/pot.json', tracked)
        self.assertIn('cab/cab.xml', tracked)
        revisions, _ = await self.call('ars_scene_revisions', {})
        self.assertEqual([r['tool'] for r in revisions['revisions'][:4]],
                         ['ars_scene_remove_object', 'ars_scene_set_params', 'ars_scene_move_object', 'ars_scene_add_object'])
        self.assertEqual(revisions['running'], revisions['head'])
        self.assertEqual(self.asked, [])

    async def test_set_params_restitution_writes_the_object_entry(self):
        await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        entry = lambda: next(o for o in json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))['objects']
                             if o['name'] == 'pot')
        changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'restitution': '0.7'}})
        self.assertFalse(failed, changed)
        self.assertEqual(entry()['restitution'], .7)
        changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.size': '0.07 0.05'}})
        self.assertFalse(failed, changed)
        self.assertEqual(entry()['restitution'], .7)  # other edits keep it
        _, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'restitution': 'high'}})
        self.assertTrue(failed)

    async def test_failed_reload_reverts_and_keeps_the_old_scene(self):
        base_tree = git(self.root, 'rev-parse', 'HEAD^{tree}')
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        self.reloader.status = 'FAILED'
        text, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8], 'reload': True})
        self.assertTrue(failed)
        error = json.loads(text)
        self.assertEqual((error['status'], error['error']['code']), ('FAILED', 'WORKER_FAILED'))
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD^{tree}'), base_tree)  # HEAD tree is the running tree again
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        log = self.log()
        self.assertTrue(log[0].startswith('Revert ARS edit'))
        self.assertEqual(log[1], 'ars: add object pot|ars_scene_add_object')
        rows = (await self.call('ars_scene_revisions', {}))[0]['revisions']
        self.assertEqual([r['gate'] for r in rows[:2]], ['revert', 'rejected'])
        self.assertEqual([e['status'] for e in self.events()], ['rejected'])
        # The next edit works on top of the revert.
        self.reloader.status = 'RELOADED'
        result, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8], 'reload': True})
        self.assertFalse(failed, result)

    def replayed_tree(self, base):
        """The tree rec replay rebuilds: base plus the patch of every 'ok' event, in order."""
        clone = self.temp / ('replay-' + base[:8])
        subprocess.run(['git', 'clone', '-q', str(self.root), str(clone)], check=True, capture_output=True, env=GIT_ENV)
        git(clone, 'checkout', '-q', base)
        for event in self.events():
            if event['status'] == 'ok':
                git(clone, 'apply', '--binary', str(self.root / '.recon' / 'blobs' / event['blob_refs']['patch']))
        git(clone, 'add', '-A')
        return git(clone, 'write-tree')

    async def test_object_batch_replace_remove_and_replay(self):
        from ars.agent_workflows_verified.scene_tools import rec
        from ars.agent_workflows_verified.checks.static import check_revision
        from r2s_support import Sandbox, run_modules

        box = Sandbox()
        self.addCleanup(box.cleanup)
        self.root = self.reloader.root = box.init()
        self.startup.config = self.root / 'scene.json'
        rows = [dict(name='left', spec=BOX, position=[0, 0, 0]), dict(name='right', spec=BOX, position=[1, 0, 0])]
        result, failed = await self.call('ars_scene_add_object', dict(objects=rows))
        self.assertFalse(failed, result)
        self.assertEqual(self.reloader.deferred['commits'], [result['commit']])
        self.assertEqual(len(self.events()), 2)  # init and one combined patch
        await self.call('ars_scene_write_records', dict(append='## Understanding\nscene\n## Build 1\nboxes\n'))
        rows[0] = dict(rows[0], spec=POT, quaternion=[0, 0, 2, 2])
        rows[1] = dict(rows[1], position=[2, 0, 0])
        added, failed = await self.call('ars_scene_add_object', dict(objects=rows, replace=True))
        self.assertFalse(failed, added)
        subject = git(self.root, 'show', '-s', '--format=%h %s', added['commit'])
        self.assertEqual(added['GEN-07']['problems'], [f'missing ## Build 2 entry ({subject})'])
        ctx, _ = run_modules(self.root)
        names = ['left', 'right']
        self.assertEqual(rec.changed_objects(ctx.ws, added['parent'], added['commit']), names)
        history = [v for v in check_revision(ctx, self.events()) if v['id'] == 'FRM-03']
        self.assertEqual([(v['target'], v['verdict']) for v in history], [(n, 'pass') for n in names])
        tree = git(self.root, 'rev-parse', 'HEAD^{tree}')
        removed, failed = await self.call('ars_scene_remove_object', dict(names=names))
        self.assertFalse(failed, removed)
        self.assertEqual(removed['parent'], added['commit'])
        for name in names:
            for path in (name, f'packs/{name}', f'evidence/{name}.json'):
                self.assertFalse((self.root / path).exists())
        for row in rows:
            result, failed = await self.call('ars_scene_add_object', row)
            self.assertFalse(failed, result)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD^{tree}'), tree)
        report = rec.replay(ctx.ws, box.root / 'replay')
        self.assertEqual(report['status'], 'IDENTICAL', report)

    async def test_object_batch_checks_overlap_and_report_all_failures(self):
        base = git(self.root, 'rev-parse', 'HEAD')
        both = asyncio.Event()
        started = []

        async def build(repo, name, spec, checked=None):
            started.append(name)
            if len(started) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 2)
            if name == 'cab':
                raise scene_tools.ToolError('broken mesh')
            return None, dict(ok=False, check=dict(errors=['invalid inertia'])), {}

        rows = [dict(name=n, spec=BOX, position=[0, 0, 0]) for n in ('cab', 'pot')]
        with patch.object(self.tools, '_build', build), patch.object(os, 'cpu_count', return_value=2):
            text, failed = await self.call('ars_scene_add_object', dict(objects=rows, replace=True))
        self.assertTrue(failed)
        self.assertIn('cab: broken mesh', text)
        self.assertRegex(text, 'pot: .*invalid inertia')
        self.assertEqual((git(self.root, 'rev-parse', 'HEAD'), git(self.root, 'status', '--porcelain')), (base, ''))
        self.assertEqual((self.asked, self.events(), self.reloader.deferred), ([], [], None))

    async def test_deferred_batch_reloads_once(self):
        base = git(self.root, 'rev-parse', 'HEAD')
        self.reloader.commit = base
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        self.assertFalse(failed, added)
        moved, failed = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]})
        self.assertFalse(failed, moved)
        self.assertEqual(([added['status'], moved['status']], self.reloader.calls), (['DEFERRED', 'DEFERRED'], []))
        self.assertEqual(self.reloader.deferred['commits'], [added['commit'], moved['commit']])
        self.assertEqual(self.reloader.commit, base)  # the old scene keeps running
        changed, failed = await self.call('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.size': '0.07 0.05'}, 'reload': True})
        self.assertFalse(failed, changed)
        self.assertEqual((changed['status'], len(self.reloader.calls), self.reloader.deferred), ('RELOADED', 1, None))
        call = self.reloader.calls[0]
        self.assertEqual((call['head'], call['render_only']), (changed['commit'], False))
        pot = next(o for o in call['scene']['objects'] if o['name'] == 'pot')
        self.assertEqual(pot['position'], [0.1, 0, 0.8])
        self.assertEqual([(e['status'], e['gate']['reload']) for e in self.events()],
                         [('ok', 'deferred'), ('ok', 'deferred'), ('ok', 'RELOADED')])
        self.assertEqual(self.replayed_tree(base), git(self.root, 'rev-parse', 'HEAD^{tree}'))

    async def test_failed_batch_reload_reverts_the_whole_batch(self):
        base = git(self.root, 'rev-parse', 'HEAD')
        base_tree = git(self.root, 'rev-parse', 'HEAD^{tree}')
        self.reloader.commit = base
        added, _ = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        moved, _ = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]})
        self.reloader.status = 'FAILED'
        text, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'reload': True})
        self.assertTrue(failed)
        error = json.loads(text)
        self.assertEqual((error['status'], error['batch_reverted']), ('FAILED', [moved['commit'], added['commit']]))
        self.assertEqual((git(self.root, 'rev-parse', 'HEAD^{tree}'), self.reloader.deferred), (base_tree, None))
        self.assertEqual(self.reloader.commit, error['reverted_by'])
        rows = (await self.call('ars_scene_revisions', {}))[0]['revisions']
        self.assertEqual([r['gate'] for r in rows[:4]], ['revert', 'rejected', 'rejected', 'rejected'])
        self.assertEqual([(e['status'], e['gate']['reload']) for e in self.events()],
                         [('ok', 'deferred'), ('ok', 'deferred'), ('ok', 'FAILED'), ('ok', 'reverted')])
        self.assertEqual(self.replayed_tree(base), base_tree)
        # The next edit reloads on its own on top of the revert.
        self.reloader.status = 'RELOADED'
        result, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'reload': True})
        self.assertFalse(failed, result)
        self.assertEqual((result['status'], len(self.reloader.calls)), ('RELOADED', 2))

    async def test_live_tool_flushes_pending_edits_once(self):
        from ars.front.agent_terminal.tools.core import LIVE_SCENE_TOOLS, STATIC_TOOLS
        self.assertIn('ars_state', LIVE_SCENE_TOOLS)
        self.assertIn('ars_scene_object_model', STATIC_TOOLS)
        base = git(self.root, 'rev-parse', 'HEAD')
        self.reloader.commit = base
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        self.assertFalse(failed, added)
        moved, failed = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]})
        self.assertFalse(failed, moved)
        self.assertEqual((added['status'], added['pending'], moved['pending'], moved['checked']), ('DEFERRED', 1, 2, 'object exists'))
        self.assertEqual(added['checked'], 'asset contract')
        pending = (await self.call('ars_scene_revisions', {}))[0]['pending']
        self.assertEqual(pending, [added['commit'], moved['commit']])
        self.tools.ars_scene_object_model = AsyncMock(return_value={'ok': True})
        result, failed = await self.call('ars_scene_object_model', {'name': 'pot'})
        self.assertEqual((failed, self.reloader.calls), (False, []))  # reads the committed scene: no reload
        seen = []
        self.tools.ars_state = AsyncMock(side_effect=lambda **_: seen.append(self.reloader.commit) or {'ok': True})
        result, failed = await self.call('ars_state', {})
        self.assertFalse(failed, result)
        self.assertEqual((len(self.reloader.calls), seen, self.reloader.deferred), (1, [moved['commit']], None))
        call = self.reloader.calls[0]
        self.assertEqual((call['head'], call['origin'], call['value']['carry']), (moved['commit'], 'agent', 'unchanged'))
        self.assertEqual(next(o for o in call['scene']['objects'] if o['name'] == 'pot')['position'], [0.1, 0, 0.8])
        await self.call('ars_state', {})
        self.assertEqual(len(self.reloader.calls), 1)  # nothing pending any more
        self.assertNotIn('pending', (await self.call('ars_scene_revisions', {}))[0])

    async def test_concurrent_live_tools_flush_once(self):
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0]})
        reload = self.reloader.reload

        async def slow(*args, **kwargs):
            await asyncio.sleep(0.05)
            return await reload(*args, **kwargs)
        self.reloader.reload = slow
        self.tools.ars_state = AsyncMock(return_value={'ok': True})
        self.tools.ars_frames = AsyncMock(return_value={'ok': True})
        results = await asyncio.gather(self.call('ars_state', {}), self.call('ars_frames', {}))
        self.assertEqual([failed for _, failed in results], [False, False])
        self.assertEqual(len(self.reloader.calls), 1)

    async def test_failed_flush_reverts_the_pending_edits_and_names_them(self):
        base = git(self.root, 'rev-parse', 'HEAD')
        base_tree = git(self.root, 'rev-parse', 'HEAD^{tree}')
        self.reloader.commit = base
        added, _ = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]})
        moved, _ = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]})
        self.reloader.status = 'FAILED'
        self.tools.ars_view_capture = AsyncMock(return_value={'ok': True})
        text, failed = await self.call('ars_view_capture', {})
        self.assertTrue(failed)
        self.tools.ars_view_capture.assert_not_called()  # the tool never sees the stale scene
        error = json.loads(text)
        self.assertEqual((error['status'], error['error']['code']), ('FAILED', 'WORKER_FAILED'))
        self.assertEqual([p['commit'] for p in error['pending']], [added['commit'], moved['commit']])
        self.assertEqual(error['pending'][0]['subject'], 'ars: add object pot')
        self.assertIn('ars_view_capture did not run', error['note'])
        self.assertEqual((git(self.root, 'rev-parse', 'HEAD'), git(self.root, 'rev-parse', 'HEAD^{tree}')), (error['reverted_by'], base_tree))
        self.assertEqual((self.reloader.deferred, self.reloader.commit), (None, error['reverted_by']))
        self.assertEqual([(e['status'], e['gate']['reload']) for e in self.events()],
                         [('ok', 'deferred'), ('ok', 'deferred'), ('ok', 'reverted')])
        self.assertEqual(self.replayed_tree(base), base_tree)
        self.reloader.status = 'RELOADED'
        result, failed = await self.call('ars_view_capture', {})  # nothing pending: runs on the old scene, which is HEAD
        self.assertEqual((failed, len(self.reloader.calls)), (False, 1))

    async def test_rejected_flush_keeps_the_edits_pending(self):
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        moved, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0]})
        self.reloader.status = 'REJECTED'
        self.tools.ars_state = AsyncMock(return_value={'ok': True})
        text, failed = await self.call('ars_state', {})
        self.assertTrue(failed)
        self.assertIn('stay committed and pending', text)
        self.tools.ars_state.assert_not_called()
        self.assertEqual((git(self.root, 'rev-parse', 'HEAD'), self.reloader.deferred['commits']), (moved['commit'], [moved['commit']]))
        self.reloader.status = 'RELOADED'
        result, failed = await self.call('ars_state', {})
        self.assertEqual((failed, self.reloader.commit, self.reloader.deferred), (False, moved['commit'], None))

    async def test_driver_flushes_pending_edits_before_a_trial(self):
        """The pipeline loads pending edits before its trial checks; a failed load is one agent turn, not a run error."""
        from ars.agent_workflows_verified.driver.run import Pipeline
        agent_turn = AsyncMock(return_value=1)
        turn = patch.object(driver_editor, 'agent_turn', agent_turn)
        turn.start()
        self.addCleanup(turn.stop)
        editor = types.SimpleNamespace(startup=self.startup, service=types.SimpleNamespace(tools=self.tools))
        self.assertEqual(await driver_editor.flush_edits(None, editor, None, 0), (True, 0))  # nothing pending
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        moved, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0]})
        self.assertEqual(await driver_editor.flush_edits(None, editor, None, 0), (True, 0))
        self.assertEqual((len(self.reloader.calls), self.reloader.commit), (1, moved['commit']))
        await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0]})
        self.reloader.status = 'FAILED'
        self.assertEqual(await driver_editor.flush_edits('stage', editor, 'session', 0), (False, 1))
        text = agent_turn.call_args.args[-1]
        self.assertIn('did not load before the trial', text)
        self.assertIn('reverted', text)
        self.assertIsNone(self.reloader.deferred)
        agent_turn.assert_awaited_once()

    def test_every_tool_is_classified_once(self):
        """A new tool must say whether it reads the running scene (flush first) or not."""
        from ars.front.agent_terminal.tools.core import LIVE_SCENE_TOOLS, STATIC_TOOLS, TOOLS
        self.assertEqual(LIVE_SCENE_TOOLS & STATIC_TOOLS, set())
        self.assertEqual(set(TOOLS) - (LIVE_SCENE_TOOLS | STATIC_TOOLS), set(), 'classify the new tool in tools.py')
        self.assertEqual((LIVE_SCENE_TOOLS | STATIC_TOOLS) - set(TOOLS), set())
        self.assertTrue(set(scene_tools.DEFERRABLE) <= STATIC_TOOLS)

    def test_every_tool_has_one_concurrency_class(self):
        """A new tool must say how it runs beside concurrent calls (tools.CONCURRENCY)."""
        from ars.front.agent_terminal.tools import core as tools
        groups = (tools.FREE_TOOLS, tools.READ_TOOLS, tools.CONTROL_TOOLS, tools.EXCLUSIVE_TOOLS)
        self.assertEqual(sum(map(len, groups)), len(tools.TOOLS), 'a tool is in two concurrency classes')
        self.assertEqual(set(tools.CONCURRENCY), set(tools.TOOLS), 'give the new tool a concurrency class in tools.py')
        self.assertTrue(tools.LIVE_SCENE_TOOLS.isdisjoint(tools.FREE_TOOLS))  # a live reader holds the scene gate
        self.assertTrue(set(scene_tools.DEFERRABLE) <= tools.EXCLUSIVE_TOOLS)
        hints = {t['name']: t['annotations']['readOnlyHint'] for t in ArsTools.catalogue()}
        self.assertFalse(any(hints[n] for n in (tools.CONTROL_TOOLS | tools.EXCLUSIVE_TOOLS) & set(hints)))

    async def test_write_waits_for_a_long_flush_instead_of_failing(self):
        """A write arriving while a flush reloads queues on the scene gate (it used to fail after LOCK_TIMEOUT) and
        commits after the reload; the reader that flushed saw the scene without it."""
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        first, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0]})
        reload, order = self.reloader.reload, []

        async def slow(*args, **kwargs):
            order.append('reload')
            await asyncio.sleep(0.3)
            return await reload(*args, **kwargs)
        self.reloader.reload = slow
        self.tools.ars_state = AsyncMock(side_effect=lambda **_: order.append('state') or {'ok': True})
        with patch.object(scene_tools, 'LOCK_TIMEOUT', 0.05):
            reader = asyncio.create_task(self.call('ars_state', {}))
            await asyncio.sleep(0.05)
            moved, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0]})
            self.assertFalse(failed, moved)
            self.assertFalse((await reader)[1])
        self.assertEqual((moved['status'], moved['parent'], order), ('DEFERRED', first['commit'], ['reload', 'state']))
        self.assertEqual(self.reloader.deferred['commits'], [moved['commit']])

    async def test_concurrent_writes_both_commit(self):
        """Parallel writes commit one after the other (exclusive class); the second starts from the first's commit. The add
        builds before it takes the gate, so the move may commit first."""
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        results = await asyncio.gather(self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]}),
                                       self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0]}))
        self.assertEqual([failed for _, failed in results], [False, False], results)
        first, second = sorted((r for r, _ in results), key=lambda r: r['commit'] != git(self.root, 'rev-parse', 'HEAD~1'))
        self.assertEqual(second['parent'], first['commit'])
        self.assertEqual(self.reloader.deferred['commits'], [first['commit'], second['commit']])

    def test_status_polls_never_take_the_index_lock(self):
        """git status refreshes a stat-dirty index under .git/index.lock (an optional lock), failing a concurrent commit;
        the read-only polls (checks, SceneRepo, scene_commit) pass --no-optional-locks."""
        from ars.agent_workflows_verified.scene_tools import workspace
        from ars.app.runtime.reload.scene_reload import scene_commit
        index = self.root / '.git' / 'index'
        repo = SceneRepo.open(self.root / 'scene.json')
        for poll in (lambda: workspace.dirty(self.root), repo.dirty, lambda: scene_commit(self.root / 'scene.json')):
            stamp = time.time() + 5
            os.utime(self.root / 'scene.json', (stamp, stamp))  # same bytes, new mtime: the index entry is stat-dirty
            before = index.stat()
            poll()
            after = index.stat()
            self.assertEqual((after.st_ino, after.st_mtime_ns), (before.st_ino, before.st_mtime_ns), poll)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')

    def test_check_world_request_without_a_physical_identity(self):
        """ars.lanes raising Missing (no physical identity) asks the full rollout instead of failing the run."""
        from ars.agent_workflows_verified.checks import ars, world
        from ars.agent_workflows_verified.checks.common import Missing
        ctx = types.SimpleNamespace(modules=['ars'], commit='c', tree='t', thresholds={'ARS-03': {}})
        with patch.object(ars, 'counts', return_value={'cpu': 40}), \
                patch.object(ars, 'lanes', side_effect=Missing('probe failed')):
            self.assertEqual(world.request(ctx, 'cpu')['steps'], 40)
        with patch.object(ars, 'counts', return_value={'cpu': 40}), \
                patch.object(ars, 'lanes', return_value=('k', {'stored': True})):
            self.assertIsNone(world.request(ctx, 'cpu'))

    async def test_long_call_waits_by_call_id(self):
        """A tool run past DETACH_S answers RUNNING and goes on; its call_id collects the result."""
        from ars.front.agent_terminal.tools import calls
        builds = []

        async def slow(tools_, *args):
            builds.append(str(args[0]))
            await asyncio.sleep(0.3)
            return await in_process_assets(tools_, *args)
        with patch.object(scene_tools.SceneTools, '_assets', slow), patch.object(calls, 'DETACH_S', 0.05):
            running, failed = await self.call('ars_asset_check', {'name': 'pot', 'spec': POT})
            self.assertEqual((failed, running['status'], running['note']), (False, 'RUNNING', calls.RUNNING_NOTE))
            self.assertGreaterEqual(running['running_s'], 0)
            with patch.object(calls, 'DETACH_S', 5):
                result, failed = await self.call('ars_asset_check', {'name':'pot', 'spec':POT, 'call_id':running['call_id']})
        self.assertFalse(failed, result)
        self.assertEqual((result['ok'], builds, self.tools.runs), (True, ['pack'], {}))

    async def test_gpu_subprocesses_wait_for_a_slot(self):
        """Renders and view checks run GPU_SLOTS at a time; other ARS CLI groups do not wait."""
        running, peak = [0], {}

        def fake(command, **_):
            group = command[5]
            running[0] += 1
            peak[group] = max(peak.get(group, 0), running[0])
            time.sleep(0.1)
            running[0] -= 1
            return RunResult(0, '{"ok": true}', '', None)
        with patch.object(scene_tools, 'GPU_SLOTS', 1), patch.object(scene_tools, 'watched_run', fake), \
                patch.object(scene_tools.warm_python, 'interpreter', str):
            await asyncio.gather(*(self.tools._ars('video', 'x') for _ in range(3)))
            await asyncio.gather(self.tools._ars('video', 'x'), self.tools._ars('inspect', 'x'))
            await asyncio.gather(*(self.tools._ars('assets', 'x') for _ in range(3)))
            await asyncio.gather(*(self.tools._ars('robots', 'check', 'x') for _ in range(3)))
        self.assertEqual(peak, {'video': 1, 'inspect': 1, 'assets': 3, 'robots': 3})

    async def test_still_and_section_output_contracts(self):
        render = self.tools.ars_recording_render
        with self.assertRaisesRegex(scene_tools.ToolError, 'mp4'):
            await render('still.png', video=False)
        with self.assertRaisesRegex(scene_tools.ToolError, 'width, height'):
            await render('top.png', section={'view':'top'}, width=64, height=64)
        with patch.object(self.tools, '_render', new_callable=AsyncMock) as recording:
            await render('still.mp4', video=False)
            self.assertFalse(recording.await_args.args[7])
        with patch.object(scene_tools, 'render_section_view', new_callable=AsyncMock) as section:
            await render('top.png', section={'view':'top'})
            self.assertEqual(section.await_args.args[3], {'view':'top'})

    async def test_batch_preflight_and_fixed_primitive(self):
        fixed = dict(kind='primitives', free=False, geoms=[dict(type='sphere', size=[.1])])
        result, failed = await self.call('ars_asset_check', dict(objects=[
            dict(name='fixed', spec=fixed), dict(name='bad', spec=dict(fixed, static=True))]))
        self.assertFalse(failed, result)
        self.assertEqual([(row['index'], row['ok']) for row in result['results']], [(0, True), (1, False)])
        self.assertIn('static', str(result['results'][1]['errors']))
        single, failed = await self.call('ars_asset_check', dict(name='fixed', spec=fixed))
        self.assertFalse(failed, single)
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(self.root / single['build'] / single['entry']))
        self.assertEqual(model.njnt, 0)

    async def test_batch_looks_commit_once_and_roll_back(self):
        def row(name):
            return dict(object=name, look=dict(schema='scene-recon.look.v2', object=name,
                        materials=dict(oak=dict(source='frame 1', base_color=[.3,.4,.5])),
                        assign=[dict(geoms='*', material='oak')]))
        before = git(self.root, 'rev-parse', 'HEAD')
        reply, failed = await self.call('ars_scene_set_look', dict(looks=[row('cab'), row('missing')]))
        self.assertTrue(failed, reply)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), before)
        self.assertFalse((self.root / 'evidence/look/cab.json').exists())
        reply, failed = await self.call('ars_scene_set_look', dict(looks=[row('cab'), row('ground')]))
        self.assertFalse(failed, reply)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD^'), before)
        self.assertEqual(len(self.reloader.calls), 0)
        for name in ('cab', 'ground'):
            self.assertTrue((self.root / f'evidence/look/{name}.json').is_file())

    async def test_concurrent_asset_checks_build_once(self):
        """Two checks of one asset at once: one build, the other reuses it (it used to remove the build mid-way)."""
        builds = []

        async def counted(tools, *args):
            builds.append(str(args[0]))
            await asyncio.sleep(0.05)
            return await in_process_assets(tools, *args)
        with patch.object(scene_tools.SceneTools, '_assets', counted):
            results = await asyncio.gather(*(self.call('ars_asset_check', {'name': 'pot', 'spec': POT}) for _ in range(2)))
        self.assertEqual([failed for _, failed in results], [False, False], results)
        self.assertEqual((builds, results[0][0]['build']), (['pack'], results[1][0]['build']))

    async def test_render_only_edits_take_the_render_path(self):
        """A lighting edit is checked on the running worker (render_check, no CPU compile) and reloads with
        render_only; an edit that moves an object does not."""
        from ars.base.contracts.scene.config import RENDER_FIELDS
        self.assertEqual(RENDER_FIELDS, ('camera_rig', 'lighting'))
        scene = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))  # a scene SceneConfig loads
        (self.root / 'scene.json').write_bytes((json.dumps({'schema_version': 1, 'bodies': [], 'solver': 'mujoco', **scene}, indent=2) + '\n').encode())
        git(self.root, 'commit', '-qam', 'loadable')
        await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0], 'reload': True})  # .gitignore gets .agent/
        repo = SceneRepo.open(self.root / 'scene.json')
        light = {'type': 'directional', 'direction': [0, 0, -1], 'color': [1, 1, 1], 'intensity_lux': 8}
        run = scene_tools.watched_run

        def no_compile(command, *args, **kwargs):
            self.assertNotIn('validate_candidate', ' '.join(map(str, command)))
            return run(command, *args, **kwargs)
        with patch.object(scene_tools, 'watched_run', no_compile):  # also inside a batch of render edits only
            deferred, failed = await self.call('ars_scene_set_lighting', {'lighting': {'lights': [light]}})
            self.assertEqual((failed, deferred['status'], self.reloader.calls[-1]['render_only']), (False, 'DEFERRED', False))
            result, failed = await self.call('ars_scene_set_lighting', {'lighting': {'lights': [dict(light, intensity_lux=7)]}, 'reload': True})
        self.assertFalse(failed, result)
        self.assertEqual((result['status'], self.reloader.calls[-1]['render_only'], len(self.reloader.calls)), ('RELOADED', True, 2))
        self.assertIn('render_check', [c.args[0] for c in self.tools.bridge.read.call_args_list])
        lit = repo.head()
        self.assertTrue(scene_tools.render_only(repo, f'{lit}~2', lit, ['scene.json']))
        self.assertTrue(scene_tools.same_physics(repo, f'{lit}~2'))
        await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'reload': True})
        self.assertFalse(self.reloader.calls[-1]['render_only'])
        self.assertFalse(scene_tools.render_only(repo, lit, repo.head(), ['scene.json']))
        self.assertFalse(scene_tools.same_physics(repo, lit))
        self.assertTrue(scene_tools.render_only(repo, lit, lit, ['evidence/look/cab.json']))
        self.assertFalse(scene_tools.render_only(repo, lit, lit, ['.gitignore']))  # nothing the worker reads changed
        self.assertFalse(scene_tools.render_only(repo, lit, lit, ['cab/cab.xml']))
        # Render fields the running worker cannot bind are refused before the commit.
        head = repo.head()
        self.tools.bridge.read = AsyncMock(return_value={'status': 'REJECTED', 'error': 'unknown camera site'})
        text, failed = await self.call('ars_scene_set_lighting', {'lighting': {'lights': [dict(light, intensity_lux=9)]}, 'reload': True})
        self.assertTrue(failed)
        self.assertIn('unknown camera site', text)
        self.assertEqual(repo.head(), head)

    def test_physics_sha256_ignores_render_fields_only(self):
        from ars.base.contracts.scene.config import SceneConfig
        scene = json.loads((Path(__file__).resolve().parents[1] / 'fixtures' / 'drop.json').read_text(encoding='utf-8'))
        lit = dict(scene, lighting={'key_light': False, 'lights': [{'type': 'directional', 'direction': [0, 0, -1],
                                                                    'color': [1, 1, 1], 'intensity_lux': 8}]})
        moved = dict(scene, bodies=[dict(scene['bodies'][0], position=[0, 0, 2]), *scene['bodies'][1:]])
        plain, lit, moved = (SceneConfig.from_dict(s) for s in (scene, lit, moved))
        self.assertNotEqual(plain.sha256, lit.sha256)
        self.assertEqual(plain.physics_sha256, lit.physics_sha256)
        self.assertNotEqual(plain.physics_sha256, moved.physics_sha256)

    async def test_evidence_parts_refuse_unknown_roles(self):
        head = git(self.root, 'rev-parse', 'HEAD')
        text, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='parts', payload={
            'pull_bar': 'handle', 'pull_post_l': 'handle_mount', 'drawer': 'assembly'}))
        self.assertTrue(failed)
        for part in ("'pull_post_l': 'handle_mount'", "'drawer': 'assembly'", 'allowed roles: carcass, door, drawer, front, handle'):
            self.assertIn(part, text)
        self.assertNotIn("'pull_bar'", text)
        self.assertEqual((git(self.root, 'rev-parse', 'HEAD'), self.reloader.calls), (head, []))
        result, failed = await self.call('ars_scene_write_evidence', dict(object='cab', kind='parts', payload={
            'pull_bar': 'handle', 'pull_post_l': 'handle'}))
        self.assertFalse(failed, result)

    async def test_writes_never_author_the_live_joint_state(self):
        self.reloader.live = {'initial_joints': {'cab': {'door': .5}}, 'entities': [
            {'name': 'cab', 'joints': [{'label': 'door', 'type': 'revolute', 'root': False, 'q': [.5], 'qd': [0.]}]}]}
        authored = json.loads((self.root / 'scene.json').read_text())['objects'][0].get('initial_joints')
        result, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'reload': True})
        self.assertFalse(failed, result)
        committed = json.loads(git(self.root, 'show', 'HEAD:scene.json'))['objects'][0]
        self.assertEqual((committed['position'], committed.get('initial_joints')), ([0.2, 0, 0], authored))
        self.reloader.commit, self.reloader.status = git(self.root, 'rev-parse', 'HEAD'), 'FAILED'
        result, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.3, 0, 0], 'reload': True})
        self.assertTrue(failed, result)
        self.assertEqual(json.loads(git(self.root, 'show', 'HEAD:scene.json'))['objects'][0], committed)

    async def test_lease_policy_drop_and_lost_regrant(self):
        self.reloader.lease = 'drop'
        result, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'reload': True})
        self.assertEqual(result['lease']['state'], 'dropped')
        self.reloader.lease = 'regrant'
        with patch.object(scene_tools, 'LEASE_WAIT_S', .3):
            original = self.reloader.reload

            async def reload_and_lose(*args, **kwargs):
                receipt = await original(*args, **kwargs)
                self.lease.held = False
                return receipt
            self.reloader.reload = reload_and_lose
            result, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.3, 0, 0], 'reload': True})
        self.assertEqual(result['lease'], {'policy': 'regrant', 'state': 'dropped',
                                           'next': 'ask the user to click Take control in the editor before the next write'})

    async def test_refusals_before_write(self):
        head = git(self.root, 'rev-parse', 'HEAD')
        self.lease.held = False
        text, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [1, 0, 0]})
        self.assertEqual((text, failed), (LEASE_TEXT, True))
        self.lease.held = True
        bad = {'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [0.1, 0.1, 0.1]}] * 65}
        text, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': bad, 'position': [0, 0, 1]})
        self.assertTrue(failed)
        text, failed = await self.call('ars_scene_add_object', {'name': 'cab', 'spec': POT, 'position': [0, 0, 1]})
        self.assertIn('already has', text)
        (self.root / 'stray.txt').write_text('x', encoding='utf-8')
        text, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [1, 0, 0]})
        self.assertIn('uncommitted', text)
        (self.root / 'stray.txt').unlink()
        self.startup.checkpoint_mode = CheckpointMode.parse(True)  # operation checkpoints bind one worker
        text, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [1, 0, 0]})
        self.assertIn('CHECKPOINTS_UNSUPPORTED', text)
        self.startup.checkpoint_mode = CheckpointMode.parse('boundaries')  # boundary ones reload: not refused here
        self.assertIs(self.tools._reloader(), self.startup.reloader)
        self.startup.checkpoint_mode = CheckpointMode.parse(False)
        del self.startup.reloader
        text, _ = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [1, 0, 0]})
        self.assertIn('RELOAD_UNAVAILABLE', text)
        self.assertEqual(self.asked, [])
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

    async def test_bad_objects_are_refused_before_the_build_queue(self):
        """The build's cheap checks run before the build and GPU slots (T31: refusals waited 113-326 s behind renders)."""
        from ars.base.contracts.render.gpu_slots import GPU_SLOTS, gpu_slot
        head = git(self.root, 'rev-parse', 'HEAD')
        agent = SceneRepo.open(self.root / 'scene.json').prepare_agent_dir()
        (agent / 'door').mkdir()
        box = '<geom name="white_0" type="box" size="0.1 0.1 0.1" rgba="1 1 1 1"/>'
        (agent / 'door' / 'door.xml').write_text(f'<mujoco><compiler angle="radian"/><worldbody><body name="door">{box * 2}'
                                                 '</body></worldbody></mujoco>', encoding='utf-8')
        many = {'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [0.1, 0.1, 0.1]}] * 65}
        cases = ((dict(name='door', spec={'kind': 'mjcf', 'dir': str(agent / 'door'), 'entry': 'door.xml'}), 'paths are relative to .agent/'),
                 (dict(name='pot', spec=many), 'assets operation refused: PackError: geoms must be a list of 1..64 primitives'),
                 (dict(name='door', spec={'kind': 'mjcf', 'dir': 'door', 'entry': 'door.xml'}), "duplicate geom name 'white_0'"))
        slots = gpu_slot(GPU_SLOTS)
        for _ in range(GPU_SLOTS):
            await slots.acquire()  # renders hold every GPU slot
        try:
            with patch.object(scene_tools.SceneTools, '_assets', AsyncMock(side_effect=AssertionError('built a bad spec'))):
                for args, message in cases:
                    started = time.monotonic()
                    text, failed = await asyncio.wait_for(self.call('ars_scene_add_object', {**args, 'position': [0, 0, 1]}), 10)
                    self.assertTrue(failed, text)
                    self.assertIn(message, text)
                    self.assertLess(time.monotonic() - started, 1)
                text, failed = await asyncio.wait_for(self.call('ars_scene_add_object', {'objects': [
                    {**args, 'position': [0, 0, 1]} for args, _ in cases[1:]]}), 10)
        finally:
            for _ in range(GPU_SLOTS):
                slots.release()
        self.assertTrue(failed)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith('pot: assets operation refused: PackError'), lines)
        error = json.loads(lines[1].removeprefix('door: '))
        self.assertEqual([e['code'] for e in error['errors']], ['AC-04'])  # the compiled rules: the worker's build
        self.assertEqual(error['stats']['files'], 1)
        self.assertEqual((self.asked, git(self.root, 'rev-parse', 'HEAD')), ([], head))

    async def test_concurrent_change_writes_nothing(self):
        self.reloader.commit = '0' * 40  # the editor runs another revision than HEAD
        self.answer = True
        text, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [1, 0, 0]})
        self.assertIn('not the running revision', text)
        self.assertEqual(self.reloader.calls, [])

    async def test_object_model_reads_the_support_geometry(self):
        model, failed = await self.call('ars_scene_object_model', {'name': 'cab'})
        self.assertFalse(failed, model)
        self.assertEqual((model['entry'], model['item']['position'], model['truncated']), ('cab/cab.xml', [0, 0, 0], False))
        self.assertIn('size="0.3 0.2 0.4"', model['mjcf'])
        # A sealed scene has no repository of its own: the model comes from its unpacked copy.
        self.tools.bridge.startup.config, opened = Path('sealed.arsscene'), self.tools.bridge.startup.config
        with patch('ars.base.project.bundle.open_scene', return_value=opened) as unpack:
            sealed, failed = await self.call('ars_scene_object_model', {'name': 'cab'})
        self.assertFalse(failed, sealed)
        self.assertEqual((sealed['mjcf'], unpack.call_args.args), (model['mjcf'], (Path('sealed.arsscene'),)))
        self.tools.bridge.startup.config = opened
        text, failed = await self.call('ars_scene_object_model', {'name': 'nope'})
        self.assertTrue(failed)
        self.assertIn('no scene object', text)

    async def test_stage_counts_shell_downloads(self):
        downloads = SceneRepo.open(self.root / 'scene.json').prepare_agent_dir() / 'downloads'
        downloads.mkdir()
        size = 65 * 1024 ** 2
        with (downloads / 'buffer.bin').open('wb') as stream:
            stream.truncate(size)
        args = {'path': 'downloads/textures/note.txt', 'text': 'ok'}
        result, failed = await self.call('ars_asset_stage', args)
        self.assertFalse(failed, result)
        with patch.object(scene_tools, 'AGENT_TOTAL_LIMIT', size + 2):
            result, failed = await self.call('ars_asset_stage', {**args, 'text': '!', 'append': True})
        self.assertTrue(failed)
        self.assertIn('budget', result)
        self.assertEqual((downloads / 'textures/note.txt').read_text(), 'ok')

    async def test_add_object_records_download_hash(self):
        import hashlib
        import trimesh
        asset = SceneRepo.open(self.root / 'scene.json').prepare_agent_dir() / 'downloads/model.stl'
        asset.parent.mkdir()
        trimesh.creation.box(extents=[0.1] * 3).export(asset)
        result, failed = await self.call('ars_scene_add_object', {
            'name': 'cube', 'spec': {'kind': 'import', 'file': 'downloads/model.stl', 'collision': 'hull'},
            'position': [0, 0, 1]})
        self.assertFalse(failed, result)
        self.assertEqual(self.events()[-1]['inputs'], {'.agent/downloads/model.stl': hashlib.sha256(asset.read_bytes()).hexdigest()})

    async def test_stage_and_check_stay_in_agent_dir(self):
        result, failed = await self.call('ars_asset_stage', {'path': 'pot/cube.obj', 'text': 'v 0 0 0\n'})
        self.assertFalse(failed, result)
        result, _ = await self.call('ars_asset_stage', {'path': 'pot/cube.obj', 'text': 'v 1 0 0\n', 'append': True})
        self.assertEqual(result['bytes'], 16)
        png = base64.b64encode(b'\x89PNG....').decode()
        self.assertFalse((await self.call('ars_asset_stage', {'path': 'pot/t.png', 'base64': png}))[1])
        for path in ('../x.obj', '/abs.obj', 'a\\b.obj', 'build/x.obj', 'x.exe', 'pot/../../x.obj'):
            text, failed = await self.call('ars_asset_stage', {'path': path, 'text': 'x'})
            self.assertTrue(failed, path)
        with patch.object(scene_tools, 'STAGE_FILE_LIMIT', 4):
            self.assertTrue((await self.call('ars_asset_stage', {'path': 'big.txt', 'text': '12345'}))[1])
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        check, failed = await self.call('ars_asset_check', {'name': 'pot', 'spec': POT})
        self.assertFalse(failed, check)
        self.assertTrue(check['ok'])
        self.assertTrue(check['build'].startswith('.agent/build/pot-'))
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        self.assertEqual(self.asked, [])  # staging and checks never ask
        text, failed = await self.call('ars_asset_check', {'name': 'pot', 'spec': {'kind': 'mesh', 'dir': '../scene'}})
        self.assertTrue(failed)

    async def test_set_rules_installs_a_staged_behaviour_sidecar(self):
        import hashlib
        from ars.base.contracts.scene.repo import reference_errors
        from ars.base.project.loading import load_project
        scene = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        (self.root / 'scene.json').write_bytes((json.dumps({'schema_version': 1, 'bodies': [], 'solver': 'mujoco', **scene},
                                                           indent=2) + '\n').encode())
        git(self.root, 'commit', '-qam', 'loadable')
        self.startup.context.cache = self.temp / 'cache'
        checked, run = [], scene_tools.watched_run

        def check(command, *args, **kwargs):  # the candidate compile (a worker interpreter) is out of unit scope
            if 'validate_candidate' in ' '.join(map(str, command)):
                checked.append(json.loads(Path(command[-2]).read_text(encoding='utf-8'))['behavior'])
                return RunResult(0, '', '', None)
            return run(command, *args, **kwargs)
        compile_patch = patch.object(scene_tools, 'watched_run', check)
        compile_patch.start()
        self.addCleanup(compile_patch.stop)
        script = 'API_VERSION = 1\n\n\ndef step(ctx):\n    ctx.state["on"] = 1.0\n'
        sidecar = json.dumps(dict(schema='ars.object-behavior.v1', state=[dict(name='on', initial=0, lower=0, upper=1)],
                                  script=dict(path='drive.py', params={})), indent=2)
        for path, text in (('behaviors/lathe/drive.py', script), ('behaviors/lathe/lathe.json', sidecar)):
            result, failed = await self.call('ars_asset_stage', {'path': path, 'text': text})
            self.assertFalse(failed, result)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        schema = scene_tools.SCENE_TOOLS['ars_scene_set_rules'][2]
        self.assertCountEqual(schema['properties']['behavior']['type'], ['string', 'null'])
        self.assertIn('ars_scene_set_rules(behavior=".agent/behaviors/<name>/<name>.json")', scene_tools.SCENE_RULES)

        result, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [],
                                                                  'behavior': '.agent/behaviors/lathe/lathe.json', 'reload': True})
        self.assertFalse(failed, result)
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOLS
        self.assertEqual(tags.untagged(result, TOOLS['ars_scene_set_rules'].fields), [])
        digest = hashlib.sha256(script.encode()).hexdigest()
        self.assertEqual(result['behavior'], dict(sidecar='behaviors/lathe.json', script='behaviors/drive.py',
                                                  script_sha256=digest))
        # Checked on the staged files (absolute, pinned), committed as the same bytes in behaviors/.
        self.assertEqual((Path(checked[-1]['script']['path']), checked[-1]['script']['sha256']),
                         ((self.root / '.agent/behaviors/lathe/drive.py').resolve(), digest))
        self.assertEqual((self.root / 'behaviors/lathe.json').read_text(encoding='utf-8'), sidecar)
        self.assertEqual((self.root / 'behaviors/drive.py').read_text(encoding='utf-8'), script)
        stored = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['behavior'], 'behaviors/lathe.json')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        self.assertEqual(git(self.root, 'ls-files', 'behaviors').splitlines(), ['behaviors/drive.py', 'behaviors/lathe.json'])
        self.assertEqual(reference_errors(self.root, stored), [])
        loaded = load_project(self.root / 'scene.json')[0].behavior.script
        self.assertEqual((Path(loaded.path), loaded.sha256), ((self.root / 'behaviors/drive.py').resolve(), digest))
        self.assertEqual(self.log()[0], 'ars: set constraints, rules, behavior|ars_scene_set_rules')

        # An edited script under a new name: the old installed script goes, the new one is committed.
        await self.call('ars_asset_stage', {'path': 'behaviors/lathe/motor.py', 'text': script.replace('1.0', '0.5')})
        await self.call('ars_asset_stage', {'path': 'behaviors/lathe/lathe.json', 'text': sidecar.replace('drive.py', 'motor.py')})
        result, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [],
                                                                  'behavior': '.agent/behaviors/lathe/lathe.json', 'reload': True})
        self.assertFalse(failed, result)
        self.assertEqual(git(self.root, 'ls-files', 'behaviors').splitlines(), ['behaviors/lathe.json', 'behaviors/motor.py'])
        # The committed sidecar named again is stored as named: its installed files stay (nothing changes).
        text, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [], 'behavior': 'behaviors/lathe.json'})
        self.assertTrue(failed)
        self.assertIn('the edit changes nothing', text)
        self.assertEqual(git(self.root, 'ls-files', 'behaviors').splitlines(), ['behaviors/lathe.json', 'behaviors/motor.py'])

        # The script must lie beside the sidecar (or below it): it is installed with the same relative layout.
        await self.call('ars_asset_stage', {'path': 'behaviors/other/side.json', 'text': sidecar.replace('drive.py', '../lathe/drive.py')})
        text, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [], 'behavior': '.agent/behaviors/other/side.json'})
        self.assertTrue(failed)
        self.assertIn("must lie in the sidecar's folder (.agent/behaviors/other)", text)
        text, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [], 'behavior': '.agent/behaviors/lathe/none.json'})
        self.assertTrue(failed)
        self.assertIn('does not exist', text)

        result, failed = await self.call('ars_scene_set_rules', {'constraints': [], 'rules': [], 'behavior': None, 'reload': True})
        self.assertFalse(failed, result)
        self.assertIsNone(result['behavior'])
        self.assertEqual(git(self.root, 'ls-files', 'behaviors'), '')
        self.assertNotIn('behavior', json.loads((self.root / 'scene.json').read_text(encoding='utf-8')))

        # A sidecar committed among an object's files (the lathe run's pack folder): removing the object says what to do.
        (self.root / 'packs/cab/behavior.json').write_text(sidecar.replace('drive.py', 'drive2.py'), encoding='utf-8')
        (self.root / 'packs/cab/drive2.py').write_text(script, encoding='utf-8')
        stored = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        (self.root / 'scene.json').write_text(json.dumps(dict(stored, behavior='packs/cab/behavior.json'), indent=2) + '\n')
        git(self.root, 'add', '-A')
        git(self.root, 'commit', '-qm', 'behaviour in the pack folder')
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')  # the editor runs it
        text, failed = await self.call('ars_scene_remove_object', {'name': 'cab'})
        self.assertTrue(failed)
        self.assertIn("['packs/cab/behavior.json', 'packs/cab/drive2.py'] among the files of cab", text)
        self.assertIn('ars_scene_set_rules', text)

    async def test_set_deformables_is_fba_two_way_and_clears(self):
        with patch.object(self.tools, '_scene_fields') as fields:
            fields.return_value = asyncio.Future()
            fields.return_value.set_result({})
            await self.tools.ars_scene_set_deformables([{'name': 'pad'}], {'friction_anchors': True}, substeps=10)
            self.assertEqual(fields.call_args.args, ('ars_scene_set_deformables', dict(
                softs=[{'name': 'pad'}], fba={'friction_anchors': True}, fba_coupling=dict(direction='two_way', soft_iterations=10), substeps=10)))
            await self.tools.ars_scene_set_deformables([])
            self.assertEqual(fields.call_args.args[1], dict(softs=[], fba=None, fba_coupling=None))

    async def test_set_cameras_normalises_the_mount_quaternion(self):
        # An agent-typed rotation (four rounded digits, norm^2 0.99997) is normalised like the add/move_object poses.
        with patch.object(self.tools, '_scene_fields') as fields:
            fields.return_value = asyncio.Future()
            fields.return_value.set_result({})
            mount = dict(kind='world', position=[1., 0., 1.5], quaternion=[.9063, 0, 0, .4226])
            camera = dict(id='side', model='pinhole', width=48, height=32, intrinsics=dict(fx=60., fy=60., cx=24., cy=16.),
                          mount=mount)
            result = await self.tools.ars_scene_set_cameras([camera])
            q = result['rig']['cameras'][0]['mount']['quaternion']
            self.assertAlmostEqual(sum(x * x for x in q), 1., places=12)
            self.assertEqual(fields.call_args.args[1]['camera_rig'], result['rig'])
            with self.assertRaisesRegex(ValueError, 'unit'):
                await self.tools.ars_scene_set_cameras([dict(camera, mount=dict(mount, quaternion=[0, 0, 0, 0]))])

    async def test_expected_head_conflict(self):
        """expected_head: a stale head over another object's change still writes; over this object's change, or for a
        whole-repository write, it answers CONFLICT and writes nothing."""
        repo = SceneRepo.open(self.root / 'scene.json')
        h0 = repo.head()
        moved, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.1, 0, 0], 'expected_head': h0})
        self.assertFalse(failed, moved)
        h1 = moved['commit']
        added, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8],
                                                                 'expected_head': h1})
        self.assertFalse(failed, added)
        h2 = added['commit']
        moved, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [0.2, 0, 0], 'expected_head': h1})
        self.assertFalse(failed, moved)  # only pot changed since h1
        h3 = moved['commit']
        text, failed = await self.tools.call('ars_scene_move_object', {'name': 'pot', 'position': [0.3, 0, 0.8], 'expected_head': h1})
        self.assertTrue(failed)
        conflict = json.loads(text)
        self.assertEqual((conflict['status'], conflict['head'], conflict['expected_head']), ('CONFLICT', h3, h1))
        self.assertIn('scene.json#pot', conflict['changed'])
        self.assertEqual(repo.head(), h3)
        text, failed = await self.tools.call('ars_scene_set_ground', {'height': 0.0, 'expected_head': h2})
        self.assertTrue(failed)
        self.assertEqual(json.loads(text)['status'], 'CONFLICT')
        text, failed = await self.tools.call('ars_scene_move_object', {'name': 'cab', 'position': [0, 0, 0], 'expected_head': '0' * 40})
        self.assertEqual((failed, json.loads(text)['status']), (True, 'CONFLICT'))
        self.assertEqual(repo.head(), h3)
        moved, failed = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.3, 0, 0.8], 'expected_head': h3})
        self.assertFalse(failed, moved)

    async def test_drop_commits_once_through_worker_cli(self):
        import sys
        self.startup.interpreter = sys.executable
        self.startup.device = 'cpu'
        path = self.root / 'scene.json'
        raw = json.loads(path.read_bytes())
        raw.update(schema_version=1, solver='mujoco', bodies=[dict(name='fruit', position=[1,0,.04], half_extents=[.04,.04,.04])])
        path.write_text(json.dumps(raw))
        git(self.root, 'add', 'scene.json')
        git(self.root, 'commit', '-qm', 'fruit placement')
        self.reloader.commit = git(self.root, 'rev-parse', 'HEAD')
        args = dict(names=['fruit'], release_height=.065)
        first, failed = await self.call('ars_scene_drop', args)
        self.assertFalse(failed, first)
        self.assertTrue(first['stable'], first)
        self.assertAlmostEqual(first['positions']['fruit'][2], .04, delta=.002)
        repeat, failed = await self.call('ars_scene_drop', args)
        self.assertFalse(failed, repeat)
        self.assertEqual(first['positions'], repeat['positions'])
        self.assertEqual(first['commit'], repeat['commit'])

    async def test_every_scene_result_field_is_tagged(self):
        """Tier tags (tags.py): every scene tool has a class, and each field of its successful result a detail tag."""
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOLS
        for name in scene_tools.SCENE_TOOLS:
            tags.check_spec(name, TOOLS[name])
        self.assertEqual({n for n in scene_tools.SCENE_TOOLS if TOOLS[n].cls == 'scene-edit'},
                         {'ars_scene_add_object', 'ars_scene_drop', 'ars_scene_move_object', 'ars_scene_remove_object', 'ars_scene_set_params',
                          'ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_lighting', 'ars_scene_set_look', 'ars_scene_set_rules', 'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films', 'ars_scene_set_ground', 'ars_scene_set_deformables',
                          'ars_scene_write_evidence', 'ars_scene_write_records', 'ars_recording_render',
                          'ars_view_visibility', 'ars_view_coverage', 'ars_view_change', 'ars_camera_fit'})
        calls = [('ars_asset_stage', {'path': 'pot/cube.obj', 'text': 'v 0 0 0\n'}),
                 ('ars_asset_check', {'name': 'pot', 'spec': POT}),
                 ('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0, 0, 0.8]}),
                 ('ars_scene_move_object', {'name': 'pot', 'position': [0.1, 0, 0.8]}),
                 ('ars_scene_set_params', {'name': 'pot', 'params': {'pot_body.size': '0.07 0.05'}}),
                 ('ars_scene_set_look', {'object': 'pot', 'look': {'schema': 'scene-recon.look.v2', 'object': 'pot',
                                         'materials': {'clay': {'base_color': [0.5, 0.3, 0.2], 'roughness': 0.6, 'source': 'frame 1'}},
                                         'assign': [{'geoms': '*', 'material': 'clay'}]}}),
                 ('ars_scene_object_model', {'name': 'pot'}), ('ars_scene_diff', {}), ('ars_scene_revisions', {}),
                 ('ars_scene_remove_object', {'name': 'pot'}),
                 ('ars_asset_stage', {'path': 'log.md', 'text': '# Reconstruction log\n'}),
                 ('ars_scene_write_records', {'files': {'log.md': 'log.md'}}),
                 ('ars_recording_render', {'samples': str(self.root / 'scene.json'), 'out': 'final/final.mp4', 'stills': [1.0]})]
        # The real editor test checks the compiled scene writes and their receipt tags.
        compiled = {'ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_lighting', 'ars_scene_set_rules', 'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films', 'ars_scene_set_ground', 'ars_scene_set_deformables',
                    'ars_scene_write_evidence', 'ars_cloth_state'} | {'ars_view_visibility', 'ars_view_coverage', 'ars_view_change'}  # test_view_inspect
        compiled |= {'ars_scene_drop', 'ars_camera_fit'}  # a worker-interpreter run: test_camera_fit_refines_the_committed_cameras_into_a_draft_file
        self.assertEqual({name for name, _ in calls} | compiled, set(scene_tools.SCENE_TOOLS))
        self.overrides = [dict(shape='pot/pot/worldbody/pot/pot_body', own={}, applied={}, by=[])]

        from PIL import Image
        frames = self.root / '.recon/video/k'  # a frame rec sampled from the source video, 1 s in
        frames.mkdir(parents=True)
        Image.new('RGB', (64, 40), (200, 200, 200)).save(frames / 'frame_000030.png')
        (frames / 'index.json').write_text(json.dumps({'frames': [dict(frame=30, t_s=1., file='frame_000030.png', w=64, h=40)]}))

        async def video(tools, group, *args, cwd=None):  # the `ars video` summary (recording.render_recording)
            out = Path(args[args.index('--out') + 1])
            still = dict(view='overview', time_s=1., sample=0, step=0, sha256='0' * 64,
                         path=str(out.with_name(out.stem + '-overview-1.00s.png')))
            Image.new('RGB', (32, 20), (100, 100, 100)).save(still['path'])
            return dict(schema='ars.recording-video.v1', video=str(out), video_sha256='0' * 64, samples=str(args[0]),
                        samples_sha256='0' * 64, scene='scene.json', provenance={}, renderer='nyx_fast', ray_traced=True,
                        options={}, device='cuda:0', appearance=None, cameras=['overview'], size=[640, 400], fps=30,
                        speed=1., frames=1, renders=1, stills=[still], duration_s=0., render_fps=None, video_fps=None,
                        timings={}, frame_samples=[0], status='PASS'), {}
        rendering = patch.object(scene_tools.SceneTools, '_ars', video)
        rendering.start()
        self.addCleanup(rendering.stop)
        for name, arguments in calls:
            with self.subTest(name):
                result, failed = await self.call(name, arguments)
                self.assertFalse(failed, result)
                self.assertEqual(tags.untagged(result, TOOLS[name].fields), [])
                if name == 'ars_recording_render':  # each still against the nearest source frame
                    (source,) = result['source']
                    self.assertEqual((source['frame'], source['frames'], source['frame_t_s']),
                                     ('.recon/video/k/frame_000030.png', 'video', 1.))
                    self.assertEqual((source['render']['mean'], source['source']['mean'], source['contrast_ratio']),
                                     (round(100 / 255, 4), round(200 / 255, 4), None))
                    self.assertEqual(source['cells'], [[-.392] * 3] * 3)
        # rubric v2: no exception tool (nothing blocks; the agent reads its warning cards and decides).
        self.assertFalse(hasattr(self.tools, 'ars_scene_declare_exception'))
        # Errors that list scene names are structure, the others meta.
        with self.assertRaises(scene_tools.ToolError) as caught:
            await self.tools.ars_scene_object_model('nope')
        self.assertEqual(caught.exception.tag, 'structure')
        with self.assertRaises(scene_tools.ToolError) as caught:
            await self.tools.ars_asset_stage('x.exe', text='x')
        self.assertEqual(caught.exception.tag, 'meta')

    async def test_set_look_write_textures_validation_remove_and_identity(self):
        """ars_scene_set_look writes/validates/removes evidence/look/<object>.json and copies textures into
        evidence/look/tex/<object>/ through the render-only path while keeping physical evidence_identity unchanged."""
        import io
        from PIL import Image
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager

        def png_bytes(rgb):
            buf = io.BytesIO()
            Image.new('RGB', (8, 8), rgb).save(buf, format='PNG')
            return buf.getvalue()

        def make_look(obj='cab', tex=None, schema='scene-recon.look.v2', mat_extra=None):
            mat = {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1'}
            if tex is not None:
                mat['base_color_texture'] = {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}
            if mat_extra:
                mat.update(mat_extra)
            return {'schema': schema, 'object': obj, 'materials': {'oak': mat},
                    'assign': [{'geoms': '*', 'material': 'oak'}]}

        repo = SceneRepo.open(self.root / 'scene.json')
        # Ensure .agent/ is already in .gitignore so the look commit changes only look files.
        repo.prepare_agent_dir()
        if repo.ensure_gitignore():
            git(self.root, 'add', '.gitignore')
            git(self.root, 'commit', '-q', '-m', 'ignore agent')
        base = repo.head()
        id_before = evidence_identity(repo, base, self.temp / 'id-before', robot_manager=RobotManager)

        res, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': make_look()})
        self.assertFalse(failed, res)
        self.assertEqual((res['status'], res['object'], res['files']), ('DEFERRED', 'cab', {}))
        self.assertTrue((self.root / 'evidence/look/cab.json').is_file())
        self.assertEqual(json.loads((self.root / 'evidence/look/cab.json').read_text(encoding='utf-8'))['object'], 'cab')
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'id-look', robot_manager=RobotManager), id_before)

        # 2. Copy texture from .agent/ and from the run records dir (startup.context.path) into evidence/look/tex/cab/.
        agent = repo.prepare_agent_dir()
        (agent / 'tex').mkdir(parents=True, exist_ok=True)
        oak_raw = png_bytes((120, 80, 40))
        (agent / 'tex/oak.png').write_bytes(oak_raw)
        self.run_dir.mkdir(exist_ok=True)
        orm_raw = png_bytes((255, 128, 0))
        (self.run_dir / 'orm.png').write_bytes(orm_raw)
        look_tex = make_look(tex='evidence/look/tex/cab/oak.png', mat_extra={
            'orm_texture': {'path': 'evidence/look/tex/cab/orm.png', 'projection': 'planar_xy', 'size': [0.5, 0.5]}})
        res2, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': look_tex,
            'files': {'evidence/look/tex/cab/oak.png': 'tex/oak.png',
                      'evidence/look/tex/cab/orm.png': str(self.run_dir / 'orm.png')},
            'reload': True})
        self.assertFalse(failed, res2)
        self.assertEqual(res2['status'], 'RELOADED')
        self.assertTrue(self.reloader.calls[-1]['render_only'])
        self.assertEqual((self.root / 'evidence/look/tex/cab/oak.png').read_bytes(), oak_raw)
        self.assertEqual((self.root / 'evidence/look/tex/cab/orm.png').read_bytes(), orm_raw)
        self.assertEqual(set(res2['files']), {'evidence/look/tex/cab/oak.png', 'evidence/look/tex/cab/orm.png'})
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'id-tex', robot_manager=RobotManager), id_before)

        # Updating look without files reuses existing scene texture and prunes orphaned orm texture.
        res3, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/cab/oak.png')})
        self.assertFalse(failed, res3)
        self.assertTrue((self.root / 'evidence/look/tex/cab/oak.png').is_file())
        self.assertFalse((self.root / 'evidence/look/tex/cab/orm.png').exists())

        # 3. Bad schema / object / fields refused cleanly without changing HEAD.
        head = repo.head()
        for label, args, needle in [
            ('bad schema', {'object': 'cab', 'look': make_look(schema='scene-recon.look.v1')}, 'scene-recon.look.v2'),
            ('object mismatch', {'object': 'cab', 'look': make_look(obj='other')}, 'must equal'),
            ('unknown object', {'object': 'missing', 'look': make_look(obj='missing')}, 'no scene object'),
            ('missing source', {'object': 'cab', 'look': {'schema': 'scene-recon.look.v2', 'object': 'cab',
                                                          'materials': {'m': {'roughness': 0.5}},
                                                          'assign': [{'geoms': '*', 'material': 'm'}]}}, 'source'),
            ('unused material', {'object': 'cab', 'look': {'schema': 'scene-recon.look.v2', 'object': 'cab',
                                                           'materials': {'a': {'roughness': 0.5, 'source': 'x'},
                                                                         'b': {'roughness': 0.2, 'source': 'x'}},
                                                           'assign': [{'geoms': '*', 'material': 'a'}]}}, 'not assigned'),
            ('unreferenced file', {'object': 'cab', 'look': make_look(),
                                   'files': {'evidence/look/tex/cab/unused.png': 'tex/oak.png'}}, 'not referenced'),
            ('null with files', {'object': 'cab', 'look': None,
                                 'files': {'evidence/look/tex/cab/oak.png': 'tex/oak.png'}}, 'does not accept files'),
        ]:
            with self.subTest(label):
                msg, failed = await self.call('ars_scene_set_look', args)
                self.assertTrue(failed, msg)
                self.assertIn(needle, msg)
                self.assertEqual(repo.head(), head)

        # 4. Path traversal, outside sources, wrong object tex folder, and git-ignored .agent/ paths refused on a CLEAN repo.
        outside = self.temp / 'outside.png'
        outside.write_bytes(oak_raw)
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        for label, args, needle in [
            ('dotdot in look', {'object': 'cab', 'look': make_look(tex='../outside.png')}, 'leaves the scene root'),
            ('absolute in look', {'object': 'cab', 'look': make_look(tex=outside.as_posix())}, 'must be relative to the scene root'),
            ('backslash in look', {'object': 'cab', 'look': make_look(tex='evidence\\look\\tex\\cab\\oak.png')}, 'expected a POSIX path relative to the scene root'),
            ('git-ignored .agent in look', {'object': 'cab', 'look': make_look(tex='.agent/tex/oak.png')}, 'git-ignored'),
            ('dotdot in files dest', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/cab/oak.png'),
                                      'files': {'../outside.png': 'tex/oak.png'}}, 'leaves the scene root'),
            ('dest outside look/tex/cab', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/oak.png'),
                                           'files': {'evidence/look/tex/oak.png': 'tex/oak.png'}},
             'must be under evidence/look/tex/cab/'),
            ('dest in other object folder', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/other/oak.png'),
                                             'files': {'evidence/look/tex/other/oak.png': 'tex/oak.png'}},
             'must be under evidence/look/tex/cab/'),
            ('dest outside look/tex', {'object': 'cab', 'look': make_look(tex='packs/cab/oak.png'),
                                       'files': {'packs/cab/oak.png': 'tex/oak.png'}},
             'must be under evidence/look/tex/cab/'),
            ('dotdot in files src', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/cab/oak.png'),
                                     'files': {'evidence/look/tex/cab/oak.png': '../outside.png'}}, 'parts must match'),
            ('arbitrary absolute files src', {'object': 'cab', 'look': make_look(tex='evidence/look/tex/cab/oak.png'),
                                              'files': {'evidence/look/tex/cab/oak.png': str(outside)}},
             'resolves outside .agent/ and the run records directory'),
        ]:
            with self.subTest(label):
                self.assertEqual(git(self.root, 'status', '--porcelain'), '')
                msg, failed = await self.call('ars_scene_set_look', args)
                self.assertTrue(failed, msg)
                self.assertNotIn('uncommitted changes', msg)
                self.assertIn(needle, msg)
                self.assertEqual(repo.head(), head)

        # 5. expected_head conflict when cab's look changed.
        stale_msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': make_look(), 'expected_head': base})
        self.assertTrue(failed)
        self.assertEqual(json.loads(stale_msg)['status'], 'CONFLICT')

        # 6. look: null removes the file and its now-unreferenced texture; identity stays unchanged; second null is UNCHANGED.
        removed, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None, 'reload': True, 'expected_head': repo.head()})
        self.assertFalse(failed, removed)
        self.assertEqual((removed['status'], removed['look']), ('RELOADED', None))
        self.assertTrue(self.reloader.calls[-1]['render_only'])
        self.assertFalse((self.root / 'evidence/look/cab.json').exists())
        self.assertFalse((self.root / 'evidence/look/tex/cab/oak.png').exists())
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'id-removed', robot_manager=RobotManager), id_before)
        again, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None})
        self.assertFalse(failed, again)
        self.assertEqual(again['status'], 'UNCHANGED')

    async def test_set_look_refuses_symlinks_on_clean_repo(self):
        """Committed symlinks on look JSON, texture destination, orphan, or .agent/ source are refused with specific errors."""
        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'tex').mkdir(parents=True, exist_ok=True)
        (agent / 'tex/oak.png').write_bytes(b'\x89PNG\r\n\x1a\noak')
        outside = self.temp / 'outside.png'
        outside.write_bytes(b'\x89PNG\r\n\x1a\noutside')
        # Symlink inside .agent/ escaping .agent/ (git-ignored so repo stays clean).
        (agent / 'tex/escape.png').symlink_to(outside)

        def make_look(tex=None):
            mat = {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1'}
            if tex is not None:
                mat['base_color_texture'] = {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}
            return {'schema': 'scene-recon.look.v2', 'object': 'cab', 'materials': {'oak': mat},
                    'assign': [{'geoms': '*', 'material': 'oak'}]}

        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        msg, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('evidence/look/tex/cab/oak.png'),
            'files': {'evidence/look/tex/cab/oak.png': 'tex/escape.png'}})
        self.assertTrue(failed, msg)
        self.assertNotIn('uncommitted changes', msg)
        self.assertIn('leaves .agent/', msg)

        # 1. Committed symlink escaping scene root referenced directly in look.
        (self.root / 'escape.png').symlink_to(outside)
        git(self.root, 'add', 'escape.png')
        git(self.root, 'commit', '-q', '-m', 'add escape symlink')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        head = repo.head()
        msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': make_look('escape.png')})
        self.assertTrue(failed, msg)
        self.assertNotIn('uncommitted changes', msg)
        self.assertIn('resolves outside the scene root', msg)
        self.assertEqual(repo.head(), head)

        # 2. Committed symlink at texture destination pointing inside the scene (scene.json) must be refused.
        scene_bytes = (self.root / 'scene.json').read_bytes()
        (self.root / 'evidence/look/tex/cab').mkdir(parents=True, exist_ok=True)
        (self.root / 'evidence/look/tex/cab/link.png').symlink_to(self.root / 'scene.json')
        git(self.root, 'add', 'evidence/look/tex/cab/link.png')
        git(self.root, 'commit', '-q', '-m', 'add internal texture symlink')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        head = repo.head()
        msg, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('evidence/look/tex/cab/link.png'),
            'files': {'evidence/look/tex/cab/link.png': 'tex/oak.png'}})
        self.assertTrue(failed, msg)
        self.assertNotIn('uncommitted changes', msg)
        self.assertIn('traverses a symlink', msg)
        self.assertEqual((self.root / 'scene.json').read_bytes(), scene_bytes)
        self.assertEqual(repo.head(), head)

        # 3. Committed symlink orphan cited by cab.json must not be deleted on look: null.
        (self.root / 'evidence/look/cab.json').write_text(json.dumps(make_look('evidence/look/tex/cab/link.png')), encoding='utf-8')
        git(self.root, 'add', 'evidence/look/cab.json')
        git(self.root, 'commit', '-q', '-m', 'look citing symlink')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        head = repo.head()
        msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None})
        self.assertTrue(failed, msg)
        self.assertNotIn('uncommitted changes', msg)
        self.assertIn('traverses a symlink', msg)
        self.assertEqual(repo.head(), head)

        # 4. Committed symlinked evidence/look directory pointing outside repo refused on write and null remove.
        outside_dir = self.temp / 'outside-look'
        outside_dir.mkdir()
        (outside_dir / 'cab.json').write_text('{"keep": true}', encoding='utf-8')
        git(self.root, 'rm', '-q', '-r', 'evidence/look')
        (self.root / 'evidence/look').symlink_to(outside_dir)
        git(self.root, 'add', 'evidence/look')
        git(self.root, 'commit', '-q', '-m', 'symlink evidence/look dir')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        head = repo.head()
        for label, payload in (('write', make_look()), ('remove', None)):
            with self.subTest(label):
                msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': payload})
                self.assertTrue(failed, msg)
                self.assertNotIn('uncommitted changes', msg)
                self.assertIn('traverses a symlink', msg)
                self.assertEqual((outside_dir / 'cab.json').read_text(encoding='utf-8'), '{"keep": true}')
                self.assertEqual(repo.head(), head)

    async def test_set_look_refuses_git_ignored_destinations(self):
        """Git-ignored look JSON or texture destinations are refused before writing or committing."""
        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'oak.png').write_bytes(b'\x89PNG\r\n\x1a\noak')
        (self.root / '.gitignore').write_bytes(b'.recon/\n.agent/\n*.png\n')
        git(self.root, 'add', '.gitignore')
        git(self.root, 'commit', '-q', '-m', 'ignore pngs')
        head = repo.head()
        look = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                'materials': {'oak': {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1',
                                      'base_color_texture': {'path': 'evidence/look/tex/cab/oak.png',
                                                             'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                'assign': [{'geoms': '*', 'material': 'oak'}]}
        msg, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': look, 'files': {'evidence/look/tex/cab/oak.png': 'oak.png'}})
        self.assertTrue(failed, msg)
        self.assertIn('git-ignored', msg)
        self.assertEqual(repo.head(), head)
        self.assertFalse((self.root / 'evidence/look/cab.json').exists())

        (self.root / '.gitignore').write_bytes(b'.recon/\n.agent/\nevidence/look/cab.json\n')
        git(self.root, 'add', '.gitignore')
        git(self.root, 'commit', '-q', '-m', 'ignore cab look json')
        head = repo.head()
        plain = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                 'materials': {'oak': {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1'}},
                 'assign': [{'geoms': '*', 'material': 'oak'}]}
        msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': plain})
        self.assertTrue(failed, msg)
        self.assertIn('git-ignored', msg)
        self.assertEqual(repo.head(), head)

    async def test_set_look_case_insensitive_and_samefile_pruning(self):
        """Pruning keeps a texture another look still cites via differing case or the same filesystem identity."""
        repo = SceneRepo.open(self.root / 'scene.json')
        res, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0.5, 0, 0.2], 'reload': True})
        self.assertFalse(failed, res)
        (self.root / 'evidence/look/tex/cab').mkdir(parents=True, exist_ok=True)
        (self.root / 'evidence/look/tex/pot').mkdir(parents=True, exist_ok=True)
        (self.root / 'evidence/look/tex/cab/Oak.png').write_bytes(b'\x89PNG\r\n\x1a\noak')
        hard_cab = self.root / 'evidence/look/tex/cab/HardA.png'
        hard_pot = self.root / 'evidence/look/tex/pot/HardB.png'
        hard_cab.write_bytes(b'\x89PNG\r\n\x1a\nhard')
        os.link(hard_cab, hard_pot)

        def look_doc(obj, tex, orm=None):
            mat = {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1',
                   'base_color_texture': {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}}
            if orm:
                mat['orm_texture'] = {'path': orm, 'projection': 'planar_xy', 'size': [0.5, 0.5]}
            return {'schema': 'scene-recon.look.v2', 'object': obj, 'materials': {'m': mat},
                    'assign': [{'geoms': '*', 'material': 'm'}]}

        (self.root / 'evidence/look/cab.json').write_text(
            json.dumps(look_doc('cab', 'evidence/look/tex/cab/Oak.png', 'evidence/look/tex/cab/HardA.png')), encoding='utf-8')
        # pot cites differing case 'oak.png' and hardlink 'HardB.png'
        (self.root / 'evidence/look/pot.json').write_text(
            json.dumps(look_doc('pot', 'evidence/look/tex/cab/oak.png', 'evidence/look/tex/pot/HardB.png')), encoding='utf-8')
        git(self.root, 'add', 'evidence/look')
        git(self.root, 'commit', '-q', '-m', 'add shared looks')
        self.reloader.commit = repo.head()

        removed, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None})
        self.assertFalse(failed, removed)
        self.assertFalse((self.root / 'evidence/look/cab.json').exists())
        self.assertTrue((self.root / 'evidence/look/tex/cab/Oak.png').is_file())
        self.assertTrue(hard_cab.is_file())

    async def test_set_look_model_referenced_texture_is_physical_and_never_pruned(self):
        """A texture referenced by an MJCF model (<hfield>) takes physics reload, changes evidence_identity, and is never
        pruned; an unrelated look texture with the same basename stays render-only."""
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager

        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        res, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0.5, 0, 0.2], 'reload': True})
        self.assertFalse(failed, res)
        # Add an MJCF <hfield> referencing evidence/look/tex/cab/height.png and a model texture cab/wood.png.
        hfield = self.root / 'evidence/look/tex/cab/height.png'
        hfield.parent.mkdir(parents=True, exist_ok=True)
        hfield.write_bytes(b'\x89PNG\r\n\x1a\nh1')
        (self.root / 'cab/wood.png').write_bytes(b'\x89PNG\r\n\x1a\nwood')
        cab_xml = self.root / 'cab/cab.xml'
        xml_text = cab_xml.read_text(encoding='utf-8').replace(' meshdir="meshes"', '')
        cab_xml.write_text(xml_text.replace(
            '<worldbody>',
            '<asset><hfield name="hf" file="../evidence/look/tex/cab/height.png" size="1 1 0.1 0.01"/>'
            '<texture name="wt" type="2d" file="wood.png"/></asset><worldbody>', 1), encoding='utf-8')
        git(self.root, 'add', '-A')
        git(self.root, 'commit', '-q', '-m', 'add model hfield and texture')
        self.reloader.commit = repo.head()

        id_base = evidence_identity(repo, repo.head(), self.temp / 'id-hf-0', robot_manager=RobotManager)
        (agent / 'h2.png').write_bytes(b'\x89PNG\r\n\x1a\nh2')
        look_hf = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                   'materials': {'m': {'base_color': [0.5, 0.5, 0.5], 'roughness': 0.5, 'source': 'frame 1',
                                       'base_color_texture': {'path': 'evidence/look/tex/cab/height.png',
                                                              'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                   'assign': [{'geoms': '*', 'material': 'm'}]}
        res, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': look_hf,
            'files': {'evidence/look/tex/cab/height.png': 'h2.png'}, 'reload': True})
        self.assertFalse(failed, res)
        self.assertEqual(res['status'], 'RELOADED')
        self.assertFalse(self.reloader.calls[-1]['render_only'])
        self.assertEqual(res.get('model_textures'), ['evidence/look/tex/cab/height.png'])
        id_after_hf = evidence_identity(repo, repo.head(), self.temp / 'id-hf-1', robot_manager=RobotManager)
        self.assertNotEqual(id_after_hf, id_base)

        # Removing cab's look must NEVER prune the model-referenced heightfield texture.
        rem, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None, 'reload': True})
        self.assertFalse(failed, rem)
        self.assertTrue(hfield.is_file())
        self.assertTrue(self.reloader.calls[-1]['render_only'])

        # Same basename (wood.png) in pot's look folder stays render-only and keeps evidence_identity unchanged.
        (agent / 'pot_wood.png').write_bytes(b'\x89PNG\r\n\x1a\npotwood')
        look_pot = {'schema': 'scene-recon.look.v2', 'object': 'pot',
                    'materials': {'w': {'base_color': [0.4, 0.3, 0.2], 'roughness': 0.5, 'source': 'frame 1',
                                        'base_color_texture': {'path': 'evidence/look/tex/pot/wood.png',
                                                               'projection': 'planar_xy', 'size': [0.3, 0.3]}}},
                    'assign': [{'geoms': '*', 'material': 'w'}]}
        res_pot, failed = await self.call('ars_scene_set_look', {
            'object': 'pot', 'look': look_pot,
            'files': {'evidence/look/tex/pot/wood.png': 'pot_wood.png'}, 'reload': True})
        self.assertFalse(failed, res_pot)
        self.assertTrue(self.reloader.calls[-1]['render_only'])
        self.assertEqual(evidence_identity(repo, repo.head(), self.temp / 'id-pot-wood', robot_manager=RobotManager), id_after_hf)

    async def test_set_look_ground_implicit_and_refusal(self):
        """ars_scene_set_look accepts object='ground' when implicit_ground=True (textures under
        evidence/look/tex/ground/, render-only reload, orphan pruning, expected_head checks implicit_ground) and
        refuses it with a clear message when implicit_ground=False."""
        repo = SceneRepo.open(self.root / 'scene.json')
        if repo.ensure_gitignore():
            git(self.root, 'add', '.gitignore')
            git(self.root, 'commit', '-q', '-m', 'ignore agent')
            self.reloader.commit = repo.head()
        agent = repo.prepare_agent_dir()
        (agent / 'tile.png').write_bytes(b'\x89PNG\r\n\x1a\ntile')
        base = repo.head()

        ground_look = {
            'schema': 'scene-recon.look.v2', 'object': 'ground',
            'materials': {'floor': {
                'base_color': [0.7, 0.7, 0.68], 'roughness': 0.65, 'source': 'frame 1',
                'base_color_texture': {'path': 'evidence/look/tex/ground/tile.png',
                                       'projection': 'planar_xy', 'size': [1.0, 1.0]}}},
            'assign': [{'geoms': '*', 'material': 'floor'}]}
        res, failed = await self.call('ars_scene_set_look', {
            'object': 'ground', 'look': ground_look,
            'files': {'evidence/look/tex/ground/tile.png': 'tile.png'},
            'reload': True, 'expected_head': base})
        self.assertFalse(failed, res)
        self.assertEqual(res['object'], 'ground')
        self.assertEqual(res['status'], 'RELOADED')
        self.assertTrue(self.reloader.calls[-1]['render_only'])
        self.assertTrue((self.root / 'evidence/look/ground.json').is_file())
        self.assertTrue((self.root / 'evidence/look/tex/ground/tile.png').is_file())

        # Removing ground look prunes orphan ground texture and stays render-only.
        rem, failed = await self.call('ars_scene_set_look', {
            'object': 'ground', 'look': None, 'reload': True, 'expected_head': repo.head()})
        self.assertFalse(failed, rem)
        self.assertTrue(self.reloader.calls[-1]['render_only'])
        self.assertFalse((self.root / 'evidence/look/ground.json').exists())
        self.assertFalse((self.root / 'evidence/look/tex/ground/tile.png').exists())

        # Turning implicit_ground off causes expected_head conflict for stale head and refuses new ground look.
        before_toggle = repo.head()
        scene_data = repo.scene()
        scene_data['implicit_ground'] = False
        repo.scene_json.write_text(json.dumps(scene_data, indent=1) + '\n', encoding='utf-8')
        git(self.root, 'add', 'scene.json')
        git(self.root, 'commit', '-q', '-m', 'disable implicit ground')
        self.reloader.commit = repo.head()

        stale_text, failed = await self.tools.call('ars_scene_set_look', {
            'object': 'ground', 'look': ground_look, 'expected_head': before_toggle})
        self.assertTrue(failed)
        stale = json.loads(stale_text)
        self.assertEqual(stale['status'], 'CONFLICT')
        self.assertIn('scene.json#implicit_ground', stale['changed'])

        refused, failed = await self.call('ars_scene_set_look', {
            'object': 'ground', 'look': ground_look, 'expected_head': repo.head()})
        self.assertTrue(failed)
        self.assertIn('implicit_ground=false', refused)

        # A ground look left over from before the toggle can still be removed (look=null).
        leftover = self.root / 'evidence/look/ground.json'
        leftover.parent.mkdir(parents=True, exist_ok=True)
        leftover.write_text(json.dumps(dict(ground_look, materials={'floor': {'base_color': [.5, .4, .3],
                                                                                'source': 'frame 1'}})), encoding='utf-8')
        git(self.root, 'add', 'evidence/look/ground.json')
        git(self.root, 'commit', '-q', '-m', 'leftover ground look')
        self.reloader.commit = repo.head()
        removed, failed = await self.call('ars_scene_set_look', {
            'object': 'ground', 'look': None, 'expected_head': repo.head()})
        self.assertFalse(failed, removed)
        self.assertFalse(leftover.exists())

        # 'ground' is reserved: no scene object may take the implicit ground's name.
        reserved, failed = await self.call('ars_asset_check', {'name': 'ground', 'spec': {}})
        self.assertTrue(failed)
        self.assertIn('reserved for the implicit ground', reserved)

    async def test_set_look_expected_head_actual_textures_and_worker_ownership(self):
        """expected_head conflicts on actual texture paths written/referenced/removed, and delegated workers own only tex/<item>/."""
        from ars.front.agent_terminal.backend import tags

        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'oak.png').write_bytes(b'\x89PNG\r\n\x1a\noak')
        res, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0.5, 0, 0.2], 'reload': True})
        self.assertFalse(failed, res)
        shared = self.root / 'evidence/look/tex/shared.png'
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_bytes(b'\x89PNG\r\n\x1a\nv1')
        cab_look = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                    'materials': {'m': {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1',
                                        'base_color_texture': {'path': 'evidence/look/tex/shared.png',
                                                               'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                    'assign': [{'geoms': '*', 'material': 'm'}]}
        (self.root / 'evidence/look/cab.json').write_text(json.dumps(cab_look), encoding='utf-8')
        git(self.root, 'add', 'evidence/look')
        git(self.root, 'commit', '-q', '-m', 'cab cites shared texture')
        h0 = repo.head()
        shared.write_bytes(b'\x89PNG\r\n\x1a\nv2')
        git(self.root, 'add', 'evidence/look/tex/shared.png')
        git(self.root, 'commit', '-q', '-m', 'update shared texture')
        self.reloader.commit = repo.head()

        # Stale expected_head conflicts when removing cab's look (which references shared.png) or re-referencing shared.png.
        msg, failed = await self.call('ars_scene_set_look', {'object': 'cab', 'look': None, 'expected_head': h0})
        self.assertTrue(failed, msg)
        body = json.loads(msg)
        self.assertEqual(body['status'], 'CONFLICT')
        self.assertIn('evidence/look/tex/shared.png', body['changed'])

        # Concurrent edit to pot does not conflict with cab.
        h1 = repo.head()
        res_pot, failed = await self.call('ars_scene_move_object', {'name': 'pot', 'position': [0.6, 0, 0.2], 'reload': True})
        self.assertFalse(failed, res_pot)
        worker_cab = tags.FULL._replace(classes=tags.WORKER_CLASSES, items=frozenset({'cab'}))
        cab_owned = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                     'materials': {'m': {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1',
                                         'base_color_texture': {'path': 'evidence/look/tex/cab/oak.png',
                                                                'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                     'assign': [{'geoms': '*', 'material': 'm'}]}
        text, failed = await self.tools.call('ars_scene_set_look', {
            'object': 'cab', 'look': cab_owned,
            'files': {'evidence/look/tex/cab/oak.png': 'oak.png'}, 'expected_head': h1}, access=worker_cab)
        self.assertFalse(failed, text)
        h2 = json.loads(text)['commit']

        # Worker cannot write textures outside evidence/look/tex/cab/.
        for bad_dest in ('evidence/look/tex/shared.png', 'evidence/look/tex/pot/oak.png'):
            text, failed = await self.tools.call('ars_scene_set_look', {
                'object': 'cab', 'look': cab_owned,
                'files': {bad_dest: 'oak.png'}, 'expected_head': h2}, access=worker_cab)
            self.assertTrue(failed, text)
            self.assertIn('evidence/look/tex/cab/', text)
            self.assertEqual(repo.head(), h2)

    async def test_set_look_refuses_reparse_points_and_preserves_hardlinks(self):
        """Windows directory junctions / NTFS reparse points are refused even when resolve() would follow them, and
        atomic temp+os.replace writes sever existing hard links instead of overwriting files outside the scene."""
        from ars.base.project import scene_repo as scene_repo_mod
        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'oak1.png').write_bytes(b'\x89PNG\r\n\x1a\noak-v1')
        (agent / 'oak2.png').write_bytes(b'\x89PNG\r\n\x1a\noak-v2')

        def make_look(tex):
            return {'schema': 'scene-recon.look.v2', 'object': 'cab',
                    'materials': {'m': {'base_color': [0.5, 0.4, 0.3], 'roughness': 0.5, 'source': 'test',
                                        'base_color_texture': {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                    'assign': [{'geoms': '*', 'material': 'm'}]}

        res, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('evidence/look/tex/cab/oak.png'),
            'files': {'evidence/look/tex/cab/oak.png': 'oak1.png'},
        })
        self.assertFalse(failed, res)
        # Hard-link an outside file to both the look JSON and the texture, then overwrite via ars_scene_set_look.
        outside_tex = self.temp / 'hardlinked_outside.png'
        outside_json = self.temp / 'hardlinked_outside.json'
        tex_path = self.root / 'evidence/look/tex/cab/oak.png'
        json_path = self.root / 'evidence/look/cab.json'
        os.link(tex_path, outside_tex)
        os.link(json_path, outside_json)
        orig_json = outside_json.read_bytes()
        res2, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': {**make_look('evidence/look/tex/cab/oak.png'), 'note': 'v2'},
            'files': {'evidence/look/tex/cab/oak.png': 'oak2.png'},
        })
        self.assertFalse(failed, res2)
        self.assertEqual(tex_path.read_bytes(), b'\x89PNG\r\n\x1a\noak-v2')
        self.assertEqual(outside_tex.read_bytes(), b'\x89PNG\r\n\x1a\noak-v1')
        self.assertEqual(outside_json.read_bytes(), orig_json)

        # Simulated Windows directory junction / NTFS reparse point on evidence/look must be refused.
        head = repo.head()
        look_dir = (self.root / 'evidence/look').resolve()
        real_lstat = os.lstat

        def fake_lstat(path):
            st = real_lstat(path)
            if Path(path) == look_dir:
                return types.SimpleNamespace(st_mode=st.st_mode, st_reparse_tag=0xA0000003)
            return st

        with patch.object(scene_repo_mod.os, 'lstat', side_effect=fake_lstat):
            msg, failed = await self.call('ars_scene_set_look', {
                'object': 'cab', 'look': make_look('evidence/look/tex/cab/oak.png'),
                'files': {'evidence/look/tex/cab/oak.png': 'oak1.png'},
            })
        self.assertTrue(failed, msg)
        self.assertIn('reparse point', msg)
        self.assertEqual(repo.head(), head)

    async def test_set_look_shared_texture_case_conflict_worker_refusal_and_parent_report(self):
        """Case-insensitive expected_head conflict on shared textures; overwriting a texture cited by another object's
        look is refused for delegated workers and reported in `shared_textures` for the parent; malformed other look
        with non-empty list `materials` does not break unrelated edits."""
        from ars.front.agent_terminal.backend.tags import Access
        from ars.front.agent_terminal.session.common import CALL_ACCESS
        from ars.front.agent_terminal.tools.scene_head import head_conflict, object_targets

        res, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0.5, 0, 0.05], 'reload': True})
        self.assertFalse(failed, res)
        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'oak_v1.png').write_bytes(b'\x89PNG\r\n\x1a\noak-v1')
        (agent / 'oak_v2.png').write_bytes(b'\x89PNG\r\n\x1a\noak-v2')

        def make_look(obj, tex):
            return {'schema': 'scene-recon.look.v2', 'object': obj,
                    'materials': {'m': {'base_color': [0.5, 0.4, 0.3], 'roughness': 0.5, 'source': 'test',
                                        'base_color_texture': {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                    'assign': [{'geoms': '*', 'material': 'm'}]}

        # Commit a malformed unrelated look file with a non-empty `materials` list; edits on cab/pot must not crash.
        (self.root / 'evidence/look').mkdir(parents=True, exist_ok=True)
        (self.root / 'evidence/look/broken.json').write_text('{"schema": "scene-recon.look.v2", "object": "broken", "materials": ["bad"]}', encoding='utf-8')
        git(self.root, 'add', 'evidence/look/broken.json')
        git(self.root, 'commit', '-q', '-m', 'add malformed look')
        self.reloader.commit = repo.head()

        res, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('cab', 'evidence/look/tex/cab/Oak.png'),
            'files': {'evidence/look/tex/cab/Oak.png': 'oak_v1.png'}, 'reload': True,
        })
        self.assertFalse(failed, res)
        self.assertNotIn('shared_textures', res)

        # pot cites cab's committed Oak.png.
        res, failed = await self.call('ars_scene_set_look', {
            'object': 'pot', 'look': make_look('pot', 'evidence/look/tex/cab/Oak.png'), 'reload': True,
        })
        self.assertFalse(failed, res)
        shared_head = repo.head()

        # Delegated worker for cab is REFUSED when overwriting Oak.png (also case-insensitively oak.png) cited by pot.
        worker_access = Access(tier=1, role='build', classes=frozenset({'scene-edit'}), tags=frozenset({'meta', 'structure'}), items=frozenset({'cab'}))
        for dest in ('evidence/look/tex/cab/Oak.png', 'evidence/look/tex/cab/oak.png'):
            msg, failed = await self.tools.call('ars_scene_set_look', {
                'object': 'cab', 'look': make_look('cab', dest),
                'files': {dest: 'oak_v2.png'}, 'expected_head': shared_head,
            }, access=worker_access)
            self.assertTrue(failed, msg)
            self.assertIn('delegated worker may not overwrite textures cited by other objects', msg)
            self.assertIn('pot', msg)
            self.assertEqual(repo.head(), shared_head)

        # Parent overwrites Oak.png: allowed, and result reports shared_textures={'evidence/look/tex/cab/Oak.png': ['pot']}.
        res, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('cab', 'evidence/look/tex/cab/Oak.png'),
            'files': {'evidence/look/tex/cab/Oak.png': 'oak_v2.png'}, 'reload': True,
        })
        self.assertFalse(failed, res)
        self.assertEqual(res.get('shared_textures'), {'evidence/look/tex/cab/Oak.png': ['pot']})

        # Case-insensitive head_conflict: pot referencing lowercase oak.png catches the commit that changed Oak.png.
        pot_args = {'object': 'pot', 'look': make_look('pot', 'evidence/look/tex/cab/oak.png')}
        hits = head_conflict(repo, shared_head, repo.head(), object_targets('ars_scene_set_look', pot_args),
                             tool='ars_scene_set_look', arguments=pot_args)
        self.assertTrue(hits)
        self.assertIn('evidence/look/tex/cab/Oak.png', hits)

    async def test_set_look_model_referenced_texture_worker_refusal_and_parent_report(self):
        """A texture referenced by any MJCF model (even another object with no look file, via a .inc include or
        differently cased path, or the worker's own object) is physical: a delegated worker may never overwrite it,
        while the parent succeeds and receives it in `model_textures`."""
        from ars.front.agent_terminal.backend.tags import Access

        repo = SceneRepo.open(self.root / 'scene.json')
        agent = repo.prepare_agent_dir()
        (agent / 'h_v2.png').write_bytes(b'\x89PNG\r\n\x1a\nh-v2')
        (agent / 'own_v2.png').write_bytes(b'\x89PNG\r\n\x1a\nown-v2')
        res, failed = await self.call('ars_scene_add_object', {'name': 'pot', 'spec': POT, 'position': [0.5, 0, 0.2], 'reload': True})
        self.assertFalse(failed, res)

        # pot has NO look file; its MJCF includes a .inc fragment referencing cab's texture with uppercase filename.
        pot_xml = self.root / 'pot/pot.xml'
        (self.root / 'pot/terrain.inc').write_text(
            '<mujocoinclude><asset>'
            '<hfield name="pot_hf" file="../evidence/look/tex/cab/HEIGHT.PNG" size="1 1 0.1 0.01"/>'
            '</asset></mujocoinclude>',
            encoding='utf-8',
        )
        pot_text = pot_xml.read_text(encoding='utf-8').replace(' meshdir="meshes"', '')
        pot_xml.write_text(pot_text.replace(
            '<worldbody>', '<include file="terrain.inc"/><worldbody>', 1), encoding='utf-8')
        # cab's own MJCF also references another texture in evidence/look/tex/cab/.
        cab_xml = self.root / 'cab/cab.xml'
        cab_text = cab_xml.read_text(encoding='utf-8').replace(' meshdir="meshes"', '')
        cab_xml.write_text(cab_text.replace(
            '<worldbody>',
            '<asset><hfield name="cab_hf" file="../evidence/look/tex/cab/own_hf.png" size="1 1 0.1 0.01"/></asset><worldbody>',
            1), encoding='utf-8')
        for name, raw in (('height.png', b'\x89PNG\r\n\x1a\nh-v1'), ('own_hf.png', b'\x89PNG\r\n\x1a\nown-v1')):
            p = self.root / 'evidence/look/tex/cab' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        git(self.root, 'add', 'pot/pot.xml', 'pot/terrain.inc', 'cab/cab.xml', 'evidence/look/tex/cab')
        git(self.root, 'commit', '-q', '-m', 'models reference textures in cab look dir')
        self.reloader.commit = repo.head()
        base_head = repo.head()

        def make_look(path):
            return {'schema': 'scene-recon.look.v2', 'object': 'cab',
                    'materials': {'m': {'base_color': [0.5, 0.5, 0.5], 'roughness': 0.5, 'source': 'frame 1',
                                        'base_color_texture': {'path': path, 'projection': 'planar_xy', 'size': [0.5, 0.5]}}},
                    'assign': [{'geoms': '*', 'material': 'm'}]}

        # Delegated worker owning cab is REFUSED on both pot's (no-look) hfield texture and cab's own hfield texture.
        worker_access = Access(tier=1, role='build', classes=frozenset({'scene-edit'}),
                               tags=frozenset({'meta', 'structure'}), items=frozenset({'cab'}))
        for dest, src in (('evidence/look/tex/cab/height.png', 'h_v2.png'),
                          ('evidence/look/tex/cab/own_hf.png', 'own_v2.png')):
            with self.subTest(dest=dest):
                msg, failed = await self.tools.call('ars_scene_set_look', {
                    'object': 'cab', 'look': make_look(dest),
                    'files': {dest: src}, 'expected_head': base_head,
                }, access=worker_access)
                self.assertTrue(failed, msg)
                self.assertIn('model-referenced', msg)
                self.assertEqual(repo.head(), base_head)

        # Parent caller succeeds, gets model_textures reported in result, and triggers full physics reload.
        res, failed = await self.call('ars_scene_set_look', {
            'object': 'cab', 'look': make_look('evidence/look/tex/cab/height.png'),
            'files': {'evidence/look/tex/cab/height.png': 'h_v2.png'}, 'reload': True,
        })
        self.assertFalse(failed, res)
        self.assertEqual(res.get('model_textures'), ['evidence/look/tex/cab/height.png'])
        self.assertNotIn('shared_textures', res)
        self.assertFalse(self.reloader.calls[-1]['render_only'])

    async def test_linked_agent_dir_is_refused(self):
        """A symlinked .agent directory must not widen allowed source roots for write_records or set_look."""
        from ars.base.project.scene_repo import SceneRepoError
        repo = SceneRepo.open(self.root / 'scene.json')
        outside_dir = self.temp / 'outside_agent'
        outside_dir.mkdir()
        (outside_dir / 'secret.png').write_bytes(b'\x89PNG\r\n\x1a\nsecret')
        (outside_dir / 'note.md').write_text('# secret\n', encoding='utf-8')
        # Ensure .agent/ is gitignored before replacing it with a symlink so repo stays clean.
        agent = repo.prepare_agent_dir()
        (agent / 'records').rmdir()
        agent.rmdir()
        try:
            os.symlink(outside_dir, self.root / '.agent', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks unavailable')
        # Git's `/.agent/` only ignores directories, not symlinks; ignore the symlink too so repo stays clean.
        exclude = repo.git_dir / 'info' / 'exclude'
        exclude.write_text(exclude.read_text(encoding='utf-8') + '/.agent\n', encoding='utf-8')
        self.assertEqual(git(self.root, 'status', '--porcelain'), '')
        with self.assertRaisesRegex(SceneRepoError, 'symlink or reparse point'):
            repo.prepare_agent_dir()
        head = repo.head()
        for tool, args in [
            ('ars_scene_set_look', {
                'object': 'cab',
                'look': {'schema': 'scene-recon.look.v2', 'object': 'cab',
                         'materials': {'m': {'base_color': [0.5, 0.5, 0.5], 'roughness': 0.5, 'source': 's',
                                             'base_color_texture': {'path': 'evidence/look/tex/cab/s.png', 'projection': 'planar_xy', 'size': [1, 1]}}},
                         'assign': [{'geoms': '*', 'material': 'm'}]},
                'files': {'evidence/look/tex/cab/s.png': str(outside_dir / 'secret.png')},
            }),
            ('ars_scene_write_records', {'files': {'evidence/final/secret.png': str(outside_dir / 'secret.png')}}),
            ('ars_scene_write_records', {'files': {'log.md': 'note.md'}}),
        ]:
            with self.subTest(tool=tool):
                msg, failed = await self.call(tool, args)
                self.assertTrue(failed, msg)
                self.assertIn('symlink or reparse point', msg)
                self.assertEqual(repo.head(), head)

    async def test_write_evidence_refuses_look(self):
        """ars_scene_write_evidence refuses kind='look'/'looks' and look-shaped payloads, allows non-look surveys."""
        repo = SceneRepo.open(self.root / 'scene.json')
        head = repo.head()
        look_payload = {'schema': 'scene-recon.look.v2', 'object': 'cab',
                        'materials': {'oak': {'base_color': [0.4, 0.25, 0.15], 'source': 'frame 1'}},
                        'assign': [{'geoms': '*', 'material': 'oak'}]}
        for label, args in [
            ('kind=look', {'object': 'cab', 'kind': 'look', 'payload': look_payload}),
            ('kind=looks', {'object': 'cab', 'kind': 'looks', 'payload': look_payload}),
            ('entries look', {'object': 'cab', 'entries': [{'kind': 'limitations', 'payload': ['ok']},
                                                           {'kind': 'look', 'payload': look_payload}]}),
            ('look schema under other kind', {'object': 'cab', 'kind': 'appearance', 'payload': look_payload}),
            ('look-shaped materials+assign under other kind', {
                'object': 'cab', 'kind': 'surface',
                'payload': {'materials': look_payload['materials'], 'assign': look_payload['assign']}}),
        ]:
            with self.subTest(label):
                msg, failed = await self.call('ars_scene_write_evidence', args)
                self.assertTrue(failed, msg)
                self.assertIn('ars_scene_set_look', msg)
                self.assertEqual(repo.head(), head)

        # Legitimate physical-material survey with materials/assign keys in non-look shapes is allowed.
        for label, payload in [
            ('survey list+dict', {'materials': ['wood', 'steel'], 'assign': {'top': 'sample_1'}}),
            ('survey dict+part-rows', {'materials': {'wood': {'density': 600}}, 'assign': [{'part': 'top', 'sample': 's1'}]}),
        ]:
            with self.subTest(label):
                res, failed = await self.call('ars_scene_write_evidence', {
                    'object': 'cab', 'kind': 'material_survey', 'payload': payload})
                self.assertFalse(failed, res)

        # write_records also hints ars_scene_set_look when given an evidence/look/ destination.
        agent = repo.prepare_agent_dir()
        (agent / 'cab.json').write_text(json.dumps(look_payload), encoding='utf-8')
        msg, failed = await self.call('ars_scene_write_records', {'files': {'evidence/look/cab.json': 'cab.json'}})
        self.assertTrue(failed, msg)
        self.assertIn('ars_scene_set_look', msg)

    async def test_set_lighting_stores_portable_paths(self):
        """ars_scene_set_lighting checks the fields and stores the environment map scene-relative or through
        ${ARS_CATALOGUE_ROOT}, the two forms seal accepts; null restores the default stage."""
        written = []

        async def fields(tools, tool, values, **options):
            written.append(values)
            return {'status': 'RELOADED'}
        catalogue = self.temp / 'catalogue'
        (catalogue / 'content' / 'environments').mkdir(parents=True)
        (catalogue / 'content' / 'environments' / 'sky.hdr').write_bytes(b'#?RADIANCE')
        (self.root / 'env').mkdir()
        (self.root / 'env' / 'room.hdr').write_bytes(b'#?RADIANCE')
        (self.temp / 'outside.hdr').write_bytes(b'#?RADIANCE')
        light = {'type': 'directional', 'direction': [0, 0, -1], 'color': [1, 1, 1], 'intensity_lux': 8}
        with patch.object(scene_tools.SceneTools, '_scene_fields', fields), patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(catalogue)}):
            result = await self.tools.ars_scene_set_lighting({'lights': [light], 'environment': {'hdr': 'env/room.hdr'}})
            self.assertEqual(result['lighting']['environment']['hdr'], 'env/room.hdr')
            result = await self.tools.ars_scene_set_lighting({'environment': {'hdr': str(catalogue / 'content/environments/sky.hdr')}})
            self.assertEqual(result['lighting']['environment']['hdr'], '${ARS_CATALOGUE_ROOT}/content/environments/sky.hdr')
            await self.tools.ars_scene_set_lighting({'environment': {'hdr': '${ARS_CATALOGUE_ROOT}/content/environments/sky.hdr'}})
            await self.tools.ars_scene_set_lighting(None)
            for bad, message in ((str(self.temp / 'outside.hdr'), 'outside the scene repository'), ('env/missing.hdr', 'not found')):
                with self.subTest(bad), self.assertRaisesRegex(scene_tools.ToolError, message):
                    await self.tools.ars_scene_set_lighting({'environment': {'hdr': bad}})
            for bad in ({'materials': []}, {'lights': [dict(light, intensity_lux=-1)]}, [light]):
                with self.subTest(bad), self.assertRaises(scene_tools.ToolError):
                    await self.tools.ars_scene_set_lighting(bad)
        self.assertEqual([w['lighting'] and w['lighting'].get('environment', {}).get('hdr') for w in written],
                         ['env/room.hdr', '${ARS_CATALOGUE_ROOT}/content/environments/sky.hdr',
                          '${ARS_CATALOGUE_ROOT}/content/environments/sky.hdr', None])

    async def test_scene_edits_do_not_ask(self):
        """Scene edits commit and reload without consulting ask()."""
        for index, answer in enumerate(('interrupted', 'withdrawn', 'timeout', None, False), 1):
            with self.subTest(answer):
                head = git(self.root, 'rev-parse', 'HEAD')
                self.answer = answer
                result, failed = await self.call('ars_scene_move_object', {'name': 'cab', 'position': [index, 0, 0], 'reload': True})
                self.assertFalse(failed, result)
                self.assertNotEqual(git(self.root, 'rev-parse', 'HEAD'), head)
                self.assertEqual(git(self.root, 'status', '--porcelain'), '')
                self.assertEqual(len(self.reloader.calls), index)
                self.assertEqual(self.asked, [])

    def test_build_mode_session_cwd_and_sandbox(self):
        from ars.front.agent_terminal.session.config import read_config
        from ars.front.agent_terminal.session.routes import _agent_cwd
        on = {'ARS_AGENT_TERMINAL': '1'}
        config = read_config(_agent_cwd(on, self.startup))
        self.assertEqual((config.cwd, config.sandbox), ((self.root / '.agent').resolve(), 'workspace-write'))
        self.assertEqual(read_config(_agent_cwd({**on, 'ARS_AGENT_TERMINAL_SANDBOX': 'read-only'}, self.startup)).sandbox,
                         'read-only')
        with self.assertRaises(ValueError):
            _agent_cwd({**on, 'ARS_AGENT_TERMINAL_SANDBOX': 'danger-full-access'}, self.startup)
        explicit = {**on, 'ARS_AGENT_TERMINAL_CWD': str(self.temp)}
        self.assertEqual(_agent_cwd(explicit, self.startup), explicit)
        outside = types.SimpleNamespace(config=self.temp / 'cab' / 'cab.xml')
        self.assertEqual(_agent_cwd(on, outside), on)
        self.assertEqual(_agent_cwd({}, self.startup), {})

    def test_ars_cli_switch_and_session_rules(self):
        """ARS_AGENT_ARS_CLI (default on): the worker interpreter as ARS_PYTHON plus one rule line; '0' hides both."""
        from aiohttp import web
        from ars.front.agent_terminal.session.config import read_config
        from ars.front.agent_terminal.session.routes import attach
        from ars.front.agent_terminal.tools.core import RULES, session_rules
        on = {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CODEX': sys.executable, 'ARS_WARM_PYTHON': '0'}
        self.assertTrue(read_config(on).ars_cli)
        self.assertFalse(read_config({**on, 'ARS_AGENT_ARS_CLI': '0'}).ars_cli)
        with self.assertRaises(ValueError):
            read_config({**on, 'ARS_AGENT_ARS_CLI': 'yes'})
        self.assertEqual(session_rules(None), RULES)
        self.assertEqual(session_rules('py'), RULES + '\n' + scene_tools.ARS_CLI_RULE)
        self.assertIn('ARS_PYTHON', scene_tools.ARS_CLI_RULE)

        async def control(command):
            return {}
        for environ, expected in ((on, 'python'), ({**on, 'ARS_AGENT_ARS_CLI': '0'}, None)):
            with self.subTest(environ.get('ARS_AGENT_ARS_CLI')):
                service = attach(web.Application(), environ, self.startup, control)
                self.assertEqual(service.ars_python, expected)

    async def checks(self, running, usage=0, args=('--phase', 'pre-trial')):
        """ars_checks with a stub checks CLI; `running`: the worker's revision, `usage`: the exit code of its
        --world-request run. (argv of each CLI run, worker reads, result)"""
        head = git(self.root, 'rev-parse', 'HEAD')
        self.reloader.commit, self.startup.device = running, 'cuda'
        self.tools.peer = types.SimpleNamespace(sessions={0: types.SimpleNamespace(backend=types.SimpleNamespace(agent_env={}))},
                                                config=types.SimpleNamespace(cwd=str(self.root)), recorders={})
        runs, reads, polls = [], [], iter(['PENDING', 'READY'])

        real = scene_tools.start_watched

        def start(argv, **kwargs):
            args = argv[3:]
            i = args.index('--scene')  # the tool adds the current scene
            runs.append(args[:i] + args[i+2:])
            asked = '--world-request' in argv
            out = json.dumps({'steps': 500, 'commit': head, 'tree': 't'}) if asked else 'scorecard'
            script = f'import sys;sys.stdout.write({out!r});sys.exit({usage if asked else 0})'
            return real([sys.executable, '-c', script], **kwargs)

        async def read(kind, command, payload=None, folder=False):
            reads.append((kind, payload['action']))
            if payload['action'] == 'start':
                return {'status': 'ACCEPTED'}, Path('/worker')
            return {'status': next(polls)}
        self.tools.bridge.read = read
        self.tools.flush_scene = AsyncMock(side_effect=lambda tool: runs.append('flush'))
        with patch.object(scene_tools, 'start_watched', start):
            result, failed = await self.call('ars_checks', {'args': list(args)})
        self.assertFalse(failed, result)
        if not usage:
            self.assertEqual((result['exit_code'], result['output']), (0, 'scorecard'))
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOLS
        self.assertFalse(tags.untagged(result, TOOLS['ars_checks'].fields))  # every result field has a detail tag
        return runs, reads, result

    async def test_checks_run_the_device_lanes_on_the_worker(self):
        runs, reads, result = await self.checks(git(self.root, 'rev-parse', 'HEAD'))
        job = Path(result['world'])
        self.assertEqual(job.parent, Path('/worker/check-world'))
        job_arg = json.loads(runs[2][-1])
        self.assertEqual(runs, ['flush', ['--phase', 'pre-trial', '--reuse', '--world-request', 'cuda'],
                                ['--phase', 'pre-trial', '--reuse', '--world-job', runs[2][-1]]])  # the CLI runs beside the job
        self.assertEqual(job_arg, {'dir': str(job), 'device': 'cuda', 'steps': 500,
                                   'commit': git(self.root, 'rev-parse', 'HEAD'), 'tree': 't'})
        self.assertEqual(reads, [('check_world', 'start'), ('check_world', 'result'), ('check_world', 'result')])

    async def test_checks_help_runs_the_cli_once(self):
        """--help: no flush of pending edits and no world request, the CLI once (T31: 36 s for a help text)."""
        runs, reads, result = await self.checks(git(self.root, 'rev-parse', 'HEAD'), args=['--help'])
        self.assertEqual((runs, reads, result['world']), ([['--help', '--reuse']], [], None))

    async def test_a_running_checks_call_shows_its_progress(self):
        """RUNNING answers of ars_checks: the finished module summaries without hints, the items in progress, the bound commit, and
        head_moved once HEAD is another commit."""
        from ars.front.agent_terminal.tools import calls
        from ars.front.agent_terminal.tools.checks_progress import CHECKS_RUNNING_FIELDS
        head = git(self.root, 'rev-parse', 'HEAD')
        self.startup.reloader = None  # subprocess lanes: one CLI run
        self.tools.peer = types.SimpleNamespace(sessions={0: types.SimpleNamespace(backend=types.SimpleNamespace(agent_env={}))},
                                                config=types.SimpleNamespace(cwd=str(self.root)), recorders={})
        self.tools.flush_scene = AsyncMock()
        hold = self.temp / 'hold'
        hold.touch()
        script = ('import json, os, sys, time\n'
                  f'print("checks: commit {head} in {self.root.as_posix()}", file=sys.stderr)\n'
                  'print("checks: [static] pass=4 warning=1  -> static.json", file=sys.stderr)\n'
                  'print("  WARNING VIS-11  cab: no look", file=sys.stderr)\n'
                  'print("    fix: write a look file  (1 s)", file=sys.stderr)\n'
                  'print("ARS_PROGRESS " + json.dumps(dict(schema="ars.progress.v1", stage="PHY-01", done=0, total=1, elapsed_s=0)),'
                  ' file=sys.stderr, flush=True)\n'
                  f'while os.path.exists({str(hold)!r}): time.sleep(.02)\n'
                  'print("scorecard")\n')
        real = scene_tools.start_watched
        arguments = {'args': ['--only', 'static,mj']}
        with patch.object(scene_tools, 'start_watched', lambda argv, **kwargs: real([sys.executable, '-c', script], **kwargs)), \
                patch.object(calls, 'BACKGROUND_S', 2):
            running, failed = await self.call('ars_checks', arguments)
            self.assertFalse(failed, running)
            elapsed = running['in_progress'][0].pop('elapsed_s')
            self.assertEqual({k: running[k] for k in CHECKS_RUNNING_FIELDS},
                             dict(modules=['[static] pass=4 warning=1  -> static.json\n  WARNING VIS-11  cab: no look'], in_progress=[{'item': 'PHY-01'}], commit=head,
                                  head_moved=False))
            self.assertGreaterEqual(elapsed, 0)
            git(self.root, 'commit', '--allow-empty', '-m', 'edit during the checks')
            with patch.object(calls, 'DETACH_S', .05):
                again, _ = await self.call('ars_checks', {**arguments, 'call_id': running['call_id']})
            self.assertEqual((again['status'], again['commit'], again['head_moved']), ('RUNNING', head, True))
            hold.unlink()
            with patch.object(calls, 'DETACH_S', 30):
                result, failed = await self.call('ars_checks', {**arguments, 'call_id': running['call_id']})
        self.assertEqual((failed, result['exit_code'], result['output'].splitlines()[-1]), (False, 0, 'scorecard'))
        self.assertEqual(result['stale'], f'bound to commit {head[:12]}; HEAD is now {git(self.root, "rev-parse", "HEAD")[:12]}')

    def scripted_checks(self, started):
        """ars_checks with a scripted CLI that names the HEAD it binds to, then waits until self.hold is removed."""
        self.startup.reloader = None  # subprocess lanes: one CLI run
        self.tools.peer = types.SimpleNamespace(sessions={0: types.SimpleNamespace(backend=types.SimpleNamespace(agent_env={}))},
                                                config=types.SimpleNamespace(cwd=str(self.root)), recorders={})
        self.tools.flush_scene = AsyncMock()
        self.hold = self.temp / 'hold'
        self.hold.touch()
        script = ('import os, subprocess, sys, time\n'
                  f'head = subprocess.check_output(["git", "-C", {str(self.root)!r}, "rev-parse", "HEAD"], text=True).strip()\n'
                  f'print("checks: commit " + head + " in {self.root.as_posix()}", file=sys.stderr, flush=True)\n'
                  f'while os.path.exists({str(self.hold)!r}): time.sleep(.02)\n'
                  'print("scorecard")\n')
        real = scene_tools.start_watched

        def start(argv, **kwargs):
            started.append(argv)
            return real([sys.executable, '-c', script], **kwargs)
        return patch.object(scene_tools, 'start_watched', start)

    async def test_background_checks_answer_on_a_later_reply_once(self):
        """ars_checks answers RUNNING after BACKGROUND_S; the same call on the same HEAD joins the run (one CLI run); the
        driver's trial start waits for it (pending_commits kind checks), a proof-render wait does not; the result comes on
        the session's next reply after it ended, once, and a collect by call_id then says where it went."""
        from ars.base.process import pending_commits
        from ars.front.agent_terminal.tools import calls
        started, arguments = [], {'args': ['--only', 'static']}
        with self.scripted_checks(started), patch.object(calls, 'BACKGROUND_S', .3):
            running, failed = await self.call('ars_checks', arguments)
            self.assertEqual((failed, running['status']), (False, 'RUNNING'), running)
            self.assertIn(calls.BACKGROUND_NOTE, running['note'])
            joined, _ = await self.call('ars_checks', arguments)
            self.assertEqual((joined['status'], joined['call_id'], len(started)), ('RUNNING', running['call_id'], 1))
            task = self.tools.runs[running['call_id']]['task']
            self.assertEqual((pending_commits.pending(self.root, ('commit', 'checks')), pending_commits.pending(self.root, ('render',))),
                             ([task], []))
            reply, failed = await self.call('ars_asset_stage', {'path': 'a.txt', 'text': 'a'})
            self.assertFalse(failed, reply)
            self.assertNotIn(calls.FINISHED_FIELD, reply)
            self.hold.unlink()
            await asyncio.wait_for(pending_commits.settled(self.root, ('commit', 'checks')), 30)
            reply, _ = await self.call('ars_asset_stage', {'path': 'b.txt', 'text': 'b'})
            entry = reply[calls.FINISHED_FIELD][running['call_id']]
            self.assertEqual((entry['tool'], entry['result']['exit_code'], entry['result']['output'].splitlines()[-1], 'stale' in entry),
                             ('ars_checks', 0, 'scorecard', False))
            again, _ = await self.call('ars_asset_stage', {'path': 'c.txt', 'text': 'c'})
            self.assertNotIn(calls.FINISHED_FIELD, again)
            refused, failed = await self.call('ars_checks', {**arguments, 'call_id': running['call_id']})
            self.assertTrue(failed)
            self.assertIn(calls.FINISHED_FIELD, refused)
        self.assertEqual((len(started), self.tools.runs), (1, {}))

    async def test_background_checks_of_an_old_commit_are_stale(self):
        """A commit while the checks run: their result says it is bound to the old commit, and the same call now starts a
        new run on the new HEAD (no join); a collect by call_id says it too."""
        from ars.base.process import pending_commits
        from ars.front.agent_terminal.tools import calls
        started, arguments = [], {'args': ['--only', 'static']}
        old = git(self.root, 'rev-parse', 'HEAD')
        with self.scripted_checks(started), patch.object(calls, 'BACKGROUND_S', .3):
            first, _ = await self.call('ars_checks', arguments)
            git(self.root, 'commit', '-q', '--allow-empty', '-m', 'edit during the checks')
            new = git(self.root, 'rev-parse', 'HEAD')
            second, _ = await self.call('ars_checks', arguments)
            self.assertEqual(second['status'], 'RUNNING')
            self.assertNotEqual(second['call_id'], first['call_id'])
            self.assertEqual(len(started), 2)
            self.hold.unlink()
            with patch.object(calls, 'DETACH_S', 30):
                collected, failed = await self.call('ars_checks', {**arguments, 'call_id': second['call_id']})
            self.assertFalse(failed, collected)
            self.assertNotIn('stale', collected)
            await asyncio.wait_for(pending_commits.settled(self.root), 30)
            reply, _ = await self.call('ars_asset_stage', {'path': 'a.txt', 'text': 'a'})
        finished = {**collected.get(calls.FINISHED_FIELD, {}), **reply.get(calls.FINISHED_FIELD, {})}  # whichever reply came after it ended
        self.assertEqual(list(finished), [first['call_id']])
        self.assertEqual(finished[first['call_id']]['stale'], f'bound to commit {old[:12]}; HEAD is now {new[:12]}')

    async def test_background_proof_render_holds_no_gate_and_records_wait_for_it(self):
        """A render of samples answers RUNNING after BACKGROUND_S and holds no scene gate (a records write commits while it
        runs); a records write naming its stills waits for it; the seal waits for it (pending_commits kind render), the
        trial start does not; its result comes on the next reply."""
        from PIL import Image
        from ars.base.process import pending_commits
        from ars.front.agent_terminal.tools import calls
        release = asyncio.Event()

        async def video(tools, group, *args, cwd=None):
            await release.wait()
            out = Path(args[args.index('--out') + 1])
            still = dict(view='overview', time_s=1., sample=0, step=0, sha256='0' * 64,
                         path=str(out.with_name(out.stem + '-overview-1.00s.png')))
            Image.new('RGB', (32, 20), (100, 100, 100)).save(still['path'])
            return dict(schema='ars.recording-video.v1', video=None, samples=str(args[0]), scene='scene.json', provenance={},
                        renderer='nyx_fast', ray_traced=True, cameras=['overview'], stills=[still], status='PASS'), {}
        arguments = {'samples': str(self.root / 'scene.json'), 'out': 'proof.mp4', 'stills': [1.0], 'video': False}
        with patch.object(scene_tools.SceneTools, '_ars', video), patch.object(calls, 'BACKGROUND_S', .1):
            running, failed = await self.call('ars_recording_render', arguments)
            self.assertEqual((failed, running['status']), (False, 'RUNNING'), running)
            task = self.tools.runs[running['call_id']]['task']
            self.assertEqual((pending_commits.pending(self.root), pending_commits.pending(self.root, ('commit', 'checks'))),
                             ([task], []))
            written, failed = await asyncio.wait_for(self.call('ars_scene_write_records', {'append': 'rendering the proof'}), 10)
            self.assertFalse(failed, written)
            self.assertNotIn(calls.FINISHED_FIELD, written)
            records = asyncio.ensure_future(self.call('ars_scene_write_records',
                                                      {'files': {'evidence/final/proof.png': 'proof-overview-1.00s.png'}}))
            await asyncio.sleep(.3)
            self.assertFalse(records.done())
            release.set()
            written, failed = await asyncio.wait_for(records, 10)
        self.assertFalse(failed, written)
        self.assertTrue((self.root / 'evidence/final/proof.png').is_file())
        entry = written[calls.FINISHED_FIELD][running['call_id']]
        self.assertEqual((entry['tool'], [s['path'] for s in entry['result']['stills']], 'stale' in entry),
                         ('ars_recording_render', ['proof-overview-1.00s.png'], True))  # the records commits moved HEAD
        self.assertEqual(pending_commits.pending(self.root), [])

    async def test_a_usage_error_ends_the_call_after_the_request_run(self):
        runs, reads, result = await self.checks(git(self.root, 'rev-parse', 'HEAD'), usage=scene_tools.USAGE_EXIT)
        self.assertEqual((runs, reads, result['exit_code'], result['world']),
                         (['flush', ['--phase', 'pre-trial', '--reuse', '--world-request', 'cuda']], [], scene_tools.USAGE_EXIT, None))

    async def test_checks_of_a_revision_the_worker_does_not_run_use_subprocess_lanes(self):
        runs, reads, result = await self.checks('0' * 40)
        self.assertEqual((runs[-1], reads, result['world']), (['--phase', 'pre-trial', '--reuse'], [], None))

    async def test_render_compare_frames_returns_source_beside_render(self):
        """compare_frames: each chosen source video frame beside each view's start-state still, returned as MCP image
        blocks (source left, render right, one height) plus the JSON result with the tagged `compare` rows."""
        import io
        import av
        import numpy as np
        from PIL import Image
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOLS, McpContent
        inputs = self.temp / 'inputs'
        inputs.mkdir()
        colours = [(10 * i, 200, 40) for i in range(6)]  # frame i is (10 i, 200, 40)
        with av.open(str(inputs / 'clip.mp4'), 'w') as container:
            stream = container.add_stream('mpeg4', rate=30)
            stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
            for colour in colours:
                frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), colour, np.uint8), format='rgb24')
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        (self.root / '.recon' / 'workspace.json').write_text(json.dumps(
            {'inputs': {'root': str(inputs), 'files': {'clip.mp4': '0' * 64, 'notes.txt': '1' * 64}}}))

        rendered = []

        async def video(tools, group, *args, cwd=None):  # start state: one still per view at 0 s
            out = Path(args[args.index('--out') + 1])
            asked = [args[i + 1] for i, a in enumerate(args) if a == '--camera']
            rendered.append(asked)
            stills = []
            for view, grey in (('overview', 90), ('ego', 160)):
                if asked and view not in asked:
                    continue
                path = out.with_name(f'{out.stem}-{view}-0.00s.png')
                Image.new('RGB', (40, 20), (grey,) * 3).save(path)
                stills.append(dict(view=view, time_s=0., sample=0, step=0, sha256='0' * 64, path=str(path)))
            return dict(schema='ars.recording-video.v1', video=None, renderer='nyx_fast', ray_traced=True, cameras=['overview', 'ego'],
                        size=[40, 20], stills=stills, status='PASS',
                        renderer_choice=dict(requested='auto', renderer='nyx_fast', note='OVRTX not installed')), {}
        with patch.object(scene_tools.SceneTools, '_ars', video):
            result, failed = await self.tools.call('ars_recording_render', {'out': 'cmp/look.mp4', 'compare_frames': [4]})
            self.assertFalse(failed, result)
            self.assertIsInstance(result, McpContent)
            *images, text = result
            self.assertEqual([b['type'] for b in images], ['image', 'image'])
            value = json.loads(text['text'])
            self.assertEqual(tags.untagged(tags.content_tree(result), TOOLS['ars_recording_render'].fields), [])
            self.assertEqual([(r['frame'], r['view'], r['returned'], r['path']) for r in value['compare']],
                             [(4, 'overview', True, 'cmp/look-frame4-overview.jpg'), (4, 'ego', True, 'cmp/look-frame4-ego.jpg')])
            self.assertAlmostEqual(value['compare'][0]['t_s'], 4 / 30, places=3)
            for block, row, grey in zip(images, value['compare'], (90, 160)):
                pair = np.asarray(Image.open(io.BytesIO(base64.b64decode(block['data']))).convert('RGB')).astype(int)
                # The 96x64 source is scaled to the 20 px render height (30 px wide), a 4 px gap, then the 40 px render.
                self.assertEqual((pair.shape[1], pair.shape[0]), (30 + 4 + 40, 20 + 18))
                self.assertEqual(list(row['size']), [74, 38])
                self.assertTrue((self.root / '.agent' / row['path']).is_file())
                self.assertLess(np.abs(pair[18 + 10, 15] - colours[4]).max(), 24)   # source half
                self.assertLess(np.abs(pair[18 + 10, 34 + 20] - grey).max(), 12)     # render half
            self.assertEqual(rendered[-1], [])  # plain frames without cameras: every camera renders

            async def pairs(arguments):
                result, failed = await self.tools.call('ars_recording_render', arguments)
                self.assertFalse(failed, result)
                *images, text = result
                rows = json.loads(text['text'])['compare']
                self.assertEqual(len(images), len(rows))
                return [(r['frame'], r['view']) for r in rows]
            # [frame, camera] items: exactly those pairs, and without `cameras` only the paired cameras render.
            self.assertEqual(await pairs({'out': 'cmp/p1.mp4', 'compare_frames': [[4, 'ego'], [1, 'overview']]}),
                             [(4, 'ego'), (1, 'overview')])
            self.assertEqual(rendered[-1], ['ego', 'overview'])
            # Plain frames as many as cameras pair positionally; otherwise every frame with every camera.
            self.assertEqual(await pairs({'out': 'cmp/p2.mp4', 'cameras': ['overview', 'ego'], 'compare_frames': [1, 4]}),
                             [(1, 'overview'), (4, 'ego')])
            self.assertEqual(await pairs({'out': 'cmp/p3.mp4', 'cameras': ['overview', 'ego'], 'compare_frames': [1]}),
                             [(1, 'overview'), (1, 'ego')])
            self.assertEqual(await pairs({'out': 'cmp/p4.mp4', 'compare_frames': [1, [4, 'ego']]}),
                             [(1, 'overview'), (1, 'ego'), (4, 'ego')])
            for n, (bad, cameras, reason) in enumerate(((list(range(9)), None, 'up to 8'), ([[1]], None, 'up to 8'),
                                                        ([[1, 'nope']], ['ego'], 'not in cameras'), ([99], None, 'past the last'))):
                text, failed = await self.tools.call('ars_recording_render', {'out': f'cmp/bad{n}.mp4', 'compare_frames': bad,
                                                                              **({'cameras': cameras} if cameras else {})})
                self.assertTrue(failed)
                self.assertIn(reason, text)
            (self.root / '.recon' / 'workspace.json').write_text(json.dumps({'inputs': {'root': str(inputs), 'files': {}}}))
            text, failed = await self.tools.call('ars_recording_render', {'out': 'cmp/none.mp4', 'compare_frames': [0]})
            self.assertTrue(failed)
            self.assertIn('one source video', text)
            # Without compare_frames the result stays one JSON text.
            text, failed = await self.tools.call('ars_recording_render', {'out': 'cmp/plain.mp4'})
            self.assertFalse(failed)
            self.assertNotIn('compare', json.loads(text))

            # Section view through ars_recording_render: invokes `ars render-view`, attaches beside frame, returns image
            # block + fully tagged JSON metadata, and refuses non-.png out or incompatible recording arguments.
            seen = []

            async def render_view(_self, group, *args, **_kw):
                self.assertEqual(group, 'render-view')
                seen.append([str(a) for a in args])
                out = Path(args[args.index('--out') + 1])
                Image.new('RGB', (64, 48), (90, 140, 190)).save(out)
                return dict(schema='ars.section-view.v1', view='top', persp=False, section='-,-,-,-,-,1.5',
                            focus='chair*', size=[64, 48], m_per_px=0.01, frame_box=[[-1, -1, 0], [1, 1, 1.5]],
                            cut_face_px=42, visible=['chair'], image=str(out), image_size=[64, 48],
                            reach={'floor_z': 0.0, 'cut_m': 1.5, 'body_m': 0.5, 'floors_m': {'floor': [4.0, 3.0]},
                                   'walkable_m2': 8.0, 'reachable_m2': 7.5, 'regions_m2': [7.5], 'passage_p5_m': 0.8,
                                   'seats_reached': {'chair': True}, 'doors_reached': {}},
                            reach_line='reach: walkable 8 m2, reachable 7.5 m2; not reached: none'), {}
            (self.root / '.recon' / 'workspace.json').write_text(json.dumps(
                {'inputs': {'root': str(inputs), 'files': {'clip.mp4': '0' * 64}}}))
            with patch.object(scene_tools.SceneTools, '_ars', render_view):
                res, failed = await self.tools.call('ars_recording_render', {
                    'out': 'views/plan.png',
                    'section': {'view': 'top', 'box': [None, None, None, None, None, 1.5], 'focus': 'chair*',
                                'hide': ['ceiling'], 'reach': True, 'beside': 4},
                })
                self.assertFalse(failed, res)
                self.assertIsInstance(res, McpContent)
                self.assertEqual([b['type'] for b in res], ['image', 'text'])
                self.assertEqual(tags.untagged(tags.content_tree(res), TOOLS['ars_recording_render'].fields), [])
                payload = json.loads(res[1]['text'])
                self.assertEqual(payload['schema'], 'ars.section-view.v1')
                self.assertEqual(payload['image'], 'views/plan.png')
                self.assertEqual(payload['beside']['frame'], 4)
                argv = seen[-1]
                self.assertIn('--section', argv)
                self.assertEqual(argv[argv.index('--section') + 1], '-,-,-,-,-,1.5')
                self.assertIn('--focus', argv)
                self.assertIn('--hide', argv)
                self.assertIn('--reach', argv)
                self.assertIn('--beside', argv)
                for bad_args, reason in (
                    ({'out': 'views/bad.mp4', 'section': {'view': 'top'}}, '.png'),
                    ({'out': 'views/bad2.png', 'section': {'view': 'top'}, 'cameras': ['ego']}, 'does not combine'),
                    ({'out': 'views/bad3.png', 'section': {'view': 'top', 'bogus': 1}}, 'unknown key'),
                ):
                    msg, failed = await self.tools.call('ars_recording_render', bad_args)
                    self.assertTrue(failed, bad_args)
                    self.assertIn(reason, msg)

    async def test_camera_fit_refines_the_committed_cameras_into_a_draft_file(self):
        """ars_camera_fit runs tools/camera_fit in process on the committed evidence/video.json
        cameras and correspondences, returns per-frame errors with scene-relative paths, writes `out` under .agent/ and
        names the ars_scene_write_evidence call that commits it; malformed arguments are refused before the run."""
        import numpy as np
        from scipy.spatial.transform import Rotation
        from ars.agent_workflows_verified.scene_tools.lib import project
        K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
        from test_camera_fit import camera
        c2w = camera()
        xyz = np.random.default_rng(1).uniform([-.4, -.4, 0], [.4, .4, .5], (8, 3))
        uv, _ = project(K, c2w, xyz)
        start = c2w.copy()
        start[:3, :3] = start[:3, :3] @ Rotation.from_euler('x', 10, degrees=True).as_matrix()
        text, failed = await self.tools.call('ars_camera_fit', {})
        self.assertTrue(failed)
        self.assertIn('seed cameras file', text)
        (self.root / 'evidence' / 'files').mkdir(parents=True, exist_ok=True)
        (self.root / 'evidence' / 'files' / 'cams.json').write_text(json.dumps({'frames': [
            dict(frame_id=5, file='f5.png', width=640, height=480, intrinsic_matrix=K.tolist(),
                 camera_to_world_opencv=start.tolist())]}))
        corr = [dict(point=f'p{i}', xyz=p.tolist(), observations=[dict(frame=5, uv=q.tolist())])
                for i, (p, q) in enumerate(zip(xyz, uv))]
        (self.root / 'evidence' / 'video.json').write_text(json.dumps(
            {'cameras': {'path': 'evidence/files/cams.json', 'sha256': '0' * 64}, 'correspondences': corr}))
        result, failed = await self.call('ars_camera_fit', {'out': 'cams/fit.json', 'held_out': ['p7']})
        self.assertFalse(failed, result)
        self.assertEqual(result['cameras']['path'], 'evidence/files/cams.json')
        row = result['frames'][0]
        self.assertEqual((row['frame'], row['solved'], row['held_out_points']), (5, True, 1))
        self.assertGreater(row['before']['median_px'], 20)
        self.assertLess(row['after']['median_px'], 0.5)
        self.assertLess(row['after']['held_out_median_px'], 0.5)
        self.assertEqual(result['out']['path'], '.agent/cams/fit.json')
        self.assertTrue(np.allclose(json.loads((self.root / '.agent' / 'cams' / 'fit.json').read_text())['frames'][0]
                                    ['camera_to_world_opencv'], c2w, atol=1e-4))
        self.assertEqual(result['commit'], dict(tool='ars_scene_write_evidence', object='video', scope='scene',
                                                kind='cameras', payload={'path': '.agent/cams/fit.json'}))
        self.assertIn('ars_scene_set_cameras', result['note'])
        self.assertLessEqual(set(result), set(scene_tools.SCENE_TOOL_TAGS['ars_camera_fit'][1]))  # every field tagged
        self.assertEqual(self.log()[-1:], ['init|'])  # nothing committed
        for arguments, reason in (({'out': 'cams/fit.json'}, 'exists or is not .json'),
                                  ({'correspondences': [{'xyz': [0, 0]}]}, 'needs xyz'),
                                  ({'frames': ['5']}, 'frames:'), ({'intrinsics': {'fx': 600}}, 'intrinsics.'),
                                  ({'frames': [9]}, 'no camera row for frames [9]')):
            text, failed = await self.tools.call('ars_camera_fit', arguments)
            self.assertTrue(failed, arguments)
            self.assertIn(reason, text)

    async def test_render_compare_frames_estimated_uses_the_frames_estimated_camera(self):
        """[N, "estimated"]: frame N beside a render from its estimated camera (evidence/video.json `cameras`), added to
        this render only as a world-fixed `estimated_<N>` row; plain frames skip other frames' estimated views; a frame
        without an estimate, or no estimates at all, is refused before rendering."""
        import av
        import numpy as np
        from PIL import Image
        inputs = self.temp / 'inputs'
        inputs.mkdir()
        with av.open(str(inputs / 'clip.mp4'), 'w') as container:
            stream = container.add_stream('mpeg4', rate=30)
            stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
            for _ in range(6):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((64, 96, 3), np.uint8), format='rgb24')))
            container.mux(stream.encode())
        (self.root / '.recon' / 'workspace.json').write_text(json.dumps(
            {'inputs': {'root': str(inputs), 'files': {'clip.mp4': '0' * 64}}}))
        calls = []

        async def video(tools, group, *args, cwd=None):
            out = Path(args[args.index('--out') + 1])
            asked = [args[i + 1] for i, a in enumerate(args) if a == '--camera']
            extra = [json.loads(args[i + 1]) for i, a in enumerate(args) if a == '--extra-camera']
            calls.append((asked, extra))
            stills = []
            for view in asked or ['overview', 'ego', *(row['id'] for row in extra)]:
                path = out.with_name(f'{out.stem}-{view}-0.00s.png')
                Image.new('RGB', (40, 20), (90, 90, 90)).save(path)
                stills.append(dict(view=view, time_s=0., sample=0, step=0, sha256='0' * 64, path=str(path)))
            return dict(schema='ars.recording-video.v1', video=None, stills=stills, status='PASS'), {}

        async def rows(arguments):
            result, failed = await self.tools.call('ars_recording_render', arguments)
            self.assertFalse(failed, result)
            return [(r['frame'], r['view']) for r in json.loads(result[-1]['text'])['compare']]
        with patch.object(scene_tools.SceneTools, '_ars', video):
            text, failed = await self.tools.call('ars_recording_render', {'out': 'est/none.mp4', 'compare_frames': [[2, 'estimated']]})
            self.assertTrue(failed)
            self.assertIn('no estimated camera for frames [2]', text)
            self.assertIn('has none', text)
            self.assertEqual(calls, [])
            c2w = np.eye(4)
            c2w[:3, 3] = [1., 2., 1.5]
            c2w[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # OpenCV camera looking along world +X
            estimates = {'frames': [dict(frame_id=2, file='a.png', width=4000, height=3000, camera_to_world_opencv=c2w.tolist(),
                                         intrinsic_matrix=[[3000, 0, 2000], [0, 3000, 1500], [0, 0, 1]]),
                                    dict(frame_id=4, file='b.png', width=96, height=64, intrinsic_matrix=None,
                                         camera_to_world_opencv=None)]}
            (self.root / 'evidence' / 'files').mkdir(parents=True, exist_ok=True)
            (self.root / 'evidence' / 'files' / 'cams.json').write_text(json.dumps(estimates))
            (self.root / 'evidence' / 'video.json').write_text(json.dumps({'cameras': {'path': 'evidence/files/cams.json',
                                                                                         'sha256': '0' * 64}}))
            self.assertEqual(await rows({'out': 'est/a.mp4', 'compare_frames': [[2, 'estimated'], [2, 'ego']]}),
                             [(2, 'estimated_2'), (2, 'ego')])
            asked, extra = calls[-1]
            self.assertEqual(asked, ['estimated_2', 'ego'])
            self.assertEqual(len(extra), 1)
            row = extra[0]
            self.assertEqual((row['id'], row['width'], row['height'], row['mount']['kind']), ('estimated_2', 2048, 1536, 'world'))
            self.assertEqual(row['mount']['position'], [1., 2., 1.5])
            self.assertAlmostEqual(row['intrinsics']['fx'], 3000 * 2048 / 4000)
            from scipy.spatial.transform import Rotation
            self.assertTrue(np.allclose(Rotation.from_quat(row['mount']['quaternion']).as_matrix(), c2w[:3, :3]))
            from ars.base.contracts.render.camera import Camera
            self.assertEqual(Camera.from_dict(row).id, 'estimated_2')
            # Plain frames pair with the scene's views, not with another frame's estimated view; explicit cameras keep theirs.
            self.assertEqual(await rows({'out': 'est/b.mp4', 'compare_frames': [1, [2, 'estimated']]}),
                             [(1, 'overview'), (1, 'ego'), (2, 'estimated_2')])
            self.assertEqual(await rows({'out': 'est/c.mp4', 'cameras': ['ego'], 'compare_frames': [[2, 'estimated'], 1]}),
                             [(2, 'estimated_2'), (1, 'ego')])
            self.assertEqual(calls[-1][0], ['ego', 'estimated_2'])
            text, failed = await self.tools.call('ars_recording_render', {'out': 'est/d.mp4', 'compare_frames': [[4, 'estimated']]})
            self.assertTrue(failed)
            self.assertIn('no estimated camera for frames [4]; the committed evidence/video.json `cameras` file has frames [2]', text)
            # The direct Python rows are plain floats a camera-rig row accepts (no JSON round trip needed).
            from ars.front.agent_terminal.tools.source_compare import estimated_cameras
            direct = estimated_cameras(types.SimpleNamespace(root=self.root), [2])[2]
            self.assertEqual(Camera.from_dict(direct).intrinsics, (1536., 1536., 1024., 768.))
            # "estimated" belongs in compare_frames only; an estimated id already in cameras is not rendered twice.
            text, failed = await self.tools.call('ars_recording_render', {'out': 'est/e.mp4', 'cameras': ['ego', 'estimated'],
                                                                          'compare_frames': [1, 2]})
            self.assertTrue(failed)
            self.assertIn('not in cameras', text)
            self.assertEqual(await rows({'out': 'est/f.mp4', 'cameras': ['estimated_2'], 'compare_frames': [[2, 'estimated']]}),
                             [(2, 'estimated_2')])
            self.assertEqual(calls[-1][0], ['estimated_2'])
            # Malformed estimates are refused as tool errors before any render.
            made = len(calls)
            for n, (change, reason) in enumerate(((dict(width=0), 'positive integers'), (dict(height=None), 'positive integers'),
                                                  (dict(camera_to_world_opencv=(2 * np.eye(4)).tolist()), 'not a rotation'),
                                                  (dict(intrinsic_matrix=[[0, 0, 1], [0, 3, 1], [0, 0, 1]]), 'fx'))):
                bad = {'frames': [{**estimates['frames'][0], **change}]}
                (self.root / 'evidence' / 'files' / 'cams.json').write_text(json.dumps(bad))
                text, failed = await self.tools.call('ars_recording_render', {'out': f'est/bad{n}.mp4',
                                                                              'compare_frames': [[2, 'estimated']]})
                self.assertTrue(failed, text)
                self.assertIn('frame 2 estimate', text)
                self.assertIn(reason, text)
            self.assertEqual(len(calls), made)


class AssetSubprocessTests(unittest.IsolatedAsyncioTestCase):
    """The real `python -I -B -m ars assets ...` subprocess of the worker interpreter (here: this interpreter)."""
    def test_last_json_skips_library_banners(self):
        text = 'Warp 1.18.0 initialized:\n   Devices:\n     "cpu" : "x"\n{\n  "schema": "s",\n  "check": {\n    "ok": true\n  }\n}\n'
        self.assertEqual(scene_tools._last_json(text), {'schema': 's', 'check': {'ok': True}})
        self.assertEqual(scene_tools._last_json('{"a": 1}'), {'a': 1})
        self.assertIsNone(scene_tools._last_json('Traceback ...\nValueError: x'))

    async def test_pack_and_check_through_the_cli(self):
        temp = temp_root()
        try:
            startup = types.SimpleNamespace(interpreter=sys.executable, context=types.SimpleNamespace(temporary=None))
            tools = ArsTools(WorkerBridge(startup, Lease()), None)
            (temp / 'spec.json').write_text(json.dumps(POT), encoding='utf-8')
            result = await tools._assets('pack', temp / 'spec.json', '--name', 'pot', '--out', temp / 'out', '--check')
            self.assertEqual((result['schema'], result['check']['ok']), ('ars.asset-pack-report.v1', True))
            check = await tools._assets('check', temp / 'out', result['entry'], '--pack', result['pack'])
            self.assertTrue(check['ok'], check)
            (temp / 'bad.json').write_text(json.dumps({'kind': 'cone'}), encoding='utf-8')
            with self.assertRaisesRegex(scene_tools.ToolError, 'refused'):
                await tools._assets('pack', temp / 'bad.json', '--name', 'pot', '--out', temp / 'bad', '--check')
        finally:
            contract.remove_tree(temp)

    @unittest.skipUnless(sys.prefix != sys.base_prefix, 'the warm interpreter is built over a venv interpreter')
    async def test_a_warm_worker_gives_the_cold_report(self):
        """SceneTools._ars through the warm interpreter (warm_python.PRELOAD, a worker that has imported ARS): the same
        report as the cold call."""
        from ars.front.agent_terminal.tools import warm_python
        temp = temp_root()
        server = warm_python.WarmPython(sys.executable)
        try:
            startup = types.SimpleNamespace(interpreter=sys.executable, context=types.SimpleNamespace(temporary=None))
            tools = ArsTools(WorkerBridge(startup, Lease()), None)
            (temp / 'spec.json').write_text(json.dumps(POT), encoding='utf-8')
            reports = {}
            for name, python in (('cold', sys.executable), ('first', server.python), ('warm', server.python)):
                if name == 'warm':  # the first call through the server started a worker for _ars calls
                    deadline = time.monotonic() + 120
                    while not any(key[0][1] == '-IB' for key in server.idle):
                        self.assertLess(time.monotonic(), deadline, 'no worker started')
                        await asyncio.sleep(.1)
                with patch.object(scene_tools.warm_python, 'interpreter', lambda real: python):
                    out = temp / name
                    report = await tools._assets('pack', temp / 'spec.json', '--name', 'pot', '--out', out, '--check')
                reports[name] = json.loads(json.dumps(report).replace(str(out), '<out>'))
            self.assertEqual((server.counts['cold'], server.counts['warm']), (1, 1))
            self.assertEqual(reports['warm'], reports['cold'])
        finally:
            server.close()
            contract.remove_tree(temp)


class CheckFailureText(unittest.TestCase):
    def test_error_first_without_warnings(self):
        stderr = ("C:\\ars\\world\\scene\\compiler.py:116: UserWarning: Custom attribute 'mujoco:eq_solref' has 6 values\n"
                  "  model = builder.finalize(device=device)\n"
                  "Traceback (most recent call last):\n"
                  '  File "C:\\ars\\world\\physics\\core\\execution\\execution.py", line 769, in _restore_actuator_filters\n'
                  "    if adr >= 0: solver.mj_data.act[adr] = ctrl[i]\n"
                  "                                           ~~~~^^^\n"
                  "IndexError: index 17 is out of bounds for axis 0 with size 16\n")
        text = scene_tools._check_failure(stderr)
        self.assertEqual(text.splitlines()[0], 'IndexError: index 17 is out of bounds for axis 0 with size 16')
        self.assertIn('_restore_actuator_filters', text)
        self.assertNotIn('Warning', text)
        self.assertNotIn('builder.finalize', text)
        self.assertNotIn('^^^', text)
        self.assertEqual(scene_tools._check_failure('\n'), 'the scene check exited without output')


if __name__ == '__main__':
    unittest.main()
