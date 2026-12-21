import asyncio
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from ars.base.project.media import Video, frame_times
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.codex import CodexAppServer
from ars.front.agent_terminal.session import delegate as delegate_module
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.session.config import read_config
from ars.front.agent_terminal.session.delegate import Delegations
from ars.front.agent_terminal.session.delegate_frames import format_frames, frames_viewed, source_videos, worker_frames
from ars.front.agent_terminal.session.events import EventLog

from test_agent_delegate import FAKE
from test_delegation_lines import _init_scene_repo, _temp_dir

VIDEO = 'videos/clip.mp4'
PARENT = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
COMMAND = re.compile(r'`("\$ARS_PYTHON" -m [^`]+ video frames [^`]+)`')
RESULT = re.compile(r'Result file: `([^`]+)`')


def rec_scene(base):
    """A scene repository that is a rec workspace whose inputs hold a 25-frame 10 fps video (frame n at n/10 s)."""
    import hashlib
    inputs = base / 'inputs'
    (inputs / 'videos').mkdir(parents=True)
    video = Video(inputs / VIDEO, (64, 48), fps=10)
    for n in range(25):
        video.write(np.full((48, 64, 3), n * 10, np.uint8))
    video.close()
    repo = _init_scene_repo(base / 'scene')
    with (repo.root / '.git' / 'info' / 'exclude').open('a', encoding='utf-8') as stream:
        stream.write('/.recon/\n')
    digest = hashlib.sha256((inputs / VIDEO).read_bytes()).hexdigest()
    (repo.root / '.recon').mkdir()
    (repo.root / '.recon' / 'workspace.json').write_text(json.dumps({'inputs': {
        'root': str(inputs), 'files': {VIDEO: digest, 'task.md': '0' * 64}, 'manifest_sha256': '1' * 64}}), encoding='utf-8')
    (repo.root / '.recon' / 'trajectory.jsonl').write_text('', encoding='utf-8')
    return repo


def read_only(root):
    """Make `root` read-only as the worker's sandbox sees the main workspace; a function that restores it, or None where
    permissions cannot guard it (Windows, root)."""
    if os.name == 'nt' or os.geteuid() == 0:
        return None
    modes = {path: path.stat().st_mode for path in [root, *root.rglob('*')]}
    for path, mode in modes.items():
        os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return lambda: [os.chmod(path, mode) for path, mode in modes.items()]


def run_frames(text, cwd, video, t0, t1):
    """Run the worker text's frame command as its shell would (cwd = its session folder); the printed index path."""
    command = COMMAND.search(text).group(1)
    filled = command.replace('<video>', video).replace('--t0 <s>', f'--t0 {t0}').replace('--t1 <s>', f'--t1 {t1}')
    filled = filled.replace('<n>', '100')
    argv = [sys.executable if a == '$ARS_PYTHON' else a for a in shlex.split(filled)]
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, env={**os.environ, 'RECON_SCENE': ''})
    if done.returncode:
        raise AssertionError(f'{filled}\n{done.stdout}\n{done.stderr}')
    return Path(cwd) / json.loads(done.stdout)['path']  # relative to cwd for the relative --out


class MiniBackend:
    def __init__(self):
        self.usage = {'input': 10, 'cached_input': 0, 'output': 5}
        self.turn = None

    async def interrupt(self):
        self.turn = None

    async def close(self):
        self.turn = None


class MiniService:
    """The service surface Delegations uses, on a real scene repository; `script` plays the worker's turn."""
    def __init__(self, repo, script, prompt):
        self.log, self.port, self.count, self.script, self.texts = EventLog(), 9, 1, script, []
        self.tools = types.SimpleNamespace(_main_repo=lambda: repo, _repo=lambda: repo, _agent_dir=lambda r: r.prepare_agent_dir())
        self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None,
                                                  delegation={'budget_tokens': 50_000, 'prompt': prompt})}
        self.step_interrupt, self.recorders = None, {}

    async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
        self.count += 1
        self.sessions[self.count] = types.SimpleNamespace(number=self.count, active=True, worker=worker,
                                                          backend=MiniBackend(), cwd=cwd)
        return self.count

    async def send(self, text, session, origin, origin_session):
        self.texts.append(text)
        self.sessions[session].backend.turn = 'U'
        asyncio.get_running_loop().create_task(self.script(self, self.sessions[session], text))

    async def cancel_tools(self, number):
        self.sessions[number].active = False


def worker_prompt(base, scene):
    from ars.agent_workflows_verified.driver.session import Session
    return Session('video-human-single').delegation(base / 'agent', scene_root=scene)['prompt']


class DelegationFramesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = _temp_dir()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.repo = rec_scene(self.base)
        patcher = patch.object(delegate_module, 'POLL_S', .02)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_frames_are_validated_against_the_video(self):
        service = MiniService(self.repo, None, None)
        manager = Delegations(service)
        refusals = {
            'out of range: videos/clip.mp4 has 25 frames, numbered 0-24': dict(frames=[[20, 25]]),
            r'frames \[9, 4\] out of range: .*\(first after last\)': dict(frames=[[9, 4]]),
            r'frames must be 1-16 \[first, last\] pairs': dict(frames=[[3]]),
            "video 'other.mp4' is not a source video of the scene inputs \\(videos/clip.mp4\\)": dict(frames=[[1, 2]], video='other.mp4'),
        }
        for message, arguments in refusals.items():
            with self.assertRaisesRegex(ToolError, message):
                await manager.start(PARENT, 'x', **arguments)
        self.assertEqual((manager.workers, service.count), ({}, 1))
        no_video = types.SimpleNamespace(workspace=lambda: None)
        with self.assertRaisesRegex(ToolError, 'no source video'):
            worker_frames(*source_videos(no_video), [[0, 1]], None)

    async def test_worker_text_names_its_frames_and_the_worker_samples_them(self):
        sampled = {}

        async def worker(svc, session, text):
            for first, last, t0, t1 in ((3, 7, '0.300', '0.700'), (15, 18, '1.500', '1.800')):
                self.assertIn(f'{first}-{last} (t {t0}-{t1} s)', text)
                index = await asyncio.to_thread(run_frames, text, session.cwd, VIDEO, t0, t1)
                sampled[first] = [row['frame'] for row in json.loads(index.read_text(encoding='utf-8'))['frames']]
            # Where the text says, as the worker's shell (cwd = its session folder) would resolve it.
            (Path(session.cwd) / RESULT.search(text).group(1)).write_text(
                json.dumps({'status': 'done', 'not_visible': ['back side']}), encoding='utf-8')
            session.backend.turn = None
            svc.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        guarded = read_only(self.repo.root / '.recon')
        if guarded:
            self.addCleanup(guarded)
        service = MiniService(self.repo, worker, worker_prompt(self.base, self.repo.root))
        manager = Delegations(service)
        started = await manager.start(PARENT, 'build the shelf', scope={'names': ['shelf']}, frames=[[3, 7], [15, 18]])
        self.assertEqual(started['frames'], [dict(video=VIDEO, count=25, ranges=[[3, 7], [15, 18]], chosen=True,
                                                  times=[['0.300', '0.700'], ['1.500', '1.800']])])
        result = await manager.result(PARENT, started['id'], wait_s=30)
        self.assertEqual(result['state'], 'completed', result.get('reason'))
        self.assertEqual(result['reported'], {'status': 'done', 'not_visible': ['back side']})
        text = service.texts[0]
        folder = Path(started['line']) / '.agent'
        self.assertIn(f"Source video in `{self.base / 'inputs'}`: `{VIDEO}` frames 3-7 (t 0.300-0.700 s), 15-18 (t 1.500-1.800 s).", text)
        self.assertIn('--out video`', text)  # FRAMES_DIR under the worker cwd (folder), where frames_viewed reads
        self.assertIn('Build what the frames show', text)
        self.assertNotIn('{{', text)
        self.assertEqual(sampled, {3: [3, 4, 5, 6, 7], 15: [15, 16, 17, 18]})
        self.assertEqual(sorted(map(tuple, (v['frames'] for v in result['frames_viewed']))), [(3, 4, 5, 6, 7), (15, 16, 17, 18)])
        self.assertEqual({v['video'] for v in result['frames_viewed']}, {VIDEO})
        self.assertEqual(result['frames'], started['frames'])
        self.assertEqual([f['path'] for f in result['files']], ['.agent/result.json'])  # sampled frames are listed above
        self.assertEqual((self.repo.root / '.recon' / 'trajectory.jsonl').read_text(encoding='utf-8'), '')
        self.assertFalse((self.repo.root / '.recon' / 'video').exists())
        if guarded:
            with self.assertRaises(PermissionError):
                (self.repo.root / '.recon' / 'probe').write_text('x', encoding='utf-8')

    async def test_without_frames_the_worker_gets_the_whole_video_and_continuing_keeps_its_frames(self):
        async def worker(svc, session, text):
            session.backend.turn = None
            svc.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        service = MiniService(self.repo, worker, worker_prompt(self.base, self.repo.root))
        manager = Delegations(service)
        started = await manager.start(PARENT, 'light the room')
        await manager.result(PARENT, started['id'], wait_s=30)
        self.assertIn(f'`{VIDEO}` frames 0-24 (t 0.000-2.400 s), the whole video (no ranges given)', service.texts[0])
        narrowed = await manager.start(PARENT, 'again', worker_id=started['id'], frames=[[2, 4]])
        await manager.result(PARENT, started['id'], wait_s=30)
        self.assertEqual(narrowed['frames'][0]['ranges'], [[2, 4]])
        kept = await manager.start(PARENT, 'once more', worker_id=started['id'])
        await manager.result(PARENT, started['id'], wait_s=30)
        self.assertEqual(kept['frames'][0]['ranges'], [[2, 4]])
        self.assertIn('frames 2-4 (t 0.200-0.400 s).', service.texts[2])


class WorkerSandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_line_worker_session_can_run_the_frame_command(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from test_agent_tools import make_tools
        with _temp_dir() as name:
            base = Path(name)
            repo = rec_scene(base)
            line = repo.line_add('w1-shelf')
            cwd = line.prepare_agent_dir()
            log_path = base / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(base)})
            tools, _, _ = make_tools()
            with patch.object(CodexAppServer, 'locate', classmethod(lambda cls, environ: ([sys.executable, str(FAKE)], None))), \
                    patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                service = AgentTerminalService(config, {}, tools=tools)
                try:
                    parent = await service.start('codex', port=9, tier=1, delegation={'budget_tokens': 10})
                    worker = await service.start('codex', port=9, tier=1, cwd=cwd, worker={
                        'id': 'w1-shelf', 'parent': parent, 'line': str(line.root), 'branch': 'line/w1-shelf',
                        'scope': {'names': ['shelf'], 'region': None}})
                    self.assertTrue(service.sessions[worker].access.shell)
                finally:
                    await service.close()
            starts = [json.loads(row)['params'] for row in log_path.read_text(encoding='utf-8').splitlines()
                      if json.loads(row).get('method') == 'thread/start']
            self.assertEqual((Path(starts[1]['cwd']), starts[1]['sandbox']), (cwd, 'workspace-write'))
            self.assertNotIn('sandbox_workspace_write.writable_roots', starts[1]['config'])
            frames = worker_frames(*source_videos(repo), [[10, 12]], None)
            text = delegate_module.worker_prompt(worker_prompt(base, repo.root), dict(
                worker_id='w1-shelf', branch='line/w1-shelf', base='abc', scope='names=shelf', brief='shelf',
                budget_tokens=1000, timeout_s=60, result_path='.agent/result.json', scene_root=str(line.root),
                inputs_dir=str(base / 'inputs'), frames=format_frames(frames)))
            restore = read_only(repo.root / '.recon')
            try:
                index = run_frames(text, cwd, VIDEO, *frames[0]['times'][0])
            finally:
                if restore:
                    restore()
            self.assertTrue(index.is_relative_to(cwd))
            self.assertEqual([r['frame'] for r in json.loads(index.read_text(encoding='utf-8'))['frames']], [10, 11, 12])
            # The command in the text writes where ars_delegate_result looks (FRAMES_DIR under the worker's cwd).
            self.assertEqual(frames_viewed(cwd), [dict(video=VIDEO, frames=[10, 11, 12])])


class FrameInputsTests(unittest.TestCase):
    """frames_viewed reads files the worker can write; frame_times counts what decoding yields."""

    def test_frames_viewed_skips_worker_written_bad_indexes(self):
        with _temp_dir() as tmp:
            folder = Path(tmp)
            rows = {'good': {'video': {'file': VIDEO}, 'frames': [{'frame': 3}, {'frame': 'x'}, 7, {'frame': 4}]},
                    'list': [1, 2, 3], 'video-str': {'video': 'oops', 'frames': [123]}, 'frames-int': {'video': {}, 'frames': 5}}
            for name, data in rows.items():
                (folder / 'video' / name).mkdir(parents=True)
                (folder / 'video' / name / 'index.json').write_text(json.dumps(data), encoding='utf-8')
            for name, raw in (('bytes', b'\xff\xfe{'), ('broken', b'{"video":')):
                (folder / 'video' / name).mkdir()
                (folder / 'video' / name / 'index.json').write_bytes(raw)
            self.assertEqual(frames_viewed(folder), [dict(video=VIDEO, frames=[3, 4])])

    def test_frames_viewed_counts_any_out_folder_under_the_worker_dir(self):
        """T27: workers chose --out video0, video1 or a stills folder; every rec index under the folder counts."""
        with _temp_dir() as tmp:
            folder = Path(tmp)
            for sub, frames in (('video0', [1, 2]), ('video1', [5]), ('stills/balcony', [9])):
                (folder / sub).mkdir(parents=True)
                (folder / sub / 'index.json').write_text(json.dumps(
                    {'video': {'file': VIDEO}, 'frames': [{'frame': f} for f in frames]}), encoding='utf-8')
            self.assertEqual(sorted(tuple(v['frames']) for v in frames_viewed(folder)), [(1, 2), (5,), (9,)])

    def test_frame_times_skip_edit_list_discarded_packets(self):
        """An MP4 whose edit list starts after its first two B-frame-coded frames (negative initial PTS): demux flags
        those packets discard and decode drops them, so the frame count must too. A 0-frame video has no times."""
        import av
        with _temp_dir() as tmp:
            folder = Path(tmp)
            source, shifted = folder / 'source.mp4', folder / 'shifted.mp4'
            with av.open(str(source), 'w') as out:
                stream = out.add_stream('libx264', rate=30)
                stream.width, stream.height, stream.pix_fmt, stream.options = 64, 64, 'yuv420p', {'bf': '2', 'g': '12'}
                for n in range(20):
                    frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), n * 11, np.uint8), format='rgb24')
                    frame.pts = n
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())
            with av.open(str(source)) as inp, av.open(str(shifted), 'w', format='mp4') as out:
                stream = inp.streams.video[0]
                copy = out.add_stream_from_template(stream)
                shift = 2 * int(1 / (stream.average_rate * stream.time_base))
                for packet in inp.demux(stream):
                    if packet.dts is not None:
                        packet.pts, packet.dts, packet.stream = packet.pts - shift, packet.dts - shift, copy
                        out.mux(packet)
            with av.open(str(shifted)) as inp:
                discarded = sum(p.is_discard for p in inp.demux(video=0))
            with av.open(str(shifted)) as inp:
                decoded = sum(1 for _ in inp.decode(video=0))
            self.assertEqual((discarded, decoded), (2, 18))
            self.assertEqual(len(frame_times(shifted)), decoded)
            empty = folder / 'empty.mp4'
            with av.open(str(empty), 'w') as out:
                stream = out.add_stream('libx264', rate=30)
                stream.width, stream.height = 64, 64
                out.start_encoding()
            self.assertEqual(frame_times(empty), [])


if __name__ == '__main__':
    unittest.main()
