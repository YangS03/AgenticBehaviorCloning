import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.agent.log_codec import records
from ars.front.agent_terminal.session.session_log import SessionLog, export, rebuildable


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class SessionLogTests(unittest.TestCase):
    def test_payload_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            states = [dict(step=i, q=list(range(300)), label='arm' * 100) for i in range(3)]
            for i, state in enumerate(states):
                log.tool('ars_state', {}, i, state)
            log.close()
            path = log.path / 'tools.jsonl'
            raw = rows(path)
            self.assertEqual(raw[0]['result']['q']['shape'], [300])
            self.assertIn('payload_delta', raw[1])
            self.assertEqual([row['result'] for row in records(path)], states)

    def test_rotation(self):
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            log.log_cap = 450
            for i in range(10):
                log.rpc('out', dict(id=i, method='hello'))
            log.close()
            path = log.path / 'rpc.jsonl'
            self.assertIn('rotate_to', rows(path)[-1])
            self.assertTrue(all(p.stat().st_size <= 450 for p in log.path.glob('rpc*.jsonl')))
            self.assertEqual([row['msg']['id'] for row in records(path)], list(range(10)))

    def test_append_only_and_unique_session_dirs(self):
        with tempfile.TemporaryDirectory() as folder:
            first = SessionLog(folder, 1, self.fail)
            first.rpc('out', {'id': 1, 'method': 'initialize'})
            size = (first.path / 'rpc.jsonl').stat().st_size
            first.rpc('in', {'id': 1, 'result': {'text': '中文'}})
            self.assertGreater((first.path / 'rpc.jsonl').stat().st_size, size)
            second = SessionLog(folder, 1, self.fail)
            self.assertEqual(second.path.name, 'session-001-2')
            first.close(); second.close()
            values = rows(first.path / 'rpc.jsonl')
            self.assertEqual([v['dir'] for v in values], ['out', 'in'])
            self.assertTrue(all(isinstance(v['t'], float) and isinstance(v['mono_ns'], int) for v in values))
            self.assertEqual(values[1]['msg']['result']['text'], '中文')

    def test_blobs_are_content_addressed_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            data = b'content-addressed\x00bytes'
            sha = log.blob(data)
            path = log.blobs / sha
            before = path.stat().st_mtime_ns
            self.assertEqual(log.blob(data), hashlib.sha256(data).hexdigest())
            self.assertEqual(path.stat().st_mtime_ns, before)
            self.assertEqual(list(log.blobs.iterdir()), [path])
            log.close()

    def test_file_versions_survive_overwrite_and_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'workspace'; root.mkdir()
            path = root / 'file.txt'
            versions = [b'baseline', b'one', b'two-two', b'three-three-three']
            path.write_bytes(versions[0])
            log = SessionLog(Path(folder) / 'run', 1, self.fail, {'cwd': root})
            log.scan('baseline')
            log.wait()
            for data in versions[1:]:
                path.write_bytes(data)
                log.scan('command', item_id='cmd')
                log.wait()
            path.unlink()
            log.scan('command', item_id='delete')
            log.wait()
            log.close()
            captured = rows(log.path / 'files.jsonl')
            self.assertEqual(len(captured), 5)
            self.assertEqual([(log.blobs / row['sha256']).read_bytes() for row in captured[:4]], versions)
            self.assertEqual([row['cause'] for row in captured], ['baseline'] + ['command'] * 4)
            self.assertTrue(captured[-1]['deleted']); self.assertIsNone(captured[-1]['sha256'])

    def test_rebuildable_paths_keep_only_their_hash(self):
        digest = 'ab' * 32
        for path in ('.recon/blobs/' + digest, 'scene/.recon/blobs/x', f'dependencies/{digest}/arm/model.obj',
                     'checks/cache/a.json', 'checks/pack-cache/m.json', 'plan-store/objects/' + digest,
                     'checks/kernel-cache/warp-1.18.0+cu12_newton-1.7.0/1.18.0/wp_module/m.cubin'):
            self.assertTrue(rebuildable(path, b'data'), path)
        for path in ('dependencies/notakey/a.obj', 'checks/runs/cam.png', 'evidence/final/a.png', '.agent/records/a.npz'):
            self.assertFalse(rebuildable(path, b'data'), path)
        self.assertTrue(rebuildable('checks/knowledge.sqlite', b'SQLite format 3\x00..ars.ktree-index.v5..'))
        self.assertFalse(rebuildable('checks/other.sqlite', b'SQLite format 3\x00..'))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'workspace'
            (root / 'checks' / 'cache').mkdir(parents=True)
            (root / 'checks' / 'cache' / 'parsed.json').write_bytes(b'cached')
            (root / 'kept.txt').write_bytes(b'kept')
            log = SessionLog(Path(folder) / 'run', 1, self.fail, {'cwd': root})
            log.scan('baseline')
            log.wait()
            log.close()
            captured = {row['path']: row for row in rows(log.path / 'files.jsonl')}
            self.assertEqual(captured['checks/cache/parsed.json']['sha256'], hashlib.sha256(b'cached').hexdigest())
            self.assertIs(captured['checks/cache/parsed.json']['stored'], False)
            self.assertFalse((log.blobs / hashlib.sha256(b'cached').hexdigest()).exists())
            self.assertEqual((log.blobs / captured['kept.txt']['sha256']).read_bytes(), b'kept')

    def test_locked_workspace_files_never_fail_the_log(self):
        from unittest.mock import patch
        from ars.front.agent_terminal.session import session_log
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'workspace'; root.mkdir()
            for name in ('tree.sqlite', 'tree.sqlite-shm', 'tree.sqlite-wal', 'db-journal'):
                (root / name).write_bytes(b'x')
            (root / 'held.txt').write_bytes(b'v1')
            log = SessionLog(Path(folder) / 'run', 1, self.fail, {'cwd': root})
            log.scan('baseline'); log.wait()
            (root / 'held.txt').write_bytes(b'v2-longer')
            real, calls = Path.read_bytes, []
            def locked(path):
                if path.name == 'held.txt' and len(calls) < 2 * (session_log.DISK_RETRIES + 1):
                    calls.append(path)
                    raise PermissionError(13, 'Permission denied')
                return real(path)
            with patch.object(Path, 'read_bytes', locked), patch.object(session_log, 'DISK_RETRY_S', 0):
                log.scan('command'); log.wait()  # retries exhausted: held.txt keeps v1
                self.assertEqual(len(calls), session_log.DISK_RETRIES + 1)
                log.scan('command'); log.wait()  # still held
                log.scan('command'); log.wait()  # released: v2 recorded
            log.close()
            self.assertFalse(log.failed)
            captured = rows(log.path / 'files.jsonl')
            self.assertEqual(sorted(r['path'] for r in captured if r['cause'] == 'baseline'), ['held.txt', 'tree.sqlite'])
            self.assertEqual([(log.blobs / r['sha256']).read_bytes() for r in captured if r['path'] == 'held.txt'],
                             [b'v1', b'v2-longer'])
            self.assertFalse(any(r.get('deleted') for r in captured))
        events = []
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, lambda kind, **fields: events.append((kind, fields)))
            log.streams['rpc.jsonl'].close()
            class Full:  # a write that fails without a file name
                tell, close = (lambda self: 0), (lambda self: None)
                def write(self, data):
                    raise OSError(28, 'No space left on device')
            log.streams['rpc.jsonl'] = Full()
            log.rpc('out', {'id': 1})
            log.rpc('out', {'id': 2})
            self.assertTrue(log.failed)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0][1]['code'], 'AGENT_LOG_WRITE_FAILED')
            self.assertIn(str(log.path), events[0][1]['message'])
            log.close()

    def test_tool_rows_keep_full_result_and_externalise_images(self):
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            png = b'\x89PNG\r\n\x1a\n' + bytes(32)
            result = {'text': 'x' * 200000, 'image': {'type': 'image', 'mimeType': 'image/png',
                                                     'data': base64.b64encode(png).decode()}}
            before = dict(generation=2, step=10, sequence=3, history_version=4)
            after = dict(generation=2, step=11, sequence=4, history_version=5)
            log.tool('ars_step', {'count': 1}, 'request-1', result, before=before, after=after, duration=.5)
            log.close()
            row = rows(log.path / 'tools.jsonl')[0]
            self.assertEqual(row['result']['text'], result['text'])
            image = row['result']['image']['data']
            self.assertEqual(image, {'blob': hashlib.sha256(png).hexdigest(), 'mime': 'image/png', 'bytes': len(png)})
            self.assertEqual((log.blobs / image['blob']).read_bytes(), png)
            self.assertEqual((row['request_id'], row['before'], row['after']), ('request-1', before, after))

    def test_missing_blobs_read_as_not_packaged(self):
        from ars.base.contracts.agent.log_codec import NOT_PACKAGED
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            log.tool('ars_state', {}, 1, dict(q=list(range(300))))
            png = b'image bytes'
            log.rpc('in', {'content': [{'type': 'image', 'mimeType': 'image/png',
                                        'data': base64.b64encode(png).decode()}]})
            log.close()
            for blob in log.blobs.iterdir():
                blob.unlink()
            (tool,) = records(log.path / 'tools.jsonl')
            self.assertEqual(tool['result']['q']['missing'], NOT_PACKAGED)
            image = [row for row in records(log.path / 'rpc.jsonl')][-1]['msg']['content'][0]['data']
            self.assertEqual(image, {'blob': hashlib.sha256(png).hexdigest(), 'mime': 'image/png', 'bytes': len(png),
                                     'missing': NOT_PACKAGED})
            index = export(Path(folder) / 'agent', Path(folder) / 'export')  # an unpacked .recon/sessions-<id>
            self.assertEqual([s['name'] for s in index['sessions']], ['session-001'])
            self.assertEqual(list((Path(folder) / 'export' / 'blobs').iterdir()), [])

    def test_export_copies_sessions_and_referenced_blobs(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'run'
            first = SessionLog(source, 1, self.fail)
            sha = first.blob(b'export me')
            first.row('files.jsonl', {'root': 'cwd', 'path': 'a', 'sha256': sha})
            second = SessionLog(source, 2, self.fail)
            unused = second.blob(b'leave me')
            first.close(); second.close()
            before = {p.relative_to(source): (p.read_bytes(), p.stat().st_mtime_ns) for p in source.rglob('*') if p.is_file()}
            target = Path(folder) / 'export'
            export(source, target, session=1)
            index = json.loads((target / 'index.json').read_text(encoding='utf-8'))
            self.assertEqual(index['schema'], 'ars.agent-log-export.v1')
            self.assertEqual(index['source'], str(source.resolve()))
            self.assertEqual([s['name'] for s in index['sessions']], ['session-001'])
            for name, info in index['sessions'][0]['files'].items():
                data = (target / 'session-001' / name).read_bytes()
                self.assertEqual(info, {'sha256': hashlib.sha256(data).hexdigest(), 'lines': len(data.splitlines())})
            self.assertEqual((target / 'blobs' / sha).read_bytes(), b'export me')
            self.assertFalse((target / 'blobs' / unused).exists())
            self.assertEqual(before, {p.relative_to(source): (p.read_bytes(), p.stat().st_mtime_ns)
                                      for p in source.rglob('*') if p.is_file()})
