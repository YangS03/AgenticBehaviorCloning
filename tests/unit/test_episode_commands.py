import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace

from ars.front.cli.main import main
from ars.base.records.episode_commands import export_episode
from ars.base.records.operation_journal import OperationJournal


class EpisodeCommands(unittest.TestCase):
    def test_worker_receipt_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config.json').write_text(json.dumps(dict(replay=dict(device='cpu'), sha256='scene', effective={})))
            ctx = SimpleNamespace(path=root, identity=lambda: {})
            command = dict(schema='ars.command.v1', request_id='target', generation=0, name='step', payload={'count': 2})
            row = dict(sequence=0, command=command, status='APPLIED', before=dict(step=4, generation=0),
                       after=dict(step=6, generation=0))
            data = json.dumps(row).encode()
            (root/('command-'+hashlib.sha256(b'target').hexdigest()+'.json')).write_bytes(data)
            with OperationJournal(ctx) as journal:
                journal.begin(command, 0)
                journal.complete('target', hashlib.sha256(data).hexdigest())
                export_episode(root, root/'episode.json', 1, None, True)
            result = json.loads((root/'episode.json').read_text())
            self.assertEqual(result['deterministic'], 'off')
            self.assertEqual(result['schema'], 'ars.episode-commands.v1')
            self.assertEqual(result['commands'], [dict(row, reason=None)])

    def test_episode_number_uses_stable_id(self):
        from ars.app.evaluation.episode_replay import episode_stem
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('episode-z', 'episode-a'):
                (root/(name+'-task.json')).write_text('{}')
            self.assertEqual(episode_stem(root, 1), 'episode-a')
            self.assertEqual(episode_stem(root, 2), 'episode-z')

    def test_replay_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'episode-a-task.json').write_text('{}')
            journal = root/'episode-a-commands.json'
            for code, number in [('EPISODE_NOT_FOUND', 2), ('MISSING_JOURNAL', 1),
                                 ('MISSING_REVISION', 1), ('CODE_MISMATCH', 1)]:
                if code == 'MISSING_REVISION':
                    journal.write_text(json.dumps(dict(schema='ars.episode-commands.v1', definition='revision.json',
                                                       package_sha256='old', candidate_commit='0'*40)))
                if code == 'CODE_MISMATCH':
                    (root/'revision.json').write_text('{}')
                output = io.StringIO()
                with redirect_stdout(output), redirect_stderr(output):
                    self.assertNotEqual(main(['exec', 'replay', tmp, '--episode', str(number), '--device', 'cpu', '--strict']), 0)
                self.assertEqual(json.loads(output.getvalue())['reason'], code)
