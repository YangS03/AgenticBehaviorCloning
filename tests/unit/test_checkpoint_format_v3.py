"""Checkpoint format v3 store (base.records.checkpoint.store): blobs, index, refs, retention and the ars checkpoint
CLI on synthetic fields; no physics import."""
import io
import json
import sqlite3
import struct
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ars.base.contracts.checkpoint import Field, ProviderEntry, SceneCheckpoint
from ars.base.records.artifacts import RunContext
from ars.base.records.checkpoint import store
from ars.base.records.checkpoint.packaged import copy_settled_store


def point(step=0, value=0., identity='{"config":"c"}'):
    fields = (Field('native.state.0.q', (2,), '<f4', struct.pack('<2f', value, 1.)),
              Field('runtime.tcp_goals', (2,), '|u1', b'{}'))
    providers = (ProviderEntry('native', 'v3', '1' * 64), ProviderEntry('runtime', 'v3', '2' * 64, ('runtime.tcp_goals',)))
    return SceneCheckpoint(identity, step, fields, providers)


class FormatV3(unittest.TestCase):
    def setUp(self):
        self.context = RunContext.create(task_id='checkpoint-format-v3', candidate_commit='0' * 40)
        self.root = store.root_of(self.context)

    def write(self, step, branch='main', parent=None, **kwargs):
        return store.write_checkpoint(self.context, point(step, float(step)), transaction_id=f'tx-{branch}-{step}',
                                      branch=branch, parent=parent, **kwargs)

    def test_layout_manifest_and_round_trip(self):
        receipt = self.write(3, kind='boundary', label='lid open')
        path = Path(receipt['path'])
        self.assertEqual(path.parent, self.root / 'blobs')
        self.assertEqual({p.name for p in self.root.iterdir()}, {'index.sqlite', 'blobs', 'identity', 'receipts'})
        checkpoint, manifest = store.read_checkpoint(path)
        self.assertEqual(checkpoint, point(3, 3.))
        self.assertEqual(manifest['schema'], store.FILE_SCHEMA)
        self.assertEqual([p['namespace'] for p in manifest['providers']], ['native', 'runtime'])
        encodings = {f['name']: f['encoding'] for p in manifest['providers'] for f in p['fields']}
        self.assertEqual(encodings, {'native.state.0.q': 'raw', 'runtime.tcp_goals': 'json'})
        row, = store.query_checkpoints(self.context.path, 'main')['items']
        self.assertEqual((row['kind'], row['label'], row['step'], row['fields']), ('boundary', 'lid open', 3, 2))
        # One identity file per distinct identity.
        self.write(4, parent=receipt['checkpoint_id'])
        self.assertEqual(len(list((self.root / 'identity').iterdir())), 1)

    def test_bad_fields_never_commit(self):
        for bad in (Field('native.q', (1,), '<f4', struct.pack('<f', float('nan'))), Field('native.q', (2,), '<f4', bytes(4))):
            with self.assertRaises(ValueError):
                store.write_checkpoint(self.context, SceneCheckpoint('{}', 0, (bad,), (ProviderEntry('native', 'v', '0' * 64),)),
                                       transaction_id='tx' + str(bad.shape), branch='main', parent=None)
        self.assertEqual(list((self.root / 'blobs').iterdir()), [])
        with self.assertRaisesRegex(ValueError, 'outside every provider'):
            SceneCheckpoint('{}', 0, (Field('other.q', (0,), '<f4', b''),), (ProviderEntry('native', 'v', '0' * 64),))

    def test_corruption_is_named(self):
        receipt = self.write(1)
        path = Path(receipt['path'])
        data = bytearray(path.read_bytes())
        data[-30] ^= 0xFF
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, 'digest'):
            store.read_checkpoint(path)
        report = store.verify(self.root)
        self.assertFalse(report['ok'])
        self.assertIn('corrupt blob', report['errors'][0])
        (self.root / 'identity' / (point().identity_sha256 + '.json')).unlink()
        self.assertTrue(any('identity file missing' in e for e in store.verify(self.root, deep=True)['errors']))

    def test_a_packaged_start_names_no_folder_of_the_machine_that_wrote_it(self):
        identity = json.dumps({'assets': [{'source': {'references': {'/one/arm.stl': 'b', '/one/base.stl': 'a'}},
                                           'render_materials': {'0': {'texture': '/one/skin.png'}}}], 'device': 'cpu'})
        saved = point(5, 5., identity)
        receipt = store.write_checkpoint(self.context, saved, transaction_id='tx', branch='main', parent=None)
        scene = self.context.path / 'scene'
        relative = copy_settled_store(receipt, scene)
        checkpoint, _ = store.read_scene_checkpoint(scene / relative)
        self.assertNotIn('/one/', checkpoint.identity)
        self.assertEqual(json.loads(checkpoint.identity)['assets'][0]['source'], {'references': ['a', 'b']})
        self.assertEqual((checkpoint.fields, checkpoint.providers, checkpoint.step), (saved.fields, saved.providers, 5))
        packaged = (scene / relative).parent.parent
        self.assertEqual(packaged.name, store._file_sha(scene / relative))
        self.assertTrue(store.verify(packaged, deep=True)['ok'])
        self.assertNotIn(b'/one/', b''.join(p.read_bytes() for p in packaged.rglob('*') if p.is_file()))
        # The source is unchanged, and a packaged start is copied as it is.
        self.assertEqual(store.read_checkpoint(receipt['path'])[0], saved)
        again = {'path': scene / relative, 'sha256': packaged.name}
        self.assertEqual(copy_settled_store(again, self.context.path / 'other'), relative)

    def test_orphan_blob_and_transaction_recovery(self):
        receipt = self.write(1)
        self.assertEqual(self.write(1), receipt)  # the same transaction is recovered, not written twice
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            store.write_checkpoint(self.context, point(1, 9.), transaction_id='tx-main-1', branch='main', parent=None)
        (self.root / 'blobs' / ('f' * 32 + '.npz')).write_bytes(Path(receipt['path']).read_bytes())
        self.assertTrue(any('orphan blob' in e for e in store.verify(self.root)['errors']))

    def test_refs_and_retention(self):
        a = self.write(1)
        b = self.write(2, parent=a['checkpoint_id'])
        store.add_ref(self.root, b['checkpoint_id'], 'episode:x/outcome')
        with self.assertRaisesRegex(ValueError, 'unknown checkpoint'):
            store.add_ref(self.root, '0' * 32, 'episode:x/outcome')
        self.assertEqual(store.prune(self.root, 'all')['kept'], 2)
        self.assertEqual(store.prune(self.root, 'referenced', dry_run=True)['removed_checkpoints'], 1)
        self.assertTrue(Path(a['path']).exists())
        report, = store.retain(self.context.path, 'referenced')
        self.assertEqual((report['removed_checkpoints'], report['kept']), (1, 1))
        self.assertFalse(Path(a['path']).exists())
        verified = store.verify(self.root)
        self.assertTrue(verified['ok'], verified)
        self.assertEqual(len(verified['warnings']), 1)  # b's parent was pruned; lineage keeps its id
        from ars.agent_workflows_verified.driver.run_cleanup import retain_checkpoints
        outcome = self.context.path / 'episode-1-outcome.json'
        outcome.write_text(json.dumps(dict(checkpoints=[dict(checkpoint_id=b['checkpoint_id'])])), encoding='utf-8')
        retain_checkpoints(self.context.path, 'none')
        self.assertFalse(self.root.exists())
        self.assertEqual(json.loads(outcome.read_text(encoding='utf-8'))['checkpoints'], dict(pruned=True, count=1))

    def test_keep_mode_cli_over_environment(self):
        self.assertEqual(store.keep_checkpoints(None, {}), 'referenced')
        self.assertEqual(store.keep_checkpoints(None, {'ARS_KEEP_CHECKPOINTS': 'none'}), 'none')
        self.assertEqual(store.keep_checkpoints('all', {'ARS_KEEP_CHECKPOINTS': 'none'}), 'all')
        with self.assertRaises(ValueError):
            store.keep_checkpoints(None, {'ARS_KEEP_CHECKPOINTS': 'some'})

    def test_disk_cap_refuses_with_prune_hint(self):
        from unittest.mock import patch
        self.write(1)
        with patch.object(store, 'MAX_DISK_BYTES', store.disk_bytes(self.root) + 10):
            with self.assertRaisesRegex(ValueError, 'ars checkpoint prune'):
                self.write(2)

    def test_cli(self):
        a = self.write(1)
        b = self.write(2, parent=a['checkpoint_id'])
        def run(*argv):
            out = io.StringIO()
            with redirect_stdout(out):
                code = store.main([str(v) for v in argv])
            return code, json.loads(out.getvalue())
        code, summary = run('inspect', self.root)
        self.assertEqual((code, summary['checkpoints'], summary['branches']['main']['steps']), (0, 2, [1, 2]))
        self.assertEqual(run('inspect', a['path'])[1]['step'], 1)
        self.assertEqual(run('verify', self.root, '--deep')[0], 0)
        changed = run('diff', a['path'], b['path'])[1]
        self.assertTrue(changed['identity']['equal'])
        self.assertEqual(list(changed['fields']['differing']), ['native.state.0.q'])
        self.assertEqual(run('prune', self.root, '--keep', 'referenced', '--dry-run')[1]['removed_checkpoints'], 2)

    def test_v2_index_is_refused(self):
        self.write(1)
        with sqlite3.connect(self.root / 'index.sqlite') as db:
            db.execute("UPDATE meta SET value='ars.checkpoint-index.v2' WHERE key='schema'")
        with self.assertRaisesRegex(ValueError, 'unsupported checkpoint index schema'):
            self.write(2)


if __name__ == '__main__':
    unittest.main()
