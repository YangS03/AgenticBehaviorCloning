"""Complete file verification, bounded submission and exception completion."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.world.assets.sources import digest
from ars.world.robots.library.asset_identity import _verify_files, identity, portable_assets, portable_config


@dataclass
class Binding:
    instance: str
    source: dict
    kinematic_xml: str


class AssetVerification(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.files = {}
        for index in range(17):
            name = f'f{index:02d}.bin'
            path = self.root / name
            path.write_bytes(bytes([index]) * 43)
            self.files[name] = digest(path)
        bundle = self.root / 'bundle'
        bundle.mkdir()
        xml = bundle / 'resolved.xml'
        xml.write_text('<mujoco/>')
        self.prepared = {'resolved.xml': digest(xml)}
        (bundle / 'bundle.json').write_text(json.dumps(self.prepared))
        self.binding = Binding('robot', {'files': self.files}, str(xml))
        instance = SimpleNamespace(name='robot', source_root=str(self.root), pack='stub', pack_sha256='stub', attachments=())
        self.execution = SimpleNamespace(model_bindings=[self.binding], config=SimpleNamespace(model_robots=[instance]))
        stub = patch('ars.world.robots.library.asset_identity.read_manifest', return_value=({}, {}))
        stub.start()
        self.addCleanup(stub.stop)

    def test_complete_identity_record(self):
        expected = asdict(self.binding)
        del expected['kinematic_xml']
        expected['prepared_files'] = self.prepared
        self.assertEqual(identity(self.execution), [expected])

    def test_how_the_files_are_packaged_does_not_decide_compatibility(self):
        def record(source, **changed):
            return [{'instance': 'robot', 'model_sha256': 'ir', 'semantics': {'tcp': changed.get('tcp', [0, 0, .1])},
                     'source': {'pack_id': 'arm', 'actuator_limits': {'j1': changed.get('limit', 10.)}, **source,
                                'attachment_source': {'pack_id': changed.get('hand', 'hand'), **source}},
                     'prepared_files': {'ars_resolved.xml': str(source)}, 'render_materials': {0: str(source)}}]
        checkout = record({'revision': 'c1', 'files': {'arm.xml': 'a'}, 'references': {'/one/mesh.stl': 'm'}})
        sealed = {'revision': 'c2', 'files': {'arm.xml': 'b', 'sealed-assets/m-mesh.stl': 'm'}}
        self.assertEqual(portable_assets(checkout), portable_assets(record(sealed)))
        for name, value in (('tcp', [0, 0, .2]), ('limit', 11.), ('hand', 'other')):
            self.assertNotEqual(portable_assets(checkout), portable_assets(record(sealed, **{name: value})), name)

    def test_the_record_names_no_folder_of_this_machine(self):
        source = {'files': self.files, 'references': {str(self.root / 'arm.stl'): 'b', 'C:/ars/base.stl': 'a'},
                  'asset_digests': {'/one/skin.png': 'c'}}
        self.execution.model_bindings = [Binding('robot', source, self.binding.kinematic_xml)]
        self.assertEqual(identity(self.execution)[0]['source'],
                         {'files': self.files, 'references': ['a', 'b'], 'asset_digests': ['c']})

    def test_the_folder_of_the_environment_map_does_not_decide_compatibility(self):
        def digest_of(hdr):
            return portable_config(SimpleNamespace(to_dict=lambda: {'lighting': {'environment': {'hdr': hdr, 'multiplier': .4}}}))
        self.assertEqual(digest_of('/one/content/room.hdr'), digest_of('/two/content/room.hdr'))
        self.assertNotEqual(digest_of('/one/content/room.hdr'), digest_of('/one/content/street.hdr'))
        self.assertTrue(portable_config(SimpleNamespace(to_dict=lambda: {'lighting': None})))

    def test_last_batch_mutation_is_not_cached(self):
        before = identity(self.execution)
        changed = self.root / 'f16.bin'
        changed.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint asset content mismatch: f16.bin'):
            identity(self.execution)
        self.files['f16.bin'] = digest(changed)
        self.assertNotEqual(identity(self.execution), before)

    def test_prepared_content_checked_separately(self):
        Path(self.binding.kinematic_xml).write_text('<modified/>')
        with self.assertRaisesRegex(ValueError, 'checkpoint prepared asset content mismatch: resolved.xml'):
            identity(self.execution)

    def test_escaping_and_absolute_paths_reject(self):
        for name in ('../outside.bin', str(self.root / 'f00.bin')):
            with self.subTest(name=name), ThreadPoolExecutor(max_workers=4) as pool:
                with self.assertRaisesRegex(ValueError, 'asset path'):
                    _verify_files(pool, self.root, {name: 'unused'}, 'mismatch: ')

    def test_submission_is_bounded_and_complete(self):
        sizes, seen = [], []
        class ObservingPool:
            def map(self, function, items):
                values = list(items)
                sizes.append(len(values))
                for item in values:
                    seen.append(item[0])
                    yield function(item)
        _verify_files(ObservingPool(), self.root, self.files, 'mismatch: ')
        self.assertEqual(seen, list(self.files))
        self.assertTrue(all(size <= 8 for size in sizes))

    def test_failure_waits_for_started_readers(self):
        started, finished = threading.Event(), threading.Event()
        def controlled(path):
            if path.name == 'f00.bin':
                if not started.wait(3):
                    raise RuntimeError('second reader did not start')
                raise OSError('injected read failure')
            if path.name == 'f01.bin':
                started.set()
                time.sleep(.05)
                finished.set()
            return digest(path)
        with patch('ars.world.robots.library.asset_identity.digest', side_effect=controlled):
            with self.assertRaisesRegex(OSError, 'injected read failure'):
                identity(self.execution)
        self.assertTrue(finished.is_set())

    def test_missing_file_is_not_swallowed(self):
        (self.root / 'f08.bin').unlink()
        with self.assertRaises(FileNotFoundError):
            identity(self.execution)


if __name__ == '__main__':
    unittest.main()
