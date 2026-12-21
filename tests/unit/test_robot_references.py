"""ars.world.robots.library.references.resolve_references: pack references resolve by path. Neither the source
checkout's commit nor a file's recorded digest is checked; a missing or escaping file is an error."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from ars.world.robots.library.references import resolve_references

ROOT = Path(__file__).resolve().parents[2]
FILE = re.compile(r'\bfile="([^"]+)"')


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ResolveReferencesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name).resolve()
        self.source, self.pack = root / 'source', root / 'pack'
        (self.source / 'model').mkdir(parents=True)
        self.pack.mkdir()
        (self.source / 'model' / 'mesh.obj').write_bytes(b'v 0 0 0\n')
        (self.source / 'model' / 'model.xml').write_bytes(b'<mujoco/>\n')
        self.rows = [{'path': '../source', 'files': {'model/mesh.obj': sha(b'v 0 0 0\n'), 'model/model.xml': '0' * 64}}]

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolves_current_content(self):
        files = resolve_references(self.pack, self.rows)
        self.assertEqual(files, {str(self.source / 'model/mesh.obj'): sha(b'v 0 0 0\n'),
                                 str(self.source / 'model/model.xml'): sha(b'<mujoco/>\n')})
        (self.source / 'model' / 'mesh.obj').write_bytes(b'v 1 0 0\n')
        self.assertEqual(resolve_references(self.pack, self.rows)[str(self.source / 'model/mesh.obj')], sha(b'v 1 0 0\n'))

    def test_any_commit_of_a_git_source(self):
        git = ['git', '-C', str(self.source), '-c', 'user.name=t', '-c', 'user.email=t@t']
        subprocess.run([*git, 'init', '-q'], check=True)
        subprocess.run([*git, 'add', '.'], check=True)
        subprocess.run([*git, 'commit', '-qm', 'a'], check=True)
        (self.source / 'model' / 'mesh.obj').write_bytes(b'v 2 0 0\n')
        subprocess.run([*git, 'commit', '-qam', 'b'], check=True)
        rows = [{**self.rows[0], 'commit': 'f' * 40}]  # a stale field from an old pack is ignored
        self.assertIn(str(self.source / 'model/mesh.obj'), resolve_references(self.pack, rows))

    def test_missing_file_is_an_error(self):
        (self.source / 'model' / 'mesh.obj').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'robot reference missing: model/mesh.obj under ../source'):
            resolve_references(self.pack, self.rows)

    def test_path_rules(self):
        with self.assertRaisesRegex(ValueError, 'reference must be relative'):
            resolve_references(self.pack, [{'path': str(self.source), 'files': {}}])
        with self.assertRaisesRegex(ValueError, 'escapes source'):
            resolve_references(self.pack, [{'path': '../source/model', 'files': {'../../pack': ''}}])


class CheckoutPathTests(unittest.TestCase):
    def test_composed_model_keeps_the_path_of_a_symlinked_menagerie(self):
        from ars.world.robots.parts.compose import _assemble
        packs = ROOT / 'content/robots'
        shipped = json.loads((packs / 'assemblies/kuka-iiwa-14-robotiq-2f85/provenance.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder).resolve() / 'repo'
            link, out = repo / 'third_party/mujoco_menagerie', repo / 'content/robots/assemblies/composed'
            link.parent.mkdir(parents=True)
            out.mkdir(parents=True)
            try:
                link.symlink_to((ROOT / 'third_party/mujoco_menagerie').resolve(), target_is_directory=True)
            except OSError as error:
                self.skipTest(f'this account cannot create symlinks: {error}')
            (repo / 'mount.json').write_text(json.dumps(shipped['mount']), encoding='utf-8')
            _assemble(packs / 'arms/kuka-iiwa-14/manifest.json', packs / 'grippers/robotiq-2f85/manifest.json',
                      repo / 'mount.json', out, name='composed', source_root=link, cache_root=Path(folder) / 'cache',
                      reference_assets=True, instance='gripper')
            files = [name for name in FILE.findall((out / 'composed/model.xml').read_text(encoding='utf-8'))
                     if 'kuka_iiwa_14' in name]
            self.assertTrue(files)
            for name in files:
                self.assertTrue(name.startswith('../../../../../third_party/mujoco_menagerie/kuka_iiwa_14/'), name)

    def test_no_shipped_pack_model_names_a_file_outside_the_checkout(self):
        bad = []
        for xml in (ROOT / 'content/robots').rglob('*.xml'):
            for name in FILE.findall(xml.read_text(encoding='utf-8')):
                path = Path(os.path.normpath(xml.parent / name))  # not resolve(): third_party may be a link
                if ':' in name or not path.is_relative_to(ROOT):
                    bad.append(f'{xml.relative_to(ROOT).as_posix()}: {name}')
        self.assertEqual(bad, [])


if __name__ == '__main__':
    unittest.main()
