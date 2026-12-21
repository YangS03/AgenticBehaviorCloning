"""Scene repository plumbing (build mode): layout checks, .agent/, commits with trailers, revert, timeline, diff,
materialised revisions, the writer lock and rec trajectory events."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ars.base.contracts.scene.repo import mjcf_params
from ars.base.project.scene_repo import AGENT_DIR, SceneRepo, SceneRepoError

GIT_ENV = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@x.invalid', 'GIT_COMMITTER_NAME': 't',
           'GIT_COMMITTER_EMAIL': 't@x.invalid'}
BOX = '<mujoco><worldbody><body name="{0}"><geom name="{0}_g" type="box" size="{1}" density="500"/></body></worldbody></mujoco>\n'


def git(root, *args):
    return subprocess.run(['git', '-c', f'safe.directory={Path(root).as_posix()}', '-c', 'core.longpaths=true', '-C', str(root), *args], check=True,
                          capture_output=True, text=True, env=GIT_ENV).stdout.strip()


def temp_root():
    base = os.environ.get('ARS_TEST_TMP')
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix='scene-repo-', dir=base)


def write_object(root, name, size='0.1 0.1 0.1'):
    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / f'{name}.xml').write_text(BOX.format(name, size), encoding='utf-8')
    (root / 'packs' / name).mkdir(parents=True, exist_ok=True)
    (root / 'packs' / name / 'manifest.json').write_text(json.dumps({'entry': f'{name}/{name}.xml'}), encoding='utf-8')
    return dict(name=name, pack=f'packs/{name}/manifest.json', pack_sha256='0' * 64, source_root='.', position=[0, 0, 0],
                quaternion=[0, 0, 0, 1])


def make_repo():
    root = Path(temp_root())
    git(root, 'init', '-q')
    git(root, 'config', 'core.autocrlf', 'false')
    scene = {'objects': [write_object(root, 'cab')]}
    (root / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    git(root, 'add', '-A')
    git(root, 'commit', '-q', '-m', 'init')
    return root


class SceneRepoTests(unittest.TestCase):
    def setUp(self):
        self.root = make_repo()
        self.repo = SceneRepo.open(self.root / 'scene.json')

    def tearDown(self):
        def retry(function, path, _):
            os.chmod(path, 0o700); function(path)
        shutil.rmtree(self.root, onerror=retry)

    def test_open_refuses_non_repositories_and_nested_scenes(self):
        outside = Path(temp_root())
        try:
            (outside / 'scene.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SceneRepoError):
                SceneRepo.open(outside / 'scene.json')
            (self.root / 'sub').mkdir()
            (self.root / 'sub' / 'scene.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(SceneRepoError, 'repository root'):
                SceneRepo.open(self.root / 'sub' / 'scene.json')
        finally:
            shutil.rmtree(outside)

    def test_agent_dir_is_ignored_and_keeps_the_tree_clean(self):
        folder = self.repo.prepare_agent_dir()
        (folder / 'pot.obj').write_text('v 0 0 0\n', encoding='utf-8')
        self.assertEqual(folder, self.root / AGENT_DIR)
        self.assertTrue(self.repo.ignored('.agent/pot.obj'))
        self.assertEqual(self.repo.dirty(), '')
        self.repo.require_clean()
        # The tracked .gitignore lists it after the first edit; idempotent.
        self.assertTrue(self.repo.ensure_gitignore())
        self.assertFalse(self.repo.ensure_gitignore())
        made = self.repo.commit('ars: ignore', {'ARS-Tool': 'test'})
        self.assertNotIn('.agent', git(self.root, 'ls-files'))
        self.assertIsNotNone(made)

    def test_commit_trailers_revisions_and_revert(self):
        base = self.repo.head()
        self.assertIsNone(self.repo.commit('nothing', {'ARS-Tool': 'x'}))
        scene = self.repo.scene()
        scene['objects'][0]['position'] = [1, 0, 0]
        self.repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
        made = self.repo.commit('ars: move object cab', {'ARS-Tool': 'ars_scene_move_object', 'ARS-Request': 'agent-1'})
        self.assertEqual(made['parent'], base)
        self.assertIn(b'scene.json', made['patch'])
        self.assertEqual(git(self.root, 'log', '-1', '--format=%an <%ae>'), 'ARS agent <agent@ars.invalid>')
        rows = self.repo.revisions()
        self.assertEqual(rows[0]['trailers'], {'ARS-Tool': 'ars_scene_move_object', 'ARS-Request': 'agent-1'})
        self.assertEqual((rows[0]['tool'], rows[0]['gate'], rows[0]['head']), ('ars_scene_move_object', 'ok', True))
        reverted = self.repo.revert(made['commit'], 'WORKER_FAILED: boom', {'ARS-Request': 'agent-1'})
        self.assertEqual(self.repo.tree(reverted), self.repo.tree(base))
        rows = self.repo.revisions()
        self.assertEqual([r['gate'] for r in rows[:2]], ['revert', 'rejected'])
        self.assertEqual(rows[0]['trailers']['ARS-Reverts'], made['commit'])
        self.assertEqual(len(git(self.root, 'rev-list', 'HEAD').split()), 3)  # no history rewrite

    def test_structured_diff(self):
        base = self.repo.head()
        scene = self.repo.scene()
        scene['objects'][0]['position'] = [0, 0, .5]
        scene['objects'].append(write_object(self.root, 'pot'))
        (self.root / 'cab' / 'cab.xml').write_text(BOX.format('cab', '0.2 0.1 0.1'), encoding='utf-8')
        self.repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('edit', {})
        diff = self.repo.diff(base, 'HEAD')
        self.assertEqual([a['name'] for a in diff['added']], ['pot'])
        self.assertEqual([m['name'] for m in diff['moved']], ['cab'])
        self.assertEqual(diff['params'], [dict(entity='cab', param='cab_g.size', before='0.1 0.1 0.1', after='0.2 0.1 0.1')])
        self.assertIn('pot/pot.xml', {f['path'] for f in diff['files']})

    def test_mjcf_params_use_sidecar_keys(self):
        text = '<mujoco><worldbody><body name="b" pos="0 0 1"><inertial mass="2" pos="0 0 0"/><joint name="j" range="0 1"/>' \
               '<geom name="g" size="1" rgba="1 0 0 1"/></body></worldbody></mujoco>'
        self.assertEqual(mjcf_params(text), {'b.pos': '0 0 1', 'b.inertial.mass': '2', 'b.inertial.pos': '0 0 0',
                                             'j.range': '0 1', 'g.size': '1'})

    def test_materialise_detached_clean_clone(self):
        base = self.repo.head()
        self.assertEqual(self.repo.materialise(base, self.root.parent / 'unused'), self.repo.scene_json)
        (self.root / 'cab' / 'cab.xml').write_text(BOX.format('cab', '0.3 0.1 0.1'), encoding='utf-8')
        self.repo.commit('edit', {})
        target = Path(temp_root())
        try:
            scene = self.repo.materialise(base, target)
            self.assertEqual(scene.name, 'scene.json')
            self.assertIn('0.1 0.1 0.1', (scene.parent / 'cab' / 'cab.xml').read_text(encoding='utf-8'))
            self.assertEqual(git(scene.parent, 'status', '--porcelain'), '')
            with self.assertRaises(SceneRepoError):
                self.repo.materialise(base, self.root / 'inside')
        finally:
            def retry(function, path, _):
                os.chmod(path, 0o700); function(path)
            shutil.rmtree(target, onerror=retry)

    def test_lock_is_exclusive(self):
        with self.repo.lock():
            with self.assertRaisesRegex(SceneRepoError, 'locked'):
                with SceneRepo.open(self.root / 'scene.json').lock(timeout=.2):
                    pass
        with self.repo.lock(timeout=.2):
            pass

    def test_agent_lock_is_separate_from_the_scene_lock(self):
        # .agent writers (library copies, staged assets) never wait for a scene edit holding the scene lock.
        with self.repo.lock(), SceneRepo.open(self.root / 'scene.json').agent_lock(timeout=.2):
            with self.assertRaisesRegex(SceneRepoError, 'parallel operation'):
                with SceneRepo.open(self.root / 'scene.json').agent_lock(timeout=.2):
                    pass

    def test_rec_trajectory_event(self):
        self.assertIsNone(self.repo.record_event({'kind': 'edit'}, b'patch'))
        (self.root / '.recon').mkdir()
        (self.root / '.recon' / 'workspace.json').write_text(json.dumps({'rubric': {'fingerprint': 'r1'}}), encoding='utf-8')
        self.assertEqual(self.repo.record_event({'kind': 'edit', 'status': 'ok', 'commit': 'c'}, b'patch-1'), 0)
        self.assertEqual(self.repo.record_event({'kind': 'edit', 'status': 'rejected'}, b'patch-2'), 1)
        rows = [json.loads(line) for line in (self.root / '.recon' / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([(r['seq'], r['status'], r['actor']) for r in rows], [(0, 'ok', 'agent'), (1, 'rejected', 'agent')])
        self.assertFalse(any('rubric_sha' in r for r in rows))  # an old workspace's rubric pin is ignored
        blob = self.root / '.recon' / 'blobs' / rows[0]['blob_refs']['patch']
        self.assertEqual(blob.read_bytes(), b'patch-1')


class CatalogueReferenceTests(unittest.TestCase):
    """${ARS_CATALOGUE_ROOT} references in a checkout whose submodule is a symlink to a shared checkout (the gate
    runners and worktrees link third_party/mujoco_menagerie that way)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="catalogue-", dir=os.environ["ARS_TEST_TMP"]))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.checkout, shared, self.outside = self.root / "checkout", self.root / "shared/menagerie", self.root / "outside"
        for directory in (self.checkout / "third_party", shared / "arm", self.outside):
            directory.mkdir(parents=True)
        (shared / "arm/model.xml").write_text("<mujoco/>")
        (self.outside / "secret.xml").write_text("<mujoco/>")
        (self.checkout / ".gitmodules").write_text('[submodule "menagerie"]\n\tpath = third_party/menagerie\n\turl = x\n')
        try:
            (self.checkout / "third_party/menagerie").symlink_to(shared, target_is_directory=True)
            (self.checkout / "third_party/escape").symlink_to(self.outside, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        environment = patch.dict(os.environ, ARS_CATALOGUE_ROOT=str(self.checkout))
        environment.start()
        self.addCleanup(environment.stop)

    def test_linked_submodule_resolves_and_stores_by_its_catalogue_path(self):
        from ars.base.contracts.scene.repo import resolve_reference, stored_reference
        value = "${ARS_CATALOGUE_ROOT}/third_party/menagerie/arm/model.xml"
        resolved = resolve_reference(self.root, value)
        self.assertEqual(resolved, (self.root / "shared/menagerie/arm/model.xml").resolve())
        self.assertEqual(stored_reference(self.root / "scene", resolved), value)

    def test_links_and_parents_leaving_every_catalogue_root_are_refused(self):
        from ars.base.contracts.scene.repo import resolve_reference, stored_reference
        for value in ("${ARS_CATALOGUE_ROOT}/third_party/escape/secret.xml",
                      "${ARS_CATALOGUE_ROOT}/third_party/menagerie/../../outside/secret.xml",
                      "${ARS_CATALOGUE_ROOT}/../outside/secret.xml"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "outside ARS_CATALOGUE_ROOT"):
                resolve_reference(self.root, value)
        secret = (self.outside / "secret.xml").resolve()
        self.assertEqual(stored_reference(self.root / "scene", secret), str(secret))


if __name__ == '__main__':
    unittest.main()
