"""Library records added with ars_scene_add_object kind "library" (a GLB record from a fake remote host, an MJCF pack
from the local library) pass the Newton load check, seal, and open, load, compile and step elsewhere while the
library and its cache are gone."""
from ars.base.contracts.checkpoint import CheckpointMode
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

sys.path.append(str(Path(__file__).resolve().parents[1] / 'unit'))  # shared fixtures, as test_r2s_ars.py does

from ars.front.agent_terminal.tools import scene as scene_tools
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from ars.app.evaluation.assets import contract
from ars.base.records import library_files
from ars.world.assets.build.pack import build
from test_agent_scene_tools import GIT_ENV, Lease, StubReloader
from test_asset_library import JAR_ID, MUG_ID, fake_ssh, fixture_library, remote_ready, sha, write_setting


async def assets_with_load(self, *args):
    """The worker CLI in process, with the Newton load check (AC-12)."""
    args = [str(a) for a in args]
    out, name = Path(args[args.index('--out') + 1]), args[args.index('--name') + 1]
    result = build(out, name, json.loads(Path(args[1]).read_text(encoding='utf-8')))
    result['check'] = contract.check(out, result['entry'], pack=result['pack'], load=True)
    result['ok'] = result['check']['ok']
    return result


def git(root, *args):
    return subprocess.run(['git', '-c', f'safe.directory={Path(root).as_posix()}', '-C', str(root), *args], check=True,
                          capture_output=True, text=True, env=GIT_ENV).stdout.strip()


class LibrarySealTest(unittest.IsolatedAsyncioTestCase):
    async def test_library_objects_seal_and_load_without_the_library(self):
        from ars.front.cli.main import _validate_sealed_scene
        from ars.base.project.bundle import canonical, open_scene, pack_recon, seal
        from ars.world.robots.manager import RobotManager
        from ars.base.project.loading import load_project
        from ars.base.contracts.robots.pack import read_manifest
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            temp = Path(tmp)
            assets = fixture_library(temp / 'lib')
            repo = temp / 'build/repo'
            repo.mkdir(parents=True)
            scene = {'schema_version': 1, 'solver': 'mujoco', 'bodies': [], 'objects': [],
                     'statics': [{'name': 'plinth', 'kind': 'box', 'position': [0, 0, -0.025], 'half_extents': [0.6, 0.3, 0.025]}]}
            (repo / 'scene.json').write_bytes(canonical(scene))
            (repo / '.gitignore').write_bytes(b'.recon/\n')
            git(repo, 'init', '-q')
            git(repo, 'add', '-A')
            git(repo, 'commit', '-q', '-m', 'init')
            startup = types.SimpleNamespace(config=repo / 'scene.json', status='READY', interpreter=sys.executable,
                                            context=types.SimpleNamespace(temporary=None), reloader=StubReloader(repo),
                                            checkpoint_mode=CheckpointMode.parse(False),
                                            owner=types.SimpleNamespace(revision={'config_sha256': 'c0'}))

            async def ask(*_):
                return True
            tools = ArsTools(WorkerBridge(startup, Lease()), ask)
            tools.bridge.state = AsyncMock(return_value={'generation': 3})
            tools.bridge.read = AsyncMock(return_value={'status': 'APPLIED', 'data': []})
            remote = write_setting(temp, assets, host='lib-host', ssh=fake_ssh(temp)) if remote_ready() else None
            local = write_setting(temp / 'build', assets)
            env = {'ARS_CACHE_ROOT': str(temp / 'cache'), 'FAKE_LOG': str(temp / 'ssh.log')}
            with patch.object(scene_tools.SceneTools, '_assets', assets_with_load), patch.dict(os.environ, env):
                for name, record, setting, position in (('mug', MUG_ID, remote or local, [0, 0, 0.1]),
                                                        ('jar', JAR_ID, local, [0.3, 0, 0.1])):
                    with patch.dict(os.environ, {library_files.SETTING_ENV: str(setting)}):
                        text, failed = await tools.call('ars_scene_add_object', {
                            'name': name, 'spec': {'kind': 'library', 'id': record}, 'position': position, 'reload': True})
                    self.assertFalse(failed, text)
                    self.assertEqual(json.loads(text)['status'], 'RELOADED')
            head = git(repo, 'rev-parse', 'HEAD')
            # The library and the fetch cache disappear before the seal: nothing after the add may read them.
            shutil.rmtree(assets)
            shutil.rmtree(temp / 'cache', ignore_errors=True)
            recon = temp / 'build/scene.arsrecon'
            pack_recon(repo, recon)
            sealed = Path(seal(recon, head, out=temp / 'build/library.arsscene', validate=_validate_sealed_scene, robot_manager=RobotManager)['scene'])
            delivered = temp / 'elsewhere/delivered.arsscene'
            delivered.parent.mkdir()
            shutil.copyfile(sealed, delivered)
            shutil.rmtree(temp / 'build', onerror=lambda f, p, _: (os.chmod(p, 0o700), f(p)))
            dest = temp / 'elsewhere/scene'
            config, _ = load_project(open_scene(delivered, dest=dest))
            sources = {n: json.loads((dest / f'evidence/{n}.json').read_text(encoding='utf-8'))['asset_source'] for n in ('mug', 'jar')}
            self.assertEqual({n: s['library_id'] for n, s in sources.items()}, {'mug': MUG_ID, 'jar': JAR_ID})
            if remote:
                self.assertTrue(sources['mug']['library_path'].startswith('lib-host:'))
            self.assertEqual(sources['jar']['sha256']['jar.xml'], sha(dest / 'jar/jar.xml'))
            for item in config.objects:
                manifest, _ = read_manifest(item.pack, item.pack_sha256)
                report = contract.check(item.source_root, manifest['entry'],
                                        pack=Path(item.pack).relative_to(item.source_root).as_posix(), load=True)
                self.assertTrue(report['ok'], (item.name, report['errors']))
            execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=temp / 'compile-cache')
            try:
                execution.step(10)
            finally:
                execution.close()


if __name__ == '__main__':
    unittest.main()
