"""Main environment tooling: artifact root resolution and provision_env.py's lock handling (CPU, stdlib)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOCK = '''# header
#   torch: https://download.pytorch.org/whl/cu126
aiohttp==3.14.5 \\
    --hash=sha256:aa
    # via ars-main-env
torch==2.6.0+cu126 \\
    --hash=sha256:bb \\
    --hash=sha256:cc
    # via
    #   ars-main-env
    #   gs-nyx
torchvision==0.21.0+cu126 \
    --hash=sha256:gg
    # via ars-main-env
warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-win_amd64.whl \\
    --hash=sha256:dd
zipp==4.1.1 ; python_version < "3.13" \\
    --hash=sha256:ee

# ---- installed without their declared dependencies (requirements-nodeps.in) ----
superdex-physics==1.0.0 \\
    --hash=sha256:ff
'''


class ArtifactRoot(unittest.TestCase):
    def setUp(self):
        self.module = load('ars_artifact_root_under_test', ROOT/'tools'/'launch'/'artifact_root.py')
        self.tmp = Path(tempfile.mkdtemp(prefix='ars artifact root '))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.default, self.legacy = self.tmp/'default root', self.tmp/'legacy root'
        self.config, self.local = self.tmp/'artifact-root.json', self.tmp/'artifact-root.local.json'
        self.config.write_text(json.dumps({'default': str(self.default), 'legacy': '%ARS_TEST_LEGACY%'}), encoding='utf-8')
        self.environ = {'ARS_TEST_LEGACY': str(self.legacy)}

    def resolve(self, explicit=None, **kwargs):
        return self.module.resolve(explicit, environ=self.environ, config=self.config, local=self.local, **kwargs)

    def test_tracked_default_is_under_the_user_profile_and_local_override_is_ignored_by_git(self):
        data = json.loads((ROOT/'tools'/'launch'/'artifact-root.json').read_text(encoding='utf-8'))
        self.assertEqual(data['default'], '%USERPROFILE%\\.ars')
        self.assertIsNone(data['legacy'])
        self.assertIn('/tools/launch/artifact-root.local.json', (ROOT/'.gitignore').read_text(encoding='utf-8').splitlines())

    def test_order_flag_env_local_default_legacy(self):
        with self.assertRaises(LookupError) as failure:
            self.resolve()
        self.assertIn('provision_env.py build', str(failure.exception))
        self.legacy.mkdir()
        found = self.resolve()
        self.assertEqual((found['path'], found['source']), (str(self.legacy), 'legacy-fallback'))
        self.assertTrue(found['warning'])
        self.assertEqual(self.resolve(require_existing=False)['source'], 'repo-default')
        self.default.mkdir()
        self.assertEqual((self.resolve()['path'], self.resolve()['source']), (str(self.default), 'repo-default'))
        self.local.write_text(json.dumps({'artifact_root': '%ARS_TEST_LEGACY%\\local'}), encoding='utf-8')
        self.assertEqual((self.resolve()['path'], self.resolve()['source']), (str(Path(str(self.legacy) + '\\local')), 'local-file'))
        self.environ['ARS_ARTIFACT_ROOT'] = str(self.tmp/'from env')
        self.assertEqual(self.resolve()['source'], 'env:ARS_ARTIFACT_ROOT')
        self.assertEqual((self.resolve(str(self.tmp/'flag'))['path'], self.resolve(str(self.tmp/'flag'))['source']),
                         (str(self.tmp/'flag'), 'flag'))

    def test_a_root_that_is_not_absolute_on_this_os_never_resolves(self):
        # The tracked default is a Windows path; on Linux it is a relative name and must not resolve under the cwd.
        self.config.write_text(json.dumps({'default': 'relative root', 'legacy': 'relative legacy'}), encoding='utf-8')
        with self.assertRaises(LookupError):
            self.resolve(require_existing=False)
        with self.assertRaises(LookupError):
            self.resolve()
        self.environ['ARS_ARTIFACT_ROOT'] = str(self.tmp/'from env')
        self.assertEqual(self.resolve(require_existing=False)['source'], 'env:ARS_ARTIFACT_ROOT')

    def test_local_file_without_root_is_an_error(self):
        self.local.write_text('{}', encoding='utf-8')
        with self.assertRaises(LookupError):
            self.resolve()

    def test_powershell_twin_names_the_same_sources(self):
        text = (ROOT/'tools'/'scripts_win'/'ArtifactRoot.ps1').read_text(encoding='utf-8')
        for source in ('flag', 'env:ARS_ARTIFACT_ROOT', 'local-file', 'repo-default', 'legacy-fallback'):
            self.assertIn("'%s'" % source, text)


class ProvisionEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load('ars_provision_env_under_test', ROOT/'tools'/'env'/'provision_env.py')

    def test_parse_lock_reads_pins_urls_and_markers(self):
        self.assertEqual(self.tool.parse_lock(LOCK), {'aiohttp': '3.14.5', 'torch': '2.6.0+cu126', 'torchvision': '0.21.0+cu126',
                                                      'warp-lang': '1.18.0+cu12',
                                                      'zipp': '4.1.1', 'superdex-physics': '1.0.0'})
        with self.assertRaises(self.tool.Failure):
            self.tool.parse_lock('numpy>=2\n')

    def test_parse_lock_source_archive_has_no_version(self):
        lock = ('newton-neural @ https://github.com/newton-physics/newton-neural/archive/64911417.tar.gz \\\n'
                '    --hash=sha256:aa\n')
        self.assertEqual(self.tool.parse_lock(lock), {'newton-neural': None})
        with self.assertRaises(self.tool.Failure):
            self.tool.parse_lock('x @ https://example.org/x.exe \\\n    --hash=sha256:aa\n')

    def test_split_lock_isolates_index_packages(self):
        rest, own = self.tool.split_lock(LOCK)
        self.assertEqual(set(own), {'torch', 'torchvision'})
        self.assertIn('--hash=sha256:cc', own['torch'])
        self.assertNotIn('torch==', rest)
        self.assertEqual(self.tool.parse_lock(rest).keys(), {'aiohttp', 'warp-lang', 'zipp', 'superdex-physics'})
        self.assertEqual(self.tool.parse_lock(own['torch']), {'torch': '2.6.0+cu126'})
        self.assertEqual(self.tool.parse_lock(own['torchvision']), {'torchvision': '0.21.0+cu126'})
        with self.assertRaises(self.tool.Failure):
            self.tool.split_lock('aiohttp==1 \\\n    --hash=sha256:aa\n')

    def test_compile_project_pins_torch_to_its_explicit_index(self):
        text = self.tool.compile_project(['aiohttp==3.14.5', 'torch==2.6.0+cu126', 'torchvision==0.21.0+cu126'],
                                         self.tool.PLATFORMS['windows']['indexes'])
        self.assertIn('torch = { index = "torch-index" }', text)
        self.assertIn('torchvision = { index = "torchvision-index" }', text)
        self.assertIn('explicit = true', text)
        self.assertIn('url = "https://download.pytorch.org/whl/cu126"', text)
        with self.assertRaises(self.tool.Failure):
            self.tool.compile_project(['aiohttp==3.14.5'])
        linux = self.tool.compile_project(['torch==2.7.1+cu128', 'torchvision==0.22.1+cu128'],
                                          self.tool.PLATFORMS['linux']['indexes'])
        self.assertIn('url = "https://download.pytorch.org/whl/cu128"', linux)
        both = ['torch==1', 'torchvision==1']
        self.assertEqual(self.tool.compile_project(both), self.tool.compile_project(both, self.tool.INDEXES))

    def test_requirement_markers_select_one_platform(self):
        tmp = Path(tempfile.mkdtemp(prefix='ars requirements '))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp/'r.in').write_text('# c\naiohttp==3.14.5  # both\ntorch==2.6.0+cu126 ; sys_platform == "win32"\n'
                                "torch==2.7.1+cu128 ; sys_platform=='linux'  # linux\n", encoding='utf-8')
        self.assertEqual(self.tool.requirement_lines(tmp/'r.in', 'windows'), ['aiohttp==3.14.5', 'torch==2.6.0+cu126'])
        self.assertEqual(self.tool.requirement_lines(tmp/'r.in', 'linux'), ['aiohttp==3.14.5', 'torch==2.7.1+cu128'])
        self.assertEqual(self.tool.requirement_lines(tmp/'r.in'), self.tool.requirement_lines(tmp/'r.in', self.tool.HOST))
        for marker in ('python_version < "3.13"', 'sys_platform == "darwin"', 'sys_platform != "win32"'):
            (tmp/'bad.in').write_text(f'zipp==4.1.1 ; {marker}\n', encoding='utf-8')
            with self.assertRaises(self.tool.Failure, msg=marker):
                self.tool.requirement_lines(tmp/'bad.in', 'windows')

    def test_one_lock_per_platform_and_every_reader_uses_this_hosts_lock(self):
        self.assertEqual({c['lock'] for c in self.tool.PLATFORMS.values()}, {'main.lock.txt', 'main.linux.lock.txt'})
        self.assertEqual(self.tool.LOCK_RELATIVE, 'tools/env/' + self.tool.LOCK.name)
        runtime = load('ars_runtime_lock_under_test', ROOT/'tools'/'launch'/'ars_runtime.py')
        from ars.front.cli import dev
        self.assertEqual({runtime.REPO_LOCK, dev.MAIN_LOCK}, {self.tool.LOCK_RELATIVE})
        if self.tool.HOST:
            self.assertEqual(self.tool.LOCK.name, self.tool.PLATFORMS[self.tool.HOST]['lock'])

    def test_lock_digest_ignores_line_endings(self):
        tmp = Path(tempfile.mkdtemp(prefix='ars lock digest '))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp/'lf').write_bytes(LOCK.encode())
        (tmp/'crlf').write_bytes(LOCK.replace('\n', '\r\n').encode())
        self.assertEqual(self.tool.lock_digest(tmp/'lf'), self.tool.lock_digest(tmp/'crlf'))
        self.assertIsNone(self.tool.lock_digest(tmp/'missing'))

    def test_repository_lock_matches_requirements(self):
        checked = 0
        for platform, conf in sorted(self.tool.PLATFORMS.items()):
            lock = self.tool.HERE/conf['lock']
            if not lock.is_file():
                continue
            checked += 1
            text = lock.read_text(encoding='utf-8')
            pins = self.tool.parse_lock(text)
            for path in (self.tool.REQUIREMENTS, self.tool.NODEPS):
                for line in self.tool.requirement_lines(path, platform):
                    name = self.tool.canonical(line.split('@')[0].split('==')[0].strip())
                    self.assertIn(name, pins, (platform, line))
                    if '==' in line:
                        self.assertEqual(pins[name], line.split('==', 1)[1].strip(), (platform, line))
                    else:  # a direct URL: the lock carries the same one
                        self.assertIn(line.replace(' ', ''), text.replace(' ', ''), (platform, line))
            self.assertEqual(set(self.tool.MODULES) - set(pins), set(), platform)
            _, own = self.tool.split_lock(text, conf['indexes'])
            for name, url in conf['indexes'].items():
                self.assertIn(f'#   {name}: {url}', text, platform)
                self.assertEqual(set(self.tool.parse_lock(own[name])), {name}, platform)
        if not checked:
            self.skipTest('no platform lock in this checkout')

    def test_rebuild_keeps_host_settings_of_the_old_marker(self):
        tmp = Path(tempfile.mkdtemp(prefix='ars marker '))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.assertEqual(self.tool.host_settings(tmp, {'name': 'main'}), {})
        old = {'name': 'main', 'lock': {'sha256': 'old'}, 'blender': '/opt/blender', 'codex_api': {'port': 1}}
        (tmp/'ars-env.json').write_text(json.dumps(old), encoding='utf-8')
        self.assertEqual(self.tool.host_settings(tmp, {'name': 'main', 'lock': {'sha256': 'new'}}),
                         {'blender': '/opt/blender', 'codex_api': {'port': 1}})

    def test_auto_import_pth_is_removed_only_when_listed(self):
        tmp = Path(tempfile.mkdtemp(prefix='ars pth '))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        site = tmp/'Lib'/'site-packages' if os.name == 'nt' else tmp/'lib'/'python3.12'/'site-packages'
        site.mkdir(parents=True)
        (site/'paths.pth').write_text('C:\\somewhere\n', encoding='utf-8')
        (site/'distutils-precedence.pth').write_text('import os; x = 1\n', encoding='utf-8')
        removed = self.tool._remove_pth(tmp)
        self.assertEqual([r['file'] for r in removed], ['distutils-precedence.pth'])
        self.assertTrue((site/'paths.pth').is_file())
        (site/'zz_patch.pth').write_text('import ars_basket_contact_demo\n', encoding='utf-8')
        with self.assertRaises(self.tool.Failure):
            self.tool._remove_pth(tmp)

    def test_build_and_lock_default_the_uv_cache_into_the_artifact_root(self):
        saved = {k: os.environ.get(k) for k in ('UV_CACHE_DIR', 'TEMP', 'TMP', 'TMPDIR')}
        saved_tempdir = tempfile.tempdir
        def restore():
            tempfile.tempdir = saved_tempdir
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.addCleanup(restore)
        tmp = Path(tempfile.mkdtemp(prefix='ars configure '))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.tool.configure(self.tool.parse(['lock', '--artifact-root', str(tmp/'root'), '--temp-dir', str(tmp/'t')]))
        self.assertEqual(Path(os.environ['UV_CACHE_DIR']), (tmp/'root'/'cache'/'uv').resolve())
        self.assertEqual(Path(os.environ['TEMP']), (tmp/'t').resolve())
        self.tool.configure(self.tool.parse(['build', '--artifact-root', str(tmp/'root'), '--cache-dir', str(tmp/'c')]))
        self.assertEqual(Path(os.environ['UV_CACHE_DIR']), (tmp/'c').resolve())


if __name__ == '__main__':
    unittest.main()
