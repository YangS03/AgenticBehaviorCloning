"""Default data/cache/kernel-cache roots follow the launchers' artifact root (stdlib, no GPU)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import ars.base.records.artifacts as artifacts
from ars.base.records.artifacts import RunContext, artifact_home, kernel_cache_root

ROOT = Path(__file__).resolve().parents[2]
COMMIT = '0' * 40


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ArtifactHome(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir()
        Path(base).mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix='ars-artifact-home-unit-', dir=base))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def checkout(self, *, tool=True):
        """A minimal checkout: pyproject.toml plus the real resolver with a temporary default and legacy root."""
        checkout = self.tmp/'checkout'
        (checkout/'tools'/'launch').mkdir(parents=True)
        (checkout/'pyproject.toml').write_text('', encoding='utf-8')
        if tool:
            shutil.copy(ROOT/'tools'/'launch'/'artifact_root.py', checkout/'tools'/'launch'/'artifact_root.py')
        config = {'default': str(self.tmp/'default'), 'legacy': str(self.tmp/'legacy')}
        (checkout/'tools'/'launch'/'artifact-root.json').write_text(json.dumps(config), encoding='utf-8')
        return checkout

    def test_env_wins_over_the_checkout(self):
        home = artifact_home({'ARS_ARTIFACT_ROOT': str(self.tmp/'env')}, checkout=self.checkout())
        self.assertEqual(home, {'path': self.tmp/'env', 'source': 'env:ARS_ARTIFACT_ROOT', 'warning': None})

    def test_checkout_resolver_order_default_then_legacy(self):
        checkout = self.checkout()
        (self.tmp/'default').mkdir()
        self.assertEqual(artifact_home({}, checkout=checkout),
                         {'path': self.tmp/'default', 'source': 'repo-default', 'warning': None})
        (self.tmp/'default').rmdir()
        (self.tmp/'legacy').mkdir()
        home = artifact_home({}, checkout=checkout)
        self.assertEqual((home['path'], home['source']), (self.tmp/'legacy', 'legacy-fallback'))
        self.assertIn('does not exist', home['warning'])
        (checkout/'tools'/'launch'/'artifact-root.local.json').write_text(json.dumps({'artifact_root': str(self.tmp/'local')}),
                                                                          encoding='utf-8')
        self.assertEqual(artifact_home({}, checkout=checkout)['source'], 'local-file')

    def test_without_a_root_falls_back_to_the_per_user_home_with_a_warning(self):
        environ = {'LOCALAPPDATA': str(self.tmp/'appdata')}
        for checkout in (self.checkout(), self.tmp/'snapshot'):
            home = artifact_home(environ, checkout=checkout)
            self.assertEqual((home['path'], home['source']), (self.tmp/'appdata'/'AgenticReal2Sim', 'legacy-home'))
            self.assertIn('no ARS artifact root', home['warning'])
            shutil.rmtree(self.tmp/'checkout', ignore_errors=True)

    def test_this_checkout_uses_the_launchers_resolver(self):
        tool = load('ars_artifact_root_test', ROOT/'tools'/'launch'/'artifact_root.py')
        try:
            expected = Path(tool.resolve(environ={})['path'])
        except LookupError:
            expected = artifacts.legacy_home({})
        self.assertEqual(artifact_home({})['path'], expected)
        launch = load('ars_launch_runtime_artifact_home', ROOT/'tools'/'launch'/'ars_runtime.py')
        self.assertEqual(launch.artifact_home({}), expected)
        self.assertEqual(launch.artifact_home({'ARS_ARTIFACT_ROOT': str(self.tmp)}), self.tmp)

    def test_run_context_defaults_and_overrides(self):
        clean = {k: v for k, v in os.environ.items() if k not in ('ARS_DATA_ROOT', 'ARS_CACHE_ROOT', 'ARS_KERNEL_CACHE_ROOT')}
        with mock.patch.dict(os.environ, {**clean, 'ARS_ARTIFACT_ROOT': str(self.tmp/'root')}, clear=True):
            context = RunContext.create(task_id='unit', candidate_commit=COMMIT)
            self.assertEqual(context.path.parent.parent, (self.tmp/'root'/'data'/'runs').resolve())
            self.assertEqual(context.cache, (self.tmp/'root'/'cache').resolve())
            self.assertEqual(kernel_cache_root(), (self.tmp/'root'/'kernel-cache').resolve())
            os.environ.update(ARS_DATA_ROOT=str(self.tmp/'data'), ARS_CACHE_ROOT=str(self.tmp/'cache'))
            context = RunContext.create(task_id='unit', candidate_commit=COMMIT)
            self.assertEqual((context.path.parent.parent, context.cache), ((self.tmp/'data'/'runs').resolve(), (self.tmp/'cache').resolve()))
            context = RunContext.create(task_id='unit', candidate_commit=COMMIT, root=self.tmp/'explicit', cache=self.tmp/'explicit-cache')
            self.assertEqual(context.path.parent.parent, (self.tmp/'explicit'/'runs').resolve())
            os.environ['ARS_DATA_ROOT'] = ''
            with self.assertRaises(ValueError):
                RunContext.create(task_id='unit', candidate_commit=COMMIT)

    def test_run_context_warns_when_it_falls_back(self):
        home = {'path': self.tmp/'home', 'source': 'legacy-home', 'warning': 'no ARS artifact root (test)'}
        clean = {k: v for k, v in os.environ.items() if k not in ('ARS_DATA_ROOT', 'ARS_CACHE_ROOT')}
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(artifacts, 'artifact_home', return_value=home):
            with self.assertWarnsRegex(UserWarning, 'no ARS artifact root'):
                context = RunContext.create(task_id='unit', candidate_commit=COMMIT)
        self.assertEqual(context.cache, (self.tmp/'home'/'cache').resolve())

    def test_launchers_hand_the_resolved_root_to_their_children(self):
        for name in ('Start-Editor.ps1', 'Invoke-Ars.ps1'):
            text = (ROOT/'tools'/'scripts_win'/name).read_text(encoding='utf-8')
            resolved = text.index('$ArtifactRoot = Resolve-LaunchPath $ArtifactRootInfo.path')
            handed = text.index("$ChildEnv['ARS_ARTIFACT_ROOT'] = $ArtifactRoot")
            self.assertLess(resolved, handed, name)
            self.assertEqual(text.count('$ChildEnv = @{'), 1, name)


if __name__ == '__main__':
    unittest.main()
