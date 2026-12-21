import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
POWERSHELL = shutil.which('powershell') if os.name == 'nt' else None

WRAPPER = r'''param([string]$Scene, [string]$Repo, [switch]$SharedKernelCache, [switch]$PrewarmAfterPrepare, [switch]$UseInstalledPackage,
    [switch]$NoBuildModeKernelCache)
. (Join-Path $env:ARS_TEST_LAUNCH 'BuildMode.ps1')
Resolve-ArsBuildMode $Scene $Repo $PSBoundParameters ([bool]$UseInstalledPackage) | ConvertTo-Json -Compress
'''


@unittest.skipUnless(POWERSHELL, 'Windows PowerShell launcher logic')
class LaunchBuildMode(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('ARS_TEST_TMP')
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix='ars-build-mode-', dir=base)).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.wrapper = self.tmp/'wrapper.ps1'
        self.wrapper.write_text(WRAPPER, encoding='utf-8')
        self.scene_repo = self.tmp/'scene repo'
        (self.scene_repo/'.git').mkdir(parents=True)
        self.scene = self.scene_repo/'scene.json'
        self.scene.write_text('{}', encoding='utf-8')

    def resolve(self, *switches, scene=None, **environ):
        env = {k: v for k, v in os.environ.items()
               if k not in ('ARS_AGENT_TERMINAL', 'ARS_AGENT_TERMINAL_CWD', 'ARS_SHARED_KERNEL_CACHE')}
        env.update({'ARS_TEST_LAUNCH': str(ROOT/'tools'/'scripts_win'), 'ARS_AGENT_TERMINAL': '1', **environ})
        # -Command, as from a PowerShell prompt: -File cannot pass -Switch:$false.
        quote = lambda value: "'" + str(value).replace("'", "''") + "'"
        command = [POWERSHELL, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
                   ' '.join(['&', quote(self.wrapper), '-Scene', quote(scene or self.scene), '-Repo', quote(ROOT), *switches])]
        result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout.strip().splitlines()[-1])
        return value['build_mode'], value['shared'], value['prewarm'], value['state']

    def test_build_mode_defaults_both_on(self):
        self.assertEqual(self.resolve(), (True, True, True, 'on'))

    def test_explicit_choices_win(self):
        self.assertEqual(self.resolve('-SharedKernelCache:$false'), (True, False, False, 'off'))
        self.assertEqual(self.resolve('-PrewarmAfterPrepare:$false'), (True, True, False, 'on'))
        self.assertEqual(self.resolve('-SharedKernelCache', '-PrewarmAfterPrepare'), (True, True, True, 'off'))
        self.assertEqual(self.resolve('-NoBuildModeKernelCache'), (True, None, None, 'off'))
        self.assertEqual(self.resolve('-NoBuildModeKernelCache', '-SharedKernelCache'), (True, True, None, 'off'))
        # The caller's environment decides the cache (ars_runtime.py reads it); prewarm follows it.
        self.assertEqual(self.resolve(ARS_SHARED_KERNEL_CACHE='0'), (True, None, False, 'off'))
        self.assertEqual(self.resolve(ARS_SHARED_KERNEL_CACHE='1'), (True, None, True, 'on'))

    def test_other_launches_are_unchanged(self):
        self.assertEqual(self.resolve(ARS_AGENT_TERMINAL='0'), (False, None, None, 'n/a'))
        self.assertEqual(self.resolve(ARS_AGENT_TERMINAL_CWD=str(self.tmp)), (False, None, None, 'n/a'))
        self.assertEqual(self.resolve('-SharedKernelCache', ARS_AGENT_TERMINAL='0'), (False, True, None, 'n/a'))
        self.assertEqual(self.resolve('-UseInstalledPackage'), (True, None, None, 'n/a'))
        plain = self.tmp/'plain'
        plain.mkdir()
        (plain/'scene.json').write_text('{}', encoding='utf-8')
        self.assertEqual(self.resolve(scene=plain/'scene.json'), (False, None, None, 'n/a'))
        # A scene at the root of this checkout (a Git root too) is not build mode.
        self.assertEqual(self.resolve(scene=ROOT/'scene.json')[0], False)

    def test_start_editor_uses_it_before_the_kernel_cache_switches(self):
        text = (ROOT/'tools'/'scripts_win'/'Start-Editor.ps1').read_text(encoding='utf-8')
        resolved = text.index('$BuildModeInfo = Resolve-ArsBuildMode')
        self.assertLess(resolved, text.index("if ($SharedKernelCache) { $ChildEnv['ARS_SHARED_KERNEL_CACHE'] = '1' }"))
        self.assertIn('BuildModeKernelCache = $BuildModeInfo.state', text)
        self.assertIn('BuildModeKernelCache={4}', text)


if __name__ == '__main__':
    unittest.main()
