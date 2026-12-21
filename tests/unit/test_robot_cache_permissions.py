import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest

from ars.world.robots.manager import RobotManager


class RobotCachePermissions(unittest.TestCase):
    def test_prepared_and_composed_entries_inherit_permissions(self):
        pack = Path(__file__).resolve().parents[2] / 'content/robots/sensors/intel-realsense-d405'
        if os.name == 'posix':
            self.addCleanup(os.umask, os.umask(0o027))
        with tempfile.TemporaryDirectory() as folder:
            manager = RobotManager(pack, folder)
            prepared = manager.prepare(pack / 'manifest.json')
            composed = manager.compose(prepared, prepared, name='second', site='mount')
            control = manager.cache / 'default-mode'
            control.mkdir()
            for entry in (prepared.directory, composed.directory):
                with self.subTest(entry=entry):
                    if os.name == 'nt':
                        protected = subprocess.check_output(
                            ['powershell', '-NoProfile', '-Command',
                             '(Get-Acl -LiteralPath $env:ARS_TEST_ENTRY).AreAccessRulesProtected'],
                            env={**os.environ, 'ARS_TEST_ENTRY': str(entry)}, text=True)
                        self.assertEqual(protected.strip(), 'False')
                    else:
                        self.assertEqual(stat.S_IMODE(entry.stat().st_mode), stat.S_IMODE(control.stat().st_mode))
