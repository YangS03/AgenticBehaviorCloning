"""ars.world.assets.sources.source_revision: a clean read-only checkout whose files only changed ctime (hard-linked
elsewhere) stays clean and fast; a content edit is still refused; a git call that hangs fails with a clear error."""
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from ars.base.contracts.scene.repo import git_command
from ars.world.assets import sources


def git(root, *args):
    return subprocess.check_output([*git_command(root), *args], text=True).strip()


def read_only(root, writable=False):
    for folder, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            path = Path(folder) / name
            if path.is_dir() or path.parent.name == '.git' or '.git' in path.parts:
                mode = path.stat().st_mode
                path.chmod(mode | stat.S_IWUSR if writable else mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    mode = Path(root).stat().st_mode
    Path(root).chmod(mode | stat.S_IWUSR if writable else mode & ~stat.S_IWUSR)


@unittest.skipIf(os.name == 'nt', 'POSIX hard links and modes')
class SourceRevision(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'src'
        self.copy = Path(folder.name) / 'copy'
        self.root.mkdir()
        self.copy.mkdir()
        for i in range(3):
            (self.root / f'm{i}.xml').write_text(f'<mujoco model="m{i}"/>\n')
        git(self.root, 'init', '-q')
        git(self.root, 'add', '-A')
        git(self.root, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'pin')
        git(self.root, 'update-index', '-q', '--refresh')
        self.head = git(self.root, 'rev-parse', 'HEAD')
        time.sleep(1.1)  # ctime moves past the index entries
        for path in self.root.glob('*.xml'):
            os.link(path, self.copy / path.name)  # a hard-linked copy changes every file's ctime
        read_only(self.root)
        self.addCleanup(read_only, self.root, True)

    def test_ctime_only_change_is_clean(self):
        commands = []
        def spy(command, **kwargs):
            commands.append(command)
            return run(command, **kwargs)
        run = subprocess.check_output
        with patch('ars.world.assets.sources.subprocess.check_output', side_effect=spy):
            self.assertEqual(sources.source_revision(self.root), self.head)
        # The index stat cache still matches under the check's settings, so the clean-tree check never re-hashes the
        # tree (a read-only index cannot be refreshed: without core.trustctime=false every call re-hashes all files).
        prefix = commands[0][:commands[0].index('status')]
        self.assertEqual(subprocess.run([*prefix, 'diff-files', '--quiet']).returncode, 0)

    def test_content_edit_is_refused(self):
        path = self.copy / 'm0.xml'  # the same inode as the source file
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
        time.sleep(1.1)
        path.write_text('<mujoco model="edited"/>\n')
        with self.assertRaisesRegex(ValueError, 'local changes'):
            sources.source_revision(self.root)

    def test_hanging_git_fails_with_a_clear_error(self):
        def hang(command, **kwargs):
            self.assertIn('core.trustctime=false', command)
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        with patch('ars.world.assets.sources.subprocess.check_output', side_effect=hang):
            with self.assertRaisesRegex(RuntimeError, 'update-index --refresh'):
                sources.source_revision(self.root)


if __name__ == '__main__':
    unittest.main()
