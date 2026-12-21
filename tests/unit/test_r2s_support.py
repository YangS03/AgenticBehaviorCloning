"""Test fixtures clean up after themselves: the fake ARS Git repo goes, failures are loud, ARS_TEST_TMP is honoured."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import r2s_support as support
from r2s_support import Sandbox

TESTS = Path(__file__).resolve().parent


class SandboxCleanupTest(unittest.TestCase):
    def test_cleanup_removes_the_fake_ars_git_repo(self):
        box = Sandbox()
        self.addCleanup(support.remove_tree, box.root)  # if an assertion below fails first
        objects = [p for p in (box.root / "fake_ars" / ".git" / "objects").rglob("*") if p.is_file()]
        self.assertTrue(objects)
        if os.name == "nt":  # Git writes object files read-only; plain rmtree cannot delete them on Windows
            self.assertTrue(any(not os.access(p, os.W_OK) for p in objects))
        box.cleanup()
        self.assertFalse(box.root.exists())

    def test_a_tree_left_behind_is_an_error(self):
        box = Sandbox()
        self.addCleanup(support.remove_tree, box.root)
        with mock.patch.object(support.shutil, "rmtree"):  # deletes nothing
            with self.assertRaises(OSError):
                box.cleanup()
        self.assertTrue(box.root.exists())

    def test_a_failed_removal_leaves_the_directory_listable(self):
        root = Path(tempfile.mkdtemp(prefix="sr_test_handler_"))
        self.addCleanup(support.remove_tree, root)
        (root / "sub").mkdir()
        (root / "sub" / "file").write_text("x")
        with self.assertRaises(OSError):  # not empty: the retry fails too
            support._make_writable_and_retry(os.rmdir, root / "sub", OSError())
        self.assertTrue(os.access(root / "sub", os.R_OK | os.X_OK))
        error = PermissionError("denied")
        with self.assertRaises(PermissionError) as raised:  # Python 3.12 rmtree reports os.open; it is not retried
            support._make_writable_and_retry(os.open, root / "sub", error)
        self.assertIs(raised.exception, error)

    def test_remove_tree_stops_the_stability_workers_writing_into_it(self):
        from ars.base.process import stability
        root = Path(tempfile.mkdtemp(prefix="sr_test_watch_"))
        self.addCleanup(support.remove_tree, root)
        journal = root / "scene" / ".git" / "checks" / "stability-v8"
        journal.mkdir(parents=True)
        (journal / "generation").write_text("g1")
        # Stands in for the stability supervisor: writes into its journal until its generation is cancelled.
        writer = "\n".join([
            "import itertools, pathlib, sys, time",
            "d = pathlib.Path(sys.argv[1])",
            "for i in itertools.count():",
            "    if (d / 'generation').read_text() != 'g1':",
            "        break",
            "    (d / f'{i}.log').write_text('x')",
            "    time.sleep(.002)"])
        proc = subprocess.Popen([sys.executable, "-c", writer, str(journal)])
        self.addCleanup(proc.kill)
        with stability._active_lock:
            stability._active[journal] = ("tree", proc)
        self.addCleanup(stability._active.pop, journal, None)
        while not (journal / "3.log").exists():
            self.assertIsNone(proc.poll())
        support.remove_tree(root)
        self.assertFalse(root.exists())
        self.assertIsNotNone(proc.poll())

    def test_ars_test_tmp_is_the_temp_root(self):
        root = Path(tempfile.mkdtemp(prefix="sr_test_tmp_root_"))
        self.addCleanup(support.remove_tree, root)
        tmp = root / "ars_test_tmp"
        code = ("import os, r2s_support, tempfile; box = r2s_support.Sandbox(); "
                "print(box.root.parent); print(tempfile.gettempdir()); print(os.environ['TEMP']); box.cleanup()")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=TESTS, capture_output=True, text=True,
                             env={**os.environ, "ARS_TEST_TMP": str(tmp)}, check=True).stdout.splitlines()
        self.assertEqual([Path(p).resolve() for p in out], [tmp.resolve()] * 3)
        self.assertEqual(list(tmp.iterdir()), [])  # the Sandbox was created there and removed


if __name__ == "__main__":
    unittest.main()
