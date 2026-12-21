"""The worker interpreter a process hands to WorkerProcess must be its own environment (venv symlinks not followed)."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

from ars.app.runtime.session.process import current_interpreter, package_digest


class CurrentInterpreter(unittest.TestCase):
    def test_child_runs_in_this_environment_and_sees_the_same_sources(self):
        # A POSIX venv's bin/python is a symlink to the base interpreter: Path(sys.executable).resolve() started the
        # base interpreter (another sys.prefix, no ars), so WorkerProcess failed "installed Python sources differ".
        python = current_interpreter()
        self.assertTrue(python.is_absolute())
        self.assertEqual(python, Path(os.path.abspath(sys.executable)))
        # The same probe as WorkerProcess: isolated mode, so only the interpreter's own environment counts.
        done = subprocess.run([str(python), "-I", "-B", "-c",
                               "import sys; from ars.app.runtime.session.process import package_digest; print(sys.prefix); print(package_digest())"],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        prefix, digest = done.stdout.split()[-2:]
        self.assertEqual(os.path.normcase(os.path.realpath(prefix)), os.path.normcase(os.path.realpath(sys.prefix)))
        self.assertEqual(digest, package_digest())


if __name__ == "__main__":
    unittest.main()
