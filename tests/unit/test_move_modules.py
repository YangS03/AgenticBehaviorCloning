"""Focused move-map rewrite fixtures."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools/dev"
with patch.object(sys, "path", [str(TOOLS), *sys.path]):
    import move_modules as move


class MoveModulesTests(unittest.TestCase):
    def setUp(self):
        self.old = "src/ars/sample/user.py"
        self.new = "src/ars/base/sample/user.py"
        paths = {
            self.old: self.new,
            "src/ars/sample/__init__.py": "src/ars/base/sample/__init__.py",
            "src/ars/sample/first.py": "src/ars/front/renamed.py",
        }
        self.names = move.Names(paths, set(paths) | {"src/ars/sample/second.py"})

    def rewrite(self, text):
        return move.python_source(text, self.old, self.new, self.names, set())

    def test_split_import(self):
        result = self.rewrite("def load():\n    from ars.sample import (\n        first as a, second,\n    )")
        self.assertEqual(move.embedded(result, self.names, self.new),
                         "def load():\n    from ars.front import renamed as a\n    from ars.sample import second")
        self.assertEqual(self.names.text("sample/first.py sample/second.py"),
                         "front/renamed.py sample/second.py")

    def test_relative_import(self):
        self.assertEqual(self.rewrite("from . import first"), "from ...front import renamed as first")

    def test_schema(self):
        self.assertEqual(self.names.text("ars.sample-checkpoint.v1 ars.sample.v2 ars.sample.first.v1"),
                         "ars.sample-checkpoint.v1 ars.sample.v2 ars.sample.first.v1")

    def test_depth(self):
        source = ("HERE = Path(__file__).resolve().parent\n"
                  "ROOT = HERE.parents[2]\n"
                  "SRC = Path(__file__).parent.parent.parent\n"
                  "DATA = Path(__file__).with_name('data.json')")
        self.assertEqual(self.rewrite(source), source.replace("parents[2]", "parents[3]")
                         .replace("parent.parent.parent\n", "parent.parent.parent.parent\n"))

    def test_patch(self):
        self.assertEqual(self.names.text('mock.patch("ars.sample.first.run")'),
                         'mock.patch("ars.front.renamed.run")')

    def test_module_command(self):
        self.assertEqual(self.names.text("python -m ars.sample.first"), "python -m ars.front.renamed")

    def test_bare_directory_string(self):
        self.assertEqual(self.names.text('"sample:" and "sample/" + name and "sample/{x}" and sample/user.py'),
                         '"sample:" and "sample/" + name and "base/sample/{x}" and base/sample/user.py')

    def test_bare_directory_fstring(self):
        self.assertEqual(self.names.text('f"sample/{cam}" and f"see sample/{x}" and f"sample/user.py {x}"'),
                         'f"sample/{cam}" and f"see sample/{x}" and f"base/sample/user.py {x}"')
        paths = {"src/ars/sample/nested/__init__.py": "src/ars/base/nested/__init__.py"}
        names = move.Names(paths, set(paths))
        self.assertEqual(names.text('f"sample/nested/{b}/"'), 'f"base/nested/{b}/"')

    def test_module_into_same_named_package(self):
        # world/assets/library.py -> world/assets/library/records.py: a name already moved is not moved again.
        paths = {"src/ars/kit/library.py": "src/ars/kit/library/records.py"}
        names = move.Names(paths, set(paths) | {"src/ars/kit/__init__.py", "src/ars/kit/other.py"})
        self.assertEqual(names.text("ars.kit.library.copy and kit.library.copy"),
                         "ars.kit.library.records.copy and kit.library.records.copy")
        self.assertEqual(names.text("ars.kit.library.records.copy and kit.library.records"),
                         "ars.kit.library.records.copy and kit.library.records")
        result = move.python_source("from ars.kit import library\nfrom ars.kit.library import copy\n",
                                    "src/ars/kit/other.py", "src/ars/kit/other.py", names, set())
        self.assertEqual(result, "from ars.kit.library import records as library\n"
                                 "from ars.kit.library.records import copy\n")
        self.assertEqual(move.embedded(result, names, "src/ars/kit/other.py"), result)

    def test_escaped_newline_probe(self):
        text = "write('a.py', 'import os\\nfrom ars.sample import first\\n')"
        self.assertEqual(move.embedded(text, self.names, "tests/unit/test_x.py"),
                         "write('a.py', 'import os\\nfrom ars.front import renamed as first\\n')")

    def test_prune_empty_source_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ("src/ars/gone/sub/__pycache__/a.pyc", "src/ars/gone/__pycache__/b.pyc",
                         "src/ars/kept/other.py", "src/ars/kept/inner/__pycache__/c.pyc"):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"")
            removed = move.prune_empty({"src/ars/gone/sub/a.py": "x", "src/ars/gone/b.py": "y",
                                        "src/ars/kept/inner/c.py": "z"}, root)
            self.assertEqual(sorted(removed), ["src/ars/gone", "src/ars/gone/sub", "src/ars/kept/inner"])
            self.assertFalse((root / "src/ars/gone").exists())
            self.assertTrue((root / "src/ars/kept/other.py").exists())
