"""app.learning layout: learning methods (ppo, mbrl) never import each other; tasks and init_state import no method."""
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2] / "src"
LEARNING = ROOT / "ars/app/learning"
METHODS = ("ppo", "mbrl", "distill")


def imports(path):
    package = ".".join(path.relative_to(ROOT).parts[:-1])
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            module = importlib.util.resolve_name(module, package) if node.level else module
            yield module
            yield from (module + "." + alias.name for alias in node.names)


def owner(name):
    """The learning sub-package a module name belongs to (None outside app.learning)."""
    parts = name.split(".")
    return parts[3] if parts[:3] == ["ars", "app", "learning"] and len(parts) > 3 else None


class LearningLayoutTests(unittest.TestCase):
    def test_subpackages(self):
        for name in ("init_state", "ppo", "mbrl", "tasks", "tasks/goal", "tasks/motion_tracking"):
            self.assertTrue((LEARNING / name / "__init__.py").is_file(), name)

    def test_import_graph(self):
        paths = sorted(LEARNING.rglob("*.py"))
        self.assertTrue(paths)
        for path in paths:
            here = path.relative_to(LEARNING).parts[0]
            for name in imports(path):
                there = owner(name)
                if there in METHODS:
                    self.assertEqual(here, there, (str(path), name))


if __name__ == "__main__":
    unittest.main()
