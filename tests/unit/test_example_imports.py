"""Every `ars` import in examples/ names something that exists: each `from ars.x import y` resolves y (an attribute or a
submodule of ars.x) and each `import ars.x` finds ars.x. Examples are parsed, never run; a renamed or moved framework
name fails here with the example's file:line."""
import ast
import importlib
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def ars_imports(path):
    """(line, module, name or None) of each absolute `ars` import in `path`, function-level ones included."""
    for node in ast.walk(ast.parse(path.read_bytes(), str(path))):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module and node.module.split('.')[0] == 'ars':
            yield from ((node.lineno, node.module, alias.name) for alias in node.names if alias.name != '*')
        elif isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name, None) for alias in node.names if alias.name.split('.')[0] == 'ars')


def problem(module, name):
    try:
        loaded = importlib.import_module(module)
    except ImportError as error:
        return f'{module}: {type(error).__name__}: {error}'
    if name is None or hasattr(loaded, name) or (hasattr(loaded, '__path__')
                                                 and importlib.util.find_spec(f'{module}.{name}') is not None):
        return None
    return f'{module} has no {name}'


class ExampleImports(unittest.TestCase):
    def test_every_ars_import_in_examples_resolves(self):
        seen, problems = {}, []
        for path in sorted((ROOT / 'examples').rglob('*.py')):
            for line, module, name in ars_imports(path):
                if (module, name) not in seen:
                    seen[module, name] = problem(module, name)
                if seen[module, name]:
                    problems.append(f'{path.relative_to(ROOT).as_posix()}:{line}: {seen[module, name]}')
        self.assertGreater(len(seen), 50)
        self.assertEqual(problems, [], '\n' + '\n'.join(problems))


if __name__ == '__main__':
    unittest.main()
