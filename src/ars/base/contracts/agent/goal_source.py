"""Syntax of the Python Goal leaf shared by Goal.parse and the evaluator."""
import ast
import builtins
import math

HELPER_NAMES = frozenset(("body_pose", "body_point", "in_frame", "particles"))
MAX_INT_LITERAL = 10**6
SAFE_BUILTINS = {name: getattr(builtins, name) for name in ('abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'len', 'list', 'max',
                              'min', 'range', 'reversed', 'round', 'set', 'sorted', 'str', 'sum', 'tuple', 'zip')}
# Value methods that write files, reach attributes through format strings, or change the sample in place.
DENIED_ATTRIBUTES = frozenset({'format', 'format_map', 'tofile', 'dump', 'dumps', 'save', 'savez', 'write', 'mro',
                               'append', 'extend', 'insert', 'remove', 'pop', 'popitem', 'clear', 'update', 'setdefault',
                               'sort', 'fill', 'put', 'resize', 'itemset', 'setflags', 'add', 'discard'})
_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
              ast.Await, ast.Yield, ast.YieldFrom, ast.With, ast.AsyncWith, ast.AsyncFor, ast.Delete, ast.Try)


def validate(source):
    """Return the compiled check function code or raise ValueError for invalid source."""
    if not isinstance(source, str) or not source.strip():raise ValueError('python goal source must be a non-empty string')
    try:tree = ast.parse(source)
    except SyntaxError as exc:raise ValueError(f'python goal source does not parse: {exc}') from None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != 'check' \
            or len(tree.body[0].args.args) != 1:
        raise ValueError('python goal source must be exactly one function `def check(s):`')
    allowed = set(SAFE_BUILTINS) | HELPER_NAMES | {'math', 'True', 'False', 'None'}
    local = {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    local |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for node in ast.walk(tree):
        line = getattr(node, 'lineno', '?')
        if isinstance(node, _FORBIDDEN):
            raise ValueError(f'python goal: {type(node).__name__} is not allowed (line {line}); a check is a few pure expressions')
        if isinstance(node, ast.Attribute) and node.attr.startswith('_') or isinstance(node, ast.Name) and node.id.startswith('_'):
            raise ValueError(f'python goal: names starting with "_" are not allowed (line {line})')
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, ast.Store) or isinstance(node, ast.AugAssign)                 and not isinstance(node.target, ast.Name):
            raise ValueError(f'python goal: assigning into items or attributes is not allowed (line {line}); the check is read-only')
        if isinstance(node, ast.Attribute) and node.attr in DENIED_ATTRIBUTES:
            raise ValueError(f'python goal: .{node.attr} is not allowed (line {line})')
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in allowed | local:
            raise ValueError(f'python goal: {node.id!r} is not available (line {line}); use s, math and the helpers '
                             f'{sorted(HELPER_NAMES)}')
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'math' \
                and not callable(getattr(math, node.attr, None)) and node.attr not in ('pi', 'tau', 'e', 'inf'):
            raise ValueError(f'python goal: math.{node.attr} is not available (line {line})')
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) > MAX_INT_LITERAL:
            raise ValueError(f'python goal: integer literal {node.value} is too large (line {line})')
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Pow, ast.LShift)) and any(
                isinstance(x, (ast.List, ast.Tuple, ast.Constant)) and not isinstance(getattr(x, 'value', 0.), (int, float))
                for x in (node.left, node.right)):
            raise ValueError(f'python goal: repeating a sequence or string is not allowed (line {line})')
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.LShift)) and not (
                isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) <= 8):
            raise ValueError(f'python goal: ** and << take a constant exponent of at most 8 (line {line}); use math.pow')
    return compile(tree, '<python goal>', 'exec')
