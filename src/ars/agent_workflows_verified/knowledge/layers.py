"""The layered ways to build a capability or test point, as its card lists them (README "Node card and link groups", layers),
most packaged first:

1. generator: the one-call instance builder (an entry of kind generator: `module:attr` plus its run line);
2. building_blocks: what an agent composes when the generator does not fit: the agent tools (`ars_*`) bound to the
   node, then the framework functions and classes the generator module imports from `ars`, then the node's bound
   symbols; each with a call snippet or signature and a one-line purpose;
3. docs: the doc sections with full usage;
4. examples: shipped scenes, scripts and videos.

Everything is derived from the tree's binds and entries and from the source (AST only, nothing is imported), so a
new generator or bind shows up without hand-written card text. Tools are callable in an agent session; framework
functions and classes are Python for the building agent's own scripts (only build-tier agents read capability cards:
the `capability-read` tool class, backend/tags.py)."""
import ast
import copy
import hashlib
import json
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ars.agent_workflows_verified.knowledge import links

BLOCKS = 8  # building blocks listed in a card
PURPOSE_CHARS = 110
CALL_CHARS = 110
GENERATORS = 3  # distinct generators listed on a capability card (from its test points)


def _short(text, cap):
    text = ' '.join((text or '').split())
    first = text.split('. ')[0].rstrip('.')
    return first if len(first) <= cap else first[:cap - 1].rstrip() + '…'


def _facts(path, derive, cache, *args):
    """Share AST-derived summaries across CLI processes. Hash exactly the bytes being parsed."""
    try:
        source = path.read_bytes()
    except OSError:
        source = b''
    if cache is None:
        return derive(_parse(source), *args)
    key = hashlib.sha256(json.dumps([derive.__name__, *args]).encode() + b'\0' + source).hexdigest()
    target = cache / (key + '.json')
    try:
        return json.loads(target.read_bytes())
    except OSError:
        pass
    result = derive(_parse(source), *args)
    with suppress(OSError):  # a shared index can be read-only
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=cache) as staging:
            pending = Path(staging) / target.name
            pending.write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
            pending.replace(target)
    return result


@lru_cache(maxsize=256)
def _parse(source):
    try:
        return ast.parse(source.decode('utf-8'))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None


def _strings(node):
    """The literal text of a string expression ('a' + 'b' + NAME keeps the literals)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp):
        return _strings(node.left) + _strings(node.right)
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value for v in node.values if isinstance(v, ast.Constant))
    return ''


def _required(node):
    """Required keys of a tool schema expression: the string tuple passed to obj(...) (or a `required` list)."""
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and len(call.args) >= 2 and isinstance(call.args[1], (ast.Tuple, ast.List)):
            return [e.value for e in call.args[1].elts if isinstance(e, ast.Constant)]
        if isinstance(call, ast.Dict):
            for k, v in zip(call.keys, call.values):
                if isinstance(k, ast.Constant) and k.value == 'required' and isinstance(v, (ast.Tuple, ast.List)):
                    return [e.value for e in v.elts if isinstance(e, ast.Constant)]
    return []


def _registry(tree):
    """Tool names, descriptions and required keys declared in one registry source."""
    out = {}
    if tree is None:
        return out
    for d in ast.walk(tree):
        if not isinstance(d, ast.Dict):
            continue
        for k, v in zip(d.keys, d.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.startswith('ars_')):
                continue
            parts = v.elts if isinstance(v, ast.Tuple) else v.args if isinstance(v, ast.Call) else []
            text = max((_strings(e) for e in parts), key=lambda t: len(t.split()), default='')
            if len(text.split()) >= 3 and len(text) > len(out.get(k.value, ('',))[0]):
                out[k.value] = (text, _required(v))
    return out


def _tools(repo, cache):
    out = {}
    for path in sorted((Path(repo) / links.TOOL_DIR).rglob('*.py')):
        for name, row in _facts(path, _registry, cache).items():
            if name not in out or len(row[0]) > len(out[name][0]):
                out[name] = row
    return out


def tool_block(name, repo=None):
    return _tool_block(name, _tools(repo or links.repo_root(), None))


def _tool_block(name, registry):
    found = registry.get(name)
    if not found:
        return {}
    text, required = found
    call = f'{name}({{' + ', '.join(f'"{k}": …' for k in required) + '})'
    return _block(name, 'tool', call, text)


def _block(name, kind, call, doc):
    out = {'name': name, 'kind': kind, 'call': call}
    if doc.strip():
        out['purpose'] = _short(doc, PURPOSE_CHARS)
    return out


def _def(tree, attr):
    if tree is None:
        return None
    body = tree.body
    found = None
    for part in attr.split('.'):  # Class.method walks into the class
        found = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                      and n.name == part), None)
        if found is None:
            return None
        body = found.body if isinstance(found, ast.ClassDef) else []
    return found


def api_block(spec, repo=None, cache=None):
    """{name, kind: api, call, purpose} of a public function or class `module:attr` ({} for anything else)."""
    repo = str(repo or links.repo_root())
    module, _, attr = spec.partition(':')
    if not attr or any(p.startswith('_') for p in attr.split('.')):
        return {}
    rel = links.module_file(module, repo)
    return _facts(Path(repo) / rel, _api, cache, spec) if rel else {}


def _api(tree, spec):
    module, attr = spec.split(':', 1)
    node = _def(tree, attr)
    if node is None:
        return {}
    target = node
    if isinstance(node, ast.ClassDef):
        target = next((b for b in node.body if isinstance(b, ast.FunctionDef) and b.name == '__init__'), None)
    args = ''
    if target is not None and not isinstance(target, ast.ClassDef):
        a = copy.deepcopy(target.args)  # the parsed module is cached
        a.args = [x for x in a.args if x.arg not in ('self', 'cls')]
        for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
            if x is not None:
                x.annotation = None
        args = ast.unparse(a)
    call = f'{module}.{attr}({args})'
    if len(call) > CALL_CHARS:
        call = call[:CALL_CHARS - 2].rstrip(', ') + '…)'
    doc = ast.get_docstring(node) or (ast.get_docstring(target) if isinstance(target, ast.FunctionDef) else '') or ''
    return _block(spec, 'api', call, doc)


def imported(spec, repo=None, cache=None):
    """'module:attr' of every public function or class a generator's module imports from ars (its building blocks)."""
    repo = str(repo or links.repo_root())
    module = spec.partition(':')[0]
    rel = links.module_file(module, repo)
    return _facts(Path(repo) / rel, _imports, cache) if rel else []


def _imports(tree):
    out = []
    for node in tree.body if tree else ():
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('ars.') and not node.level:
            out += [f'{node.module}:{a.name}' for a in node.names if not a.name.startswith('_')]
    return out


def building_blocks(tools, generators, symbols, repo=None, cache=None):
    """Up to BLOCKS blocks: the tools, then what the generators import, then the bound symbols (each listed once;
    a name without a registry entry or a public def is left out)."""
    out, seen = [], set()
    registry = _tools(repo or links.repo_root(), cache) if tools else {}
    candidates = [('tool', t) for t in tools] + [('api', s) for g in generators for s in imported(g, repo, cache)]
    candidates += [('api', s) for s in symbols]
    for kind, spec in candidates:
        if spec in seen or spec in generators:
            continue
        seen.add(spec)
        block = _tool_block(spec, registry) if kind == 'tool' else api_block(spec, repo, cache)
        if block:
            out.append(block)
        if len(out) == BLOCKS:
            break
    return out


def generator(entry, repo=None, cache=None):
    """{ref, run, call, purpose} of a generator entry ({} for any other kind)."""
    if not entry or entry.get('kind') != 'generator' or not entry.get('ref'):
        return {}
    api = api_block(entry['ref'], repo, cache)
    out = {'ref': entry['ref'], 'run': entry.get('run', '')}
    if api:
        out.update(call=api['call'], purpose=api['purpose'])
    return out
