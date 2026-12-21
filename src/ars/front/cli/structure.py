"""Check (f) of `ars dev check`: structure ratchets (docs/architecture/layers.md).

The package-level rules in dev.py cannot see coupling inside a package. These ratchets count it on the static import
graph of src/ars (every `import`/`from` statement, function-level (lazy) ones included, TYPE_CHECKING ones excluded)
and on a few attribute reads. Each one is stored in STRUCTURE_RATCHETS, may only go down, and a count below its
allowance is stale and fails too (`ars dev check --update-seams` lowers it; raising one is a reviewed edit):

- dir_cycles: strongly connected components of the directory graph (a module belongs to its containing package),
  per group, once for eager imports and once with lazy ones. A component may only lose members.
- module_cycles: import-time (eager) cycles between modules.
- private_imports: `from x import _y` across directories ("source -> target:_y"); the allowlist only shrinks.
- execution_private: private members of an Execution (`execution._x`, `e._x`, `owner._x`) read outside the files that
  own the Execution loop (EXECUTION_OWNERS).
- module_lines: files above MODULE_LINES lines, each pinned at its size; a pinned file may not grow, a new file may not
  pass MODULE_LINES. Frozen code (backends/fba/) is not counted. A pinned file that shrank is reported by --update-seams only,
  so edits of a big file never conflict on this document.
- fba_boundary: world/physics/backends/fba is frozen; only fba.integration is imported from outside, and fba imports only
  base.*, FBA_OUTBOUND and itself. mode "recorded" allows the listed violations; mode "enforced" allows none.
- robots_tooling: the robot runtime model (world/robots outside ROBOT_TOOLING) does not import the composition and
  acceptance tooling (ROBOT_TOOLING); listed edges are today's exceptions.
"""
import ast
import json
import os
import re
from pathlib import Path

STRUCTURE_RATCHETS = "tests/unit/structure_ratchets.json"  # beside flat_files.json and seam_allowlist.json
STRUCTURE_SCHEMA = "ars.structure-ratchets.v1"
MODULE_LINES = 800
# Package paths under src/ars (dotted module names would be read as module-name strings by check c).
FROZEN = ("world/physics/backends/fba",)
EXECUTION_OWNERS = ("world/physics/core/execution/execution.py", "world/physics/core/execution/worlds.py",
                    "world/physics/core/execution/checkpoint.py", "world/physics/core/execution/worlds_checkpoint.py",
                    "world/physics/core/execution/health.py", "world/physics/core/execution/controls.py")
EXECUTION_NAMES = {"execution", "_execution", "e", "owner"}
FBA = "world/physics/backends/fba"
FBA_INBOUND = "world/physics/backends/fba/integration"
FBA_OUTBOUND = ("base", "world/physics/core/pins", "world/physics/coupling/wrench_feed")
ROBOTS = "world/robots"
ROOT_MODULES = {"ars", "ars.__main__"}  # the entry point and the package root (version reads) are not part of a layer
ROBOT_TOOLING = ("world/robots/parts", "world/robots/sensors", "world/robots/playtest")


def _under(name, prefixes):
    """Whether dotted module `name` is one of the package paths `prefixes` or inside one."""
    path = name.replace(".", "/").removeprefix("ars/")
    return any(path == p or path.startswith(p + "/") for p in prefixes)


def _modules(root):
    """{dotted module: path} of every .py file under root/ars (packages by their __init__)."""
    found = {}
    for path in sorted((root / "ars").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = ".".join(path.relative_to(root).with_suffix("").parts)
        found[name.removesuffix(".__init__")] = path
    return found


def _directory(name, modules):
    return name if modules[name].name == "__init__.py" else name.rpartition(".")[0]


def _typing_only(test):
    return "TYPE_CHECKING" in ast.unparse(test)


def _imports(tree, package):
    """(absolute module, imported names, lazy) for each import of ars.* in tree; TYPE_CHECKING blocks skipped."""
    found = []

    def visit(node, lazy):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and _typing_only(child.test):
                for other in child.orelse:
                    visit_statement(other, lazy)
                continue
            visit_statement(child, lazy)

    def visit_statement(child, lazy):
        if isinstance(child, ast.Import):
            found.extend((a.name, [], lazy) for a in child.names if a.name.split(".")[0] == "ars")
        elif isinstance(child, ast.ImportFrom):
            base = package.split(".")[: len(package.split(".")) - (child.level - 1)] if child.level else []
            module = ".".join(base + ([child.module] if child.module else []))
            if module.split(".")[0] == "ars":
                found.append((module, [a.name for a in child.names], lazy))
        visit(child, lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))
    visit(tree, False)
    return found


def import_graph(repo):
    """(modules, edges, trees): edges are (source, target module, imported name or None, lazy)."""
    root = Path(repo).resolve() / "src"
    modules = _modules(root)
    edges, trees = [], {}

    def resolve(name):
        while name and name not in modules:
            name = name.rpartition(".")[0]
        return name or None
    for name, path in modules.items():
        tree = trees[name] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module, names, lazy in _imports(tree, _directory(name, modules)):
            if not names:
                target = resolve(module)
                if target:
                    edges.append((name, target, None, lazy))
            for imported in names:
                if f"{module}.{imported}" in modules:
                    edges.append((name, f"{module}.{imported}", None, lazy))
                elif resolve(module):
                    edges.append((name, resolve(module), imported, lazy))
    return modules, edges, trees


def _components(nodes, adjacency):
    """Strongly connected components with two or more members, each sorted."""
    index, low, stack, on, found = {}, {}, [], set(), []
    for start in nodes:
        if start in index:
            continue
        work = [(start, iter(sorted(adjacency.get(start, ()))))]
        index[start] = low[start] = len(index); stack.append(start); on.add(start)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = low[child] = len(index); stack.append(child); on.add(child)
                    work.append((child, iter(sorted(adjacency.get(child, ())))))
                elif child in on:
                    low[node] = min(low[node], index[child])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop(); on.discard(member); component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    found.append(sorted(component))
    return sorted(found)


def _group(name):
    parts = name.split(".")
    return parts[1] if len(parts) > 1 else parts[0]


def structure_facts(repo):
    """Today's value of every ratchet for the tree at repo."""
    modules, edges, trees = import_graph(repo)
    edges = [e for e in edges if not {e[0], e[1]} & ROOT_MODULES]
    source = Path(repo).resolve() / "src/ars"
    facts = {"dir_cycles": {}, "private_imports": {}, "execution_private": {}, "module_lines": {},
             "fba_boundary": {}, "robots_tooling": {}}
    for kind, use_lazy in (("eager", False), ("all", True)):
        adjacency = {}
        for s, t, _, lazy in edges:
            a, b = _directory(s, modules), _directory(t, modules)
            if a != b and (use_lazy or not lazy):
                adjacency.setdefault(a, set()).add(b)
        cycles = {}
        for component in _components(sorted({_directory(m, modules) for m in modules}), adjacency):
            cycles.setdefault(_group(component[0]), []).append(component)
        facts["dir_cycles"][kind] = dict(sorted(cycles.items()))
    adjacency = {}
    for s, t, _, lazy in edges:
        if not lazy and s != t:
            adjacency.setdefault(s, set()).add(t)
    facts["module_cycles"] = _components(sorted(modules), adjacency)

    def count(table, key):
        table[key] = table.get(key, 0) + 1
    for s, t, imported, _ in edges:
        if imported and imported.startswith("_") and not imported.startswith("__") and \
                _directory(s, modules) != _directory(t, modules):
            count(facts["private_imports"], f"{s} -> {t}:{imported}")
        if _under(t, (FBA,)) and not _under(s, (FBA,)) and not _under(t, (FBA_INBOUND,)):
            count(facts["fba_boundary"], f"{s} -> {t}")
        if _under(s, (FBA,)) and not _under(t, (FBA,) + FBA_OUTBOUND):
            count(facts["fba_boundary"], f"{s} -> {t}" + (f":{imported}" if imported else ""))
        if _under(s, (ROBOTS,)) and not _under(s, ROBOT_TOOLING) and _under(t, ROBOT_TOOLING):
            count(facts["robots_tooling"], f"{s} -> {t}")
    for name, tree in trees.items():
        relative = modules[name].relative_to(source).as_posix()
        if relative not in EXECUTION_OWNERS:
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                    base = node.value
                    base = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
                    if base in EXECUTION_NAMES:
                        count(facts["execution_private"], relative)
        lines = modules[name].read_bytes().count(b"\n")
        if lines > MODULE_LINES and not _under(name, FROZEN):
            facts["module_lines"][relative] = lines
    for key in ("private_imports", "execution_private", "module_lines", "fba_boundary", "robots_tooling"):
        facts[key] = dict(sorted(facts[key].items()))
    return facts


def _covered(component, allowed):
    return any(set(component) <= set(other) for other in allowed)


def _compare(document, facts):
    """(failures, stale) of facts against a ratchet document."""
    failures, stale = [], []
    for kind in ("eager", "all"):
        have, allowed = facts["dir_cycles"][kind], document["dir_cycles"].get(kind, {})
        for group in sorted(set(have) | set(allowed)):
            for component in have.get(group, []):
                if not _covered(component, allowed.get(group, [])):
                    failures.append(f"dir_cycles {kind} {group}: new or larger directory cycle {component}")
            for component in allowed.get(group, []):
                if component not in have.get(group, []):
                    stale.append(f"dir_cycles {kind} {group}: recorded cycle {component} is gone or smaller")
    for component in facts["module_cycles"]:
        if not _covered(component, document["module_cycles"]):
            failures.append(f"module_cycles: new or larger import-time cycle {component}")
    stale += [f"module_cycles: recorded cycle {c} is gone or smaller" for c in document["module_cycles"]
              if c not in facts["module_cycles"]]
    for key in ("private_imports", "execution_private", "fba_boundary", "robots_tooling"):
        have, allowed = facts[key], document[key]
        if key == "fba_boundary":
            allowed = allowed["allowed"] if document[key]["mode"] == "recorded" else {}
        for entry in sorted(set(have) | set(allowed)):
            if have.get(entry, 0) > allowed.get(entry, 0):
                failures.append(f"{key}: {entry} {have[entry]} > allowed {allowed.get(entry, 0)}")
            elif have.get(entry, 0) < allowed[entry]:
                stale.append(f"{key}: {entry} {have.get(entry, 0)} < allowed {allowed[entry]}")
    for name, lines in facts["module_lines"].items():
        limit = document["module_lines"].get(name, MODULE_LINES)
        if lines > limit:
            failures.append(f"module_lines: src/ars/{name} has {lines} lines > allowed {limit}: split it "
                            f"(new files stay <= {MODULE_LINES})")
    return failures, stale


def ratchet_document(facts, *, base=None, mode="recorded"):
    return {"schema": STRUCTURE_SCHEMA, "recorded_at": base,
            "note": "structure ratchets (src/ars/front/cli/structure.py); every value may only go down",
            "dir_cycles": facts["dir_cycles"], "module_cycles": facts["module_cycles"],
            "private_imports": facts["private_imports"], "execution_private": facts["execution_private"],
            "module_lines": facts["module_lines"],
            "fba_boundary": {"mode": mode, "allowed": facts["fba_boundary"] if mode == "recorded" else {}},
            "robots_tooling": facts["robots_tooling"]}


def _load(repo):
    path = Path(repo).resolve() / STRUCTURE_RATCHETS
    document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return document if document.get("schema") == STRUCTURE_SCHEMA else None


def check_process_notes(paths):
    return [f"{path}: keep worker process notes outside the repository"
            for path in paths if not path.startswith("tests/records/")
            and re.search(r"(?i)(^|/)(REPORT|HANDOFF|PAUSE|BRIEF|PROGRESS)[^/]*\.md$", path)]


def check_structure(repo, *, document=None, facts=None):
    document = _load(repo) if document is None else document
    if document is None:
        return [f"{STRUCTURE_RATCHETS}: missing or schema is not {STRUCTURE_SCHEMA}"]
    failures, stale = _compare(document, structure_facts(repo) if facts is None else facts)
    return ([f"{STRUCTURE_RATCHETS}: {f}" for f in failures]
            + [f"{STRUCTURE_RATCHETS}: stale, {s}: lower it (ars dev check --update-seams)" for s in stale])


def update_structure(repo, *, base=None):
    """Lower STRUCTURE_RATCHETS to the tree (pinned module sizes too); refuses to raise anything."""
    document = _load(repo)
    facts = structure_facts(repo)
    failures, _ = _compare(document, facts)
    if failures:
        raise ValueError("structure ratchets above the allowance need a reviewed edit, not --update-seams: "
                         + "; ".join(failures))
    write_ratchets(repo, ratchet_document(facts, base=base, mode=document["fba_boundary"]["mode"]))
    return facts


def write_ratchets(repo, document):
    """Indented JSON, LF, atomic rename (like the seam allowlist)."""
    path = Path(repo).resolve() / STRUCTURE_RATCHETS
    pending = path.with_name(path.name + ".pending")
    pending.write_bytes((json.dumps(document, indent=2) + "\n").encode("utf-8"))
    os.replace(pending, path)
    return path
