"""Small development checks over installed ARS, with external evidence."""
import ast
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import site
import subprocess
import sys
from ars.base.contracts.env import dependency_environment
from ars.base.records.artifacts import RunContext, atomic_json, checked_root
from ars.front.cli.structure import check_process_notes, check_structure, update_structure


def git(repo, *args, input=None):
    return subprocess.check_output(["git", "-c", f"safe.directory={Path(repo).resolve().as_posix()}", "-C", str(repo), *args], input=input, text=True).strip()


# The public ars.env package is app.evaluation. Imports follow docs/architecture/layers.md.
# Only front.cli imports workflows; workflows use AGENT_WORKFLOW_DEPENDENCIES and their light reads.
WORKFLOWS = "agent_workflows_verified"
GROUPS = {"base": 0, "world": 1, "app": 2, WORKFLOWS: 3, "front": 4}
PACKAGES = {
    "base": {"contracts": 0, "process": 0, "records": 1, "sim": 1, "project": 2, "tasks": 3},
    "world": {"assets": 0, "robots": 1, "physics": 2, "scene": 3, "render": 3},
    "app": {"runtime": 0, "evaluation": 1, "learning": 2},
    WORKFLOWS: {WORKFLOWS: 0},
    "front": {"agent_terminal": 0, "editor": 1, "cli": 2},
}
ROOT_FILES = ("__init__.py", "__main__.py")
AGENT_WORKFLOW_DEPENDENCIES = {"base.contracts", "base.process"}
# docs/architecture/layers.md light read edges: these reader modules may be imported across the order above; their
# top-level import closure must never reach HEAVY_IMPORTS (checked even where the rank allows the edge).
LIGHT_READ_EDGES = {
    "base.tasks": ("ars.base.project.loading",),
    WORKFLOWS: ("ars.base.records.state", "ars.base.records.frames", "ars.base.records.samples", "ars.world.assets.mjcf.surface",
                "ars.base.records.checkpoint.store", "ars.base.records.checkpoint.packaged"),
}
HEAVY_IMPORTS = ("newton", "warp", "numpy")
# Engine-free packages: no newton/warp/numpy and no ars.base.sim/scene/runtime imports (array_functions below excepted).
LIGHT_PACKAGES = {"base.contracts", "base.process", "base.records", "base.tasks"}
# Known reversed import edges.
# Keyed by (file under src/ars, imported module); a listed edge that no longer exists is stale.
# The ray caster must share the scene initializer's retained Windows CUDA driver handle.
LAYER_EXCEPTIONS = (("replay-device", "agent_workflows_verified/scene_tools/rendering/raycast.py", "ars.world.scene.engine"),)
# String references (check c): child-process `-m` targets and module-name strings must name an existing module, and as
# edges they follow the import rules (`-m ars`, the public entry, is always allowed). Code strings run in a child
# (`-c`, embedded probes) must name existing modules. Process-boundary edges that the import rules refuse:
# (file under src/ars, named module, reason).
STRING_EXCEPTIONS = (
    ("agent_workflows_verified/checks/ars.py", "ars.app.runtime.media.appearance_probe", "candidate probe"),
    ("agent_workflows_verified/checks/final.py", "ars.world.physics.core.execution.health", "candidate probe"),
    ("front/agent_terminal/tools/scene.py", "ars.agent_workflows_verified.driver.checks", "agent shell command"),
    ("agent_workflows_verified/flows/teacher_student/flow.py", "ars.base.project.exec_file", "optional stage probe (find_spec)"),
)


def _lookup(path):
    """(group.package, match length) of a path under src/ars ('a/b.py' or 'a/b/'): 'root' for the root files,
    None for an unknown path."""
    parts = path.split("/")
    if len(parts) == 1 and parts[0] in ROOT_FILES:
        return "root", len(path)
    if parts[0] == "env":
        return "app.evaluation", len("env")
    if parts[0] == WORKFLOWS:
        return WORKFLOWS, len(parts[0])
    if parts[0] in GROUPS and len(parts) > 1:
        name = parts[1].removesuffix(".py")
        node = f"{parts[0]}.{name}" if name in PACKAGES[parts[0]] else (parts[0] if name == "__init__" else None)
        return node, len(parts[0]) + 1 + len(parts[1])
    return None, 0


def _flat_package(name):
    """The package of a dotted ars module name, without its group: ars.world.physics.x -> physics."""
    parts = name.split(".")[1:]
    return parts[1] if parts[0] in GROUPS and len(parts) > 1 else parts[0]


def _node(path):
    return _lookup(path)[0]


def _module_node(name):
    """(group.package, match length) of a dotted ars module name: the longer of its file and package matches."""
    parts = name.split(".")[1:]
    if not parts or parts == ["__main__"]:
        return "root", len(name)
    joined = "/".join(parts)
    return max(_lookup(joined + ".py"), _lookup(joined + "/"), key=lambda found: found[1])


def _target_nodes(node, relative):
    """{imported module name: group.package} of one import node; for `from x import a` the submodule x.a decides
    when it is placed more precisely than x (`from ars.world import physics`)."""
    found = {}
    for name in _ars_imports(node, relative):
        target, length = _module_node(name)
        if isinstance(node, ast.ImportFrom) and name != "ars":
            for alias in node.names:
                deeper, deeper_length = _module_node(f"{name}.{alias.name}")
                if deeper_length > length + len(alias.name):
                    found.setdefault(name, set()).add(deeper)
                    continue
                found.setdefault(name, set()).add(target)
        else:
            found.setdefault(name, set()).add(target)
    return found


def _rank(node):
    group, _, package = node.partition(".")
    return GROUPS[group], PACKAGES[group].get(package or group, 0)


def _layer_allowed(source, target):
    if source == target or target == "root" or source is None or target is None:
        return source == target or target == "root"
    if source == "root":
        return target == "front.cli"
    if target == WORKFLOWS:
        return source == "front.cli"
    if source == WORKFLOWS:
        return target in AGENT_WORKFLOW_DEPENDENCIES
    if "." not in source or "." not in target:  # a group __init__.py: empty, imports nothing and is imported by none
        return False
    (gs, ps), (gt, pt) = _rank(source), _rank(target)
    return gt < gs or (gt == gs and pt < ps)


def _package_cycles(edges):
    """Strongly connected components (two or more packages) of {source: {target: site}}, each sorted."""
    index, low, stack, on, found = {}, {}, [], set(), []
    def visit(node):
        index[node] = low[node] = len(index)
        stack.append(node); on.add(node)
        for target in edges.get(node, ()):
            if target not in index:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in on:
                low[node] = min(low[node], index[target])
        if low[node] == index[node]:
            component = []
            while True:
                member = stack.pop(); on.discard(member); component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                found.append(sorted(component))
    for node in sorted(edges):
        if node not in index:
            visit(node)
    return sorted(found)


def _top_level_imports(path, module):
    """Absolute module names imported when `module` (at `path`) is imported; function bodies excluded."""
    names = []
    def walk(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
                    base = ".".join(package[:len(package) - node.level + 1] + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                names.append(base)
                names.extend(base + "." + a.name for a in node.names)
            for field in ("body", "orelse", "finalbody", "handlers"):
                if isinstance(getattr(node, field, None), list):
                    walk(getattr(node, field))
    walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body)
    return names


def _heavy_closure(repo, target):
    """First heavy import reachable from `target` at import time, as a chain, or None."""
    root = repo / "src"
    def locate(module):
        base = root.joinpath(*module.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
        return None
    seen, stack = set(), [(target, (target,))]
    while stack:
        module, chain = stack.pop()
        parts = module.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if parts[0] != "ars":
                if parts[0] in HEAVY_IMPORTS:
                    return chain
                break
            path = locate(name)
            if path is None or name in seen:
                continue
            seen.add(name)
            stack.extend((child, chain + (child,)) for child in _top_level_imports(path, name))
    return None


def _ars_imports(node, relative):
    """Absolute ars module names imported by one Import/ImportFrom node."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names if a.name.split(".")[0] == "ars"]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        package = ("ars",) + relative.parts[:-1]
        if node.level > len(package):
            return []
        base = package[:len(package) - node.level + 1]
        name = ".".join(base + ((node.module,) if node.module else ()))
    else:
        name = node.module or ""
    if name == "ars":
        return ["ars." + a.name for a in node.names]
    return [name] if name.split(".")[0] == "ars" else []


DYNAMIC_IMPORTS = {
    "world/physics/core/particles/registry.py": "particle solver lookup from the reviewed id/class table",
    "world/robots/adapters/verified.py": "verifier plugin: robots runtime -> parts.verification by name (world/robots/INTERFACES.md)",
}


def check_source(repo, *, exceptions_used=None, exceptions=LAYER_EXCEPTIONS):
    repo = Path(repo).resolve()
    issues = []
    matched = set()
    light_reads = set()
    banned = ("gap", "gap_core", "viser")
    heavy_nodes = {"base.sim", "world.scene", "world.render", "app.runtime"}  # what light packages may not import
    package_edges = {}  # every import counts, function-level (lazy) ones included: {source: {target: first site}}
    for path in sorted((repo / "src/ars").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(repo / "src/ars")
        source = _node(relative.as_posix())
        for node in ast.walk(tree):
            reported = len(issues)
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
                fn = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                if fn in {"import_module", "__import__"} and relative.as_posix() not in DYNAMIC_IMPORTS:
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: dynamic imports require explicit review")
            targets = _target_nodes(node, relative) if names else {}
            for name in names:
                if name.split(".")[0] in banned:
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: excluded dependency {name}")
                array_functions = {"base/contracts/render/image_content.py": {"stats", "_luma", "compare", "colour"},  # RGB pixel reductions only
                                   "base/records/camera_observation.py": {"read_camera_observation"}, "base/records/samples.py": {"write_columns", "read_samples"},
                                   "base/records/checkpoint/store.py": {"_manifest", "write_checkpoint", "read_manifest", "read_blob",
                                                                       "read_checkpoint", "diff"}, "base/records/checkpoint/packaged.py": {"_name_files_by_content"},
                                   "base/records/control_stream.py": {"empty", "concatenate", "timeline", "contiguous", "write_entries", "read_control"}}
                array_import = (
                    name == "numpy"
                    and any(isinstance(fn, ast.FunctionDef)
                            and fn.name in array_functions.get(path.relative_to(repo / "src/ars").as_posix(), set())
                            and node in ast.walk(fn) for fn in tree.body)
                )
                reached = set().union(*targets.values()) if targets else set()
                if source in LIGHT_PACKAGES and not array_import and (name.split(".")[0] in HEAVY_IMPORTS or reached & heavy_nodes):
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: lightweight boundary {name}")
                if source in {"base.sim", "app.runtime", "app.evaluation"} and WORKFLOWS in reached:
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: reversed workflow dependency")
            for name, found in targets.items():
                for target in found:
                    if source and target and target != source and "root" not in (source, target):
                        package_edges.setdefault(source, {}).setdefault(target, f"{path.relative_to(repo)}:{node.lineno}")
            core_reversed = source == "base.sim" and isinstance(node, ast.ImportFrom) and any(
                found & {"world.scene", "world.render", "app.runtime", "app.evaluation"} for found in targets.values())
            # The layer table reports only edges that no older rule above or below already reports.
            if len(issues) != reported or core_reversed:
                if core_reversed:
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: reversed core dependency")
                continue
            for name, found in targets.items():
                if name in LIGHT_READ_EDGES.get(source, ()):
                    light_reads.add(name)
                    continue
                refused = sorted(t or "unknown" for t in found if not _layer_allowed(source, t))
                if not refused:
                    continue
                listed = next((e for e in exceptions if e[1] == relative.as_posix() and e[2] == name), None)
                if listed is not None:
                    matched.add(listed)
                else:
                    issues.append(f"{path.relative_to(repo)}:{node.lineno}: reversed layer dependency "
                                  f"{source or 'unknown'} -> {', '.join(refused)} ({name})")
    for cycle in _package_cycles(package_edges):
        sites = ", ".join(f"{a} -> {b} ({site})" for a in cycle for b, site in sorted(package_edges[a].items()) if b in cycle)
        issues.append(f"package import cycle (lazy imports included) {{{', '.join(cycle)}}}: {sites}")
    group_edges = {}
    for a, targets in package_edges.items():
        for b, site in targets.items():
            ga, gb = a.split(".")[0], b.split(".")[0]
            if ga != gb and "root" not in (ga, gb):
                group_edges.setdefault(ga, {}).setdefault(gb, f"{a} -> {b} ({site})")
    for cycle in _package_cycles(group_edges):
        sites = ", ".join(site for a in cycle for b, site in sorted(group_edges[a].items()) if b in cycle)
        issues.append(f"group import cycle (lazy imports included) {{{', '.join(cycle)}}}: {sites}")
    for exception in exceptions:
        # Only a present file can prove an exception stale; partial trees skip it.
        if exception not in matched and (repo / "src/ars" / exception[1]).is_file():
            issues.append(f"src/ars/{exception[1]}: stale layer exception {exception[0]} {exception[2]}")
    for target in sorted(light_reads):
        chain = _heavy_closure(repo, target)
        if chain:
            issues.append(f"light read edge {target} loads heavy module: {' -> '.join(chain)}")
    if exceptions_used is not None:
        exceptions_used.extend(f"{group} src/ars/{file} -> {name}" for group, file, name in exceptions
                               if (group, file, name) in matched)
    return issues


def check_top_level(repo):
    """Check (a): src/ars holds only ROOT_FILES and the GROUPS directories; a group directory holds only __init__.py
    and its PACKAGES."""
    root = Path(repo).resolve() / "src/ars"
    issues = []
    for entry in sorted(root.iterdir()):
        if entry.name == "__pycache__" or (entry.is_file() and entry.suffix != ".py"):
            continue
        if entry.name in ROOT_FILES or (entry.is_dir() and entry.name in (*GROUPS, "env")):
            continue
        issues.append(f"src/ars/{entry.name}: not a group, {WORKFLOWS} or a root file (dev.GROUPS)")
    for group, packages in PACKAGES.items():
        if group == WORKFLOWS or not (root / group).is_dir():
            continue
        for entry in sorted((root / group).iterdir()):
            if entry.name in ("__init__.py", "__pycache__") or entry.name.removesuffix(".py") in packages and entry.is_dir():
                continue
            if entry.is_file() and entry.suffix != ".py":
                continue
            issues.append(f"src/ars/{group}/{entry.name}: not a package of group {group} (dev.PACKAGES)")
    return issues


# Check (b): the most .py files allowed directly in these directories under src/ars (a group directory holds only its
# __init__.py). A count may only go down: above its limit fails, below it is a stale limit to lower
# (`ars dev check --update-seams` lowers it).
FLAT_FILES = "tests/unit/flat_files.json"
FLAT_SCHEMA = "ars.flat-files.v1"


def _flat_counts(repo, directories):
    root = Path(repo).resolve() / "src/ars"
    return {d: sum(1 for p in (root / d).glob("*.py")) for d in directories}


def check_flat_files(repo):
    path = Path(repo).resolve() / FLAT_FILES
    document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if document.get("schema") != FLAT_SCHEMA:
        return [f"{FLAT_FILES}: missing or schema is not {FLAT_SCHEMA}"]
    issues = []
    for directory, have in _flat_counts(repo, document["limits"]).items():
        limit = document["limits"][directory]
        if have > limit:
            issues.append(f"src/ars/{directory}: {have} flat .py files > allowed {limit}: put new modules in a "
                          f"subpackage ({FLAT_FILES})")
        elif have < limit:
            issues.append(f"src/ars/{directory}: stale flat-file limit {limit} > {have}: lower {FLAT_FILES} "
                          "(ars dev check --update-seams)")
    return issues


def update_flat_files(repo):
    """Lower FLAT_FILES limits to the tree's counts; never raises one (that is a reviewed edit)."""
    path = Path(repo).resolve() / FLAT_FILES
    document = json.loads(path.read_text(encoding="utf-8"))
    counts = _flat_counts(repo, document["limits"])
    document["limits"] = {d: min(limit, counts[d]) for d, limit in document["limits"].items()}
    write_seam_allowlist(path, document)


def check_capability_binds(repo):
    """Check (d): every capability-tree binding (content/capabilities/tree) resolves, so a stale bind fails here
    rather than in an agent run."""
    from ars.agent_workflows_verified.knowledge import links, store
    repo = Path(repo).resolve()
    nodes = [n for p in sorted((repo / "content/capabilities/tree").glob("*.jsonl")) for n in store.read_shard(p)]
    return [f"content/capabilities: {problem}" for problem in links.problems(nodes, repo)]


def check_shims(repo):
    """Check (e): no re-export stubs. A module whose body (docstring and __all__ aside) is only imports, one of them
    from outside its own package, is a shim left behind by a move."""
    root = Path(repo).resolve() / "src/ars"
    issues = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        body = [s for s in tree.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                and not (isinstance(s, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in s.targets))]
        if not body or not all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in body):
            continue
        relative = path.relative_to(root)
        own = ".".join(("ars", *relative.parent.parts))
        outside = [name for s in body for name in _ars_imports(s, relative) if name != own and not name.startswith(own + ".")]
        if outside:
            issues.append(f"src/ars/{relative.as_posix()}: re-export stub ({', '.join(outside)}); "
                          "import from the real module instead")
    return issues


_CODE_IMPORT = re.compile(r"\bfrom\s+(ars(?:\.\w+)+)\s+import\b|\bimport\s+(ars(?:\.\w+)+)")
_MODULE_NAME = re.compile(r"ars(?:\.[A-Za-z_]\w*)+")


def _existing_module(root, name):
    base = root.joinpath(*name.split(".")[1:])
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def string_references(repo):
    """[(file under src/ars, line, kind, named module)] of child-process module names in src/ars: `-m` targets of list
    or tuple literals, module-name string constants under an existing top-level entry, and the imports inside code
    strings (`-c`, embedded probes). Docstrings are skipped; schema names (`ars.x.v1`, `ars.x-y`) never match."""
    root = Path(repo).resolve() / "src/ars"
    found = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(root).as_posix()
        if rel == "front/cli/dev.py":  # the checker's own tables
            continue
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        flagged = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)):
                for flag, value in zip(node.elts, node.elts[1:]):
                    if (isinstance(flag, ast.Constant) and flag.value == "-m" and isinstance(value, ast.Constant)
                            and isinstance(value.value, str) and value.value.split(".")[0] == "ars"):
                        found.append((rel, value.lineno, "-m", value.value))
                        flagged.add(id(value))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or id(node) in docs | flagged:
                continue
            text = node.value
            if _MODULE_NAME.fullmatch(text) and not re.search(r"\.v\d+$", text) and (
                    (root / text.split(".")[1]).is_dir() or (root / (text.split(".")[1] + ".py")).is_file()):
                found.append((rel, node.lineno, "name", text))
            for match in _CODE_IMPORT.finditer(text):
                found.append((rel, node.lineno, "code", match.group(1) or match.group(2)))
    return found


def check_strings(repo, *, exceptions=STRING_EXCEPTIONS, exceptions_used=None):
    """Check (c): every named module exists, and `-m` targets and module names follow the import rules (code strings
    run in a child: existence only). STRING_EXCEPTIONS lists the process-boundary edges the rules refuse."""
    repo = Path(repo).resolve()
    root = repo / "src/ars"
    issues, matched = [], set()
    for rel, line, kind, name in string_references(repo):
        listed = next((e for e in exceptions if e[0] == rel and e[1] == name), None)
        if listed is not None:
            matched.add(listed)
            continue
        if name != "ars" and not _existing_module(root, name):
            issues.append(f"src/ars/{rel}:{line}: {kind} string names missing module {name}")
            continue
        if kind == "code" or name == "ars":
            continue
        source, target = _node(rel), _module_node(name)[0]
        if source != target and not _layer_allowed(source, target):
            issues.append(f"src/ars/{rel}:{line}: reversed {kind} string {source} -> {target} ({name})")
    for exception in exceptions:
        if exception not in matched and (root / exception[0]).is_file():
            issues.append(f"src/ars/{exception[0]}: stale string exception {exception[2]} {exception[1]}")
    if exceptions_used is not None:
        exceptions_used.extend(f"{label} src/ars/{file} -> {name}" for file, name, label in exceptions
                               if (file, name, label) in matched)
    return issues


# ---------------------------------------------------------------------------------------------------------------
# Seam ratchet (architecture plan slice S0). The layer table above checks package import edges; these rules count
# data-level coupling sites that the import check cannot see, per (rule, file, enclosing function or class qualname),
# against SEAM_ALLOWLIST. A scope with more sites than its allowance is new coupling and fails; a scope with fewer is
# a stale allowance and fails too, so every PR that removes coupling lowers the allowlist in the same change
# (`ars dev check --update-seams` lowers counts; it never raises one). Keys carry no line numbers, so edits that only
# shift lines never touch the allowlist; file:line appears only in failure messages.
SEAM_ALLOWLIST = "tests/unit/seam_allowlist.json"  # beside its test, tests/unit/test_layering.py
SEAM_SCHEMA = "ars.seam-allowlist.v2"
SEAM_MODULE_SCOPE = "<module>"
# Newton implementation paths: the data rules count everything outside them.
SEAM_IMPLEMENTATION = ("world/physics/", "world/robots/adapters/", "base/sim/")
# The former adapters package: editor transport, agent terminal and the robot acceptance runners.
SEAM_TRANSPORT = ("front/editor/", "front/agent_terminal/", "app/evaluation/robots/")
SEAM_RENDERERS = ("nyx", "ovrtx", "newton_warp")
# Execution/WorldExecution/RobotControls: the step, read_state, snapshot and state-write hot path (bus plan B4 replaces their device syncs).
SEAM_HOT_PATHS = tuple(f"world/physics/core/execution/{n}.py" for n in ("execution", "worlds", "controls"))
_SEAM_FIELD = re.compile(r"^(shape_|body_|joint_|particle_|bvh_|tri_|edge_|spring_|muscle_|equality_|articulation_"
                         r"|mujoco$|soft_contact|rigid_contact)")
_SEAM_META = {"device", "world_count", "particle_count", "body_count", "joint_count", "shape_count",
              "joint_coord_count", "joint_dof_count"}
_SEAM_INTERNAL = {"state_0", "state_1", "control", "solver", "mjw_data", "collision", "contacts"}
_SEAM_BYPASS = {"execution", "state_0", "state_1", "read_state"}
SEAM_RULES = {
    "newton_reads": "Newton Model/State/Control/solver data read outside the implementation paths and transport "
                    "(execution.model, model.<field|count|device>, state.<field>, execution.<state_0|control|solver|...>, "
                    "solver private fields)",
    "execution_private": "private Execution member (execution._x / e._x) read outside the implementation paths "
                         "and transport",
    "renderer_imports": "import of a concrete renderer package (world/render/<nyx|ovrtx|newton_warp>) "
                        "from outside that package",
    "scene_impl_imports": "scene/ import of ars.world.physics* or ars.world.robots* (bus/arch target: one physics "
                          "registry edge)",
    "owner_render_calls": "render/capture/capture_many calls inside `with <execution>.read_state()`: rendering on the "
                          "physics owner thread (render.observation.capture_many is the sanctioned inline tap)",
    "device_sync_hot": "wp.synchronize_device() in the Execution hot path (" + ", ".join(SEAM_HOT_PATHS) + ")",
    "bus_bypass": "state read that bypasses SimBus: execution/state_0/state_1/read_state in transport or in the "
                  "worker's transport Handler (app/runtime/session/worker.py)",
}


def _attr_base(node):
    base = node.value
    return base.attr if isinstance(base, ast.Attribute) else base.id if isinstance(base, ast.Name) else ""


def _imported(node, relative):
    """Absolute ars names one import node mentions: the module and, for `from x import a`, also x.a."""
    names = _ars_imports(node, relative)
    if isinstance(node, ast.ImportFrom):
        names = names + [n + "." + a.name for n in names for a in node.names if not n.endswith("." + a.name)]
    return names


def _scopes(tree):
    """{id(node): qualname of the innermost enclosing function or class} ('<module>' at top level)."""
    owner = {}

    def visit(node, name):
        for child in ast.iter_child_nodes(node):
            owner[id(child)] = name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, child.name if name == SEAM_MODULE_SCOPE else f"{name}.{child.name}")
            else:
                visit(child, name)
    visit(tree, SEAM_MODULE_SCOPE)
    return owner


def seam_sites(repo):
    """{rule: {file under src/ars: [(line, scope qualname), ...]}} for every SEAM_RULES rule, one entry per site."""
    root = Path(repo).resolve() / "src/ars"
    sites = {rule: {} for rule in SEAM_RULES}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        rel = relative.as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        scope = _scopes(tree)

        def add(rule, node):
            sites[rule].setdefault(rel, []).append((node.lineno, scope.get(id(node), SEAM_MODULE_SCOPE)))
        implementation = rel.startswith(SEAM_IMPLEMENTATION)
        # transport never holds an Execution (bus_bypass guards it); its `self.model` is an LLM model name.
        data_scope = not implementation and not rel.startswith(SEAM_TRANSPORT)
        backend = next((b for b in SEAM_RENDERERS if rel.startswith(f"world/render/{b}/")), None)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and data_scope:
                attr, base = node.attr, _attr_base(node)
                if (attr == "model" and base in {"execution", "e", "self", "env", "tiled"}
                        or base in {"model", "_model"} and (_SEAM_FIELD.match(attr) or attr in _SEAM_META)
                        or base in {"state", "state_0", "state_1"} and _SEAM_FIELD.match(attr)
                        or base in {"execution", "e"} and attr in _SEAM_INTERNAL
                        or base == "solver" and attr.startswith(("_", "mjw", "soft", "compound"))):
                    add("newton_reads", node)
                elif base in {"execution", "e"} and attr.startswith("_") and not attr.startswith("__"):
                    add("execution_private", node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = _imported(node, relative)
                if any(n == f"ars.world.render.{b}" or n.startswith(f"ars.world.render.{b}.")
                       for n in names for b in SEAM_RENDERERS if b != backend):
                    add("renderer_imports", node)
                if rel.startswith("world/scene/") and any(_flat_package(n) in {"physics", "robots"}
                                                          for n in names if n.count(".")):
                    add("scene_impl_imports", node)
            if isinstance(node, ast.With) and not implementation and any(
                    isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Attribute)
                    and item.context_expr.func.attr == "read_state" for item in node.items):
                for inner in (n for statement in node.body for n in ast.walk(statement)):
                    if isinstance(inner, ast.Call):
                        name = inner.func.attr if isinstance(inner.func, ast.Attribute) else (
                            inner.func.id if isinstance(inner.func, ast.Name) else "")
                        inline = rel == "world/render/observation.py" and scope.get(id(inner)) == "capture_many"
                        if name in {"render", "capture", "capture_many"} and not inline:
                            add("owner_render_calls", inner)
            if (rel in SEAM_HOT_PATHS and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "synchronize_device" and _attr_base(node.func) in {"wp", "warp"}):
                add("device_sync_hot", node)
        transport = [tree] if rel.startswith(SEAM_TRANSPORT) else [
            n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Handler"] if rel == "app/runtime/session/worker.py" else []
        for part in transport:
            for node in ast.walk(part):
                if (isinstance(node, ast.Attribute) and node.attr in _SEAM_BYPASS
                        or isinstance(node, ast.Name) and node.id == "execution"):
                    add("bus_bypass", node)
    return {rule: {f: sorted(found) for f, found in sorted(files.items())} for rule, files in sites.items()}


def _seam_counts(found):
    counts = {}
    for _, qualname in found:
        counts[qualname] = counts.get(qualname, 0) + 1
    return dict(sorted(counts.items()))


def seam_allowlist(sites, *, base=None):
    """The allowlist document for `sites`: per rule, file and scope qualname, the count of sites."""
    return {"schema": SEAM_SCHEMA, "recorded_at": base,
            "note": "counts per (rule, file, enclosing function/class qualname) may only go down; no line numbers",
            "rules": {rule: {"description": SEAM_RULES[rule], "total": sum(len(v) for v in files.values()),
                             "files": {f: _seam_counts(found) for f, found in files.items()}}
                      for rule, files in sites.items()}}


def write_seam_allowlist(path, document):
    """Indented JSON (atomic rename, LF)."""
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_bytes((json.dumps(document, indent=2) + "\n").encode("utf-8"))
    os.replace(temporary, path)
    return path


def _seam_comparison(allowlist, sites):
    """(rule, file, qualname, have, allowed, lines) for every scope in the tree or the allowlist."""
    allowed = allowlist.get("rules", {})
    for rule in SEAM_RULES:
        files = (allowed.get(rule) or {}).get("files", {})
        for name in sorted(set(files) | set(sites[rule])):
            found = sites[rule].get(name, ())
            have, limits = _seam_counts(found), files.get(name, {})
            for qualname in sorted(set(have) | set(limits)):
                yield (rule, name, qualname, have.get(qualname, 0), limits.get(qualname, 0),
                       [line for line, q in found if q == qualname])


def check_seams(repo, *, allowlist=None, sites=None):
    """Ratchet issues of the tree at `repo` against its allowlist (default: the repo's SEAM_ALLOWLIST)."""
    repo = Path(repo).resolve()
    if allowlist is None:
        path = repo / SEAM_ALLOWLIST
        if not path.is_file():
            return [f"{SEAM_ALLOWLIST}: seam allowlist missing"]
        allowlist = json.loads(path.read_text(encoding="utf-8"))
    if allowlist.get("schema") != SEAM_SCHEMA:
        return [f"{SEAM_ALLOWLIST}: schema must be {SEAM_SCHEMA}"]
    sites = seam_sites(repo) if sites is None else sites
    issues = [f"{SEAM_ALLOWLIST}: unknown seam rule {rule}" for rule in sorted(set(allowlist.get("rules", {})) - set(SEAM_RULES))]
    for rule, name, qualname, have, limit, lines in _seam_comparison(allowlist, sites):
        where = ", ".join(f"src/ars/{name}:{line}" for line in lines)
        if have > limit:
            issues.append(f"src/ars/{name} {qualname}: seam {rule} {have} > allowed {limit} (new coupling: {where}): "
                          f"{SEAM_RULES[rule]}")
        elif have < limit:
            issues.append(f"src/ars/{name} {qualname}: stale seam allowance {rule} {limit} > {have}"
                          + (f" (remaining: {where})" if where else "")
                          + f": lower {SEAM_ALLOWLIST} (ars dev check --update-seams)")
    return issues


def update_seams(repo):
    """Lower SEAM_ALLOWLIST to the tree's counts; refuses to raise any scope's count (that is a reviewed edit)."""
    repo = Path(repo).resolve()
    path = repo / SEAM_ALLOWLIST
    current = json.loads(path.read_text(encoding="utf-8"))
    sites = seam_sites(repo)
    raised = [f"{rule} {name} {qualname} ({', '.join(map(str, lines))})"
              for rule, name, qualname, have, limit, lines in _seam_comparison(current, sites) if have > limit]
    if raised:
        raise ValueError("seam counts above the allowlist need a reviewed allowlist edit, not --update-seams: "
                         + "; ".join(raised))
    write_seam_allowlist(path, seam_allowlist(sites, base=git(repo, "rev-parse", "--short", "HEAD")))
    return {rule: sum(map(len, files.values())) for rule, files in sites.items()}


def check_index_eol(repo):
    """Report CRLF/mixed index blobs whose attributes require LF."""
    issues = []
    for record in git(repo, "ls-files", "--eol", "-z", "--", ":(attr:eol=lf)").split("\0"):
        if not record:
            continue
        info, path = record.split("\t", 1)
        index, working, attributes = info.split(None, 2)
        if index in {"i/crlf", "i/mixed"} and "eol=lf" in attributes.split() and "attr/-text" not in attributes.split():
            issues.append(f"{path}: {index} contradicts eol=lf; run git add --renormalize -- {path}")
    return issues


def require_matching_install(repo):
    installed = Path(importlib.util.find_spec("ars").origin).parent
    source = Path(repo) / "src/ars"
    expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.py")}
    actual = {p.relative_to(installed): p.read_bytes() for p in installed.rglob("*.py")}
    if expected != actual:
        raise ValueError("installed wheel does not match candidate source; rebuild and reinstall")
    return str(installed)


# This platform's lock (tools/env/provision_env.py PLATFORMS; tests check that the names agree).
MAIN_LOCK = "tools/env/main.linux.lock.txt" if sys.platform.startswith("linux") else "tools/env/main.lock.txt"
SCENE_PATCHES = ("ars_basket_contact_demo",)


def artifact_root_report(repo):
    """The launchers' artifact root for this checkout (tools/launch/artifact_root.py), or why none resolves."""
    path = Path(repo) / "tools" / "launch" / "artifact_root.py"
    if not path.is_file():
        return {"error": f"{path} not found"}
    spec = importlib.util.spec_from_file_location("ars_artifact_root", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        return module.resolve()
    except (LookupError, OSError, ValueError) as error:
        return {"error": f"artifact root: {error}"}


def environment_report(repo):
    """The dependency environment this interpreter runs on, against the checkout's main lock (see SETUP.md).

    Follows a launch overlay (runtime.json) or a provision_env.py dev-venv (ars-dev-venv.json) to the environment
    it stands on and reads that environment's ars-env.json. Problems are warnings only; they never fail a check."""
    env, via = dependency_environment()
    try:
        marker = json.loads((env / "ars-env.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marker = None
    lock_file = Path(repo) / MAIN_LOCK
    repo_lock = hashlib.sha256(lock_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if lock_file.is_file() else None
    env_lock = ((marker or {}).get("lock") or {}).get("sha256")
    warnings = []
    if marker is None:
        warnings.append(f"not on a provisioned environment ({env} has no ars-env.json); use the main environment "
                        "(python tools/env/provision_env.py build; Start-Editor.ps1 / Invoke-Ars.ps1 default to it)")
    elif repo_lock and env_lock != repo_lock:
        warnings.append(f"{env} was built from lock {str(env_lock)[:12]} but this checkout's {MAIN_LOCK} is {repo_lock[:12]}; "
                        "rebuild: python tools/env/provision_env.py build")
    auto = []
    for directory in {Path(d) for d in (*site.getsitepackages(), env / "Lib" / "site-packages")}:
        for pth in sorted(directory.glob("*.pth")) if directory.is_dir() else ():
            if any(line.startswith(("import ", "import\t")) for line in pth.read_text(encoding="utf-8", errors="replace").splitlines()):
                auto.append(str(pth))
    if auto:
        warnings.append("auto-imported .pth files run code at every start: " + ", ".join(sorted(auto)))
    loaded = [m for m in SCENE_PATCHES if m in sys.modules]
    if loaded:
        warnings.append("scene patches are loaded in this interpreter: " + ", ".join(loaded))
    root = artifact_root_report(repo)
    if root.get("warning") or root.get("error"):
        warnings.append(root.get("warning") or root["error"])
    return {"python": sys.executable, "via": via, "env": str(env), "name": (marker or {}).get("name"), "artifact_root": root,
            "lock_sha256": env_lock, "repo_lock_sha256": repo_lock,
            "matches_repo_lock": None if marker is None or repo_lock is None else env_lock == repo_lock,
            "warnings": warnings}


def source_hashes(repo):
    names = git(repo, "ls-files", "-z").split("\0")
    return {p: hashlib.sha256((Path(repo)/p).read_bytes()).hexdigest() for p in names if p and (Path(repo)/p).is_file()}


def dispatch(args):
    if args.action == "doctor":
        found = {}
        for package in ("agenticreal2sim", "newton", "warp-lang", "numpy"):
            try:
                found[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                found[package] = None
        return {"status": "PASS", "python": sys.version, "executable": sys.executable,
                "packages": found, "worker_ready": all(found.values()),
                "device_probe": "NOT_RUN", "hint": "Run on the main environment (python tools/env/provision_env.py build); doctor does not initialize CUDA."}
    if args.action == "prewarm" and args.ovrtx:
        from ars.app.runtime.prewarm import prewarm_ovrtx
        return prewarm_ovrtx(args.repo, device=(args.device or ["cuda:0"])[0], kernel_root=args.kernel_cache_root,
                             slots=args.ovrtx_slots)
    if args.action == "prewarm":
        from ars.app.runtime.prewarm import prewarm
        return prewarm(repo=args.repo, scenes=args.scene, devices=args.device, defaults=not args.no_defaults,
                       render=not args.no_render, force=args.force, root=args.kernel_cache_root,
                       background=args.background, neighbours=args.neighbours, wait=args.wait)
    if args.action == "new":
        if not args.output.is_absolute() or args.output.exists():
            raise ValueError("new task requires a new absolute output path")
        if not args.name.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid task name")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, {"task_id": args.name, "status": "PLANNED", "base_commit": None,
                                 "allowed_paths": [], "inputs": [], "outputs": [], "acceptance": []})
        return {"status": "PASS", "path": str(args.output), "kind": "development task contract; not an evaluation task"}
    repo = args.repo.resolve()
    exceptions, strings = [], []
    issues = check_source(repo, exceptions_used=exceptions)
    if args.action == "check":
        issues += check_top_level(repo)
        issues += check_strings(repo, exceptions_used=strings)
        issues += check_process_notes(git(repo, "ls-files", "--cached", "--others", "--exclude-standard", "-z").split("\0"))
        if getattr(args, "update_seams", False):
            update_seams(repo)
            update_flat_files(repo)
            update_structure(repo, base=git(repo, "rev-parse", "--short", "HEAD"))
        sites = seam_sites(repo)
        issues += check_seams(repo, sites=sites)
        issues += check_flat_files(repo)
        issues += check_structure(repo)
        issues += check_capability_binds(repo)
        issues += check_shims(repo)
        issues += check_index_eol(repo)
        environment = environment_report(repo)
        return {"status": "FAIL" if issues else "PASS", "issues": issues, "layer_exceptions": exceptions,
                # Kept apart from layer_exceptions: the gate flags any added layer exception.
                "string_exceptions": strings,
                "seams": {rule: sum(map(len, files.values())) for rule, files in sites.items()},
                "changed": git(repo, "status", "--porcelain").splitlines(), "scan": "all src/ars Python files",
                "environment": environment, "warnings": environment["warnings"]}
    if git(repo, "status", "--porcelain"):
        raise ValueError("verify/smoke require a clean candidate checkout")
    require_matching_install(repo)
    candidate = git(repo, "rev-parse", "HEAD")
    context = RunContext.create(task_id="p0p1-" + args.action, candidate_commit=candidate,
                                root=args.output_root, cache=args.cache_root, repository=repo)
    if args.action == "smoke":
        from ars.app.runtime.media.run import run
        result = run(repo / "tests/fixtures/drop.json", context, device=args.device, steps=100)
        return {**result, "artifact_path": str(context.path)}
    before = source_hashes(repo)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "ARS_TEST_TMP": str(context.temporary)}
    command = [sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", str(repo/"tests/unit"), "-v"]
    result = subprocess.run(command, cwd=context.temporary, env=env, capture_output=True, text=True)
    if before != source_hashes(repo):
        issues.append("tracked source changed during verification")
    report = {**context.identity(), "status": "PASS" if result.returncode == 0 and not issues else "FAIL",
              "command": command, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
              "issues": issues, "source_sha256": before, "python": sys.version, "platform": platform.platform(),
              "package_location": importlib.util.find_spec("ars").origin,
              "not_run": ["physics (separate validation)", "joints/evaluation integration and future slices (separate validation)"]}
    path = context.write("validation.json", report)
    return {"status": report["status"], "report": str(path), "exit_code": result.returncode, "issues": issues}
