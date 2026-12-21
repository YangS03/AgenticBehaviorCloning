"""Move one reorganization slice from the checkout root."""
import argparse
import ast
import csv
import io
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath

import check_doc_links as links

# The CSV slice column distinguishes rows sharing these source prefixes.
PREFIXES = {
    "G0": ("",), "G1-base": ("contracts/", "tasks/", "project/", "data/project_store.py", "evaluation/goals.py"),
    "G2-world": ("assets/", "physics/", "scene/"), "G3-app": ("evaluation/", "learning/"),
    "S3": ("physics/", "runtime/"), "S4": ("core/", "runtime/"),
    "S5": ("robots/", "dev.py", "cli.py"), "S6": ("core/",), "S6b": ("core/",),
    "S7a": ("physics/fba/",), "S7b": ("physics/fba/",), "S7c": (),
    "S8a": ("artifacts.py", "data/"), "S8b": ("physics/",), "S9": ("adapters/",),
    "S10": ("agent_workflows/",), "S11": ("adapters/",), "S12": ("agent_workflows/",),
    "S13": (), "R1": ("docs/", "tests/"), "R2": ("examples/",),
    "P1": ("world/physics/",),
    "P2": ("world/physics/",),
    "PL": ("world/physics/",),  # tools/dev/physics_layout_rewrite.py
    "SR2": ("world/robots/",),
    "AL": ("world/assets/",),  # tools/dev/assets_layout_rewrite.py
    "A1": ("app/runtime/",),
    "V4": ("agent_workflows/",), "V6": ("agent_workflows/",), "V7": ("agent_workflows/",),
}
# Slices that move agent_workflows/ into agent_workflows_verified/ (verified workflow namespace); other slices skip those rows.
VERIFIED_SLICES = {"V4", "V6", "V7"}
ROOT = "src/ars/"
# Robot and mesh model files (often upstream originals) never name ARS modules; `meshdir="assets/"` is theirs.
MODEL_FILES = {".xml", ".urdf", ".sdf", ".mjcf", ".obj", ".mtl", ".usda"}
DOTTED = re.compile(r"(?<![\w.])ars(?:\.[A-Za-z_]\w*)+(?:-[\w.-]+)?", re.ASCII)


def git(*args):
    env = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    result = subprocess.run(["git", *args], env=env, stdout=subprocess.PIPE)
    if args[0] != "grep" or result.returncode != 1:
        result.check_returncode()
    return result.stdout.decode("utf-8")


def module(path):
    return path.removeprefix("src/").removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def package(path):
    return posixpath.dirname(path.removeprefix("src/")).replace("/", ".")


def history(path):
    return (path.startswith(("docs/archive/", "docs/reviews/", "tests/records/", "tools/dev/moves/"))
            or path in {"content/capabilities/changes.jsonl", "examples/playground/inventory.json"}
            or posixpath.basename(path) in {"results.json", "source-fingerprints.json"}
            or "/snapshot-capabilities/" in path and path.endswith((".json", ".jsonl", ".csv", ".npz", ".npy"))
            or re.search(r"/workspaces?/(?:[^/]+/)*scripts/", "/" + path))


def select(rows, slice_id, files, refs=None):
    """(moves, new files, records) of one slice. Rows with action `moved` (a file the slice moved earlier, which a branch
    rebased after the move still names by its old path) go to `refs` when given: their names are rewritten, no file
    moves."""
    moves, new, records = {}, set(), set()
    for row in rows:
        old, dest, action = (row[k] for k in ("current", "target", "action"))
        if action == "move-record":
            records.update((old, dest))
        if row["slice"] != slice_id or old.startswith(ROOT + "agent_workflows/") and slice_id not in VERIFIED_SLICES or dest.startswith(ROOT + "agents/"):
            continue
        if old and not old.removeprefix(ROOT).startswith(PREFIXES[slice_id]):  # a new file has no source
            raise ValueError(f"{old}: outside prefixes for {slice_id}")
        if action == "new":
            new.add(dest)
        elif action == "moved":
            if refs is not None and dest in files and old not in files:
                refs[old] = dest
        elif action in {"move", "keep-record", "move-record", "split"} and dest:
            moves[old] = dest
            if action == "split" and slice_id != "G1-base":
                print(f"{old}:1: relocate only; review semantic split: {row['reason']}", file=sys.stderr)
        else:
            raise ValueError(f"{old}:1: {action} needs review: {row['reason']}")
    missing = moves.keys() - files
    if missing:
        raise ValueError("missing sources: " + ", ".join(sorted(missing)))
    return moves, new, records


class Names:
    def __init__(self, moves, files, refs=None):
        """`moves`: files this run moves. `refs`: files moved earlier (old -> new), names only."""
        self.moves = moves.copy()
        self.dirs = {posixpath.dirname(p): posixpath.dirname(q) for p, q in moves.items()
                     if p.endswith("/__init__.py") and q.endswith("/__init__.py")}
        for path in files:
            if path.startswith(ROOT) and not path.endswith(".py") and path not in self.moves:
                for parent in PurePosixPath(path).parents:
                    if (parent / "__init__.py").as_posix() in files:
                        if str(parent) in self.dirs:
                            self.moves[path] = self.dirs[str(parent)] + "/" + path.removeprefix(str(parent) + "/")
                        break
        self.mods = {module(p): module(self.moves.get(p, p)) for p in files if p.startswith(ROOT) and p.endswith(".py")}
        refs = refs or {}
        ref_dirs = {posixpath.dirname(p): posixpath.dirname(q) for p, q in refs.items()
                    if p.endswith("/__init__.py") and q.endswith("/__init__.py")}
        self.mods.update({module(p): module(q) for p, q in refs.items() if p.endswith(".py")})
        # Module names after the move. A module may become a package of its own name (assets/library.py ->
        # assets/library/records.py): a name that already starts with a new module is not rewritten again.
        self.new_mods = {q for p, q in self.mods.items() if p != q}
        self.ref_old = {q: p for p, q in refs.items()}  # new path -> old path of files moved earlier
        self.dirs = {**ref_dirs, **self.dirs}
        self.paths = {**self.dirs, **refs, **self.moves}
        self.files = files
        self.short_dotted = {p[4:]: q[4:] for p,q in self.mods.items() if p != q and "." in p[4:]}
        self.short_new = {q[4:] for q in self.new_mods}
        self.short_rx = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, sorted(self.short_dotted, key=len, reverse=True)))
                                   + r")(?![\w-]|\.[v]\d)", re.ASCII) if self.short_dotted else None
        self.short = {p[len(ROOT):]: q[len(ROOT):] for p,q in self.paths.items() if p.startswith(ROOT)}
        keys = sorted(self.short.keys() | {p for p in self.paths if not p.startswith(ROOT)}, key=len, reverse=True)
        self.unmoved = files - self.moves.keys()
        self.live_dirs = {str(parent) for p in self.unmoved if p.startswith(ROOT)
                          for parent in PurePosixPath(p).parents}
        self.path_rx = re.compile(r"(?<![\w/-])(?:" + "|".join(map(re.escape, keys)) + r")(?![\w.-])", re.ASCII) if keys else None

    @lru_cache(maxsize=None)
    def anchors(self, path):
        if path not in self.files or not path.endswith(".md") or history(path):
            return {}
        def slug(title):
            return "".join(c for c in title.strip().lower() if c.isalnum() or c in " -_").replace(" ", "-")
        changes = {}
        headings = re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", Path(path).read_text(encoding="utf-8"), re.M)
        for title in headings:
            updated = self.text(title)
            if updated != title:
                changes[slug(title)] = slug(updated)
        return changes

    def renamed(self, name, new):
        """Whether the dotted `name` already starts with a module name of `new` (a moved module's new name)."""
        head = name
        while head:
            if head in new:
                return True
            head = head.rpartition(".")[0]
        return False

    def dotted(self, name):
        if "-" in name or re.search(r"\.v\d+(?:\.|$)", name):
            return name
        if self.renamed(name, self.new_mods):
            return name
        head = name
        while head:
            if head in self.mods:
                return self.mods[head] + name[len(head):]
            head = head.rpartition(".")[0]
        return name

    def anchored(self, original):
        sep = re.search(r"[/\\]+", original)[0]
        path = re.sub(r"[/\\]+", "/", original)
        prefix = "" if path.startswith("src/") else "src/"
        path = prefix + path
        head = path.rstrip("/")
        while head.startswith(ROOT):
            if head in self.files and head not in self.moves:
                break
            if head in self.paths:
                return (self.paths[head] + path[len(head):]).removeprefix(prefix).replace("/", sep)
            if head in self.live_dirs:
                break
            head = posixpath.dirname(head)
        return original

    def text(self, text):
        if self.short_rx:
            def short(m):
                tail = re.match(r"(?:\.\w+)*", m.string[m.end():])[0]
                return m[0] if self.renamed(m[0] + tail, self.short_new) else self.short_dotted[m[0]]
            text = self.short_rx.sub(short, text)
        text = DOTTED.sub(lambda m: self.dotted(m[0]), text)
        if not self.path_rx:
            return text
        def replace(m):
            key = m[0]
            if key in self.paths:
                return self.paths[key]
            if ROOT + key in self.dirs:
                tail = m.string[m.end():]
                suffix = re.match(r"/[\w/.-]+", tail)
                if suffix and ROOT + key + suffix[0] in self.unmoved:
                    return key
                # A bare directory in a string ("scene/" + name) names a scene, rubric or repo folder, not the package;
                # so does a one-segment folder in an f-string (f"scene/{cam}" is a label) unless it names a .py file.
                if re.match(r"/[\w/.-]+\.py\b", tail):
                    return self.short[key]
                line = m.string[m.string.rfind("\n", 0, m.start()) + 1:m.start()]
                if not tail.startswith(("/{", "/*")) or (
                        "/" not in key and re.search(r"(?<!\w)[rR]?[fF][rR]?[\"'][^\"']*$", line)):
                    return key
            return self.short[key]
        def joined(match):
            parts = re.findall(r"""["']([^"']+)["']""", match[0])
            path = "/".join(parts)
            dest = self.anchored(path)
            return repr(dest) if dest != path else match[0]
        text = re.sub(r"""(?:["']src["']\s*/\s*)?["']ars["'](?:\s*/\s*["'][\w./*-]+["'])+""", joined, text)
        text = re.sub(r"(?<![\w.])(?:src[/\\]+)?ars[/\\]+[\w./\\*-]*", lambda m: self.anchored(m[0]), text)
        return self.path_rx.sub(replace, text)


def from_import(node, source, target, names, text):
    base = node.module or ""
    if node.level:
        if not source.startswith(ROOT):
            return text
        relative = "." * node.level + base
        base = resolve_name(relative, package(source))
    if base != "ars" and not base.startswith("ars."):
        return text
    old = names.ref_old.get(source) if node.level else None
    groups = {}
    for alias in node.names:
        parent = base
        # A late merge may still use the old package. For "from .. import x" check x itself.
        suffix = "" if node.module else "." + alias.name
        if old and base + suffix not in names.mods:
            stale = resolve_name(relative, package(old))
            if stale + suffix in names.mods or names.dotted(stale) + suffix in names.mods:
                parent = stale
        child = parent + "." + alias.name
        if child in names.new_mods:  # already the new name ("from ars.x.library import records")
            dest, leaf = parent, alias.name
        elif child in names.mods:
            dest, _, leaf = names.mods[child].rpartition(".")
        else:
            dest, leaf = names.dotted(parent), alias.name
        if node.level:
            here, there = package(target).split("."), dest.split(".")
            common = 0
            for a, b in zip(here, there):
                if a != b:
                    break
                common += 1
            dest = "." * (len(here) - common + 1) + ".".join(there[common:])
        binding = alias.asname or alias.name
        groups.setdefault(dest, []).append(leaf if leaf == binding and not alias.asname else f"{leaf} as {binding}")
    original_items = [a.name + (" as " + a.asname if a.asname else "") for a in node.names]
    if len(groups) == 1:
        dest, items = next(iter(groups.items()))
        if items == original_items:
            return re.sub(r"^from\s+[\w.]+", "from " + dest, text)
    statements = [f"from {dest} import {', '.join(items)}" for dest, items in groups.items()]
    if "#" in text:
        comments = [token.string for token in tokenize.generate_tokens(io.StringIO(text).readline)
                    if token.type == tokenize.COMMENT]
        if any(c.startswith(("# type:", "# noqa", "# fmt:")) for c in comments):
            raise ValueError(f"{source}:{node.lineno}: splitting changes the scope of an import directive")
        statements = comments + statements
    return ("\n" + " " * node.col_offset).join(statements)


def depth_edits(tree, source, target, names, edit):
    values = {}
    def evaluate(node):
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "with_name":
                pair = evaluate(node.func.value)
                if pair:
                    if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                        raise ValueError(f"{source}:{node.lineno}: dynamic sibling resource name")
                    leaf = node.args[0].value
                    old = str(pair[0].with_name(leaf))
                    actual = str(pair[1].with_name(leaf))
                    wanted = names.paths.get(old, old)
                    if old in names.files and wanted != actual:
                        relative = posixpath.relpath(wanted, str(pair[1].parent))
                        edit(node, f"({ast.unparse(node.func.value)}.parent / {relative!r})", "resources")
                    return PurePosixPath(old), PurePosixPath(wanted)
            if ast.unparse(node.func) in {"Path", "pathlib.Path"} and len(node.args) == 1 and ast.unparse(node.args[0]) == "__file__":
                return PurePosixPath(source), PurePosixPath(target)
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"resolve", "absolute"}:
                return evaluate(node.func.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
            pair = evaluate(node.left)
            if pair and isinstance(node.right.value, str):
                old, actual = pair[0] / node.right.value, pair[1] / node.right.value
                wanted = PurePosixPath(names.paths.get(str(old), str(old)))
                if str(old) in names.files and actual != wanted:
                    edit(node.right, repr(posixpath.relpath(str(wanted), str(pair[1]))), "resources")
                return old, wanted
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            climb, base = 1, node.value
            while isinstance(base, ast.Attribute) and base.attr == "parent":
                climb += 1
                base = base.value
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
            base = node.value.value
            if evaluate(base) is None:
                return None
            if not isinstance(node.slice, ast.Constant) or type(node.slice.value) != int:
                raise ValueError(f"{source}:{node.lineno}: nonliteral __file__ parent index")
            climb = node.slice.value + 1
        else:
            return None
        pair = evaluate(base)
        if pair is None:
            return None
        before, after = pair
        original = before.parents[climb - 1]
        expected = PurePosixPath(names.paths.get(str(original), str(original)))
        if expected not in after.parents and expected != after:
            raise ValueError(f"{source}:{node.lineno}: {expected} is no longer an ancestor of {after}")
        count = 0 if expected == after else list(after.parents).index(expected) + 1
        if count != climb:
            if isinstance(node, ast.Subscript) and count:
                edit(node.slice, str(count - 1), "depth")
            else:
                edit(node, ast.unparse(base) + ".parent" * count, "depth")
        return original, expected

    def visit(node):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            pair = evaluate(node.value)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    if pair:
                        values[t.id] = pair
                    else:
                        values.pop(t.id, None)
            if pair:
                return
        if evaluate(node) is None:
            for child in ast.iter_child_nodes(node):
                visit(child)
    visit(tree)


def python_source(text, source, target, names, categories):
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    def at(line, byte):
        return offsets[line-1] + len(lines[line-1].encode()[:byte].decode())
    edits = {}
    def edit(node, value, category):
        a, b = at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)
        if text[a:b] != value:
            edits[a,b] = value
            categories.add(category)
    tree = ast.parse(text, filename=source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            a, b = at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)
            result = from_import(node, source, target, names, text[a:b])
            if "\n" in result and lines[node.lineno - 1][:node.col_offset].strip():
                result = "; ".join(result.splitlines()) if "(" not in result else result
            edit(node, result, "imports")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "ars" in node.value:
            if names.text(node.value) != node.value:
                if id(node) in docstrings:
                    categories.add("docstrings")
                if "from ars" in node.value or "import ars" in node.value:
                    categories.add("probe strings")
                if "-m ars." in node.value:
                    categories.add("-m targets")
        elif isinstance(node, (ast.Tuple, ast.List, ast.Call)):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in {"__import__", "importlib.import_module"} and node.args:
                arg = node.args[0]
                if not isinstance(arg, ast.Constant) and "ars." in ast.unparse(arg):
                    raise ValueError(f"{source}:{node.lineno}: computed module name needs review")
            parts = node.args if isinstance(node, ast.Call) else node.elts
            for i, arg in enumerate(parts):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and names.dotted(arg.value) != arg.value:
                    if i and isinstance(parts[i-1], ast.Constant) and parts[i-1].value == "-m":
                        categories.add("-m targets")
                    if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "patch":
                        categories.add("patch targets")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                new = names.dotted(alias.name)
                if new != alias.name:
                    edit(alias, new + (" as " + alias.asname if alias.asname else ""), "imports")
    if source != target:
        depth_edits(tree, source, target, names, edit)
    for (a,b), value in sorted(edits.items(), reverse=True):
        text = text[:a] + value + text[b:]
    return text



def embedded(text, names, source):
    # A probe or a command can import a moved child from an unmoved parent.
    alias = r"[A-Za-z_]\w*(?:[ \t]+as[ \t]+[A-Za-z_]\w*)?"
    # A probe written as one string literal may separate its lines with an escaped newline ("...\nfrom ars...").
    pattern = rf"(?:\b|(?<=\\n))from[ \t]+ars(?:\.\w+)*[ \t]+import[ \t]+(?:\([^()]*?\)|{alias}(?:,[ \t]*{alias})*)"
    parts, last = [], 0
    for m in re.finditer(pattern, text):
        try:
            node = ast.parse(m[0]).body[0]
        except SyntaxError:  # an import written with escaped newlines inside a string literal
            continue
        result = from_import(node, source, source, names, m[0])
        if "\n" not in m[0]:
            result = result.replace("\n", "; ")
        parts.extend((names.text(text[last:m.start()]), result))
        last = m.end()
    return "".join(parts) + names.text(text[last:])


def transition(text):
    # Main before G0 uses the first path component as a graph node. Recognize
    # grouped and flat spellings with the same rank and light-read table.
    if "module = relative.parts[0]" not in text:
        return text
    start = "def _layer_allowed(source, target):"
    helper = ('# Grouped and flat spellings share one node until the old directories are gone.\n'
              'TRANSITION = {"contracts": "base.contracts", "tasks": "base.tasks", "project": "base.project",\n'
              '              "core": "base.sim", "data": "base.records", "assets": "world.assets",\n'
              '              "robots": "world.robots", "physics": "world.physics", "scene": "world.scene",\n'
              '              "runtime": "app.runtime", "evaluation": "app.evaluation", "learning": "app.learning",\n'
              '              "adapters": "front.editor", "cli": "front.cli"}\n'
              '_FLAT_LAYER = {grouped: flat for flat, grouped in TRANSITION.items()}\n'
              '_FLAT_LAYER.update({"world.render": "runtime", "front.agent_terminal": "adapters"})\n\n\n'
              'def _layer_package(parts):\n'
              '    return _FLAT_LAYER.get(".".join(parts[:2]), parts[0])\n\n\n')
    text = text.replace(start, helper + start)
    text = text.replace("module = relative.parts[0]", "module = _layer_package(relative.parts)")
    return text.replace('name.split(".")[1]', '_layer_package(name.split(".")[1:])')


def label(path):
    if path.startswith("content/capabilities/tree/"):
        return "captree"
    if path.endswith("ars-corpus.json"):
        return "corpus"
    if path.endswith("allowlist.json"):
        return "allowlists"
    if path.startswith("content/robots/"):
        return "provenance"
    if path in {"pyproject.toml", ".gitattributes"}:
        return path
    if path.endswith(".md"):
        return "docs"
    if path.endswith(".py"):
        return "Python references"
    return "other text"


def markdown(text, old, new, names, categories, historical_links, link_edits):
    chunks, last = [], 0
    for start, spec in links.links(text):
        resolved = links.resolve(old, spec)
        dest = names.paths.get(resolved, resolved)
        path, _, anchor = spec.partition("#")
        new_anchor = names.anchors(resolved or old).get(anchor, anchor) if anchor else anchor
        if new_anchor != anchor and not history(old):
            dest = dest or new
        elif not resolved or (old == new and resolved == dest):
            continue
        if history(old):
            if resolved != dest:
                historical_links[old, spec] += 1
            continue
        path, query, params = path.partition("?")
        if path:
            path = "/" + dest if path.startswith("/") else posixpath.relpath(dest, posixpath.dirname(new))
        updated = path + query + params + ("#" + new_anchor if anchor else "")
        if updated != spec:
            link_edits[old, spec] = updated
        chunks.extend((embedded(text[last:start], names, old), updated))
        last = start + len(spec)
    if history(old):
        return text
    chunks.append(embedded(text[last:], names, old))
    result = "".join(chunks)
    if result != text:
        categories.add("docs")
    return result


def prune_empty(sources, root=Path(".")):
    """Remove the source directories the moves left empty, deepest first; a bytecode cache does not keep one alive."""
    removed = []
    parents = {p for source in sources for p in PurePosixPath(source).parents if str(p) != "."}
    for directory in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        path = root / directory
        if not path.is_dir():
            continue
        entries = list(path.iterdir())
        if all(e.name == "__pycache__" and e.is_dir() for e in entries):
            for entry in entries:
                shutil.rmtree(entry)
            path.rmdir()
            removed.append(str(directory))
    return removed


def run(slice_id, map_path, dry_run):
    index = git("ls-files", "--stage", "-z").split("\0")
    files = {r.split("\t")[1] for r in index if r and not r.startswith("160000 ")}
    refs = {}
    with map_path.open(encoding="utf-8-sig", newline="") as table:
        moves, new_files, records = select(csv.DictReader(table), slice_id, files, refs)
    if not moves and not new_files and not refs:
        print("moves: 0\nrewritten files: 0")
        return {}, {}
    names = Names(moves, files, refs)
    destinations = list(names.moves.values()) + sorted(new_files)
    if len(set(destinations)) != len(destinations):
        raise ValueError("duplicate destination in move map")
    for dest in destinations:
        if Path(dest).exists():
            raise ValueError(f"{dest}: destination exists")
    changes, counts = {}, defaultdict(set)
    history_links = Counter()
    link_edits = {}
    # Git's binary detection also handles text without an extension.
    roots = {p.removeprefix(ROOT).split("/")[0] for p in names.paths}
    args = [arg for term in sorted(roots | {"ars", "__file__", "from ."}) for arg in ("-e", term)]
    candidates = set(git("grep", "-Ilz", "-F", *args).split("\0"))
    candidates.update(p for p in files if p.endswith((".md", ".py", ".ps1", ".cmd", ".bat")) or p in names.moves)
    for old in sorted(files & candidates):
        target = names.moves.get(old, old)
        if posixpath.splitext(old)[1].lower() in MODEL_FILES:
            continue
        if old in records or history(old) and not old.endswith(".md"):
            continue
        if Path(old).resolve() == Path(__file__).resolve() or old == "tests/unit/test_move_modules.py":
            continue
        raw = Path(old).read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            bom = raw[:2]
            encoding = "utf-16-le" if bom == b"\xff\xfe" else "utf-16-be"
        else:
            bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
            encoding = "utf-8"
            if b"\0" in raw:
                if old in names.moves and posixpath.splitext(old)[1] not in {".py", ".md", ".json", ".ps1"}:
                    continue
                # A binary file that names no moved module (it only matched a broad grep term) stays as it is.
                if old not in names.moves and names.text(raw.decode("latin-1")) == raw.decode("latin-1"):
                    continue
                raise ValueError(f"{old}: unclassified binary content")
        try:
            text = raw[len(bom):].decode(encoding)
        except UnicodeDecodeError as exc:
            line = raw[:exc.start].count(b"\n") + 1
            raise ValueError(f"{old}:{line}: unsupported text encoding") from exc
        crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
        if crlf:
            text = text.replace("\r\n", "\n")
        before = text
        categories = set()
        if old.endswith(".md"):
            text = markdown(text, old, target, names, categories, history_links, link_edits)
        else:
            if old.endswith(".py"):
                text = python_source(text, old, target, names, categories)
            if old in {ROOT + "dev.py", ROOT + "front/cli/dev.py"} and (names.moves or slice_id == "G0"):
                updated = transition(text)
                if updated != text:
                    categories.add("dev tables")
                    text = updated
            if old.startswith("content/") and old.endswith((".json", ".jsonl")):
                def bind_anchor(m):
                    path, anchor = m.groups()
                    return path + "#" + names.anchors(path).get(anchor, anchor)
                text_with_anchors = re.sub(r'(?<=")([^"\n#]+\.md)#([^"\n]+)(?=")', bind_anchor, text)
                if text_with_anchors != text:
                    categories.add(label(old))
                    text = text_with_anchors
            updated = embedded(text, names, old)
            if updated != text:
                categories.add(label(old))
            text = updated
        if history(old):
            continue
        if text != before:
            for cat in categories:
                counts[cat].add(old)
            changes[old] = bom + (text.replace("\n", "\r\n") if crlf else text).encode(encoding)
        if old.endswith(".py") and ("ars." in before or text != before or old in moves):
            tree = ast.parse(text, filename=target)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and "ars." in node.value:
                    if embedded(node.value, names, target) != node.value:
                        raise ValueError(f"{target}:{node.lineno}: residual module reference in a string literal")
        if old.endswith("docs_layout_allowlist.json"):
            continue
        if (remaining := embedded(text, names, target)) != text:
            line = next(i for i, (a,b) in enumerate(zip(text.splitlines(), remaining.splitlines()), 1) if a != b)
            raise ValueError(f"{old}:{line}: residual reference")
    allow = "tests/unit/docs_layout_allowlist.json"
    if allow in files:
        raw = changes.get(allow, Path(allow).read_bytes())
        data = json.loads(raw)
        original = json.loads(Path(allow).read_bytes())
        # Archived links refer to their original literal spelling.
        entries = Counter()
        for entry in original["broken_links"]:
            source, target = entry["source"], entry["target"]
            entries[names.paths.get(source, source), link_edits.get((source, target), target)] += entry["count"]
        entries.update(history_links)
        data["broken_links"] = [dict(source=s, target=t, count=n) for (s,t),n in sorted(entries.items())]
        data["code_dir_md"].sort()
        audit = dict(data, broken_links=[dict(e, target="" if history(e["source"]) else e["target"])
                                        for e in data["broken_links"]])
        for line, token in enumerate(json.dumps(audit, ensure_ascii=False, indent=1).splitlines(), 1):
            if names.text(token) != token:
                raise ValueError(f"{allow}:{line}: residual reference: {token}")
        if data != json.loads(raw):
            changes[allow] = (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()
            counts["allowlists"].add(allow)
    print(f"moves: {len(names.moves)} ({len(moves)} CSV files, {len(names.moves)-len(moves)} package resources)")
    print(f"earlier moves rewritten by name: {len(refs)}")
    print(f"new: {len(new_files)}")
    categories = {"imports", "docstrings", "probe strings", "patch targets", "-m targets", "depth", "resources",
                  "captree", "corpus", "provenance", "allowlists", "dev tables", "pyproject.toml",
                  ".gitattributes", "docs", "other text"}
    for category in sorted(counts.keys() | categories):
        print(f"{category}: {len(counts[category])}")
    print(f"rewritten files: {len(changes)}")
    if not dry_run:
        for old, dest in sorted(names.moves.items()):
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            git("mv", "--", old, dest)
        for dest in new_files:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).touch(exist_ok=False)
        for old, data in changes.items():
            Path(names.moves.get(old, old)).write_bytes(data)
        for directory in prune_empty(names.moves):
            print(f"removed empty directory: {directory}")
    return names.moves, changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slice_id", choices=PREFIXES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--map", type=Path, default=Path("STRUCTURE-map-v2.csv"))
    args = parser.parse_args()
    run(args.slice_id, args.map, args.dry_run)
