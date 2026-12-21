"""Move src/ars/world/physics to the backends / effects / core / coupling layout (slice PL of move_modules.py).

The table below (DIRS, FILES, SPLIT) says by rule where an old path goes. Before the layout move the script moves every
file and rewrites every reference (imports, relative imports, patch targets, docs and their links, tree bindings,
test_map, .gitattributes) through tools/dev/move_modules.py. --apply also records the complete map in
tools/dev/moves/PL.csv, so after the move has landed the script still knows every old name: on a branch rebased onto
it, the files still at an old path (ones the branch added under an old folder) move, and every reference to an old
name is rewritten even when nothing is left to move.

    python tools/dev/physics_layout_rewrite.py                    # dry run: rows, then the files it would rewrite
    python tools/dev/physics_layout_rewrite.py --base origin/main -v   # also the branch's added files, diffs
    python tools/dev/physics_layout_rewrite.py --apply [--commit-moves]

--apply first deletes the emptied package initialisers in FILES (None), then moves and rewrites. --commit-moves splits
the result into a commit of the renames alone (old bytes at the new paths: git and rebases follow them) and leaves the
reference rewrites in the working tree for a second commit. Pinned sources (PINNED_SOURCES) change bytes when their
imports are rewritten: audit them and update their pins in that second commit.

Names that moved out of a module that stayed (SYMBOLS: WrenchFeed left host/feedback.py for coupling/wrench_feed.py)
are rewritten by name too (SYMBOL lines); imports of a removed module (GONE) are reported for porting by hand.
"""
import argparse
import ast
import csv
import difflib
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

PHYSICS = 'src/ars/world/physics'
SLICE = 'PL'
RECORD = 'tools/dev/moves/PL.csv'  # the complete map, written by --apply; read on branches after the move

# Whole packages: every file below moves with the folder unless FILES names it.
DIRS = {
    'fba': 'backends/fba',
    'host': 'backends/superdex',
    'solvers/mujoco': 'backends/mujoco',
    'solvers/vbd': 'backends/vbd',
    'solvers/one_way': 'coupling/one_way',
    'execution': 'core/execution',
    'builders': 'core/builders',
    'particles': 'core/particles',  # the particle layer shared by the mpm and pbf backends
    'surface': 'effects/common/wiping',
    'cutting': 'effects/common/cutting',
    'boundary': 'effects/common/particle_constraints',
}
# Single files: renames, files of split packages, files leaving a moved package. None: deleted (emptied initialiser).
FILES = {
    'registry.py': 'core/registry.py',
    'pins.py': 'core/pins.py',
    'render_export.py': 'core/render_export.py',
    'solvers/__init__.py': None,
    'solvers/assembly.py': 'core/assembly.py',
    'solvers/nedo.py': 'backends/nedo/solver.py',
    'solvers/nedo.json': 'backends/nedo/solver.json',  # read as Path(__file__).with_suffix('.json')
    'cloth/__init__.py': 'backends/uipc/__init__.py',
    'cloth/uipc.py': 'backends/uipc/cloth.py',
    'cloth/uipc_checkpoint.py': 'backends/uipc/checkpoint.py',
    'cloth/uipc_proxies.py': 'backends/uipc/proxies.py',
    'cloth/uipc_readout.py': 'backends/uipc/readout.py',
    # Effects only libuipc runs (plan section 5): ClothUipc reaches them through backends/uipc/extension.py.
    'cloth/embroidery.py': 'effects/uipc/embroidery.py',
    'cloth/uipc_embroidery.py': 'effects/uipc/stitching.py',
    'cloth/crease.py': 'effects/uipc/crease.py',
    'cloth/uipc_bags.py': 'effects/uipc/bags.py',
    'cloth/cohesive.py': 'effects/uipc/cohesive.py',
    'cloth/cohesive_uipc.py': 'effects/uipc/films.py',
    'cloth/rind.py': 'effects/uipc/rind.py',
    'cloth/rind_mesh.py': 'effects/uipc/rind_mesh.py',
    'cloth/rind_uipc.py': 'effects/uipc/rind_cells.py',
    'cloth/uipc_liquid.py': 'effects/uipc/liquid.py',
    'cloth/intersection.py': 'probes/cloth/intersection.py',
    'cloth/observation.py': 'probes/cloth/observation.py',
    'cloth/resolution.py': 'probes/cloth/resolution.py',
    'particles/solvers/__init__.py': None,
    'particles/solvers/mpm.py': 'backends/mpm/solver.py',
    'particles/solvers/pbf.py': 'backends/pbf/solver.py',
    'particles/surface_fluid.py': 'effects/common/surface_fluid/effect.py',
    'particles/surface_fluid_kernels.py': 'effects/common/surface_fluid/kernels.py',
    'stages/__init__.py': 'effects/common/scene_rules/__init__.py',
    'stages/scene_rules.py': 'effects/common/scene_rules/rules.py',
    'stages/behavior.py': 'effects/common/scene_rules/behavior.py',
    'stages/fluid.py': 'effects/common/liquid_forces.py',
    'stages/roller_axes.py': 'effects/common/roller_axes.py',
    'stages/filled.py': 'coupling/filled/coupler.py',  # beanbag: MPM <-> libuipc impulse transfer, a coupler
    'execution/health_mujoco.py': 'backends/mujoco/health.py',
    'surface/texture_sdf_history.py': 'coupling/one_way/texture_sdf_history.py',  # before L1 moved it
    'cutting/backend.py': 'effects/common/cutting/effect.py',
    'manipulation/static_positions.py': 'backends/mujoco/static_positions.py',  # before L1 moved it
    # Effects only MuJoCo runs (plan section 5); the checkpoint pins their solver owners through registration.
    'solvers/mujoco/adhesion.py': 'effects/mujoco/adhesion.py',
    'solvers/mujoco/plasticity.py': 'effects/mujoco/plasticity.py',
    'solvers/mujoco/cables.py': 'effects/mujoco/cables.py',
    'solvers/mujoco/surface_contact.py': 'effects/mujoco/surface_contact.py',
    'solvers/mujoco/fluid.py': 'effects/mujoco/fluid.py',
    'solvers/mujoco/tendons.py': 'effects/mujoco/tendons.py',
    'solvers/mujoco/cut_meshes.py': 'effects/mujoco/cut_meshes.py',
    # FBA fill compaction: a material extension of the FBA effect (plan section 5).
    'fba/integration/plasticity.py': 'effects/fba/plasticity.py',
    # Batch K additions (named so the table states where they go; the same as their folder rules).
    'particles/lifecycle.py': 'core/particles/lifecycle.py',  # particle lifecycle: core/particles/coupling.py drives it
    'surface/liquid_kernels.py': 'effects/common/wiping/liquid_kernels.py',  # wiping liquid deposit/rinse kernels
    'cutting/components.py': 'effects/common/cutting/components.py',  # material components of cut pieces
    # Batch 2 (fx atoms) additions whose folder has no rule or whose folder rule does not fit.
    'particles/solvers/link_inertia.py': 'backends/mpm/link_inertia.py',  # articulated contact mobility of implicit MPM
    'particles/surface_fluid_tilt.py': 'effects/common/surface_fluid/tilt.py',  # film motion of the surface fluid effect
    'solvers/mujoco/passive_fasteners.py': 'effects/mujoco/passive_fasteners.py',  # passive force laws: an Effect
    'solvers/mujoco/fingertip_pads.py': 'backends/mujoco/fingertip_pads.py',  # MJCF soft-finger contact parameters
}
# Packages that split up. Value: where a file the table does not name goes (None: no rule, the file is reported).
SPLIT = {
    'solvers': None,
    'cloth': 'effects/uipc',  # a new libuipc cloth file is an effect (it plugs into backends/uipc/extension.py)
    'stages': 'effects/common/scene_rules',
    'particles/solvers': None,
}
# Initialisers of the new packages (created when a file lands in the folder and none moves there).
PACKAGES = ('core', 'backends', 'effects', 'coupling', 'probes/cloth', 'backends/nedo', 'backends/mpm', 'backends/pbf',
            'backends/uipc', 'effects/common', 'effects/uipc', 'effects/mujoco', 'effects/fba', 'effects/common/surface_fluid',
            'effects/common/scene_rules', 'coupling/filled')
# Files whose bytes are pinned elsewhere; rewriting their imports needs an audited pin update.
PINNED_SOURCES = {
    'effects/mujoco/adhesion.py': 'PINS adhesion in effects/mujoco/pins.py',
    'effects/mujoco/plasticity.py': 'PINS plasticity in effects/mujoco/pins.py',
    'effects/mujoco/cables.py': 'PINS cables in effects/mujoco/pins.py',
    'effects/mujoco/cut_meshes.py': 'PINS cut_meshes in effects/mujoco/pins.py',
}
# Names that left a module before the layout move while the module itself stayed (wrench feed:
# plan). Paths below world/physics, at their place before the move (the move of the old module is followed). Once the
# old module no longer defines a name and its new module exists, an import of it from the old module (absolute or
# relative, lazy too) and a dotted reference to it (patch target, tree binding) are rewritten to the new module.
SYMBOLS = {
    'host/feedback.py': {'WrenchFeed': 'coupling/wrench_feed.py', 'add_body_wrench': 'coupling/wrench_feed.py'},
}
# Printed beside a rewritten name whose call changed with the move.
SYMBOL_NOTES = {'WrenchFeed': 'WrenchFeed(model, pairing, ...) now takes its base.contracts.physics.coupling pairing'}
# Modules removed without a one-to-one replacement: an import of one that no longer exists is reported, not rewritten.
GONE = {
    'particles/reaction.py': 'port by hand to coupling/wrench_feed.py: Reaction -> WrenchFeed(model, '
                             'PARTICLES_MUJOCO, bodies=...), effective_masses -> wrench_feed.effective_masses',
}
# The files that hold these tables as data: never rewritten by them (neither by the moves nor by SYMBOLS).
SYMBOL_TABLES = {'tools/dev/physics_layout_rewrite.py', 'tests/unit/test_physics_layout.py'}
NO_RULE = object()
# A shortened path in prose ("physics/solvers/assembly.py" without src/ars/world/): move_modules rewrites full paths.
SHORT = re.compile(r'(?<![\w/.-])((?:world/)?physics)/([\w.-]+(?:/[\w.-]+)*)(/?)')
# The same as a module name ("physics.solvers.mujoco.static_positions.StaticPositions"; not world.physics.*).
DOTTED = re.compile(r'(?<![\w.])physics\.(\w+(?:\.\w+)*)')


def map_rel(rel):
    """Old path below world/physics (file or folder) -> new path; None if it stays, NO_RULE if the table has none."""
    parts = rel.strip('/').split('/')
    for k in range(len(parts), 0, -1):
        key, rest = '/'.join(parts[:k]), parts[k:]
        if k == len(parts) and key in FILES:
            return NO_RULE if FILES[key] is None else FILES[key]
        if key in DIRS:
            return '/'.join([DIRS[key], *rest])
        if key in SPLIT:
            return NO_RULE if not rest or SPLIT[key] is None else '/'.join([SPLIT[key], *rest])
    return None


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo).decode()


def rows(files):
    """(moves, deletions, new initialisers, files without a rule) for the tracked files of a checkout."""
    moves, deletes, unknown = {}, [], []
    for f in sorted(files):
        if not f.startswith(PHYSICS + '/'):
            continue
        rel = f[len(PHYSICS) + 1:]
        new = map_rel(rel)
        if new is None:
            continue
        if new is NO_RULE:
            (deletes if rel in FILES else unknown).append(rel)
        else:
            moves[rel] = new
    landing = set(moves.values()) | {f[len(PHYSICS) + 1:] for f in files if f.startswith(PHYSICS + '/')}
    created = [f'{p}/__init__.py' for p in PACKAGES
               if any(d.startswith(p + '/') for d in moves.values()) and f'{p}/__init__.py' not in landing]
    return moves, deletes, created, unknown


def read_record(path):
    """{old: new} (below world/physics) of the recorded map; {} before the move."""
    if not Path(path).is_file():
        return {}
    with open(path, encoding='utf-8', newline='') as table:
        return {r['current'][len(PHYSICS) + 1:]: r['target'][len(PHYSICS) + 1:] for r in csv.DictReader(table)
                if r['current']}


def refs(record, files, moves):
    """Recorded moves already done in this checkout (old path gone, new path present): rewritten by name only."""
    rel = {f[len(PHYSICS) + 1:] for f in files if f.startswith(PHYSICS + '/')}
    return {old: new for old, new in record.items() if old not in rel and new in rel and old not in moves}


def write_map(moves, created, done, path):
    with open(path, 'w', encoding='utf-8', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(['current', 'target', 'action', 'slice', 'reason'])
        for old, new in sorted(moves.items()):
            w.writerow([f'{PHYSICS}/{old}', f'{PHYSICS}/{new}', 'move', SLICE, 'physics layout'])
        for old, new in sorted(done.items()):
            w.writerow([f'{PHYSICS}/{old}', f'{PHYSICS}/{new}', 'moved', SLICE, 'physics layout (moved earlier)'])
        for new in created:
            w.writerow(['', f'{PHYSICS}/{new}', 'new', SLICE, 'package of the physics layout'])


def write_record(record, moves, path):
    merged = {**record, **moves}
    with open(path, 'w', encoding='utf-8', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(['current', 'target', 'action', 'slice', 'reason'])
        for old, new in sorted(merged.items()):
            w.writerow([f'{PHYSICS}/{old}', f'{PHYSICS}/{new}', 'moved', SLICE,
                        'physics layout (tools/dev/physics_layout_rewrite.py)'])


def short_paths(text, known):
    """Rewrite shortened physics paths and module names in prose by the table; full ones are move_modules' job.
    `known`: the old files below world/physics (a module name is rewritten only when it names one of them)."""
    def replace(m):
        rel = m[2].rstrip('.')
        new = map_rel(rel)
        if new is NO_RULE and SPLIT.get(rel):  # a split folder as a whole: where its other files go
            new = SPLIT[rel]
        if new is None or new is NO_RULE:
            return m[0]
        return m[1] + '/' + new + m[2][len(rel):] + m[3]

    def replace_dotted(m):
        parts = m[1].split('.')
        for n in range(len(parts), 0, -1):  # the longest prefix that is a module; the rest are attributes
            for rel in ('/'.join(parts[:n]) + '.py', '/'.join(parts[:n]) + '/__init__.py'):
                new = map_rel(rel) if rel in known else None
                if new is not None and new is not NO_RULE:
                    return 'physics.' + '.'.join([new[:-3].removesuffix('/__init__').replace('/', '.'), *parts[n:]])
        return m[0]
    return DOTTED.sub(replace_dotted, SHORT.sub(replace, text))


def dotted(rel):
    """Module name of a .py path below world/physics."""
    return 'ars.world.physics.' + rel[:-3].removesuffix('/__init__').replace('/', '.')


def present(rel, here):
    """Where the path `rel` (below world/physics, before the move) is in the checkout files `here`: at its old or its
    new place, else None."""
    return next((r for r in (rel, map_rel(rel)) if isinstance(r, str) and r in here), None)


def top_names(path):
    """Names a Python file defines or imports at module level."""
    names = set()
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split('.')[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


def symbol_table(repo, files):
    """({old module: {name: new module}}, {gone module: note}) that apply to this checkout. Old modules are listed by
    their names before and after the move."""
    here = {f[len(PHYSICS) + 1:] for f in files if f.startswith(PHYSICS + '/')}
    names, gone = {}, {}
    for old, moved in SYMBOLS.items():
        at = present(old, here)
        defined = top_names(repo / PHYSICS / at) if at else set()
        for name, new in moved.items():
            there = present(new, here)
            if there is None or name in defined:  # not moved on this branch yet
                continue
            final = map_rel(there)
            for home in {old, map_rel(old)} - {None, NO_RULE}:
                names.setdefault(dotted(home), {})[name] = dotted(final if isinstance(final, str) else there)
    for old, note in GONE.items():
        if present(old, here) is None:
            gone.update({dotted(home): note for home in {old, map_rel(old)} - {None, NO_RULE}})
    return names, gone


def rewrite_symbols(text, path, names, gone):
    """(text, notes): the imports and dotted references of moved names in one file rewritten to their new module;
    notes list each rewrite and each import of a gone module. `path`: the file's repository path (for relative
    imports)."""
    notes = []
    if path.endswith('.py'):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        package = '.'.join(PurePosixPath(path).parent.parts[1:]) if path.startswith('src/') else ''
        lines = text.splitlines(keepends=True)

        def at(line, byte):  # ast offsets are utf-8 bytes
            return sum(map(len, lines[:line - 1])) + len(lines[line - 1].encode()[:byte].decode())
        edits = []
        for node in ast.walk(tree) if tree else ():
            if isinstance(node, ast.Import):
                notes += [f'GONE {path}:{node.lineno} imports {a.name}: {gone[a.name]}' for a in node.names
                          if a.name in gone]
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ''
            if node.level:
                if not package:
                    continue
                try:
                    module = importlib.util.resolve_name('.' * node.level + module, package)
                except ImportError:
                    continue
            if module in gone:
                notes.append(f'GONE {path}:{node.lineno} imports {module}: {gone[module]}')
            moved = names.get(module, {})
            if not any(a.name in moved for a in node.names):
                continue
            alias = lambda a: a.name + (f' as {a.asname}' if a.asname else '')
            source = 'from ' + '.' * node.level + (node.module or '') + ' import '
            stays = [alias(a) for a in node.names if a.name not in moved]
            groups = {}
            for a in node.names:
                if a.name in moved:
                    groups.setdefault(moved[a.name], []).append(alias(a))
                    notes.append(f'SYMBOL {path}:{node.lineno} {module}.{a.name} -> {moved[a.name]}'
                                 + (f' ({SYMBOL_NOTES[a.name]})' if a.name in SYMBOL_NOTES else ''))
            statements = ([source + ', '.join(stays)] if stays else []) + [
                f'from {new} import ' + ', '.join(group) for new, group in groups.items()]
            start, end = at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)
            head = text[at(node.lineno, 0):start]  # what precedes the import on its first line
            tail = text[end:].split('\n', 1)[0]
            alone = not head.strip() and (not tail.strip() or tail.strip().startswith('#'))
            edits.append((start, end, ('\n' + head if alone else '; ').join(statements)))
        for start, end, new in sorted(edits, reverse=True):
            text = text[:start] + new + text[end:]
    for old, moved in names.items():  # dotted references: patch targets, tree bindings, prose
        for name, new in moved.items():
            pattern = (r'(?<![\w.])((?:ars\.)?)' + re.escape(old.removeprefix('ars.')) + r'([.:])' + re.escape(name)
                       + r'\b')
            def replace(m, new=new, name=name, old=old):
                notes.append(f'SYMBOL {path}: {old}{m[2]}{name} -> {new}')
                return m[1] + new.removeprefix('ars.') + m[2] + name
            text = re.sub(pattern, replace, text)
    return text, notes


def empty_module(path):
    body = ast.parse(Path(path).read_text(encoding='utf-8')).body
    return all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) for n in body)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--repo', default='.')
    p.add_argument('--base', help='also list the files this branch added under world/physics since BASE')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='preview changes (default)')
    mode.add_argument('--apply', action='store_true')
    p.add_argument('--commit-moves', action='store_true')
    p.add_argument('-v', '--verbose', action='store_true', help='print the diff of every rewritten file')
    a = p.parse_args(argv)
    repo = Path(git(a.repo, 'rev-parse', '--show-toplevel').strip())
    files = set(git(repo, 'ls-files').splitlines())
    moves, deletes, created, unknown = rows(files)
    record = read_record(repo / RECORD)
    done = refs(record, files, moves)
    if a.base:
        print(f'# files this branch added under {PHYSICS} since {a.base}:')
        for f in git(repo, 'diff', '--name-only', '--diff-filter=A', f'{a.base}...HEAD', '--', PHYSICS).split():
            new = map_rel(f[len(PHYSICS) + 1:])
            print(f'  {f[len(PHYSICS) + 1:]} -> {"(stays)" if new is None else "NO RULE" if new is NO_RULE else new}')
    print(f'# {len(moves)} moves, {len(done)} earlier moves rewritten by name, {len(deletes)} deletions, '
          f'{len(created)} new initialisers, {len(unknown)} without rule')
    for old, new in moves.items():
        print(f'MOVE {old} -> {new}')
    full = [d for d in deletes if not empty_module(repo / PHYSICS / d)]
    for old in deletes:
        print(f'DELETE {old}' + (' (NOT EMPTY: move its code first)' if old in full else ''))
    for new in created:
        print(f'NEW {new}')
    for old in unknown:
        print(f'NO RULE {old}: add it to FILES in tools/dev/physics_layout_rewrite.py')
    if unknown or (full and a.apply):
        return 2
    sys.path.insert(0, str(repo / 'tools/dev'))
    os.chdir(repo)
    import move_modules
    if a.apply:
        for old in deletes:
            git(repo, 'rm', '-q', f'{PHYSICS}/{old}')
    changes, moved = {}, {}
    if moves or done:
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            table = Path(tmp) / f'{SLICE}.csv'
            write_map(moves, created, done, table)
            moved, changes = move_modules.run(SLICE, table, dry_run=not a.apply)
    for f in SYMBOL_TABLES & set(changes):  # their old paths are data (the tables and their tests): keep them
        del changes[f]
        if a.apply:
            (repo / f).write_bytes(subprocess.check_output(['git', 'show', f'HEAD:{f}'], cwd=repo))
    # Shortened paths in prose (docs/README.md "physics/solvers/assembly.py"), after move_modules wrote its changes.
    known = {f[len(PHYSICS) + 1:] for f in files if f.startswith(PHYSICS + '/')} | set(record)
    for f in sorted(files):
        if not f.endswith('.md') or f.startswith(('docs/archive/', 'docs/reviews/', 'tests/records/')):
            continue
        new_path = moved.get(f, f)
        if a.apply:  # move_modules already moved and rewrote it
            before = (repo / new_path).read_text(encoding='utf-8')
        else:
            before = changes[f].decode('utf-8') if f in changes else (repo / f).read_text(encoding='utf-8')
        after = short_paths(before, known)
        if after != before:
            changes[f] = after.encode('utf-8')
            if a.apply:
                Path(new_path).write_text(after, encoding='utf-8', newline='')
    # Names that left a module that stayed (SYMBOLS) and imports of removed modules (GONE), after the moves.
    names, gone = symbol_table(repo, {moved.get(f, f) for f in files} if a.apply else files)  # --apply: files moved
    hints = tuple({m.rsplit('.', 1)[1] for m in (*names, *gone)})
    removed = {f'{PHYSICS}/{d}' for d in deletes}  # the emptied initialisers --apply deleted
    for f in sorted(files - removed) if hints else ():
        if (not f.endswith(('.py', '.md', '.json', '.jsonl', '.toml')) or f in SYMBOL_TABLES
                or f.startswith(('docs/archive/', 'docs/reviews/', 'tests/records/', 'tools/dev/moves/'))):
            continue
        new_path = moved.get(f, f)
        if a.apply:
            before = (repo / new_path).read_text(encoding='utf-8')
        else:
            before = changes[f].decode('utf-8') if f in changes else (repo / f).read_text(encoding='utf-8')
        if not any(h in before for h in hints):
            continue
        after, notes = rewrite_symbols(before, new_path, names, gone)
        for note in notes:
            print(note)
        if after != before:
            changes[f] = after.encode('utf-8')
            if a.apply:
                Path(new_path).write_text(after, encoding='utf-8', newline='')
    for old in sorted(changes):
        new = moved.get(old, old)
        pin = PINNED_SOURCES.get(new[len(PHYSICS) + 1:]) if new.startswith(PHYSICS + '/') else None
        print(f'REWRITE {old}' + (f' -> {new}' if new != old else '') + (f'  PINNED: update {pin}' if pin else ''))
        if a.verbose:
            before = git(repo, 'show', f'HEAD:{old}') if a.apply else (repo / old).read_text(encoding='utf-8')
            sys.stdout.writelines(difflib.unified_diff(before.splitlines(True),
                                                       changes[old].decode('utf-8', 'replace').splitlines(True),
                                                       old, new, n=0))
    if a.apply and moves:
        write_record(record, moves, repo / RECORD)
    if a.apply and a.commit_moves and moves:
        # git mv staged the renames with their old bytes; the rewrites are only in the working tree.
        for new in created:
            git(repo, 'add', f'{PHYSICS}/{new}')
        git(repo, 'commit', '-q', '-m', 'physics layout: move files (no content change)\n\n'
            'Generated by tools/dev/physics_layout_rewrite.py --apply --commit-moves; the reference rewrites follow '
            'in the next commit.')
        print('committed the renames; the rewrites are in the working tree (git add -A && git commit)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
