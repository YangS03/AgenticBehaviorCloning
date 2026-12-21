"""Physics layout ratchet (plan: backends / effects / core / coupling under src/ars/world/physics).

1. No new top-level file or folder in world/physics (TARGET). LEGACY lists old entries while a move is open (a listed
   entry that no longer exists fails as stale: delete it here); it is empty since the layout move (L2).
2. Static import edges include lazy imports. ALLOWED lists existing violations and fails on stale entries.
3. Only particle composition may import or access the registry adapter.
4. LOADERS lists reviewed uses of code loader names.
5. Backend code names no effect: no string constant (docstrings aside) under backends/ holds an effects module path
   or equals the name of an effect module (effects/<X>/<name> or effects/common/<name>), so a backend cannot reach an
   effect by a computed import or a lookup by name either.

Kinds (plan section 5): a backend (backends/<X>/, engine core only: mujoco, vbd, nedo, fba, uipc, superdex, mpm, pbf),
an effect of one backend (effects/<X>/, an effect only that backend runs), a common effect (effects/common/, a
backend-agnostic hook), the composition root (core/registry.py, core/assembly.py: may import anything; it hands each
backend its effects through the backend's extension points), a coupler (a pairwise scheme under coupling/<name>/: may
import backends) and neutral code (core/, coupling/*.py interfaces, probes, control, manipulation).
Backends never import each other (pbf and mpm included), nor the root, couplers or any effect. effects/<X> import only
backends/<X>, effects/<X>, core/ and coupling/*.py; effects/common imports no backend and no backend's effects. Neutral
code never imports a backend, coupler or effect; couplers and effects never import the root; couplers never import
effects. Cross-backend interaction goes through base.contracts and coupling/.
"""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[2]
PHYSICS = 'src/ars/world/physics'

TARGET = {'__init__.py', 'README.md', 'INTERFACES.md', 'core', 'backends', 'effects', 'coupling', 'control', 'probes',
          'manipulation'}
LEGACY = set()

# Forbidden edges still in the tree (src -> dst, paths below world/physics), each with the step that removes it.
# V1 V2 V3 V5 V7 V8 were fixed in L1, V4 (WrenchFeed out of host/feedback.py into coupling/wrench_feed.py) by the
# wrench feed; RewriteTable.test_moved_symbols covers its old names.
ALLOWED = set()

BACKENDS = ('mujoco', 'vbd', 'nedo', 'fba', 'uipc', 'superdex', 'mpm', 'pbf')
ROOTS = {'core/registry.py', 'core/assembly.py'}
# The particle solver lookup and the only file that may reach it.
PARTICLE_REGISTRY = {'core/particles/registry.py'}
# Reviewed particle solvers (id, module, class): particles/registry.py's table must equal this set, and the ids the
# solver contracts (base.contracts.solvers.PARTICLE_SOLVERS). A new particle backend is one reviewed line here.
PARTICLE_SOLVERS = {('pbf', 'ars.world.physics.backends.pbf.solver', 'SolverPBF'),
                    ('mpm', 'ars.world.physics.backends.mpm.solver', 'SolverPlasticMPM')}
PARTICLE_COMPOSITION = {'core/particles/coupling.py'}
# Reviewed code loaders ("world/physics/file:function").
LOADERS = {
    'world/physics/core/particles/registry.py:adapter': 'loads the reviewed particle solver classes',
    'world/physics/backends/mujoco/mjwarp_multiccd.py:install': 'runs a pinned, patched copy of one MuJoCo-Warp function',
    'world/physics/backends/mujoco/mjwarp_flex_bending.py:install': 'runs a pinned, patched copy of one MuJoCo-Warp function',
    'world/physics/backends/vbd/history_patch.py:verify': 'compiles patched Newton VBD code for inspection',
    'world/physics/effects/common/scene_rules/behavior.py:load_script': 'object behaviour scripts: runs the hashed script bytes',
    'world/physics/core/pins.py:methods_pinned': 'hashes the compiled code of pinned sources',
    'world/physics/core/execution/execution.py:Execution._after_torch': 'reads torch only if the process already imported it',
}
LOADER_NAMES = {'importlib', '__import__', 'runpy', 'exec', 'compile', 'spec_from_file_location',
                'module_from_spec', 'exec_module', 'pkgutil.resolve_name', 'sys.modules'}
FORBIDDEN = {  # source kind -> target kinds it may not import (backend and effect owners are checked by name)
    'backend': {'root', 'coupler', 'effect'},
    'neutral': {'backend', 'coupler', 'effect'},
    'effect': {'root', 'coupler'},
    'coupler': {'root', 'effect'},
    'root': set(),
}


def kind(rel):
    """(kind, owner) of a path below world/physics: the backend of a backend file or of an effect of one backend,
    None for a common effect and the other kinds."""
    parts = rel.split('/')
    if parts[0] == 'backends' and len(parts) >= 3:
        return 'backend', parts[1]
    if parts[0] == 'effects' and len(parts) >= 3:
        return 'effect', None if parts[1] == 'common' else parts[1]
    if rel in ROOTS:
        return 'root', None
    if parts[0] == 'coupling' and len(parts) >= 3:
        return 'coupler', None
    return 'neutral', None


def _module_file(base, parts):
    """The file (relative to world/physics) of a dotted module below ars.world.physics, or None."""
    for k in range(len(parts), -1, -1):
        stem = base.joinpath(*parts[:k])
        if (stem.parent / (stem.name + '.py')).is_file() and k:
            return '/'.join(parts[:k]) + '.py'
        if (stem / '__init__.py').is_file():
            return '/'.join([*parts[:k], '__init__.py'])
    return None


def _package(rel):
    return ['ars', 'world', 'physics', *rel.split('/')[:-1]]


def _scopes(tree):
    """{node: enclosing function or class qualname ("" at module level)}."""
    scope_of = {}

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = f'{scope}.{child.name}' if scope else child.name
            scope_of[child] = inner
            visit(child, inner)
    visit(tree, '')
    return scope_of


def _module_names(tree):
    """Recognise registry references copied to local names, including annotated assignments."""
    registry = {'registry'}
    sys_names = {'sys'}
    copies = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name.split('.')[-1] == 'registry' and alias.asname:
                    registry.add(alias.asname)
                if isinstance(node, ast.Import) and alias.name == 'sys':
                    sys_names.add(alias.asname or 'sys')
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            source = getattr(node.value, 'id', getattr(node.value, 'attr', None))
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            copies.extend((t.id, source) for t in targets if isinstance(t, ast.Name))
    while added := {name for name, source in copies if source in registry} - registry:
        registry.update(added)
    return registry, sys_names


def scan(repo):
    """Return static physics import edges and unreviewed loader or adapter uses."""
    base = Path(repo) / PHYSICS
    edges, issues = set(), []
    for path in sorted(base.rglob('*.py')):
        rel = path.relative_to(base).as_posix()
        package = _package(rel)
        tree = ast.parse(path.read_text(encoding='utf-8'))
        scope_of = _scopes(tree)
        registry_names, sys_names = _module_names(tree)
        targets = []
        # Package version reads do not load code.
        metadata = {n.value for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == 'metadata'
                    and isinstance(n.value, ast.Name) and n.value.id == 'importlib'}
        for node in ast.walk(tree):
            name = None
            adapter = False
            if isinstance(node, ast.Import):
                targets.extend(a.name.split('.') for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module.split('.') if node.module else []
                if node.level:
                    module = package[:len(package) - node.level + 1] + module
                targets.extend(module + [a.name] for a in node.names)
                if module[:3] == ['ars', 'world', 'physics'] and '/'.join(module[3:]) + '.py' in PARTICLE_REGISTRY:
                    adapter = any(a.name == 'adapter' for a in node.names)
                if node.module in ('sys', 'pkgutil'):
                    name = next((f'{node.module}.{a.name}' for a in node.names
                                 if f'{node.module}.{a.name}' in LOADER_NAMES), None)
                elif node.module != 'importlib.metadata' and module:
                    name = module[0]
            elif isinstance(node, ast.alias) and node.name != 'importlib.metadata':
                name = node.name.split('.')[0]
            elif isinstance(node, ast.Name) and node not in metadata:
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
                owner = getattr(node.value, 'id', getattr(node.value, 'attr', None))
                adapter = owner in registry_names and name == 'adapter'
                if owner in sys_names and name == 'modules':
                    owner = 'sys'
                if f'{owner}.{name}' in LOADER_NAMES:
                    name = f'{owner}.{name}'
            if adapter and rel not in PARTICLE_COMPOSITION:
                issues.append(f'{PHYSICS}/{rel}:{node.lineno}: registry adapter is for particle composition only')
            if name in LOADER_NAMES and f'world/physics/{rel}:{scope_of[node]}' not in LOADERS:
                issues.append(f'{PHYSICS}/{rel}:{node.lineno}: review {name} in LOADERS')
        for target in targets:
            if target[:3] != ['ars', 'world', 'physics']:
                continue
            dst = _module_file(base, target[3:])
            if dst and dst != rel:
                edges.add((rel, dst))
    return edges, issues


def import_edges(repo):
    return scan(repo)[0]


def forbidden(edge):
    (src, dst), (sk, sname), (dk, dname) = edge, kind(edge[0]), kind(edge[1])
    if dk in FORBIDDEN[sk]:
        return True
    if sk == dk == 'backend':
        return sname != dname
    if sk == 'effect':
        if dk in ('backend', 'effect'):  # effects/<X>: its own backend and effects; effects/common: common only
            return dname != sname or (dk == 'backend' and sname is None)
        # neutral code: effects/<X> may reach only core/ and the coupling/*.py interfaces
        return sname is not None and not (dst.startswith('core/') or (dst.startswith('coupling/')
                                                                       and dst.count('/') == 1))
    return False


def effect_names(repo):
    """Names of the effect modules and packages (effects/<X>/<name>, effects/common/<name>)."""
    base = Path(repo) / PHYSICS / 'effects'
    if not base.is_dir():
        return set()
    return {p.stem for owner in base.iterdir() if owner.is_dir() for p in owner.iterdir()
            if p.name not in ('__init__.py', '__pycache__') and (p.suffix == '.py' or p.is_dir())}


def backend_strings(repo):
    """Issues for string constants in backend code that name an effect module (docstrings are prose: skipped)."""
    base = Path(repo) / PHYSICS
    names = effect_names(repo)
    issues = []
    for path in sorted((base / 'backends').rglob('*.py')) if (base / 'backends').is_dir() else ():
        tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
        docs = {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        rel = path.relative_to(base).as_posix()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
                    and ('ars.world.physics.effects' in node.value or node.value in names)):
                issues.append(f'{PHYSICS}/{rel}:{node.lineno} names effect {node.value!r}: backends name no effect; '
                              'the composition root hands it over through an extension point')
    return issues


def check_layout(repo, allowed=ALLOWED, legacy=LEGACY):
    base = Path(repo) / PHYSICS
    issues = []
    present = {p.name for p in base.iterdir() if p.name != '__pycache__'}
    issues += [f'{PHYSICS}/{n}: new top-level entry; put it in the backend, effect, core or coupling folder it belongs '
               'to (plan section 2)' for n in sorted(present - TARGET - legacy)]
    issues += [f'{PHYSICS}/{n}: listed in LEGACY but gone; remove it from tests/unit/test_physics_layout.py'
               for n in sorted(legacy - present)]
    if (base / 'backends').is_dir():  # code only: backends/README.md may describe them
        issues += [f'{PHYSICS}/backends/{p.name}: one folder per backend' for p in (base / 'backends').iterdir()
                   if p.is_file() and p.suffix == '.py' and p.name != '__init__.py']
        issues += [f'{PHYSICS}/backends/{p.name}: not a backend of BACKENDS' for p in (base / 'backends').iterdir()
                   if p.is_dir() and p.name != '__pycache__' and p.name not in BACKENDS]
    if (base / 'effects').is_dir():
        issues += [f'{PHYSICS}/effects/{p.name}: effects live in effects/<backend>/ or effects/common/'
                   for p in (base / 'effects').iterdir() if p.name != '__pycache__' and (
                       (p.is_file() and p.suffix == '.py' and p.name != '__init__.py')
                       or (p.is_dir() and p.name not in (*BACKENDS, 'common')))]
    edges, scan_issues = scan(repo)
    issues += scan_issues
    edges = {e for e in edges if forbidden(e)}
    issues += [f'{PHYSICS}/{s} imports {d}: {kind(s)[0]} {kind(s)[1] or ""} -> {kind(d)[0]} {kind(d)[1] or ""} is '
               'forbidden; go through base.contracts or coupling/' for s, d in sorted(edges - allowed)]
    issues += [f'stale ALLOWED entry {s} -> {d}: the edge is gone, delete it' for s, d in sorted(allowed - edges)]
    issues += backend_strings(repo)
    return issues


class PhysicsLayout(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def write(self, rel, code=''):
        path = self.root / PHYSICS / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding='utf-8')

    def test_current_tree(self):
        self.assertEqual(check_layout(ROOT), [])

    def test_allowed_edges_are_forbidden_edges(self):
        self.assertEqual([e for e in ALLOWED if not forbidden(e)], [])

    def test_new_top_level_entry_and_stale_legacy(self):
        self.write('__init__.py')
        self.write('fba/__init__.py')
        self.write('particle_surface.py')
        issues = check_layout(self.root, allowed=set(), legacy={'fba', 'host'})
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('particle_surface.py: new top-level entry', issues[0])
        self.assertIn('host: listed in LEGACY but gone', issues[1])

    def test_backend_strings(self):
        self.write('effects/mujoco/adhesion.py')
        self.write('effects/common/cutting/__init__.py')
        self.write('backends/mujoco/checkpoint.py', '"""Pins adhesion (prose)."""\n'
                   "OWNERS = {'adhesion': 1}\n"
                   "def load():\n    '''cutting is prose too.'''\n"
                   "    return __import__('ars.world.physics.effects.mujoco.adhesion')\n"
                   "KEY = 'cutting'\nOK = 'adhesion_like'\n")
        issues = backend_strings(self.root)
        self.assertEqual(len(issues), 3, issues)
        self.assertTrue(any("checkpoint.py:2 names effect 'adhesion'" in i for i in issues), issues)
        self.assertTrue(any("names effect 'ars.world.physics.effects.mujoco.adhesion'" in i for i in issues), issues)
        self.assertTrue(any("names effect 'cutting'" in i for i in issues), issues)

    def test_backend_edges(self):
        for rel in ('__init__.py', 'backends/__init__.py', 'backends/pbf/__init__.py', 'backends/mpm/__init__.py',
                    'core/__init__.py', 'core/particles/__init__.py', 'core/particles/measures.py',
                    'core/assembly.py', 'coupling/__init__.py', 'coupling/wrench_feed.py'):
            self.write(rel)
        self.write('backends/mpm/solver.py', 'X = 1\n')
        self.write('backends/pbf/solver.py', 'from ars.world.physics.core.particles.measures import M\n'
                   'from ars.world.physics.coupling.wrench_feed import WrenchFeed\n'
                   'def f():\n    from ars.world.physics.backends.mpm import solver\n')
        self.write('core/particles/registry.py', 'from ars.world.physics.backends.pbf.solver import P\n')
        self.write('core/assembly.py', 'from ars.world.physics.backends.pbf import solver\n')
        issues = check_layout(self.root, allowed={('x.py', 'y.py')}, legacy=set())
        self.assertEqual(len(issues), 3, issues)
        self.assertIn('backends/pbf/solver.py imports backends/mpm/solver.py: backend pbf -> backend mpm', issues[0])
        self.assertIn('core/particles/registry.py imports backends/pbf/solver.py: neutral', issues[1])
        self.assertIn('stale ALLOWED entry x.py -> y.py', issues[2])

    def test_adapter(self):
        self.write('core/particles/coupling.py', 'from .registry import adapter')
        self.write('backends/pbf/solver.py', 'from ...core.particles.registry import adapter as load\n'
                   'registry.adapter("mpm")\nars.world.physics.core.particles.registry.adapter("mpm")\nself.adapter')
        issues = scan(self.root)[1]
        self.assertEqual(len(issues), 3, issues)
        self.assertTrue(all('solver.py' in issue and 'registry adapter' in issue for issue in issues))

    def test_particle_solvers_reviewed(self):
        from ars.base.contracts.solvers import PARTICLE_SOLVERS as contract
        from ars.world.physics.core.particles import registry
        self.assertEqual(set(registry._CLASSES), PARTICLE_SOLVERS)
        self.assertEqual({sid for sid, _, _ in PARTICLE_SOLVERS}, set(contract))
        self.assertEqual(dict(registry.SOLVERS), {sid: f'{m}:{c}' for sid, m, c in PARTICLE_SOLVERS})

    def test_annotated_registry_alias(self):
        self.write('backends/pbf/solver.py', 'from ...core.particles import registry as reg\nr: ModuleType = reg\n'
                   'r.adapter("mpm")')
        issues = scan(self.root)[1]
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('registry adapter', issues[0])

    def test_loaders(self):
        self.write('core/load.py', 'def load():\n    from sys import modules\n    from runpy import run_path\n'
                   '    import importlib as lib\n    pkgutil.resolve_name, sys.modules, __import__, exec, compile\n'
                   '    lib.spec_from_file_location, lib.module_from_spec, loader.exec_module')
        issues = scan(self.root)[1]
        self.assertEqual({i.split()[-3] for i in issues}, LOADER_NAMES)
        self.assertIn('core/load.py:2: review sys.modules', '\n'.join(issues))
        self.assertIn('core/load.py:3: review runpy', '\n'.join(issues))
        with unittest.mock.patch.dict(LOADERS, {'world/physics/core/load.py:load': 'test'}):
            self.assertEqual(scan(self.root)[1], [])

    def test_kinds(self):
        """Replaces test_legacy_kinds (renamed on purpose in the L2 layout): L2 moved every module that test named
        (particles/solvers/pbf.py, cloth/uipc_embroidery.py, solvers/assembly.py, stages/filled.py, ...) and LEGACY
        is empty, so the same kind() classification is checked at the paths those modules now have."""
        self.assertEqual(kind('backends/pbf/solver.py'), ('backend', 'pbf'))
        self.assertEqual(kind('backends/uipc/cloth.py'), ('backend', 'uipc'))
        self.assertEqual(kind('effects/uipc/stitching.py'), ('effect', 'uipc'))
        self.assertEqual(kind('effects/common/scene_rules/behavior.py'), ('effect', None))
        self.assertEqual(kind('effects/__init__.py'), ('neutral', None))
        self.assertEqual(kind('probes/cloth/observation.py'), ('neutral', None))
        self.assertEqual(kind('core/assembly.py'), ('root', None))
        self.assertEqual(kind('core/particles/coupling.py'), ('neutral', None))
        self.assertEqual(kind('coupling/wrench_feed.py'), ('neutral', None))
        self.assertEqual(kind('coupling/one_way/net_force.py'), ('coupler', None))
        self.assertEqual(kind('coupling/filled/coupler.py'), ('coupler', None))

    def test_effect_edges(self):
        # Plan section 5: effects/<X> -> backends/<X>, effects/<X>, core/, coupling/*.py; effects/common -> no backend;
        # backends -> no effect.
        ok = [('effects/uipc/bags.py', 'backends/uipc/proxies.py'), ('effects/uipc/films.py', 'effects/uipc/cohesive.py'),
              ('effects/mujoco/surface_contact.py', 'core/builders/surface_materials.py'),
              ('effects/uipc/stitching.py', 'coupling/wrench_feed.py'),
              ('effects/common/cutting/effect.py', 'probes/contact_forces.py'),
              ('effects/common/wiping/wiping.py', 'core/execution/model_writes.py'),
              ('core/registry.py', 'effects/uipc/bags.py'), ('core/assembly.py', 'backends/mujoco/bvh.py')]
        bad = [('backends/uipc/cloth.py', 'effects/uipc/bags.py'), ('backends/mujoco/checkpoint.py', 'effects/common/x.py'),
               ('effects/uipc/bags.py', 'backends/mujoco/bvh.py'), ('effects/uipc/bags.py', 'effects/fba/plasticity.py'),
               ('effects/uipc/bags.py', 'effects/common/wiping/wiping.py'), ('effects/uipc/bags.py', 'probes/inspection.py'),
               ('effects/uipc/bags.py', 'coupling/one_way/coupling.py'), ('effects/common/wiping/wiping.py', 'backends/uipc/cloth.py'),
               ('effects/common/wiping/wiping.py', 'effects/uipc/bags.py'), ('effects/fba/plasticity.py', 'core/registry.py'),
               ('core/execution/execution.py', 'effects/common/roller_axes.py')]
        self.assertEqual([e for e in ok if forbidden(e)], [])
        self.assertEqual([e for e in bad if not forbidden(e)], [])

    def test_effect_folders(self):
        for rel in ('__init__.py', 'effects/__init__.py', 'effects/common/__init__.py', 'effects/uipc/__init__.py',
                    'effects/stray.py', 'effects/wiping/__init__.py', 'backends/__init__.py', 'backends/genesis/__init__.py'):
            self.write(rel)
        issues = check_layout(self.root, allowed=set(), legacy=set())
        self.assertEqual(len(issues), 3, issues)
        self.assertIn('backends/genesis: not a backend', issues[0])
        self.assertIn('effects/stray.py: effects live in', ' '.join(issues))
        self.assertIn('effects/wiping: effects live in', ' '.join(issues))


def load_rewrite():
    spec = importlib.util.spec_from_file_location('physics_layout_rewrite', ROOT / 'tools/dev/physics_layout_rewrite.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RewriteTable(unittest.TestCase):
    """tools/dev/physics_layout_rewrite.py: the move table and the reference rewrites other branches run."""
    def setUp(self):
        self.t = load_rewrite()

    def test_map(self):
        m = self.t.map_rel
        self.assertEqual(m('solvers/nedo.py'), 'backends/nedo/solver.py')
        self.assertEqual(m('particles/solvers/pbf.py'), 'backends/pbf/solver.py')
        self.assertEqual(m('particles/reaction.py'), 'core/particles/reaction.py')
        self.assertEqual(m('cloth/crease.py'), 'effects/uipc/crease.py')
        self.assertEqual(m('cloth/uipc_proxies.py'), 'backends/uipc/proxies.py')
        self.assertEqual(m('cloth/zipper.py'), 'effects/uipc/zipper.py')  # a new cloth file is an effect
        self.assertEqual(m('solvers/mujoco/adhesion.py'), 'effects/mujoco/adhesion.py')
        self.assertEqual(m('fba/integration/plasticity.py'), 'effects/fba/plasticity.py')
        self.assertEqual(m('stages/fits.py'), 'effects/common/scene_rules/fits.py')
        self.assertEqual(m('fba/kernels/core.py'), 'backends/fba/kernels/core.py')
        self.assertIs(m('solvers/new_backend.py'), self.t.NO_RULE)
        self.assertIsNone(m('probes/inspection.py'))
        self.assertIsNone(m('backends/pbf/solver.py'))
        targets = [v for v in self.t.FILES.values() if v] + [f'{v}/x.py' for v in self.t.DIRS.values()]
        self.assertEqual([v for v in targets if m(v) is not None], [], 'a target is itself an old path')

    def test_rows(self):
        P = self.t.PHYSICS
        files = {f'{P}/__init__.py', f'{P}/solvers/__init__.py', f'{P}/solvers/assembly.py', f'{P}/cloth/crease.py',
                 f'{P}/particles/solvers/pbf.py', f'{P}/particles/solvers/odd.py', f'{P}/probes/x.py'}
        moves, deletes, created, unknown = self.t.rows(files)
        self.assertEqual(moves, {'cloth/crease.py': 'effects/uipc/crease.py', 'particles/solvers/pbf.py':
                                 'backends/pbf/solver.py', 'solvers/assembly.py': 'core/assembly.py'})
        self.assertEqual(deletes, ['solvers/__init__.py'])
        self.assertEqual(sorted(created), ['backends/__init__.py', 'backends/pbf/__init__.py', 'core/__init__.py',
                                           'effects/__init__.py', 'effects/uipc/__init__.py'])
        self.assertEqual(unknown, ['particles/solvers/odd.py'])

    def test_record_drives_later_rewrites(self):
        P = self.t.PHYSICS
        record = {'cloth/uipc.py': 'backends/uipc/cloth.py', 'registry.py': 'core/registry.py',
                  'solvers/nedo.py': 'backends/nedo/solver.py'}
        files = {f'{P}/backends/uipc/cloth.py', f'{P}/core/registry.py', f'{P}/cloth/uipc_embroidery.py'}
        moves = self.t.rows(files)[0]
        self.assertEqual(moves, {'cloth/uipc_embroidery.py': 'effects/uipc/stitching.py'})
        # nedo.py is gone on both sides (deleted later): no reference row
        self.assertEqual(self.t.refs(record, files, moves), {'cloth/uipc.py': 'backends/uipc/cloth.py',
                                                             'registry.py': 'core/registry.py'})
        self.assertEqual(self.t.refs(record, {f'{P}/core/registry.py'}, {}), {'registry.py': 'core/registry.py'})

    def test_reference_only_names(self):
        sys.path.insert(0, str(ROOT / 'tools/dev'))
        import move_modules
        P = self.t.PHYSICS
        files = {f'{P}/backends/uipc/cloth.py', f'{P}/backends/uipc/__init__.py', f'{P}/probes/x.py'}
        names = move_modules.Names({}, files, {f'{P}/cloth/uipc.py': f'{P}/backends/uipc/cloth.py',
                                              f'{P}/cloth/__init__.py': f'{P}/backends/uipc/__init__.py'})
        self.assertEqual(names.text('from ars.world.physics.cloth.uipc import UipcCloth'),
                         'from ars.world.physics.backends.uipc.cloth import UipcCloth')
        self.assertEqual(names.text('see src/ars/world/physics/cloth/uipc.py'),
                         'see src/ars/world/physics/backends/uipc/cloth.py')

    def test_stale_relative_import_after_the_move(self):
        # A branch merged after the move keeps its old hunk `from ..geometry import colliders` in pbf, now at
        # backends/pbf/solver.py: it is resolved at the old place; an import already right at the new place stays.
        sys.path.insert(0, str(ROOT / 'tools/dev'))
        import move_modules
        P = self.t.PHYSICS
        refs = {f'{P}/particles/solvers/pbf.py': f'{P}/backends/pbf/solver.py',
                f'{P}/particles/geometry.py': f'{P}/core/particles/geometry.py',
                f'{P}/particles/__init__.py': f'{P}/core/particles/__init__.py'}
        files = set(refs.values()) | {f'{P}/backends/pbf/__init__.py', f'{P}/backends/__init__.py',
                                      f'{P}/core/__init__.py', f'{P}/core/particles/measures.py', f'{P}/core/particles/reaction.py'}  # reaction: new on the branch
        names = move_modules.Names({}, files, refs)
        pbf = f'{P}/backends/pbf/solver.py'
        for line, expect in (('from .. import geometry as g', 'from ...core.particles import geometry as g'),
                             ('from .. import measures', 'from ...core.particles import measures'),
                             ('from ..geometry import colliders', 'from ...core.particles.geometry import colliders'),
                             ('from ..reaction import SLOTS', 'from ...core.particles.reaction import SLOTS'),
                             ('from ...core.particles.geometry import colliders',
                              'from ...core.particles.geometry import colliders')):
            node = ast.parse(line).body[0]
            self.assertEqual(move_modules.from_import(node, pbf, pbf, names, line), expect)

    def test_short_paths(self):
        known = {'solvers/assembly.py', 'solvers/mujoco/static_positions.py', 'particles/__init__.py'}
        s = lambda text: self.t.short_paths(text, known)
        self.assertEqual(s('`static_positions=physics.solvers.mujoco.static_positions.StaticPositions`, '
                           'world.physics.solvers.assembly, physics.particles, physics.solvers.other'),
                         '`static_positions=physics.backends.mujoco.static_positions.StaticPositions`, '
                         'world.physics.solvers.assembly, physics.core.particles, physics.solvers.other')
        self.assertEqual(s('`physics/solvers/assembly.py` (`make_solver`), [`physics/solvers/mujoco/`]'),
                         '`physics/core/assembly.py` (`make_solver`), [`physics/backends/mujoco/`]')
        self.assertEqual(s('physics/particles. and physics/probes/x.py, physics/README.md'),
                         'physics/core/particles. and physics/probes/x.py, physics/README.md')
        self.assertEqual(s('`physics/stages/` (behavior) `world/physics/solvers/mujoco`'),
                         '`physics/effects/common/scene_rules/` (behavior) `world/physics/backends/mujoco`')
        self.assertEqual(s('src/ars/world/physics/registry.py examples/physics/registry.py'),
                         'src/ars/world/physics/registry.py examples/physics/registry.py')

    def test_moved_symbols(self):
        # V4: WrenchFeed and add_body_wrench left host/feedback.py (which stays, with WrenchAccumulator) for
        # coupling/wrench_feed.py; particles/reaction.py was removed.
        P = self.t.PHYSICS
        root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        sources = {'host/feedback.py': 'from x import compose_pose\nclass WrenchAccumulator: pass\n',
                   'coupling/wrench_feed.py': 'class WrenchFeed: pass\n'}
        for rel, code in sources.items():
            (root / P / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / P / rel).write_text(code, encoding='utf-8')
        files = {f'{P}/{rel}' for rel in sources}
        names, gone = self.t.symbol_table(root, files)
        new = 'ars.world.physics.coupling.wrench_feed'
        moved = {'WrenchFeed': new, 'add_body_wrench': new}
        self.assertEqual(names, {'ars.world.physics.host.feedback': moved,
                                 'ars.world.physics.backends.superdex.feedback': moved})
        self.assertEqual(set(gone), {'ars.world.physics.particles.reaction', 'ars.world.physics.core.particles.reaction'})
        r = lambda text, path=f'{P}/host/stage.py': self.t.rewrite_symbols(text, path, names, gone)[0]
        self.assertEqual(r('from ars.world.physics.host.feedback import WrenchAccumulator,WrenchFeed,compose\nx = 1\n'),
                         'from ars.world.physics.host.feedback import WrenchAccumulator, compose\n'
                         f'from {new} import WrenchFeed\nx = 1\n')
        self.assertEqual(r('def f():\n    if x:\n        from ars.world.physics.host.feedback import add_body_wrench  # k\n'),
                         f'def f():\n    if x:\n        from {new} import add_body_wrench  # k\n')
        self.assertEqual(r('import numpy as np;from ars.world.physics.host.feedback import compose, WrenchFeed as F\n'),
                         'import numpy as np;from ars.world.physics.host.feedback import compose; '
                         f'from {new} import WrenchFeed as F\n')
        self.assertEqual(r('from .feedback import (compose,\n    WrenchFeed)\n', f'{P}/backends/superdex/stage.py'),
                         f'from .feedback import compose\nfrom {new} import WrenchFeed\n')
        self.assertEqual(r("patch('ars.world.physics.host.feedback.WrenchFeed'); 'ars.world.physics.host.feedback:WrenchFeed'"
                           " ars.world.physics.host.feedback.WrenchAccumulator"),
                         f"patch('{new}.WrenchFeed'); '{new}:WrenchFeed' ars.world.physics.host.feedback.WrenchAccumulator")
        text, notes = self.t.rewrite_symbols('from ..reaction import SLOTS\n', f'{P}/particles/solvers/pbf.py', names, gone)
        self.assertEqual(text, 'from ..reaction import SLOTS\n')
        self.assertIn('GONE', notes[0])
        # --apply reads the table after the files moved: host/feedback.py is at backends/superdex/feedback.py.
        (root / P / 'backends/superdex').mkdir(parents=True)
        (root / P / 'host/feedback.py').rename(root / P / 'backends/superdex/feedback.py')
        self.assertEqual(self.t.symbol_table(root, {f'{P}/backends/superdex/feedback.py',
                                                    f'{P}/coupling/wrench_feed.py'}), (names, gone))
        (root / P / 'backends/superdex/feedback.py').rename(root / P / 'host/feedback.py')
        # A branch that has not taken the move yet (host/feedback.py still defines WrenchFeed): nothing to rewrite.
        (root / P / 'host/feedback.py').write_text('class WrenchFeed: pass\n', encoding='utf-8')
        self.assertEqual(self.t.symbol_table(root, files)[0]['ars.world.physics.host.feedback'],
                         {'add_body_wrench': new})

    def test_slice_registered(self):
        source = (ROOT / 'tools/dev/move_modules.py').read_text(encoding='utf-8')
        self.assertIn(f'"{self.t.SLICE}": ("world/physics/",)', source)

if __name__ == '__main__':
    unittest.main()
