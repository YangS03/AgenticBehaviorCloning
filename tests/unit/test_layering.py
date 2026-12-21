"""Layer check (docs/architecture/layers.md) and the layering refactor comparison tool."""
import argparse
import hashlib
import importlib.util
import json
import os
import posixpath
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from ars.front.cli.dev import (LAYER_EXCEPTIONS, SEAM_ALLOWLIST, SEAM_RULES, STRING_EXCEPTIONS, check_flat_files, check_index_eol,
                     check_seams, check_shims, check_source, check_strings, check_top_level, seam_allowlist, seam_sites,
                     update_seams, write_seam_allowlist)

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools/dev/compare_test_results.py'


def pinned_checkout_inputs():
    """Resolve repository inputs of pack, provenance, scene and task byte checks."""
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().rstrip('\0').split('\0')
    tracked = set(files)
    expected = {}
    # _mujoco_sources verifies these two in-repository solver implementations.
    paths = {'src/ars/world/physics/effects/mujoco/adhesion.py', 'src/ars/world/physics/backends/mujoco/bvh.py',
             'tests/fixtures/camera-rig.json', 'tests/fixtures/camera-commands.json'}
    procedural = {posixpath.dirname(name) for name in files if name.endswith('/procedural.json')}

    def include(directory, names):
        # names: a list, or {name: sha256} whose working-tree digests are checked too
        for name in names:
            path = posixpath.normpath(posixpath.join(directory, name))
            if path in tracked:
                paths.add(path)
                if isinstance(names, dict):
                    expected[path] = names[name]

    for name in files:
        directory, _, basename = name.rpartition('/')
        if any(parent.as_posix() in procedural for parent in Path(name).parents):
            paths.add(name)  # test_committed_procedural_packs_regenerate_identically compares every byte
        if basename in {'manifest.json', 'provenance.json'}:
            record = json.loads((ROOT / name).read_bytes())
            if 'semantics_sha256' in record or ('definition' in record and 'sha256' in record):
                paths.add(name)
                field, sha = ('semantics', 'semantics_sha256') if 'semantics_sha256' in record else ('definition', 'sha256')
                target = posixpath.normpath(posixpath.join(directory, record[field]))
                paths.add(target)
                expected[target] = record[sha]
            if basename == 'provenance.json':
                include(directory, record.get('files', {}))
                include(directory, record.get('raw_sha256', {}))
                include(directory + '/original', record.get('original_files', {}))
                for row in record.get('upstream_files', []):
                    if 'local' in row:
                        include(directory, {row['local']: row['sha256']})
                for ref in record.get('references', []):
                    include(posixpath.join(directory, ref['path']), ref['files'])
        if name.startswith('src/ars/agent_workflows_verified/') and name.endswith('.md'):  # the agent text
            paths.add(name)

    # Scene and task paths are relative to the declaring file, including fixture packs.
    records = subprocess.check_output(['git', 'grep', '-IlzE', '"(pack|scene)_sha256"', '--', '*.json'], cwd=ROOT)
    for name in records.decode().rstrip('\0').split('\0'):
        record = json.loads((ROOT / name).read_bytes())
        if isinstance(record, dict):
            directory = posixpath.dirname(name)
            if isinstance(record.get('scene'), str) and 'scene_sha256' in record:
                include(directory, [record['scene']])
            for key in ('robots', 'objects'):
                rows = record.get(key)
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict) and 'pack_sha256' in row and isinstance(row.get('pack'), str):
                            include(directory, [row['pack']])
    return paths, expected





class LayerCheck(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def write(self, name, code):
        path = self.root / 'src/ars' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding='utf-8')

    def test_current_tree_passes_with_listed_exceptions(self):
        used, strings = [], []
        self.assertEqual(check_source(ROOT, exceptions_used=used), [])
        self.assertEqual(len(used), len(LAYER_EXCEPTIONS))
        self.assertEqual(check_top_level(ROOT), [])
        self.assertEqual(check_flat_files(ROOT), [])
        self.assertEqual(check_shims(ROOT), [])
        self.assertEqual(check_strings(ROOT, exceptions_used=strings), [])
        self.assertEqual(len(strings), len(STRING_EXCEPTIONS))

    def test_pack_and_instruction_checkout_attributes(self):
        paths, expected = pinned_checkout_inputs()
        listed = subprocess.check_output(['git', 'ls-files', '-z', '--', 'content/robots'],
                                         cwd=ROOT).decode().rstrip('\0').split('\0')
        self.assertTrue(any(name.endswith('/manifest.json') for name in listed))
        paths |= set(listed)
        files = ('\0'.join(sorted(paths)) + '\0').encode()
        output = subprocess.check_output(['git', 'check-attr', '--cached', '-z', '--stdin', 'text', 'eol'],
                                         cwd=ROOT, input=files)
        fields = output.decode().split('\0')
        issues = []
        for path, text, eol in zip(fields[::6], fields[2::6], fields[5::6]):
            if text != 'unset' and eol not in {'lf', 'crlf'}:
                with (ROOT / path).open('rb') as stream:
                    if b'\0' not in stream.read(8000):
                        issues.append(f'{path}: missing fixed eol or -text')
        # Git can retain old bytes when a switch introduces rules for unchanged blobs.
        for path, sha in expected.items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != sha:
                issues.append(f'{path}: working-tree digest differs from its manifest or provenance')
        self.assertFalse(issues, '\n'.join(issues))

    def test_index_eol_rejects_crlf_and_mixed_until_renormalized(self):
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        (self.root / '.gitattributes').write_bytes(b'*.json text eol=lf\nraw.json -text\n')
        for name, data in [('crlf.json', b'{}\r\n'), ('mixed.json', b'{}\r\n{}\n'),
                           ('raw.json', b'{}\r\n')]:
            (self.root / name).write_bytes(data)
            blob = subprocess.check_output(['git', '-C', str(self.root), 'hash-object', '-w', '--stdin'],
                                           input=data).decode().strip()
            subprocess.run(['git', '-C', str(self.root), 'update-index', '--add', '--cacheinfo',
                            f'100644,{blob},{name}'], check=True)
        issues = check_index_eol(self.root)
        self.assertEqual([issue.split(':', 1)[0] for issue in issues], ['crlf.json', 'mixed.json'])
        subprocess.run(['git', '-C', str(self.root), 'add', '--renormalize', '.'], check=True)
        self.assertEqual(check_index_eol(self.root), [])
        self.assertEqual((self.root / 'crlf.json').read_bytes(), b'{}\r\n')

    def test_calls_in_annotations_and_class_keywords(self):
        self.write('world/physics/example.py', 'def f() -> tuple(): pass\nclass C(metaclass=__import__("m")): pass')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('example.py:2: dynamic imports require explicit review', issues[0])

    def test_new_reversed_edge_fails(self):
        self.write('base/sim/extra.py', 'import ars.world.physics.backends.fba\n')
        self.write('base/records/extra.py', 'def f():\n    from ars.world.robots import pack\n')
        self.write('base/sim/relative.py', 'from ..robots import pack\nfrom . import extra\n')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 3, issues)
        self.assertTrue(all('reversed layer dependency' in issue for issue in issues), issues)

    def test_allowed_edges_pass(self):
        self.write('world/scene/a.py', 'import ars.world.physics.core.execution.execution\nfrom ars.world.physics import solvers\n')
        self.write('front/cli/main.py', 'from ars.agent_workflows_verified.scene_tools import iteration\nimport ars.front.editor.tiled\n')
        self.write('agent_workflows_verified/w.py', 'from ars.base.contracts.scene.config import SceneConfig\n')
        self.write('world/physics/core/builders/d.py', 'from ars.world.assets.shapes import shell\n')
        self.assertEqual(check_source(self.root), [])

    def test_rank_three_order_is_strict(self):
        self.write('world/physics/a.py', 'from ars.world.robots import tcp\nfrom ars.world.assets.shapes import shell\n')
        self.write('world/robots/b.py', 'from ars.world.assets.geometry import mesh\n')
        self.assertEqual(check_source(self.root), [])
        self.write('world/assets/c.py', 'def f():\n    from ars.world.robots import manager\n')
        self.write('world/robots/d.py', 'def f():\n    from ars.world.physics import inspection\n')
        issues = check_source(self.root)
        self.assertEqual(sum('reversed layer dependency world.assets -> world.robots' in issue for issue in issues), 1, issues)
        self.assertEqual(sum('reversed layer dependency world.robots -> world.physics' in issue for issue in issues), 1,
                         issues)

    def test_equal_rank_and_group_order(self):
        self.write('world/scene/a.py', 'from ars.world.render import cameras\n')  # scene = render: neither imports the other
        self.write('base/__init__.py', '')
        self.write('base/contracts/x.py', 'from ars.world.robots import tcp\n')  # group base < world
        self.write('front/editor/y.py', 'from ars.front.cli import main\n')  # editor < cli inside front
        self.write('app/evaluation/z.py', 'from ars.world.robots import tcp\nfrom ars.base.tasks import definition\n')  # app over world, base
        issues = check_source(self.root)
        self.assertEqual(len(issues), 3, issues)
        for edge, issue in zip(('base.contracts -> world.robots', 'front.editor -> front.cli', 'world.scene -> world.render'),
                               issues):  # files in path order
            self.assertIn(edge, issue)

    def test_only_cli_imports_agent_workflows(self):
        self.write('front/cli/main.py', 'from ars.agent_workflows_verified.scene_tools import iteration\n')
        self.write('front/agent_terminal/a.py', 'from ars.agent_workflows_verified import x\n')
        self.write('agent_workflows_verified/w.py', 'from ars.base.project import loading\n')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('agent_workflows_verified -> base.project', issues[0])  # files in path order
        self.assertIn('front.agent_terminal -> agent_workflows_verified', issues[1])

    def test_base_process_is_stdlib_only(self):
        self.write('agent_workflows_verified/w.py', 'from ars.base.process.watched import watched_run\n')
        self.write('world/assets/a.py', 'from ars.base.process import watched\n')
        self.assertEqual(check_source(self.root), [])
        self.write('base/process/x.py', 'from ars.base.contracts import validate\nimport numpy\n')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('base.process -> base.contracts', issues[0])

    def test_top_level_set_is_strict(self):
        for name in ('__init__.py', '__main__.py', 'base/__init__.py', 'base/contracts/__init__.py', 'front/cli/main.py'):
            self.write(name, '')
        self.assertEqual(check_top_level(self.root), [])
        self.write('newpkg/__init__.py', '')
        self.write('base/stray.py', '')
        issues = check_top_level(self.root)
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('src/ars/newpkg: not a group', issues[0])
        self.assertIn('src/ars/base/stray.py: not a package of group base', issues[1])

    def test_flat_file_ratchet(self):
        for name in ('world/robots/a.py', 'world/robots/b.py'):
            self.write(name, '')
        limits = self.root / 'tests/unit/flat_files.json'
        limits.parent.mkdir(parents=True, exist_ok=True)
        for limit, found in ((2, None), (1, '2 flat .py files > allowed 1'), (3, 'stale flat-file limit 3 > 2')):
            limits.write_text(json.dumps({'schema': 'ars.flat-files.v1', 'limits': {'world/robots': limit}}), encoding='utf-8')
            issues = check_flat_files(self.root)
            self.assertEqual(len(issues), 0 if found is None else 1, issues)
            if found:
                self.assertIn(found, issues[0])

    def test_no_reexport_stubs(self):
        self.write('world/physics/__init__.py', 'from .boundary import x\n')  # its own subpackage: a package API
        self.write('world/physics/old.py', '"""Moved."""\nfrom ars.world.scene.engine import *\n__all__ = []\n')
        self.write('world/physics/real.py', 'from ars.base.sim import health\nX = 1\n')
        issues = check_shims(self.root)
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('src/ars/world/physics/old.py: re-export stub (ars.world.scene.engine)', issues[0])

    def test_string_references(self):
        self.write('world/robots/__init__.py', '')
        self.write('world/robots/tcp.py', '')
        self.write('world/scene/__init__.py', '')
        self.write('world/scene/engine.py', '')
        self.write('world/robots/a.py', 'CMD = ["python", "-m", "ars.world.scene.engine"]\nOK = ["-m", "ars"]\n')
        self.write('world/scene/b.py', 'NAME = "ars.world.robots.gone"\nPROBE = "from ars.world.robots import tcp"\nS = "ars.scene-manifest.v1"\n')
        issues = check_strings(self.root, exceptions=())
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('reversed -m string world.robots -> world.scene (ars.world.scene.engine)', issues[0])
        self.assertIn('name string names missing module ars.world.robots.gone', issues[1])
        used = []
        table = (('world/robots/a.py', 'ars.world.scene.engine', 'LX'), ('world/scene/b.py', 'ars.world.robots.x', 'gone'))
        issues = check_strings(self.root, exceptions=table, exceptions_used=used)
        self.assertEqual(used, ['LX src/ars/world/robots/a.py -> ars.world.scene.engine'])
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('stale string exception gone', issues[1])

    def test_package_cycle_counts_lazy_imports(self):
        # Seam B removed the base.project -> world.robots light read, so the lazy upward edge is reported too; the
        # cycle checks still see the loop through the lazy imports.
        self.write('base/project/a.py', 'def f():\n    from ars.world.robots.manager import RobotManager\n')
        self.write('world/robots/b.py', 'def g():\n    from ars.base.project import loading\n')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 3, issues)
        self.assertIn('reversed layer dependency base.project -> world.robots', issues[0])
        self.assertIn('package import cycle (lazy imports included) {base.project, world.robots}', issues[1])
        self.assertIn('group import cycle (lazy imports included) {base, world}', issues[2])

    def test_older_rule_reports_each_edge_once(self):
        self.write('app/runtime/r.py', 'from ars.agent_workflows_verified import x\n')
        self.write('base/sim/c.py', 'from ars.app.runtime.session import process\n')
        self.write('base/tasks/t.py', 'from ars.world.scene import compiler\n')
        issues = check_source(self.root)
        self.assertEqual(len(issues), 3, issues)
        self.assertFalse(any('reversed layer dependency' in issue for issue in issues), issues)

    def test_listed_exception_and_stale_exception(self):
        # A synthetic table keeps this test independent of the live exception list.
        table = (('LX', 'app/runtime/session/process.py', 'ars.front.editor.worker_client'),)
        self.write('app/runtime/session/process.py', 'from ars.front.editor.worker_client import WorkerClient\n')
        used = []
        self.assertEqual(check_source(self.root, exceptions_used=used, exceptions=table), [])
        self.assertEqual(used, ['LX src/ars/app/runtime/session/process.py -> ars.front.editor.worker_client'])
        self.assertEqual(len(check_source(self.root, exceptions=())), 1)
        self.write('app/runtime/session/process.py', 'from ars.app.runtime.session.worker_client import WorkerClient\n')
        issues = check_source(self.root, exceptions=table)
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('stale layer exception LX', issues[0])


class SeamRatchet(unittest.TestCase):
    """S0: data-level coupling counts (dev.SEAM_RULES) may only go down; a stale allowance fails as well."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def write(self, name, *lines):
        path = self.root / 'src/ars' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(line + '\n' for line in lines), encoding='utf-8')

    def test_current_tree_matches_allowlist(self):
        self.assertEqual(check_seams(ROOT), [])
        recorded = json.loads((ROOT / SEAM_ALLOWLIST).read_text(encoding='utf-8'))
        self.assertEqual(set(recorded['rules']), set(SEAM_RULES))
        for rule, value in recorded['rules'].items():
            self.assertEqual(value['total'], sum(sum(scopes.values()) for scopes in value['files'].values()), rule)
            for name, scopes in value['files'].items():
                self.assertTrue(scopes and all(type(n) is int and n > 0 for n in scopes.values()), f'{rule} {name}')

    def test_line_shifts_pass_and_moves_between_scopes_fail(self):
        self.write('app/runtime/a.py', 'class C:', '    def f(self, execution):', '        return execution._fault')
        allowed = seam_allowlist(seam_sites(self.root))
        self.assertEqual(allowed['rules']['execution_private']['files'], {'app/runtime/a.py': {'C.f': 1}})
        # New code above the site shifts its line: the allowlist has no line numbers, nothing to update.
        self.write('app/runtime/a.py', 'import os', '', 'def g():', '    return os.sep', 'class C:', '    def f(self, execution):',
                   '        return execution._fault')
        self.assertEqual(check_seams(self.root, allowlist=allowed), [])
        # The same read moved into another function: new coupling there, a stale allowance here; lines in the message.
        self.write('app/runtime/a.py', 'def g(execution):', '    return execution._fault', 'class C:', '    def f(self):',
                   '        return None')
        issues = check_seams(self.root, allowlist=allowed)
        self.assertEqual(len(issues), 2, issues)
        self.assertIn('src/ars/app/runtime/a.py C.f: stale seam allowance execution_private 1 > 0', issues[0])
        self.assertIn('src/ars/app/runtime/a.py g: seam execution_private 1 > allowed 0 (new coupling: src/ars/app/runtime/a.py:2)',
                      issues[1])

    def test_each_rule_counts_its_sites(self):
        self.write('app/runtime/a.py', 'def f(execution, state):', '    n = execution.model.shape_body', '    s = state.body_q',
                   '    c = execution._checkpoints')
        self.write('world/render/registry.py', 'def g():', '    from ars.world.render.nyx.renderer import R')
        self.write('world/render/nyx/renderer.py', 'from ars.world.render.nyx import kernels')
        self.write('world/render/stream.py', 'def s(e, b, v):', '    with e.read_state() as state:',
                   '        b.capture(state, v)')
        self.write('world/scene/c.py', 'from ars.world.physics import solvers as native', 'from ars.world.physics.core.builders.rope import build_rods',
                   'from ars.base.contracts.scene import config')
        self.write('world/physics/core/execution/execution.py', 'import warp as wp', 'def r(m):', '    wp.synchronize_device(m.device)')
        self.write('world/physics/x.py', 'def p(execution):', '    return execution.model.shape_body, execution._fault')
        self.write('front/editor/server.py', 'def h(worker):', '    return worker.execution')
        self.write('app/runtime/session/worker.py', 'class Handler:', '    def handle(self, execution):', '        return execution.read_state',
                   'def serve(execution):', '    return execution.snapshot()')
        counts = {rule: {f: len(v) for f, v in files.items()} for rule, files in seam_sites(self.root).items()}
        self.assertEqual(counts, {
            'newton_reads': {'app/runtime/a.py': 3},          # execution.model, model.shape_body, state.body_q
            'execution_private': {'app/runtime/a.py': 1},
            'renderer_imports': {'world/render/registry.py': 1},  # a backend importing itself is not counted
            'scene_impl_imports': {'world/scene/c.py': 2},
            'owner_render_calls': {'world/render/stream.py': 1},
            'device_sync_hot': {'world/physics/core/execution/execution.py': 1},
            'bus_bypass': {'front/editor/server.py': 1, 'app/runtime/session/worker.py': 2},  # only the transport Handler
        })

    def test_owner_render_calls_include_sensor_functions(self):
        calls = ('b.render(state, views, outputs)', 'b.capture(state, view)', 'b.capture_many(state, views)',
                 'render(b, state, views, outputs)', 'capture(b, state, view)', 'capture_many(b, state, views)')
        self.write('world/render/stream.py', 'def service(e, b):', '    with e.read_state() as state:',
                   *('        ' + call for call in calls), '    capture(b, state, view)')
        self.write('world/render/observation.py', 'def capture_many(e, b):', '    with e.read_state() as state:',
                   *('        ' + call for call in calls))
        allowed = seam_allowlist(seam_sites(self.root))['rules']['owner_render_calls']
        self.assertEqual(allowed['files'], {'world/render/stream.py': {'service': 6}})

    def test_new_and_stale_sites_fail(self):
        self.write('app/runtime/a.py', 'def f(execution):', '    return execution._fault')
        allowed = seam_allowlist(seam_sites(self.root))
        self.assertEqual(check_seams(self.root, allowlist=allowed), [])
        self.write('app/runtime/a.py', 'def f(execution):', '    return execution._fault, execution._access')
        issues = check_seams(self.root, allowlist=allowed)
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('seam execution_private 2 > allowed 1', issues[0])
        self.write('app/runtime/a.py', 'def f(execution):', '    return None')
        issues = check_seams(self.root, allowlist=allowed)
        self.assertEqual(len(issues), 1, issues)
        self.assertIn('stale seam allowance execution_private 1 > 0', issues[0])
        self.assertEqual(len(check_seams(self.root, allowlist={**allowed, 'schema': 'x'})), 1)
        unknown = {**allowed, 'rules': {**allowed['rules'], 'gone': {'files': {}}}}
        self.assertIn('unknown seam rule gone', check_seams(self.root, allowlist=unknown)[0])

    def test_update_only_lowers(self):
        self.write('app/runtime/a.py', 'def f(execution):', '    return execution._fault, execution._access')
        path = self.root / SEAM_ALLOWLIST
        path.parent.mkdir(parents=True, exist_ok=True)
        write_seam_allowlist(path, seam_allowlist(seam_sites(self.root)))
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        subprocess.run(['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q',
                        '--allow-empty', '-m', 'x'], check=True)
        self.write('app/runtime/a.py', 'def f(execution):', '    return execution._fault')
        self.assertEqual(update_seams(self.root)['execution_private'], 1)
        self.assertEqual(check_seams(self.root), [])
        self.write('app/runtime/a.py', 'def f(execution):', '    return execution._fault, execution._access')
        with self.assertRaises(ValueError):
            update_seams(self.root)


def load_tool():
    spec = importlib.util.spec_from_file_location('_ars_compare_test_results', TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompareTool(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def record(self, name, status='PASS', exceptions=('L1 a', 'L4 b'), state='s'):
        value = dict(schema='ars.layering-test-record.v1', stage=name, head='0' * 40,
                     sources=dict(src_ars_digest=name, tests={'tests/unit/test_x.py': 'h'}),
                     suites={'unit-cpu': dict(returncode=0, tests={'m.T.test_a': dict(status=status, exception=None),
                                                                   'm.T.test_b': dict(status='SKIP', reason='r')})},
                     static=dict(dev_check=dict(status='PASS', issues=[], layer_exceptions=list(exceptions))),
                     fingerprint={'cpu': dict(result=dict(scenes={'drop': dict(state=state)}))})
        path = self.root / (name + '.json')
        path.write_text(json.dumps(value), encoding='utf-8')
        return str(path)

    def compare(self, *args):
        return subprocess.run([sys.executable, '-I', '-B', str(TOOL), 'compare', *args], capture_output=True, text=True)

    def test_lane_cache_env_shares_one_kernel_cache_per_lane(self):
        tool = load_tool()
        lanes = [tool.lane_cache_env(self.root / 'lanes' / name) for name in ('cpu-0', 'cpu-1')]
        self.assertEqual(lanes[0], dict(ARS_CACHE_ROOT=str(self.root / 'lanes/cpu-0'),
                                        WARP_CACHE_PATH=str(self.root / 'lanes/cpu-0/warp-default'),
                                        ARS_SHARED_KERNEL_CACHE='1',
                                        ARS_KERNEL_CACHE_ROOT=str(self.root / 'lanes/cpu-0/kernels')))
        self.assertNotEqual(lanes[0]['ARS_KERNEL_CACHE_ROOT'], lanes[1]['ARS_KERNEL_CACHE_ROOT'])
        # The kernel store seeds and keeps the shared modules (<root>/<key>/<warp version>/wp_*) like the others.
        module = self.root / 'lanes/cpu-0/kernels/warp-1_newton-1/1.0/wp_m_abc'
        module.mkdir(parents=True)
        (module / 'wp_m_abc.o').write_bytes(b'x')
        store = self.root / 'store'
        self.assertEqual(tool.publish_lane_cache(self.root / 'lanes/cpu-0', store), 1)
        self.assertEqual(tool.seed_lane_cache(store, self.root / 'lanes/cpu-1'), 1)
        self.assertTrue((self.root / 'lanes/cpu-1/kernels/warp-1_newton-1/1.0/wp_m_abc/wp_m_abc.o').is_file())

    def test_identical_records_pass(self):
        result = self.compare(self.record('b0'), self.record('s1'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)['differences'], [])

    def test_test_tmp_stays_short(self):
        # Tests make ARS_TEST_TMP their TMPDIR; Warp's NVRTC aborts on a TMPDIR over ~125 characters.
        if os.environ.get('ARS_TEST_TMP'):
            self.assertLessEqual(len(os.environ['ARS_TEST_TMP']), 100, os.environ['ARS_TEST_TMP'])
        tool, work = load_tool(), self.root / 'work'
        label = 'integration-cuda/test_robot_composition_extreme/shard-12/resource-retry'
        paths = {tool.environment(ROOT, work, run, 'cuda', name)[1]['ARS_TEST_TMP']
                 for run in ('candidate-run', 'baseline-run') for name in (label, 'unit-cuda')}
        self.assertEqual(len(paths), 4)
        self.assertEqual({len(path) - len(str(work)) for path in paths}, {len('/t/') + 8})

    def test_status_fingerprint_and_exception_changes_fail(self):
        baseline = self.record('b0')
        for candidate, rule in ((self.record('s1', status='FAIL'), '2-status'),
                                (self.record('s2', state='t'), '3-fingerprint'),
                                (self.record('s3', exceptions=('L1 a',)), '4-dev-check')):
            result = self.compare(baseline, candidate)
            self.assertEqual(result.returncode, 1)
            self.assertIn(rule, {d['rule'] for d in json.loads(result.stdout)['differences']})
        result = self.compare(baseline, self.record('s4', exceptions=('L1 a',)), '--planned-removals', 'L4')
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_lane_child_stays_on_the_physical_gpu_of_its_record(self):
        tool = load_tool()
        probe = 'import os; print(os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER"))'

        def child(parent_cvd, device):
            with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': parent_cvd}):
                env, _, _ = tool.environment(self.root, self.root / 'work', 'run', 'cuda', 'integration-cuda/test_x')
            env.update(tool.lane_cuda_env(device))
            return subprocess.run([sys.executable, '-I', '-c', probe], env=env, capture_output=True, text=True,
                                  check=True).stdout.split()

        # No --cuda-devices: the child inherits the record's physical GPU, in nvidia-smi (PCI bus) order.
        self.assertEqual(child('2', None), ['2', 'PCI_BUS_ID'])
        self.assertEqual(child('2,3', None), ['2,3', 'PCI_BUS_ID'])
        # --cuda-devices entries are physical GPUs, whatever the record's own CUDA_VISIBLE_DEVICES.
        self.assertEqual(child('2', '3'), ['3', 'PCI_BUS_ID'])
        self.assertEqual(child('2', 'GPU-abc'), ['GPU-abc', 'PCI_BUS_ID'])

    def test_select_routes_items_by_suite_and_default_is_unchanged(self):
        tool = load_tool()
        for suite, names in (('unit', ('test_a', 'test_b', 'test_c', 'test_both')), ('integration', ('test_i', 'test_both'))):
            (self.root / 'tests' / suite).mkdir(parents=True, exist_ok=True)
            for name in names:
                (self.root / 'tests' / suite / f'{name}.py').write_text('', encoding='utf-8')
        modules = ['test_a', 'test_b', 'test_c', 'test_both']

        def args(select=None, **given):
            base = dict(deferred_unit=set(), cuda_unit_modules=None, cuda_modules=None, modules=None)
            space = argparse.Namespace(**dict(base, **given))
            space.selected = tool.parse_select(select, self.root) if select is not None else None
            return space

        # Default: every unit module as one discovery (no patterns) and every integration module, on both profiles.
        for profile in ('cpu', 'cuda'):
            self.assertEqual(tool.unit_modules(args(), profile, modules), modules)
            self.assertIsNone(tool.unit_patterns(args(), profile, modules))
            self.assertIsNone(tool.integration_modules(args(), profile))
        self.assertEqual(tool.selected_tests(args(), 'unit', modules), {})
        # Modules, classes and methods go to the suite that has the file; a whole module wins over its classes.
        chosen = tool.parse_select(['test_a', 'test_b.T.test_x', 'test_b.U', 'test_i.K.test_y', 'test_both',
                                    'unit/test_c.T', 'test_a.T.test_z', 'tests/integration/test_gone.py', 'test_nope'],
                                   self.root)
        self.assertEqual(chosen, dict(unit=dict(test_a=None, test_b=['test_b.T.test_x', 'test_b.U'], test_both=None,
                                                test_c=['test_c.T']),
                                      integration=dict(test_i=['test_i.K.test_y'], test_both=None),
                                      unmatched=['tests/integration/test_gone.py', 'test_nope']))
        targeted = args(['test_a', 'test_b.T.test_x', 'test_i.K.test_y'])
        for profile in ('cpu', 'cuda'):
            units = tool.unit_modules(targeted, profile, modules)
            self.assertEqual(units, ['test_a', 'test_b'])
            self.assertEqual(tool.selected_tests(targeted, 'unit', units), dict(test_b=['test_b.T.test_x']))
            self.assertEqual(tool.integration_modules(targeted, profile), {'test_i'})
        self.assertEqual(tool.unit_patterns(targeted, 'cpu', ['test_a']), ['test_a.py'])
        # Nothing selected in a suite records nothing there; on cuda the device lists still narrow the selection.
        self.assertEqual((tool.unit_modules(args([]), 'cpu', modules), tool.integration_modules(args([]), 'cpu')), ([], set()))
        narrowed = args(['test_a', 'test_b', 'test_i'], cuda_unit_modules=['test_b'], cuda_modules=[])
        self.assertEqual(tool.unit_modules(narrowed, 'cuda', modules), ['test_b'])
        self.assertEqual(tool.unit_modules(narrowed, 'cpu', modules), ['test_a', 'test_b'])
        self.assertEqual(tool.integration_modules(narrowed, 'cuda'), set())
        self.assertEqual(tool.selected_estimate({('unit-cpu', 'test_b.T.test_x'): 4, ('unit-cpu', 'test_b.T.test_w'): 2,
                                                 ('unit-cuda', 'test_b.T.test_x'): 9}, 'unit-cpu', ['test_b.T']), 6)
        self.assertIn("'--select'", TOOL.read_text(encoding='utf-8'))

    def test_child_runs_whole_modules_and_selected_ids_together(self):
        start = self.root / 'unit'
        start.mkdir()
        body = 'import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n    def test_y(self):\n        pass\n'
        for name in ('test_a', 'test_b'):
            (start / f'{name}.py').write_text(body, encoding='utf-8')
        out = self.root / 'out.json'
        subprocess.run([sys.executable, '-I', '-B', str(TOOL), 'child', '--start', str(start), '--pattern', 'test*.py',
                        '--out', str(out), '--patterns', 'test_a.py', '--names', 'test_b.T.test_y'], capture_output=True)
        self.assertEqual(sorted(json.loads(out.read_text(encoding='utf-8'))),
                         ['test_a.T.test_x', 'test_a.T.test_y', 'test_b.T.test_y'])

    def test_unit_chunks_pack_modules_and_merge_as_one_suite(self):
        tool = load_tool()
        earlier = {('unit-cpu', 'test_big.T.test_a'): 500, ('unit-cpu', 'test_mid.T.test_a'): 200,
                   ('unit-cpu', 'test_mid.T.test_b'): 100, ('unit-cuda', 'test_small.T.test_a'): 900}
        # 500 + 300 + 6 s (no earlier unit-cpu time) -> ceil(806 / 300) = 3 chunks, longest module first.
        self.assertEqual(tool.unit_chunks(['test_big', 'test_mid', 'test_small'], 'unit-cpu', earlier, 300),
                         [(500, ['test_big']), (300, ['test_mid']), (6, ['test_small'])])
        parts = [(dict(shard=f'chunk-0{i}', patterns=['x.py'], estimate=1),
                  dict(env={}, command=[i], returncode=code, duration=1.0, logs='l', tests={f'm{i}.T.t': dict(status='PASS')}))
                 for i, code in enumerate((0, 1, 'TIMEOUT'))]
        merged = tool.merge_unit_chunks(parts)
        self.assertEqual((merged['returncode'], sorted(merged['tests'])), ('TIMEOUT', ['m0.T.t', 'm1.T.t', 'm2.T.t']))
        self.assertEqual(tool.merge_unit_chunks(parts[:2])['returncode'], 1)

    def chunk(self, shard, modules, code, tests, stderr=None):
        logs = self.root / shard
        logs.mkdir()
        if stderr is not None:
            (logs / 'stderr.log').write_text(stderr, encoding='utf-8')
        return (dict(shard=shard, patterns=[m + '.py' for m in modules], estimate=100, timeout=600),
                dict(env={}, command=[shard], returncode=code, duration=1.0, logs=str(logs),
                     tests={t: dict(status='PASS') for t in tests}))

    def test_failed_unit_chunk_records_its_modules_and_running_test(self):
        tool = load_tool()
        self.assertEqual((tool.unit_chunk_timeout(6), tool.unit_chunk_timeout(300)), (600, 1200))
        hang = ('test_c (m_c.T.test_c) ... ok\ntest_d (m_c.T.test_d) ... ok\n'
                'test_hang (m_c.T.test_hang) ... ')
        # A docstring test prints its id and its first doc line ("... " ends the second line).
        crash = 'test_e (m_e.T.test_e)\nMoves the cube. ... '
        merged = tool.merge_unit_chunks([
            self.chunk('chunk-00', ['m_a'], 0, ['m_a.T.test_a'], 'test_a (m_a.T.test_a) ... ok\n'),
            self.chunk('chunk-01', ['m_b'], 1, ['m_b.T.test_b']),
            self.chunk('chunk-02', ['m_c', 'm_z'], 'TIMEOUT', ['m_c.T.test_c', 'm_c.T.test_d'], hang),
            self.chunk('chunk-03', ['m_e'], -11, [], crash)])
        self.assertEqual(merged['returncode'], 'TIMEOUT')
        self.assertEqual(merged['module_returncodes'], dict(m_c='TIMEOUT', m_e=-11, m_z='TIMEOUT'))
        self.assertEqual(merged['tests']['m_c.T.test_hang']['status'], 'TIMEOUT')
        self.assertIn('after 600 s', merged['tests']['m_c.T.test_hang']['reason'])
        self.assertEqual(merged['tests']['m_e.T.test_e']['status'], 'CRASH')
        rows = tool.flat_tests(dict(suites={'unit-cpu': merged}))
        self.assertEqual({k[1]: v['status'] for k, v in rows.items() if k[2] == '<process>'},
                         {'-': 'RC_TIMEOUT', 'm_c': 'RC_TIMEOUT', 'm_e': 'RC_-11', 'm_z': 'RC_TIMEOUT'})
        # compare: a new hang reads RC_0 -> RC_TIMEOUT per module and PASS -> TIMEOUT for its test.
        records = {}
        for name, code in (('base', 0), ('head', 'TIMEOUT')):
            parts = [self.chunk(f'{name}-00', ['m_c', 'm_z'], code, ['m_c.T.test_c'],
                                'test_c (m_c.T.test_c) ... ok\ntest_hang (m_c.T.test_hang) ... ')]
            unit = tool.merge_unit_chunks(parts)
            if code == 0:
                unit['tests'].update({'m_c.T.test_hang': dict(status='PASS'), 'm_z.T.test_z': dict(status='PASS')})
            records[name] = json.loads(Path(self.record(name)).read_text(encoding='utf-8'))
            records[name]['suites']['unit-cpu'] = unit
            Path(self.record(name)).write_text(json.dumps(records[name]), encoding='utf-8')
        result = self.compare(str(self.root / 'base.json'), str(self.root / 'head.json'))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        found = {(d['rule'], d['item'], d['baseline'], d['candidate']) for d in json.loads(result.stdout)['differences']}
        self.assertLessEqual({('2-status', 'unit-cpu :: m_c :: <process>', 'RC_0', 'RC_TIMEOUT'),
                              ('2-status', 'unit-cpu :: m_z :: <process>', 'RC_0', 'RC_TIMEOUT'),
                              ('2-status', 'unit-cpu :: - :: m_c.T.test_hang', 'PASS', 'TIMEOUT'),
                              ('1-test-set', 'unit-cpu :: - :: m_z.T.test_z', 'PASS', 'ABSENT')}, found)

    def test_timed_out_chunk_child_names_its_running_test(self):
        tool, start = load_tool(), self.root / 'unit'
        start.mkdir()
        (start / 'test_a.py').write_text('import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n',
                                         encoding='utf-8')
        (start / 'test_b.py').write_text('import time, unittest\nclass T(unittest.TestCase):\n'
                                         '    def test_hang(self):\n        time.sleep(60)\n', encoding='utf-8')
        env = dict(os.environ, ARS_TEST_TMP=str(self.root))
        result = tool.discover(sys.executable, TOOL, start, 'test*.py', env, self.root, 5,
                               patterns=['test_a.py', 'test_b.py'])
        merged = tool.merge_unit_chunks([(dict(shard='chunk-00', patterns=['test_a.py', 'test_b.py'], estimate=1),
                                          dict(result, env={}))])
        self.assertEqual(merged['module_returncodes'], dict(test_a='TIMEOUT', test_b='TIMEOUT'))
        self.assertEqual({k: v['status'] for k, v in merged['tests'].items()},
                         {'test_a.T.test_x': 'PASS', 'test_b.T.test_hang': 'TIMEOUT'})

    def test_cpu_batch_preserves_selection_and_isolation(self):
        tool = load_tool()
        a, b, c, d, e = tool.CPU_GROUPS[0]
        def job(module, lane='cpu', **extra):
            return dict(kind='integration', module=module, lane=lane, estimate=2, **extra)
        isolated = [job(a, 'cuda'), job(c, 'exclusive'), job(d, shard='case')]
        jobs = isolated + [job(a), job(b)]
        tool.fuse_cpu_jobs(jobs)
        self.assertEqual(jobs, isolated + [dict(job(a), batch=[a, b], estimate=4)])

    def test_cpu_batch_keeps_module_failures_separate(self):
        tool = load_tool()
        start = self.root / 'integration'
        start.mkdir()
        (start / 'test_a.py').write_text('raise RuntimeError("broken import")\n', encoding='utf-8')
        (start / 'test_b.py').write_text('import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n',
                                         encoding='utf-8')
        batch = ['test_a', 'test_b']
        result = tool.discover(sys.executable, TOOL, start, 'test_a.py', dict(os.environ, ARS_TEST_TMP=str(self.root)),
                               self.root, 30, batch=batch)
        modules = dict(tool.batch_records(batch, result))
        self.assertEqual([modules[m]['returncode'] for m in batch], [1, 0])
        self.assertEqual(modules['test_a']['tests']['unittest.loader._FailedTest.test_a']['status'], 'ERROR')
        self.assertEqual(modules['test_b']['tests']['test_b.T.test_x']['status'], 'PASS')

    def test_unit_chunk_child_matches_one_discovery(self):
        start = self.root / 'unit'
        start.mkdir()
        (start / 'test_a.py').write_text('import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n',
                                         encoding='utf-8')
        (start / 'test_b.py').write_text('raise RuntimeError("broken import")\n', encoding='utf-8')
        runs = {}
        for name, extra in (('whole', []), ('chunk', ['--patterns', 'test_b.py', 'test_a.py'])):
            out = self.root / f'{name}.json'
            subprocess.run([sys.executable, '-I', '-B', str(TOOL), 'child', '--start', str(start), '--pattern', 'test*.py',
                            '--out', str(out), *extra], capture_output=True)
            runs[name] = {k: (v['status'], v.get('exception')) for k, v in json.loads(out.read_text(encoding='utf-8')).items()}
        self.assertEqual(runs['chunk'], runs['whole'])
        self.assertEqual(len(runs['whole']), 2, runs)

    def test_import_only_test_change(self):
        tool = load_tool()
        old = 'from ars.front.editor.tiled import render_many\nimport os\n\ndef f():\n    from ars.front.editor import tiled\n    return 1\n'
        self.assertTrue(tool.imports_only(old, old.replace('ars.front.editor', 'ars.app.runtime')))
        self.assertFalse(tool.imports_only(old, old.replace('return 1', 'return 2')))


if __name__ == '__main__':
    unittest.main()
