"""tools/launch/ars_runtime.py: source snapshot identity, overlay runtimes and failure codes (CPU, stdlib)."""
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT/'tools'/'launch'/'ars_runtime.py'


def load_tool():
    spec = importlib.util.spec_from_file_location('ars_launch_runtime_under_test', TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def real_package_digest_source():
    """The checkout's own package_digest, so the fake package digests with the production algorithm."""
    source = (ROOT/'src/ars/app/runtime/session/process.py').read_text(encoding='utf-8')
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'package_digest')
    return 'import hashlib\nfrom pathlib import Path\n\n\n' + ast.get_source_segment(source, function) + '\n'


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode() if isinstance(text, str) else text)


def run_python(python, *args):
    return subprocess.run([str(python), *args], capture_output=True, text=True, timeout=300)


class LaunchRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load_tool()
        cls.process_source = real_package_digest_source()

    def setUp(self):
        self.tool._SYNC_HOOK = None
        self.addCleanup(setattr, self.tool, '_SYNC_HOOK', None)
        # Resolved: prepare() resolves --cache-root, and the temp root may sit behind a symlink (gate TMPDIR).
        self.root = Path(tempfile.mkdtemp(prefix='ars launch runtime ')).resolve()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.repo = self.root/'checkout with space'
        self.cache = self.root/'cache with space'
        files = {
            'src/ars/__init__.py': '"""fake ars"""\n',
            'src/ars/app/runtime/__init__.py': '',
            'src/ars/app/runtime/session/process.py': self.process_source,
            'src/ars/__pycache__/process.cpython-312.pyc': b'\0stale',
            'src/ars/stale.pyc': b'\0stale',
            'src/ars/base/records/table.json': '{"a": 1}\n',
            'src/ars/front/editor/web/app.js': 'console.log(1);\n',
            'src/ars/front/editor/web/index.html': '<!doctype html>\n',
            'src/ars/front/editor/web/tools/helper.py': 'VALUE = 1\n',
            'src/ars/front/editor/web/node_modules/pkg/index.js': 'ignored\n',
            'src/ars/front/editor/web/.pytest_cache/state': 'ignored\n',
            'LICENSE': 'license\n',
        }
        for relative, text in files.items():
            write(self.repo/relative, text)

    def prepare(self, *roles, extra=(), require=(), record=None, extra_args=()):
        argv = ['prepare', '--repo', str(self.repo), '--cache-root', str(self.cache), '--launcher', 'unit-test']
        for role in roles or (('probe', sys.executable),):
            argv += ['--role', '%s=%s' % role]
        for item in extra:
            argv += ['--extra-path', item]
        for item in require:
            argv += ['--require', item]
        if record:
            argv += ['--record', str(record)]
        argv += list(extra_args)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.tool.main(argv)
        return code, out.getvalue(), err.getvalue()

    def prepared(self, *args, **kwargs):
        code, out, err = self.prepare(*args, **kwargs)
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertEqual(len(lines), 1)
        return json.loads(lines[0])

    def published(self):
        return sorted(p.name for p in (self.cache/'sources').iterdir() if p.is_dir() and not p.name.startswith('.'))

    def test_source_set_mirrors_wheel_layout(self):
        self.assertEqual(sorted(self.tool.source_files(self.repo)), [
            'ars/LICENSE', 'ars/__init__.py', 'ars/app/runtime/__init__.py', 'ars/app/runtime/session/process.py',
            'ars/base/records/table.json', 'ars/front/editor/web/app.js', 'ars/front/editor/web/index.html',
            'ars/front/editor/web/tools/helper.py'])

    def test_digests_track_their_own_content(self):
        base = self.tool.checkout_identity(self.repo)
        write(self.repo/'src/ars/base/records/table.json', '{"a": 2}\n')
        data = self.tool.checkout_identity(self.repo)
        self.assertNotEqual(data['tree_sha256'], base['tree_sha256'])
        self.assertEqual(data['package_digest'], base['package_digest'])
        write(self.repo/'src/ars/front/editor/web/app.js', 'console.log(2);\n')
        front = self.tool.checkout_identity(self.repo)
        self.assertNotEqual(front['frontend_sha256'], data['frontend_sha256'])
        self.assertNotEqual(front['app_js_sha256'], data['app_js_sha256'])
        self.assertEqual(front['package_digest'], data['package_digest'])
        write(self.repo/'src/ars/front/editor/web/tools/helper.py', 'VALUE = 2\n')
        self.assertNotEqual(self.tool.checkout_identity(self.repo)['package_digest'], front['package_digest'])

    def test_package_digest_matches_production_algorithm(self):
        identity, snapshot, reused = self.tool.sync_source(self.repo, self.cache)
        self.assertFalse(reused)
        code = 'import sys; sys.path.insert(0, sys.argv[1]); from ars.app.runtime.session.process import package_digest; ' \
               'print(package_digest())'
        done = run_python(sys.executable, '-I', '-S', '-B', '-c', code, str(snapshot))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), identity['package_digest'])
        self.assertTrue((snapshot/'ars/front/editor/web/app.js').is_file())
        self.assertFalse((snapshot/'ars/stale.pyc').exists())
        self.assertFalse((snapshot/'ars/front/editor/web/node_modules').exists())

    def test_prepare_creates_then_reuses_and_records(self):
        record = self.root/'records'/'launch.json'
        first = self.prepared(record=record)
        self.assertEqual(first['schema'], 'ars.launch-runtime.v1')
        self.assertEqual(first['launcher'], 'unit-test')
        self.assertIsNone(first['git']['head'])
        self.assertFalse(first['source']['reused'])
        self.assertFalse(first['roles']['probe']['reused'])
        self.assertEqual(json.loads(record.read_text(encoding='utf-8')), first)
        second = self.prepared()
        self.assertTrue(second['source']['reused'])
        self.assertTrue(second['roles']['probe']['reused'])
        self.assertEqual(second['source'] | {'reused': False}, first['source'])
        self.assertEqual(second['roles']['probe']['python'], first['roles']['probe']['python'])
        python = Path(first['roles']['probe']['python'])
        self.assertTrue(python.is_relative_to(self.cache/'runtimes'))
        pth = next(python.parents[1].rglob('ars_runtime.pth')).read_text(encoding='locale').splitlines()
        self.assertEqual(pth[0], first['source']['snapshot'])
        self.assertFalse([line for line in pth if line.startswith('import')])
        done = run_python(python, '-I', '-B', '-c', 'import ars; print(ars.__file__)')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(Path(done.stdout.strip()).is_relative_to(first['source']['snapshot']))

    def test_prepare_records_the_kernel_cache_mode(self):
        names = ('ARS_SHARED_KERNEL_CACHE', 'ARS_KERNEL_CACHE_ROOT')
        saved = {name: os.environ.get(name) for name in names}
        def restore():
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.addCleanup(restore)
        for name in names:
            os.environ.pop(name, None)
        off = self.prepared()
        self.assertEqual(off['kernel_cache'], {'mode': 'per-cache-root', 'env': None, 'root': None})
        self.assertNotIn('kernel_cache_dir', off['roles']['probe'])
        os.environ['ARS_SHARED_KERNEL_CACHE'] = '1'
        os.environ['ARS_KERNEL_CACHE_ROOT'] = str(self.root/'kernels')
        on = self.prepared()
        self.assertEqual(on['kernel_cache'], {'mode': 'shared', 'env': '1', 'root': str((self.root/'kernels').resolve())})
        # The switch never changes the source identity or the runtime that is reused.
        self.assertEqual(on['source'], off['source'] | {'reused': True})
        self.assertEqual(on['roles']['probe']['python'], off['roles']['probe']['python'])
        self.assertFalse((self.root/'kernels').exists())  # recording creates nothing
        os.environ['ARS_SHARED_KERNEL_CACHE'] = 'yes'
        code, out, err = self.prepare()
        self.assertEqual((code, out), (1, ''))
        self.assertIn('ARS_SHARED_KERNEL_CACHE', err)

    def test_source_edit_selects_new_snapshot_and_keeps_old_one(self):
        first = self.prepared()
        write(self.repo/'src/ars/app/runtime/__init__.py', '# edited\n')
        second = self.prepared()
        self.assertNotEqual(second['source']['tree_sha256'], first['source']['tree_sha256'])
        self.assertNotEqual(second['source']['package_digest'], first['source']['package_digest'])
        self.assertNotEqual(second['roles']['probe']['python'], first['roles']['probe']['python'])
        self.assertFalse(second['source']['reused'])
        self.assertEqual(self.published(), sorted([first['source']['tree_sha256'], second['source']['tree_sha256']]))
        self.assertTrue(Path(first['roles']['probe']['python']).is_file())

    def test_dependency_patches_and_source_trees_are_not_loaded(self):
        environment = self.root/'dependency env'
        done = run_python(sys.executable, '-I', '-B', '-m', 'venv', '--without-pip', str(environment))
        self.assertEqual(done.returncode, 0, done.stderr)
        python = environment/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        site = Path(run_python(python, '-I', '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
                    .stdout.strip())
        old = self.root/'old source snapshot'
        write(old/'ars/__init__.py', 'raise RuntimeError("old snapshot imported")\n')
        write(site/'ars_basket_contact_demo.py', 'PATCHED = True\n')
        write(site/'zz_ars_basket_contact_demo.pth', 'import ars_basket_contact_demo\n')
        write(site/'ars_snapshot.pth', str(old)+'\n')
        sanity = run_python(python, '-I', '-c', 'import sys; print("ars_basket_contact_demo" in sys.modules)')
        self.assertEqual(sanity.stdout.strip(), 'True')
        result = self.prepared(('dep', str(python)))
        role = result['roles']['dep']
        self.assertEqual([Path(p) for p in role['dropped_paths']], [old])
        self.assertIn(str(site/'zz_ars_basket_contact_demo.pth'), role['skipped_pth_imports'])
        self.assertIn(str(site), role['dependency_paths'])
        check = run_python(role['python'], '-I', '-B', '-c',
                           'import sys, ars; print("ars_basket_contact_demo" in sys.modules, ars.__file__)')
        loaded, location = check.stdout.split(maxsplit=1)
        self.assertEqual(loaded, 'False')
        self.assertTrue(Path(location.strip()).is_relative_to(result['source']['snapshot']))

    def test_extra_paths_follow_dependency_paths(self):
        extra = self.root/'extra dir'
        write(extra/'extra_module_for_launch_test.py', 'VALUE = 7\n')
        result = self.prepared(extra=['probe='+str(extra)], require=['probe=extra_module_for_launch_test'])
        role = result['roles']['probe']
        self.assertEqual(role['extra_paths'], [str(extra.resolve())])
        lines = next(Path(role['python']).parents[1].rglob('ars_runtime.pth')).read_text(encoding='locale').splitlines()
        self.assertEqual(lines, [result['source']['snapshot'], *role['dependency_paths'], str(extra.resolve())])

    def test_environment_failures_exit_3(self):
        for role, require in [(('probe', str(self.root/'missing'/'python.exe')), ()),
                              (('probe', 'python.exe'), ()),
                              (('probe', sys.executable), ('probe=module_that_does_not_exist_for_ars',))]:
            code, out, err = self.prepare(role, require=require)
            self.assertEqual((code, out), (3, ''), err)
            self.assertTrue(err.startswith('ars-runtime: ') and err.count('\n') == 1, err)
        self.assertIn('module_that_does_not_exist_for_ars', err)

    def test_usage_failures_exit_1(self):
        cases = [['prepare', '--repo', str(self.repo), '--cache-root', str(self.repo/'cache'), '--role', 'a='+sys.executable],
                 ['prepare', '--repo', str(self.repo), '--cache-root', str(self.cache), '--role', 'a='+sys.executable,
                  '--record', str(self.repo/'record.json')],
                 ['prepare', '--repo', str(self.repo), '--cache-root', str(self.cache), '--role', 'a='+sys.executable,
                  '--require', 'b=json'],
                 ['prepare', '--repo', str(self.root), '--cache-root', str(self.cache), '--role', 'a='+sys.executable],
                 ['prepare', '--repo', str(self.repo)]]
        for argv in cases:
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(self.tool.main(argv), 1, argv)
            self.assertTrue(err.getvalue().startswith('ars-runtime: '))
        self.assertFalse((self.repo/'cache').exists())

    def test_snapshot_is_what_was_read_while_the_checkout_changes(self):
        def edit_after_read(temporary):
            write(self.repo/'src/ars/app/runtime/__init__.py', '# edited by another agent\n')
        self.tool._SYNC_HOOK = edit_after_read
        identity, snapshot, reused = self.tool.sync_source(self.repo, self.cache)
        self.assertFalse(reused)
        self.assertEqual((snapshot/'ars/app/runtime/__init__.py').read_text(), '')
        copied = self.tool.source_identity(self.tool.read_files(self.tool.snapshot_files(snapshot)))
        self.assertEqual(copied, identity)
        self.tool._SYNC_HOOK = None
        newer, newer_snapshot, _ = self.tool.sync_source(self.repo, self.cache)
        self.assertNotEqual(newer['tree_sha256'], identity['tree_sha256'])
        self.assertEqual((newer_snapshot/'ars/app/runtime/__init__.py').read_text(), '# edited by another agent\n')

    def test_concurrently_published_snapshot_is_reused(self):
        def publish_first(temporary):
            identity = self.tool.checkout_identity(self.repo)
            shutil.copytree(temporary, self.cache/'sources'/identity['tree_sha256'])
        self.tool._SYNC_HOOK = publish_first
        identity, snapshot, reused = self.tool.sync_source(self.repo, self.cache)
        self.assertTrue(reused)
        self.assertEqual(self.published(), [identity['tree_sha256']])
        self.assertFalse([p for p in (self.cache/'sources').iterdir() if p.name.startswith('.tmp-')])

    def test_cache_hits_trust_their_markers(self):
        first = self.prepared()
        snapshot = Path(first['source']['snapshot'])
        write(snapshot/'ars/base/records/table.json', 'changed inside the cache\n')
        original = self.tool.verify_overlay
        self.tool.verify_overlay = lambda *args: self.fail('a reused runtime must not be re-verified')
        self.addCleanup(setattr, self.tool, 'verify_overlay', original)
        second = self.prepared()
        self.assertTrue(second['source']['reused'])
        self.assertTrue(second['roles']['probe']['reused'])

    def test_incomplete_entries_are_rebuilt(self):
        first = self.prepared()
        snapshot = Path(first['source']['snapshot'])
        runtime = Path(first['roles']['probe']['python']).parents[1]
        (snapshot/'identity.json').unlink()
        (runtime/'runtime.json').unlink()
        second = self.prepared()
        self.assertFalse(second['source']['reused'])
        self.assertFalse(second['roles']['probe']['reused'])
        self.assertTrue((snapshot/'identity.json').is_file())
        self.assertTrue((runtime/'runtime.json').is_file())

    def test_failed_verification_is_not_published(self):
        for _ in range(2):
            code, out, err = self.prepare(require=['probe=module_that_does_not_exist_for_ars'])
            self.assertEqual((code, out), (3, ''), err)
        runtimes = [p for p in (self.cache/'runtimes').iterdir() if not p.name.startswith('.tmp-')]
        self.assertEqual(runtimes, [])

    # ------------------------------------------------------------ pruning

    def fake_snapshot(self, name, days_ago, runtime=True):
        snapshot = self.cache/'sources'/name
        write(snapshot/'ars/__init__.py', '')
        write(snapshot/'identity.json', '{}')
        write(snapshot/'last-used', '')
        when = self.now - days_ago*86400
        os.utime(snapshot/'last-used', (when, when))
        if runtime:
            write(self.cache/'runtimes'/('probe-'+name[-24:])/'runtime.json', json.dumps({'tree_sha256': name}))
        return snapshot

    def snapshots(self):
        return sorted(p.name for p in (self.cache/'sources').iterdir() if not p.name.startswith('.'))

    def runtimes(self):
        return sorted(json.loads((p/'runtime.json').read_text())['tree_sha256']
                      for p in (self.cache/'runtimes').iterdir() if (p/'runtime.json').is_file())

    def setup_prune(self, ages):
        self.now = time.time()
        names = ['%064x' % i for i in range(len(ages))]
        for name, age in zip(names, ages):
            self.fake_snapshot(name, age)
        return names

    def test_prune_keeps_recent_five_even_if_old_and_the_current_one(self):
        names = self.setup_prune([30, 31, 32, 33, 34, 35, 36, 40])
        current = names[-1]  # the oldest by last use, but used by this call
        removed, failures = self.tool.prune(self.cache, current, keep=5, max_age_days=7, now=self.now)
        self.assertEqual((sorted(removed), failures), (names[5:7], 0))
        self.assertEqual(self.snapshots(), names[:5]+[current])
        self.assertEqual(self.runtimes(), names[:5]+[current])

    def test_prune_keeps_everything_used_within_max_age(self):
        names = self.setup_prune([1, 2, 3, 4, 5, 6, 6.5, 6.9])
        self.assertEqual(self.tool.prune(self.cache, names[0], keep=5, max_age_days=7, now=self.now), ([], 0))
        self.assertEqual(self.snapshots(), names)

    def test_prune_with_zero_limits_keeps_only_the_current_snapshot(self):
        names = self.setup_prune([0, 0, 0])
        removed, _ = self.tool.prune(self.cache, names[1], keep=0, max_age_days=0, now=self.now+1)
        self.assertEqual(sorted(removed), [names[0], names[2]])
        self.assertEqual(self.snapshots(), [names[1]])

    def test_prune_removes_only_stale_temporaries(self):
        names = self.setup_prune([0])
        old, fresh = self.cache/'sources'/'.tmp-old', self.cache/'runtimes'/'.tmp-fresh'
        write(old/'x', '')
        write(fresh/'x', '')
        os.utime(old, (self.now-2*86400, self.now-2*86400))
        self.tool.prune(self.cache, names[0], now=self.now)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())

    @unittest.skipUnless(os.name == 'nt', 'a running interpreter blocks renaming its venv only on Windows')
    def test_prune_never_removes_a_snapshot_whose_runtime_is_running(self):
        first = self.prepared()
        snapshot = Path(first['source']['snapshot'])
        running = subprocess.Popen([first['roles']['probe']['python'], '-I', '-B', '-c',
                                    'import time; print("ready", flush=True); time.sleep(60)'],
                                   stdout=subprocess.PIPE, text=True)
        self.addCleanup(running.kill)
        self.assertEqual(running.stdout.readline().strip(), 'ready')
        old = time.time() - 30*86400
        os.utime(snapshot/'last-used', (old, old))
        removed, failures = self.tool.prune(self.cache, 'f'*64, keep=0, max_age_days=7)
        self.assertEqual(removed, [])
        self.assertGreaterEqual(failures, 1)
        self.assertTrue((snapshot/'identity.json').is_file())
        self.assertTrue(Path(first['roles']['probe']['python']).is_file())
        running.kill()
        running.wait(timeout=30)
        running.stdout.close()
        removed, failures = self.tool.prune(self.cache, 'f'*64, keep=0, max_age_days=7)
        self.assertEqual((removed, failures), ([snapshot.name], 0))

    def test_new_snapshot_triggers_pruning(self):
        first = self.prepared()
        old = time.time() - 30*86400
        os.utime(Path(first['source']['snapshot'])/'last-used', (old, old))
        write(self.repo/'src/ars/app/runtime/__init__.py', '# edited\n')
        code, out, err = self.prepare(extra_args=['--keep', '1', '--max-age-days', '7'])
        self.assertEqual(code, 0, err)
        second = json.loads(out)
        self.assertEqual(self.published(), [second['source']['tree_sha256']])
        self.assertFalse(Path(first['roles']['probe']['python']).exists())
        self.assertTrue(Path(second['roles']['probe']['python']).is_file())

    def test_negative_prune_limits_are_usage_errors(self):
        for option in (['--keep', '-1'], ['--max-age-days', '-1']):
            code, out, err = self.prepare(extra_args=option)
            self.assertEqual((code, out), (1, ''), err)

    def test_cli_from_other_directory_prints_one_json_line(self):
        done = subprocess.run([sys.executable, '-I', '-B', str(TOOL), 'prepare', '--repo', str(self.repo),
                               '--cache-root', str(self.cache), '--role', 'probe='+sys.executable],
                              capture_output=True, text=True, cwd=self.root, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])['source']['package_digest'],
                         self.tool.checkout_identity(self.repo)['package_digest'])

    def test_optional_modules_are_reported_not_required(self):
        extra = self.root/'extra dir'
        write(extra/'optional_module_present_for_ars.py', 'VALUE = 1\n')
        result = self.prepared(extra=['probe='+str(extra)],
                               extra_args=['--optional', 'probe=optional_module_present_for_ars,optional_module_absent_for_ars'])
        self.assertEqual(result['roles']['probe']['optional_missing'], ['optional_module_absent_for_ars'])
        code, out, err = self.prepare(extra_args=['--optional', 'unknown=x'])
        self.assertEqual((code, out), (1, ''), err)

    def test_environment_record_and_repo_lock(self):
        result = self.prepared()
        self.assertIsNone(result['repo_lock_sha256'])
        self.assertIn('environment', result['roles']['probe'])
        write(self.repo/self.tool.REPO_LOCK, 'a==1 \\\r\n    --hash=sha256:00\r\n')
        lf = self.root/'lf.txt'
        write(lf, 'a==1 \\\n    --hash=sha256:00\n')
        digest = self.tool.lock_digest(self.repo/self.tool.REPO_LOCK)
        self.assertEqual(digest, self.tool.lock_digest(lf))
        self.assertEqual(self.prepared()['repo_lock_sha256'], digest)
        env = self.root/'env'
        python = env/('Scripts' if os.name == 'nt' else 'bin')/'python.exe'
        write(python, b'')
        self.assertIsNone(self.tool.environment_record(python, digest))  # no pyvenv.cfg: not an environment
        write(env/'pyvenv.cfg', 'home = x\n')
        self.assertIsNone(self.tool.environment_record(python, digest))  # no marker: not provisioned
        write(env/'ars-env.json', json.dumps({'name': 'main', 'created_utc': 't', 'python': {'version': '3.12.15'},
                                              'lock': {'sha256': digest}}))
        record = self.tool.environment_record(python, digest)
        self.assertEqual((record['name'], record['matches_repo_lock'], record['python_version']), ('main', True, '3.12.15'))
        self.assertFalse(self.tool.environment_record(python, '0' * 64)['matches_repo_lock'])
        self.assertIsNone(self.tool.environment_record(python, None)['matches_repo_lock'])


if __name__ == '__main__':
    unittest.main()
