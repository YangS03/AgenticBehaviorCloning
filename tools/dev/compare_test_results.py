"""Per-test records and comparison runner for unit and integration test suites.

record    run unit/integration suites, `ars dev check`, the import table and the behaviour
          fingerprint with one fixed command set, and write one JSON record. With
          --jobs-cpu/--jobs-cuda jobs run in parallel, scheduled
          longest-first on CPU and CUDA lanes; the unit suite runs as chunks of whole modules
          (--unit-chunk), and small CPU integration groups share imports. --cuda-modules / --cuda-unit-modules
          narrow the cuda profile (modules that do not read a device variable repeat their cpu run there).
          --select records exactly the named items on every requested profile: whole modules (test_x), classes
          (test_x.Class) and methods (test_x.Class.test_y), each routed to the suite whose tests/<suite>/ has the
          module file (unit/test_x or integration/test_x pins the suite). Without --select every module is recorded.
          --cuda-devices spreads the CUDA lanes over several GPUs (lane i on devices[i % n]).
env       print the variables one record test process gets (KEY=VALUE lines), for the module-run scripts in
          tools/scripts_linux and tools/scripts_win (tools/README.md).
frontend  run the editor node tests (tests/editor) and bundle check on a checkout (node may be local only).
compare   apply the section 5.2 rules to two records; exit 1 on any difference. Also lists the candidate's modules
          over the configured module time budget (over_budget; reported, not a difference).
"""
import argparse
import contextlib
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

SCHEMA = 'ars.layering-test-record.v1'
MANDATORY = ('test_scene_checkpoints', 'test_world_checkpoints', 'test_robot_checkpoints', 'test_host_checkpoints',
             'test_evaluation_checkpoints', 'test_checkpoint_undo',
             'test_checkpoint_capabilities', 'test_ex_s1_core', 'test_fba_robot', 'test_multicamera_observation')
PROFILES = {
    'cpu': dict(ARS_TEST_DEVICE='cpu', ARS_CHECKPOINT_DEVICE='cpu', ARS_FBA_TEST_DEVICE='cpu',
                ARS_CAMERA_TEST_DEVICE='cpu', ARS_TEST_GRAPH='0', ARS_CHECKPOINT_GRAPH='0'),
    'cuda': dict(ARS_TEST_DEVICE='cuda:0', ARS_CHECKPOINT_DEVICE='cuda:0', ARS_FBA_TEST_DEVICE='cuda:0',
                 ARS_CAMERA_TEST_DEVICE='cuda:0', ARS_TEST_GRAPH='0', ARS_CHECKPOINT_GRAPH='0'),
}
PACKAGES = ('newton', 'warp-lang', 'mujoco', 'mujoco-warp', 'numpy')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(root, base):
    root = Path(root)
    return {p.relative_to(base).as_posix(): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def digest(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '-c', f'safe.directory={Path(repo).resolve().as_posix()}', '-C', str(repo), *args],
                                   text=True, encoding='utf-8').strip()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


# ---------------------------------------------------------------- child: one unittest discovery

def child(args):
    if not args.batch:
        sys.exit(run_suite(args))
    failed = False
    original_path = sys.path.copy()
    for module in args.batch:
        started = time.perf_counter()
        out = Path(args.out).with_name(module + '.json')
        args.pattern, args.out = module + '.py', out
        code = run_suite(args)
        sys.path[:] = original_path
        write_json(out.with_suffix('.meta'), dict(returncode=code, duration=round(time.perf_counter() - started, 3)))
        failed |= bool(code)
    sys.exit(int(failed))


def run_suite(args):
    import unittest

    class Recorder(unittest.TextTestResult):
        records = {}

        def _record(self, test, status, err=None, reason=None):
            entry = self.records.setdefault(test.id(), dict(status='PASS'))
            started = getattr(self, '_started', {}).pop(test.id(), None)
            if started is not None:
                entry['duration'] = round(time.perf_counter() - started, 3)
            if status != 'PASS' or entry['status'] == 'PASS':
                entry['status'] = status
            if reason is not None:
                entry['reason'] = reason
            if err is not None:
                entry['exception'] = err[0].__module__ + '.' + err[0].__qualname__
                entry['message'] = str(err[1]).strip().splitlines()[0][:300] if str(err[1]).strip() else ''
            write_json(args.out, self.records)

        def startTest(self, test):
            self.__dict__.setdefault('_started', {})[test.id()] = time.perf_counter()
            super().startTest(test)

        def addSuccess(self, test):
            super().addSuccess(test)
            if test.id() not in self.records or self.records[test.id()]['status'] == 'PASS':
                self._record(test, 'PASS')

        def addFailure(self, test, err):
            super().addFailure(test, err)
            self._record(test, 'FAIL', err)

        def addError(self, test, err):
            super().addError(test, err)
            self._record(test, 'ERROR', err)

        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            self._record(test, 'SKIP', reason=reason)

        def addExpectedFailure(self, test, err):
            super().addExpectedFailure(test, err)
            self._record(test, 'XFAIL', err)

        def addUnexpectedSuccess(self, test):
            super().addUnexpectedSuccess(test)
            self._record(test, 'XPASS')

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            entry = self.records.setdefault(test.id(), dict(status='PASS'))
            entry['subtests'] = entry.get('subtests', 0) + 1
            if err is not None:
                failed = issubclass(err[0], test.failureException)
                entry.setdefault('failed_subtests', []).append(subtest._subDescription())
                self._record(test, 'FAIL' if failed else 'ERROR', err)

    if args.list:
        def flatten(suite):
            for item in suite:
                yield from flatten(item) if isinstance(item, unittest.TestSuite) else [item.id()]
        write_json(args.out, list(flatten(unittest.TestLoader().discover(args.start, pattern=args.pattern))))
        return
    write_json(args.out, {})
    if args.names or args.patterns:
        # A unit chunk: each module discovered on its own, so ids and import errors match one full discovery.
        parts = [unittest.TestLoader().discover(args.start, pattern=p) for p in args.patterns or ()]
        if args.names:
            # A module shard or selected classes/methods: same top-level directory as discovery, explicit test ids.
            sys.path.insert(0, str(Path(args.start).resolve()))
            parts.append(unittest.TestLoader().loadTestsFromNames(args.names))
        suite = unittest.TestSuite(parts)
    else:
        suite = unittest.TestLoader().discover(args.start, pattern=args.pattern)
    result = unittest.TextTestRunner(verbosity=2, resultclass=Recorder).run(suite)
    return int(not result.wasSuccessful())


# ---------------------------------------------------------------- record

# Host tool settings that pass through to the tests, like PATH; every other ARS_* variable is dropped.
HOST_PASSTHROUGH = ('ARS_BLENDER', 'ARS_BLENDER_THREADS')


def environment(repo, work, run, profile, label):
    env = {k: v for k, v in os.environ.items() if not k.startswith('ARS_') or k in HOST_PASSTHROUGH}
    if env.get('ARS_BLENDER_THREADS'):
        env['PXR_WORK_THREAD_LIMIT'] = env['ARS_OVRTX_THREADS'] = env['ARS_BLENDER_THREADS']
    temporary = Path(work) / 'runs' / run / label
    temporary.mkdir(parents=True, exist_ok=True)
    # Tests make ARS_TEST_TMP their TMPDIR (tests/unit/r2s_support.py) and Warp's NVRTC aborts on a TMPDIR
    # longer than ~125 characters, so the scratch directory is work/t/<hash of run and label>, not under the logs.
    scratch = Path(work) / 't' / hashlib.sha256(f'{run}/{label}'.encode()).hexdigest()[:8]
    fixed = dict(PYTHONDONTWRITEBYTECODE='1', ARS_TEST_TMP=str(scratch), ARS_DATA_ROOT=str(temporary / 'data'),
                 ARS_CACHE_ROOT=str(Path(work) / 'cache'),
                 # test_fba_robot reads assets from an explicit checkout; use the candidate itself.
                 ARS_FBA_ASSET_REPO=str(repo), **PROFILES[profile])
    scratch.mkdir(parents=True, exist_ok=True)
    env.update(fixed)
    return env, fixed, temporary


def print_environment(args):
    _, fixed, _ = environment(args.repo.resolve(), args.work.resolve(), args.run, args.profile, args.label)
    for key, value in {**fixed, **(THREAD_LIMITS if args.profile == 'cpu' else {})}.items():
        print(f'{key}={value}')


def descendants(pid):
    """PIDs below `pid` (Linux /proc; none elsewhere). Read while the tree is alive: a grandchild that started its own
    session (Stage.command, an ars worker) is still linked to its parent then, and lost once that parent is killed."""
    children = {}
    for entry in Path('/proc').glob('[0-9]*') if Path('/proc/self/stat').is_file() else ():
        try:
            parent = int((entry / 'stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(parent, []).append(int(entry.name))
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), ()):
            found.append(child)
            todo.append(child)
    return found


def signal_pid(pid, sig):
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def kill_tree(proc):
    """Kill a timed-out test process and every process below it, so no ars worker or check run outlives the gate."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True, check=False)
    else:
        import signal
        stopped = set()
        while tree := {proc.pid, *descendants(proc.pid)} - stopped:  # stop first: a stopped process forks no more
            for pid in tree:
                signal_pid(pid, signal.SIGSTOP)
            stopped |= tree
        for pid in stopped:
            signal_pid(pid, signal.SIGKILL)
    proc.wait()


def discover(python, script, start, pattern, env, temporary, timeout, tests=None, patterns=None, batch=None):
    out = temporary / 'results.json'
    command = [str(python), '-I', '-B', str(script), 'child', '--start', str(start), '--pattern', pattern, '--out', str(out)]
    if batch:
        command += ['--batch', *batch]
    if tests:
        command += ['--names', *tests]
    if patterns:
        command += ['--patterns', *patterns]
    started = time.perf_counter()
    with open(temporary / 'stdout.log', 'wb') as stdout, open(temporary / 'stderr.log', 'wb') as stderr:
        proc = subprocess.Popen(command, cwd=env['ARS_TEST_TMP'], env=env, stdout=stdout, stderr=stderr)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            code = 'TIMEOUT'
    tests = json.loads(out.read_text(encoding='utf-8')) if out.is_file() else {}
    return dict(command=command, returncode=code, duration=round(time.perf_counter() - started, 1), tests=tests,
                logs=str(temporary))


def import_table(repo):
    root = Path(repo) / 'src/ars'
    edges = []
    for path in sorted(root.rglob('*.py')):
        relative = path.relative_to(root)
        package = relative.parts[0].removesuffix('.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        top = set()

        def mark(body):
            for node in body:
                top.add(id(node))
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    for name in ('body', 'orelse', 'finalbody', 'handlers'):
                        if isinstance(getattr(node, name, None), list):
                            mark(getattr(node, name))
        mark(tree.body)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or '']
            for name in names:
                parts = name.split('.')
                if parts[0] == 'ars' and len(parts) > 1 and parts[1].removesuffix('.py') != package:
                    edges.append(dict(source=package, target=parts[1], file=relative.as_posix(), line=node.lineno,
                                      module=name, kind='top' if id(node) in top else 'lazy'))
    return edges


def probe(python, env):
    code = ('import json,sys,importlib.metadata as m\nv={}\n'
            f'for p in {PACKAGES!r}:\n'
            '    try:v[p]=m.version(p)\n    except Exception:v[p]=None\n'
            'import warp as wp\nwp.config.quiet=True\nwp.init()\n'
            'print(json.dumps(dict(executable=sys.executable,version=sys.version,packages=v,'
            'gpus=[d.name for d in wp.get_cuda_devices()])))')
    out = subprocess.run([str(python), '-I', '-B', '-c', code], env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def record(args):
    repo = args.repo.resolve()
    work = args.work.resolve()
    args.deferred_unit = deferred_units(args.output)
    args.selected = parse_select(args.select, repo) if getattr(args, 'select', None) is not None else None
    if work.is_relative_to(repo):
        raise SystemExit('work root must be outside the repository')
    python = Path(args.python or sys.executable)
    script = Path(__file__).resolve()
    run = args.stage + '-' + time.strftime('%Y%m%dT%H%M%S')
    base_env, _, _ = environment(repo, work, run, 'cpu', 'probe')
    before = tree_hashes(repo / 'src/ars', repo)
    report = dict(schema=SCHEMA, stage=args.stage, created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  command=[str(python), '-I', '-B', str(script), *sys.argv[1:]], repo=str(repo),
                  head=git(repo, 'rev-parse', 'HEAD'),
                  dirty=git(repo, 'status', '--porcelain', '--', 'src/ars', 'tests', 'tools/dev').splitlines(),
                  platform=platform.platform(), interpreter=probe(python, base_env), work=str(work), profiles=PROFILES,
                  sources=dict(src_ars=before, src_ars_digest=digest(before),
                               tests=tree_hashes(repo / 'tests', repo), tools_dev=tree_hashes(repo / 'tools/dev', repo),
                               editor=tree_hashes(repo / 'src/ars/front/editor/web', repo)),
                  suites={}, mandatory=list(MANDATORY))
    if args.selected is not None:
        report['selection'] = args.selected

    def run_profile(profile):
        if 'unit' in args.suites:
            units = unit_modules(args, profile, [p.stem for p in sorted((repo / 'tests/unit').glob('test*.py'))])
            env, fixed, temporary = environment(repo, work, run, profile, f'unit-{profile}')
            if units:
                named = selected_tests(args, 'unit', units)
                narrowed = unit_patterns(args, profile, [m for m in units if m not in named])
                report['suites'][f'unit-{profile}'] = dict(env=fixed, **discover(
                    python, script, repo / 'tests/unit', 'test*.py', env, temporary, args.timeout,
                    patterns=narrowed, tests=[t for ids in named.values() for t in ids]))
        if 'integration' in args.suites:
            modules = {}
            selected = integration_modules(args, profile)
            for path in sorted((repo / 'tests/integration').glob('test*.py')):
                if selected is not None and path.stem not in selected:
                    continue
                env, fixed, temporary = environment(repo, work, run, profile, f'integration-{profile}/{path.stem}')
                modules[path.stem] = dict(env=fixed, **discover(
                    python, script, repo / 'tests/integration', path.name, env, temporary, args.timeout,
                    tests=selected_tests(args, 'integration', [path.stem]).get(path.stem)))
                print(f'{profile} {path.stem}: rc={modules[path.stem]["returncode"]} {modules[path.stem]["duration"]}s', flush=True)
            report['suites'][f'integration-{profile}'] = dict(modules=modules)

    def run_fingerprint(device):
        env, fixed, temporary = environment(repo, work, run, 'cpu', 'fingerprint-' + device.replace(':', '-'))
        out = temporary / 'fingerprint.json'
        command = [str(python), '-I', '-B', str(script.with_name('layering_fingerprint.py')), '--repo', str(repo),
                   '--device', device, '--output', str(out)]
        result = subprocess.run(command, cwd=env['ARS_TEST_TMP'], env=env, capture_output=True, text=True)
        report.setdefault('fingerprint', {})[device] = dict(command=command, returncode=result.returncode, env=fixed,
            stderr=result.stderr[-4000:], result=json.loads(out.read_text(encoding='utf-8')) if out.is_file() else None)

    devices = list(args.fingerprint_devices) if 'fingerprint' in args.suites else []
    if args.jobs_cpu or args.jobs_cuda:
        record_lanes(args, repo, work, run, python, script, report, devices)
        devices = []
    elif args.parallel:
        # One lane per profile: its suites, then the fingerprint on its own device; each test
        # module still runs alone in its own process within the lane.
        from concurrent.futures import ThreadPoolExecutor
        lane_device = {'cpu': 'cpu', 'cuda': 'cuda:0'}
        def lane(profile):
            run_profile(profile)
            if lane_device.get(profile) in devices:
                run_fingerprint(lane_device[profile])
        with ThreadPoolExecutor(max_workers=len(args.profiles)) as pool:
            list(pool.map(lane, args.profiles))
        devices = [d for d in devices if d not in [lane_device.get(p) for p in args.profiles]]
    else:
        for profile in args.profiles:
            run_profile(profile)
    if 'static' in args.suites and 'static' not in report:
        env, fixed, temporary = environment(repo, work, run, 'cpu', 'static')
        check = subprocess.run([str(python), '-I', '-B', '-m', 'ars', 'dev', 'check', '--repo', str(repo)],
                               cwd=env['ARS_TEST_TMP'], env=env, capture_output=True, text=True)
        report['static'] = dict(dev_check_command=check.args, dev_check_returncode=check.returncode,
                                dev_check=json.loads(check.stdout) if check.stdout.strip().startswith('{') else check.stdout,
                                dev_check_stderr=check.stderr[-4000:], imports=import_table(repo))
    for device in devices:
        run_fingerprint(device)
    if args.frontend:
        frontend = json.loads(Path(args.frontend).read_text(encoding='utf-8'))
        local = report['sources']['editor']
        frontend['sources_match_remote'] = frontend.get('sources') == local
        report['frontend'] = frontend
    if tree_hashes(repo / 'src/ars', repo) != before:
        report['issues'] = ['src/ars changed during the record run']
    write_json(args.output, report)
    print(json.dumps(summary(report), indent=1))


def integration_modules(args, profile):
    """Integration modules recorded on this profile (None = all): --cuda-modules on cuda when given, else --modules;
    --select instead names them itself (narrowed on cuda by --cuda-modules when given)."""
    chosen = getattr(args, 'selected', None)
    if chosen is not None:
        names = set(chosen['integration'])
        return names & set(args.cuda_modules) if profile == 'cuda' and args.cuda_modules is not None else names
    if profile == 'cuda' and args.cuda_modules is not None:
        return set(args.cuda_modules)
    return set(args.modules) if args.modules else None


def parse_select(items, repo):
    """--select items -> {'unit': {module: None | [test ids]}, 'integration': {...}, 'unmatched': [items]}.
    An item is a module (test_x), a class (test_x.Class) or a method (test_x.Class.test_y); 'unit/' or 'integration/'
    (and 'tests/', '.py') may prefix it. It goes to every suite whose tests/<suite>/<module>.py exists in repo; None =
    the whole module, which wins over class or method items of the same module."""
    chosen, unmatched = dict(unit={}, integration={}), []
    for item in items:
        name = item.strip().removeprefix('tests/').removesuffix('.py')
        suites = ('unit', 'integration')
        if '/' in name:
            pinned, name = name.split('/', 1)
            suites = (pinned,) if pinned in suites else ()
        module = name.split('.')[0]
        found = [s for s in suites if module and (Path(repo) / 'tests' / s / f'{module}.py').is_file()]
        if not found:
            unmatched.append(item)
        for suite in found:
            ids = chosen[suite]
            if '.' not in name:
                ids[module] = None
            elif ids.get(module, []) is not None and name not in ids.setdefault(module, []):
                ids[module].append(name)
    return dict(chosen, unmatched=unmatched)


def selected_tests(args, suite, modules):
    """{module: [test ids]} of the given modules that --select narrows to classes or methods (whole modules absent)."""
    chosen = getattr(args, 'selected', None)
    if chosen is None:
        return {}
    return {m: chosen[suite][m] for m in modules if chosen[suite].get(m)}


def deferred_units(output):
    """ars-select and ars-pair put the plan beside both records, including split profile parts."""
    plan = Path(output).with_name('selection.json')
    return set(json.loads(plan.read_text(encoding='utf-8'))['selected'].get('deferred_unit', [])) if plan.is_file() else set()


def unit_patterns(args, profile, units):
    """File patterns of a narrowed unit suite; None = the whole suite in one discovery (no filter applies)."""
    if args.deferred_unit or getattr(args, 'selected', None) is not None or (
            profile == 'cuda' and args.cuda_unit_modules is not None):
        return [f'{m}.py' for m in units]


def unit_modules(args, profile, modules):
    """Unit modules recorded on this profile: all but the deferred ones, narrowed by --select (every profile) and, on
    cuda, also by --cuda-unit-modules (None = no narrowing; [] = none)."""
    chosen = getattr(args, 'selected', None)
    allowed = [None if chosen is None else chosen['unit']] + ([args.cuda_unit_modules] if profile == 'cuda' else [])
    return [m for m in modules if m not in args.deferred_unit and all(a is None or m in a for a in allowed)]


# ---------------------------------------------------------------- record: module-level parallel lanes

# Wall-clock gated modules run alone after the parallel phase (MUJOCO_ALIGNMENT_PLAN 4.4).
EXCLUSIVE = ('test_editor_deadline', 'test_render_stream')
THREAD_LIMITS = dict.fromkeys(('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                               'ARS_BLENDER_THREADS', 'ARS_OVRTX_THREADS', 'PXR_WORK_THREAD_LIMIT'), '1')
OOM = re.compile(rb'out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|Failed to allocate .* bytes on device', re.I)


def gpu_free_mib(device=None):
    """Free MiB on `device` (a CUDA lane's --cuda-devices entry), else on the GPU this record runs on: cuda:0, the first
    CUDA_VISIBLE_DEVICES entry (index or UUID, which nvidia-smi --id accepts). Without either, the minimum over all GPUs."""
    device = device or os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    try:
        out = subprocess.run(['nvidia-smi', *([f'--id={device}'] if device else []), '--query-gpu=memory.free',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
        return min(int(v) for v in out.split())
    except Exception:
        return None


def gpu_key(device=None):
    """Stable name of the GPU a CUDA lane runs on (its --cuda-devices entry, else the record's first
    CUDA_VISIBLE_DEVICES entry, else cuda:0): its UUID, so an index and a UUID of the same GPU share one lease."""
    device = device or os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip() or '0'
    try:
        out = subprocess.run(['nvidia-smi', f'--id={device}', '--query-gpu=uuid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return out[0] if out else None
    except Exception:
        return None


def gpu_heavy(repo):
    """CUDA modules that hold the GPU exclusively."""
    return set(budget_rules(repo).get('gpu', {}).get('heavy', ()))


def host_locks_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ars_host_locks', Path(__file__).resolve().parent / 'host_locks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GpuLeases:
    """One GpuLease per GPU of the record (host_locks.GpuLease), under <host lock dir>/gpu; inactive when off or
    without nvidia-smi, then hold() waits for nothing."""

    def __init__(self, enabled=True):
        locks = host_locks_module()
        self.active = enabled and locks.GpuLease.active()
        self.directory = locks.default_lock_dir() / 'gpu' if self.active else None
        self.make, self.leases = locks.GpuLease, {}

    @contextlib.contextmanager
    def hold(self, device, exclusive):
        lease = None
        if self.active:
            if device not in self.leases:
                key = gpu_key(device)
                self.leases[device] = self.make(self.directory, key) if key else None
            lease = self.leases[device]
        if lease is None:
            yield 0.0
            return
        with lease.hold(exclusive) as waited:
            yield waited


# ---------------------------------------------------------------- record: kernel store (--kernel-store)
# Warp names each compiled module directory by a hash of its source and options and each binary by its target, and
# publishes a module by renaming a finished build directory. A per-host store under <kernel-store>/<key> keeps those
# directories across records; the key adds the Warp/Newton versions, the driver and the GPU models so binaries from an
# incompatible build never mix. Each lane cache is seeded with hard links before its first job (lanes stay private
# caches) and its new modules are published back after the record. Store files are read-only so an in-place write
# fails instead of changing the store. Tests that pass their own cache directory stay cold.
LANE_KERNEL_DIRS = ('warp', 'warp-default', 'kernels/*')
UNFINISHED = re.compile(r'_p\d+_t\d+$')


def kernel_store_key(python):
    versions = subprocess.run([str(python), '-I', '-c', "import importlib.metadata as m; "
                               "print(m.version('warp-lang'), m.version('newton'))"],
                              capture_output=True, text=True, timeout=120, check=True).stdout.split()
    try:
        gpus = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except OSError:
        gpus = []
    driver = gpus[0].split(',')[0].strip() if gpus else 'none'
    models = hashlib.sha256('|'.join([platform.machine(), *sorted({g.split(',', 1)[-1].strip() for g in gpus})]).encode())
    return re.sub(r'[^0-9A-Za-z.+_-]', '_', f'warp-{versions[0]}_newton-{versions[1]}_driver-{driver}_{models.hexdigest()[:8]}')


def kernel_modules(root):
    """(relative path, directory) of every published Warp module under the lane kernel dirs of `root`."""
    found = []
    for top in [top for name in LANE_KERNEL_DIRS for top in Path(root).glob(name)]:
        for directory in [top, *(d for d in top.glob('*') if d.is_dir() and not d.name.startswith('wp_'))]:
            for module in directory.glob('wp_*') if directory.is_dir() else ():
                if module.is_dir() and not UNFINISHED.search(module.name):
                    found.append((module.relative_to(root), module))
    return found


def copy_module(source, target, link):
    """Copy one module directory under a temporary name and rename it into place, or, when it exists, add the files it
    lacks (Warp adds a binary per target to an existing module directory). Returns 1 if anything was added."""
    import shutil
    place = (lambda a, b: os.link(a, b)) if link else (lambda a, b: (shutil.copy2(a, b), os.chmod(b, 0o444)))
    stamp = f'{os.getpid()}-{time.monotonic_ns()}'
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f'.copy-{target.name}-{stamp}')
        temporary.mkdir()
        for f in source.iterdir():
            if f.is_file():
                place(f, temporary / f.name)
        try:
            os.rename(temporary, target)
            return 1
        except OSError:  # published meanwhile: merge below
            shutil.rmtree(temporary, ignore_errors=True)
    added = 0
    for f in source.iterdir():
        if f.is_file() and not (target / f.name).exists():
            temporary = target / f'.copy-{f.name}-{stamp}'
            place(f, temporary)
            try:
                os.link(temporary, target / f.name)  # fails if another writer placed it first
                added = 1
            except OSError:
                pass
            temporary.unlink()
    return added


def lane_cuda_env(device):
    """GPU variables of a CUDA lane process. device (a --cuda-devices entry) is a physical GPU, an nvidia-smi index or
    UUID; None keeps the record's own CUDA_VISIBLE_DEVICES, which the child inherits through environment().
    CUDA_DEVICE_ORDER=PCI_BUS_ID makes a CUDA index the nvidia-smi index (CUDA's default FASTEST_FIRST order can
    differ on a host with mixed GPUs), so the lane, the GPU lease (gpu_key, by nvidia-smi) and the free-VRAM check
    all mean the same physical GPU."""
    env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID')
    if device is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(device)
    return env


def lane_cache_env(cache):
    """Environment of one lane cache. The lane's tests and the workers they spawn share one kernel cache
    (ARS_SHARED_KERNEL_CACHE) under it, so a kernel compiles once per lane instead of once per scratch cache."""
    return dict(ARS_CACHE_ROOT=str(cache), WARP_CACHE_PATH=str(cache / 'warp-default'), ARS_SHARED_KERNEL_CACHE='1',
                ARS_KERNEL_CACHE_ROOT=str(cache / 'kernels'))


def seed_lane_cache(store, cache):
    if not store.is_dir():
        return 0
    cache.mkdir(parents=True, exist_ok=True)
    link = os.stat(store).st_dev == os.stat(cache).st_dev  # hard links on one filesystem, else copies
    return sum(copy_module(module, cache / relative, link) for relative, module in kernel_modules(store))


def publish_lane_cache(cache, store):
    return sum(copy_module(module, store / relative, link=False) for relative, module in kernel_modules(cache))


def list_tests(python, script, start, pattern, env, cwd):
    out = subprocess.run([str(python), '-I', '-B', str(script), 'child', '--start', str(start), '--pattern', pattern,
                          '--out', str(Path(cwd) / 'list.json'), '--list'], cwd=cwd, env=env, capture_output=True)
    if out.returncode:
        raise RuntimeError(f'cannot list {pattern}: {out.stderr[-2000:]!r}')
    return json.loads((Path(cwd) / 'list.json').read_text(encoding='utf-8'))


def shared_fixtures(path):
    """Classes with setUpClass (and '*module*' for setUpModule): their tests share state and stay together."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'setUpModule'}
    shared = {'*module*'} if names else set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(isinstance(f, ast.FunctionDef) and f.name == 'setUpClass' for f in node.body):
            shared.add(node.name)
    return shared


def selected_estimate(previous_tests, suite, ids):
    """Seconds of earlier runs of the tests under these ids (a class id covers its methods); 60 when unknown."""
    return sum(s for (where, test), s in previous_tests.items()
               if where == suite and any(test == i or test.startswith(i + '.') for i in ids)) or 60


def previous_durations(path):
    """(suite, module) -> module seconds and (suite, test id) -> seconds from an earlier record."""
    modules, tests = {}, {}
    if path is None:
        return modules, tests
    old = json.loads(Path(path).read_text(encoding='utf-8'))
    for suite, value in old.get('suites', {}).items():
        groups = value['modules'].items() if 'modules' in value else [('-', value)]
        for module, group in groups:
            modules[(suite, module)] = group.get('duration') or 0
            for test, entry in group.get('tests', {}).items():
                tests[(suite, test)] = entry.get('duration') or 0
    for device, value in (old.get('fingerprint') or {}).items():
        timings = ((value or {}).get('result') or {}).get('timings') or {}
        modules[('fingerprint', device)] = sum(timings.values())
    return modules, tests


UNIT_MODULE_ESTIMATE = 6   # s, a unit module without an earlier duration (the suite averages ~6 s per module)
UNIT_CHUNK_TIMEOUT = (600, 4)  # s floor and factor: a unit chunk is stopped after max(600 s, 4 x its estimate)
TEST_LINE = re.compile(r'^(\w+) \(([\w.]+)\)')  # a verbose unittest line: "test_x (module.Class.test_x)"


def unit_chunk_timeout(estimate):
    floor, factor = UNIT_CHUNK_TIMEOUT
    return int(max(floor, factor * estimate))


def running_test(stderr, recorded):
    """The test a killed chunk was running: the last test started in its verbose stderr without a recorded result."""
    last = None
    for line in stderr.splitlines():
        match = TEST_LINE.match(line)
        if match:
            name, owner = match.groups()
            last = owner if owner.endswith('.' + name) else owner + '.' + name
    return last if last is not None and last not in recorded else None


def unit_chunks(modules, suite, previous_tests, target):
    """Unit modules packed longest first into ceil(total / target) chunks, each chunk's modules in name order.
    Module estimates are the sums of their tests' earlier durations."""
    known = {}
    for (name, test), seconds in previous_tests.items():
        if name == suite:
            known[test.split('.', 1)[0]] = known.get(test.split('.', 1)[0], 0) + seconds
    estimate = {m: known.get(m) or UNIT_MODULE_ESTIMATE for m in modules}
    count = max(1, min(len(modules), -(-int(sum(estimate.values())) // max(1, int(target)))))
    bins = [[0.0, []] for _ in range(count)]
    for module in sorted(modules, key=lambda m: (-estimate[m], m)):
        chunk = min(bins, key=lambda b: b[0])
        chunk[0] += estimate[module]
        chunk[1].append(module)
    return [(round(load, 1), sorted(members)) for load, members in bins if members]


def merge_unit_chunks(ordered):
    """One unit suite entry from its chunks, same keys as a single discovery. A crash or timeout code wins over 1,
    as it would end the single process. A chunk that timed out or crashed gives each of its modules a return-code
    row (`module_returncodes`, compared as `<module> :: <process>`) and records the test it was running as TIMEOUT
    (or CRASH), so a hang names its test and the modules it kept from running."""
    codes = [r['returncode'] for _, r in ordered]
    worst = [c for c in codes if c not in (0, 1)]
    tests, modules = {}, {}
    for job, result in ordered:
        tests.update(result['tests'])
        if result['returncode'] in (0, 1):
            continue
        for pattern in job['patterns'] + [f'{m}.py' for m in job.get('named', ())]:
            modules[Path(pattern).stem] = result['returncode']
        stderr = Path(result['logs']) / 'stderr.log'
        running = running_test(stderr.read_text(encoding='utf-8', errors='replace'), result['tests']) if stderr.is_file() else None
        if running is not None:
            timeout = result['returncode'] == 'TIMEOUT'
            tests[running] = dict(status='TIMEOUT' if timeout else 'CRASH', chunk=job['shard'],
                                  reason=f'running when its unit chunk ended with {result["returncode"]}'
                                         + (f' after {job["timeout"]} s' if timeout and 'timeout' in job else ''))
    return dict(env=ordered[0][1]['env'], command=[r['command'] for _, r in ordered],
                returncode=worst[0] if worst else (1 if 1 in codes else 0),
                duration=round(sum(r['duration'] for _, r in ordered), 1), tests=tests, logs=[r['logs'] for _, r in ordered],
                module_returncodes=dict(sorted(modules.items())),
                chunks=[dict(chunk=j['shard'], modules=len(j['patterns']), tests=len(r['tests']), returncode=r['returncode'],
                             duration=r['duration'], estimate=j['estimate'], timeout=j.get('timeout'),
                             resource_retry=r.get('resource_retry'))
                        for j, r in ordered])


# Share imports only. Each module still builds and closes its own scenes.
CPU_GROUPS = (
    ('test_mujoco_body_bvh', 'test_multiccd_contact', 'test_restitution_bounce', 'test_newton_contact_capacity', 'test_contact_forces'),
    ('test_control_range_roundtrip', 'test_mjcf_actuator_overrides', 'test_contact_overrides', 'test_free_block_reference'),
    ('test_scene_rules', 'test_assembled_rest', 'test_agent_frames_scene'),
    ('test_joint_torques', 'test_ik_scene_collision', 'test_explore_state'),
)


def fuse_cpu_jobs(jobs):
    candidates = {j['module']: j for j in jobs if j['kind'] == 'integration' and j['lane'] == 'cpu' and 'shard' not in j}
    for group in CPU_GROUPS:
        members = [candidates[m] for m in group if m in candidates]
        if len(members) > 1:
            for job in members:
                jobs.remove(job)
            jobs.append(dict(members[0], batch=[j['module'] for j in members], estimate=sum(j['estimate'] for j in members)))


def batch_records(batch, result):
    root = Path(result['logs'])
    for module in batch:
        path = root / (module + '.json')
        meta = path.with_suffix('.meta')
        # A killed process must also fail modules it never reached.
        stats = json.loads(meta.read_text()) if meta.exists() else dict(returncode=result['returncode'] or 1, duration=0)
        if module == batch[-1] and result['returncode'] not in (0, 1):
            stats['returncode'] = result['returncode']
        yield module, dict(result, tests=json.loads(path.read_text()) if path.exists() else {}, **stats)


def record_lanes(args, repo, work, run, python, script, report, devices):
    """Merge parallel results under the same keys as the serial record."""
    import threading
    previous, previous_tests = previous_durations(args.durations)
    exclusive = set(args.exclusive if args.exclusive is not None else EXCLUSIVE)
    # An exclusive CUDA module holds its GPU alone, host-wide: another concurrent record
    # runs the same schedule, so both would start it together and overflow the GPU (cable cutting: 2 x ~20 GB > 32 GB).
    heavy = gpu_heavy(repo)
    leases = GpuLeases(args.gpu_lease)
    no_shard = set(args.no_shard or ())
    jobs = []

    def add(kind, lane, estimate, **job):
        jobs.append(dict(kind=kind, lane=lane, estimate=estimate, **job))

    for profile in args.profiles:
        lane = 'cuda' if profile == 'cuda' else 'cpu'
        units = unit_modules(args, profile, [p.stem for p in sorted((repo / 'tests/unit').glob('test*.py'))])
        named = selected_tests(args, 'unit', units)   # --select classes/methods: one extra process of their test ids
        named_ids = [t for ids in named.values() for t in ids]
        whole = [m for m in units if m not in named]
        if 'unit' in args.suites and units and args.unit_chunk > 0:
            chunks = unit_chunks(whole, f'unit-{profile}', previous_tests, args.unit_chunk) if whole else []
            for ordinal, (estimate, members) in enumerate(chunks):
                add('unit', lane, estimate, profile=profile, shard=f'chunk-{ordinal:02d}', shard_index=ordinal,
                    patterns=[f'{m}.py' for m in members], timeout=unit_chunk_timeout(estimate))
            if named:
                estimate = selected_estimate(previous_tests, f'unit-{profile}', named_ids)
                add('unit', lane, estimate, profile=profile, shard=f'chunk-{len(chunks):02d}', shard_index=len(chunks),
                    patterns=[], named=sorted(named), tests=named_ids, timeout=unit_chunk_timeout(estimate))
        elif 'unit' in args.suites and units:
            narrowed = unit_patterns(args, profile, whole)
            add('unit', lane, previous.get((f'unit-{profile}', '-'), 60), profile=profile,
                **(dict(patterns=narrowed) if narrowed is not None else {}), **(dict(tests=named_ids) if named else {}))
        if 'integration' in args.suites:
            suite = f'integration-{profile}'
            report['suites'][suite] = dict(modules={})
            selected = integration_modules(args, profile)
            for path in sorted((repo / 'tests/integration').glob('test*.py')):
                if selected is not None and path.stem not in selected:
                    continue
                estimate = previous.get((suite, path.stem), 120)
                target = 'exclusive' if path.stem in exclusive else lane
                ids = selected_tests(args, 'integration', [path.stem]).get(path.stem)
                if ids:   # --select classes/methods of this module: one process of just those ids
                    add('integration', target, selected_estimate(previous_tests, suite, ids), profile=profile,
                        module=path.stem, path=path.name, tests=ids)
                    continue
                if args.shard_over and estimate > args.shard_over and path.stem not in no_shard and target != 'exclusive':
                    env, _, temporary = environment(repo, work, run, profile, f'list-{profile}/{path.stem}')
                    ids = list_tests(python, script, repo / 'tests/integration', path.name, env, env['ARS_TEST_TMP'])
                    shared = shared_fixtures(path) if args.shard_by == 'auto' else set()
                    groups = {}
                    for test in ids:
                        owner = test.rsplit('.', 1)[0]
                        whole = args.shard_by == 'class' or '*module*' in shared or owner.split('.')[-1] in shared
                        groups.setdefault(owner if whole else test, []).append(test)
                    if len(groups) > 1:
                        overhead = max(0, estimate - sum(previous_tests.get((suite, t), 0) for t in ids))
                        for ordinal, (key, members) in enumerate(sorted(groups.items())):
                            add('integration', target, overhead + sum(previous_tests.get((suite, t), 0) for t in members),
                                profile=profile, module=path.stem, path=path.name, shard=key.split('.', 1)[-1],
                                shard_index=ordinal, shard_count=len(groups), tests=members)
                        continue
                add('integration', target, estimate, profile=profile, module=path.stem, path=path.name)
    for device in devices:
        add('fingerprint', 'cuda' if device != 'cpu' else 'cpu', previous.get(('fingerprint', device), 300), device=device)
    if 'static' in args.suites:
        add('static', 'cpu', 30)

    lock = threading.Lock()
    cuda_gate = threading.Lock()
    kernel_dir = args.kernel_store / kernel_store_key(python) if args.kernel_store and args.lane_caches else None
    # The host's pre-warmed OVRTX shader cache: each test process locks a slot of it (world.render.ovrtx.cache).
    ovrtx_root = args.ovrtx_cache or (args.kernel_store.parent / 'ovrtx-cache' if args.kernel_store else None)
    seeded, kernel_seeded = set(), {}
    running = {}  # CUDA processes running per device (None: the record's own GPU)
    samples, shards, unit_parts, log, retries = [], {}, {}, [], []
    started_all = time.perf_counter()

    def execute(job, lane_name, retry=False, device=None):
        if job.get('profile') == 'cuda' or job['kind'] == 'fingerprint' and job['device'] != 'cpu':
            # Shared GPU lease for every CUDA process; exclusive for heavy modules and resource retries.
            alone = retry or job.get('module') in heavy
            with leases.hold(device, alone) as waited:
                result, meta = run_job(job, lane_name, retry, device)
            meta.update(gpu_lease='exclusive' if alone else 'shared', gpu_lease_wait=round(waited, 1))
            return result, meta
        return run_job(job, lane_name, retry, device)

    def run_job(job, lane_name, retry=False, device=None):
        cpu_lane = job['lane'] == 'cpu'
        if job['kind'] == 'fingerprint':
            env, fixed, temporary = environment(repo, work, run, 'cpu', 'fingerprint-' + job['device'].replace(':', '-')
                                                + ('/resource-retry' if retry else ''))
        else:
            label = {'unit': f'unit-{job.get("profile")}', 'static': 'static'}.get(job['kind'])
            if job['kind'] == 'unit' and 'shard' in job:
                label += '/' + job['shard']
            if 'batch' in job:
                label = f'integration-cpu/batch-{job["module"]}'
            elif job['kind'] == 'integration':
                label = f'integration-{job["profile"]}/{job["module"]}' + (
                    f'/shard-{job["shard_index"]:02d}' if 'shard' in job else '')
            env, fixed, temporary = environment(repo, work, run, job.get('profile', 'cpu'),
                                                label + ('/resource-retry' if retry else ''))
        lane_env = dict(THREAD_LIMITS) if cpu_lane else {}
        if ovrtx_root is not None:
            lane_env['ARS_OVRTX_CACHE_ROOT'] = str(ovrtx_root)
        lane_env.update(lane_cuda_env(device))
        if args.lane_caches:
            # One persistent cache per lane: no two processes compile into the same Warp cache at once.
            cache = work / 'cache' / 'lanes' / lane_name
            lane_env.update(lane_cache_env(cache))
            if kernel_dir is not None:
                with lock:
                    first = lane_name not in seeded
                    seeded.add(lane_name)
                if first:
                    kernel_seeded[lane_name] = seed_lane_cache(kernel_dir, cache)
        env.update(lane_env)
        begin = time.perf_counter() - started_all
        if job['kind'] in ('unit', 'integration'):
            start = repo / ('tests/unit' if job['kind'] == 'unit' else 'tests/integration')
            result = dict(env=fixed, **discover(python, script, start, job.get('path', 'test*.py'), env, temporary,
                                                job.get('timeout', args.timeout), tests=job.get('tests'),
                                                patterns=job.get('patterns') or None, batch=job.get('batch')))
        elif job['kind'] == 'fingerprint':
            out = temporary / 'fingerprint.json'
            command = [str(python), '-I', '-B', str(script.with_name('layering_fingerprint.py')), '--repo', str(repo),
                       '--device', job['device'], '--output', str(out)]
            done = subprocess.run(command, cwd=env['ARS_TEST_TMP'], env=env, capture_output=True, text=True)
            result = dict(command=command, returncode=done.returncode, env=fixed, stderr=done.stderr[-4000:],
                          result=json.loads(out.read_text(encoding='utf-8')) if out.is_file() else None)
        else:
            check = subprocess.run([str(python), '-I', '-B', '-m', 'ars', 'dev', 'check', '--repo', str(repo)],
                                   cwd=env['ARS_TEST_TMP'], env=env, capture_output=True, text=True)
            result = dict(dev_check_command=check.args, dev_check_returncode=check.returncode,
                          dev_check=json.loads(check.stdout) if check.stdout.strip().startswith('{') else check.stdout,
                          dev_check_stderr=check.stderr[-4000:], imports=import_table(repo))
        end = time.perf_counter() - started_all
        oom = False
        if job['lane'] == 'cuda' and result.get('returncode') not in (0, None):
            blobs = [(temporary / n).read_bytes() for n in ('stdout.log', 'stderr.log') if (temporary / n).is_file()]
            oom = any(OOM.search(b) for b in blobs + [(result.get('stderr') or '').encode()])
        meta = dict(kind=job['kind'], lane=lane_name, begin=round(begin, 1), end=round(end, 1), estimate=job['estimate'],
                    lane_env=lane_env, oom=oom, retry=retry,
                    **{k: job[k] for k in ('profile', 'module', 'shard', 'device', 'batch') if k in job})
        return result, meta

    def store(job, result, meta):
        with lock:
            log.append(meta)
            if job['kind'] == 'unit' and 'shard' in job:
                unit_parts.setdefault(job['profile'], {})[job['shard_index']] = (job, result)
            elif job['kind'] == 'unit':
                report['suites'][f'unit-{job["profile"]}'] = result
            elif job['kind'] == 'fingerprint':
                report.setdefault('fingerprint', {})[job['device']] = result
            elif job['kind'] == 'static':
                report['static'] = result
            elif 'batch' in job:
                report['suites']['integration-cpu']['modules'].update(batch_records(job['batch'], result))
            elif 'shard' in job:
                shards.setdefault((job['profile'], job['module']), {})[job['shard_index']] = (job, result)
            else:
                report['suites'][f'integration-{job["profile"]}']['modules'][job['module']] = result
            code = result.get('returncode', result.get('dev_check_returncode'))
            print(f'[{meta["end"]:7.1f}s] {meta["lane"]:9s} {job["kind"]} {job.get("profile", job.get("device", ""))} '
                  f'{job.get("module", "")} {job.get("shard", "")} rc={code} {round(meta["end"] - meta["begin"], 1)}s', flush=True)

    fuse_cpu_jobs(jobs)
    queues = {}
    for job in sorted(jobs, key=lambda j: -j['estimate']):
        queues.setdefault(job['lane'], []).append(job)

    def worker(lane, index):
        name = f'{lane}-{index}'
        # --cuda-devices: CUDA lane i runs on devices[i % n], each lane keeping its own cache (lane name) as before
        device = args.cuda_devices[index % len(args.cuda_devices)] if lane == 'cuda' and args.cuda_devices else None
        while True:
            with lock:
                if not queues.get(lane):
                    return
                job = queues[lane].pop(0)
            if lane == 'cuda':
                # Free-memory throttle: never start a CUDA module below the floor while another runs.
                with cuda_gate:
                    while True:
                        free = gpu_free_mib(device)
                        samples.append((round(time.perf_counter() - started_all, 1), free))
                        with lock:
                            busy = running.get(device, 0)
                        if free is None or free >= args.cuda_min_free_mib or busy == 0:
                            break
                        time.sleep(2)
                    with lock:
                        running[device] = running.get(device, 0) + 1
                    time.sleep(args.cuda_stagger)
            try:
                result, meta = execute(job, name, device=device)
            finally:
                if lane == 'cuda':
                    with lock:
                        running[device] -= 1
            if meta['oom']:
                with lock:
                    retries.append((job, result, meta))
                    log.append(meta)
                continue
            store(job, result, meta)

    lanes = [threading.Thread(target=worker, args=(lane, i), daemon=True)
             for lane, count in (('cpu', args.jobs_cpu), ('cuda', args.jobs_cuda)) for i in range(max(1, count))
             if queues.get(lane)]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    parallel_wall = time.perf_counter() - started_all
    # Resource failures: rerun once serially with nothing else running and label them.
    for job, first, meta in retries:
        result, again = execute(job, 'serial-retry', retry=True)
        result['resource_retry'] = dict(reason='cuda-oom', first_returncode=first.get('returncode'),
                                        first_logs=first.get('logs'), still_oom=again['oom'])
        store(job, result, again)
    for job in queues.get('exclusive', []):
        result, meta = execute(job, 'exclusive')
        store(job, result, meta)
    for profile, parts in sorted(unit_parts.items()):
        report['suites'][f'unit-{profile}'] = merge_unit_chunks([parts[i] for i in sorted(parts)])
    for (profile, module), parts in sorted(shards.items()):
        ordered = [parts[i] for i in sorted(parts)]
        tests = {}
        for _, result in ordered:
            tests.update(result['tests'])
        failing = [r['returncode'] for _, r in ordered if r['returncode'] != 0]
        report['suites'][f'integration-{profile}']['modules'][module] = dict(
            env=ordered[0][1]['env'], command=[r['command'] for _, r in ordered],
            returncode=failing[0] if failing else 0, duration=round(sum(r['duration'] for _, r in ordered), 1),
            tests=tests, logs=[r['logs'] for _, r in ordered],
            shards=[dict(shard=j['shard'], tests=len(r['tests']), returncode=r['returncode'], duration=r['duration'],
                         resource_retry=r.get('resource_retry')) for j, r in ordered])
    kernel_store = None
    if kernel_dir is not None:
        published = sum(publish_lane_cache(work / 'cache' / 'lanes' / lane, kernel_dir) for lane in sorted(seeded))
        kernel_store = dict(path=str(kernel_dir), seeded=kernel_seeded, published=published)
    report['parallel'] = dict(jobs_cpu=args.jobs_cpu, jobs_cuda=args.jobs_cuda, shard_over=args.shard_over,
                              shard_by=args.shard_by, unit_chunk=args.unit_chunk, lane_caches=args.lane_caches, exclusive=sorted(exclusive),
                              cuda_min_free_mib=args.cuda_min_free_mib, cuda_devices=args.cuda_devices, thread_limits=THREAD_LIMITS,
                              gpu_heavy=sorted(heavy), gpu_lease=str(leases.directory) if leases.active else None,
                              durations_from=str(args.durations) if args.durations else None,
                              parallel_wall=round(parallel_wall, 1), wall=round(time.perf_counter() - started_all, 1),
                              resource_retries=len(retries), jobs=sorted(log, key=lambda m: m['begin']),
                              gpu_free_samples=samples[::5], kernel_store=kernel_store)


def frontend(args):
    repo = args.repo.resolve()
    editor = repo / 'src/ars/front/editor/web'
    files = sorted(p.relative_to(repo).as_posix() for p in (repo / 'tests/editor').glob('*.test.mjs'))
    test = subprocess.run(['node', '--test', '--test-reporter=tap', *files], cwd=repo, capture_output=True, text=True,
                          encoding='utf-8')
    tests = {}
    stack = []
    for line in test.stdout.splitlines():
        match = re.match(r'^(\s*)(ok|not ok) \d+ - (.*?)(\s+#\s*(SKIP|TODO).*)?$', line)
        if match:
            depth = len(match.group(1)) // 4
            del stack[depth:]
            name = ' > '.join(stack + [match.group(3)])
            tests[name] = 'SKIP' if match.group(5) else ('PASS' if match.group(2) == 'ok' else 'FAIL')
        subtest = re.match(r'^(\s*)# Subtest: (.*)$', line)
        if subtest:
            depth = len(subtest.group(1)) // 4
            del stack[depth:]
            stack.append(subtest.group(2))
    build = subprocess.run(['node', 'tools/build.mjs', '--check'], cwd=editor, capture_output=True, text=True, encoding='utf-8')
    version = subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip()
    totals = {k: int(v) for k, v in re.findall(r'^# (tests|suites|pass|fail|cancelled|skipped|todo) (\d+)$', test.stdout, re.M)}
    write_json(args.output, dict(node=version, editor=str(editor), test_command=test.args, test_returncode=test.returncode,
        totals=totals, tests=tests, build_command=build.args, build_returncode=build.returncode,
        build_output=(build.stdout + build.stderr)[-2000:], sources=tree_hashes(editor, repo)))
    print(json.dumps(dict(totals=totals, test_returncode=test.returncode, build_returncode=build.returncode)))


# ---------------------------------------------------------------- compare

def flat_tests(report):
    tests = {}
    for suite, value in report.get('suites', {}).items():
        groups = value['modules'].items() if 'modules' in value else [('', value)]
        for module, group in groups:
            tests[(suite, module or '-', '<process>')] = dict(status='RC_' + str(group['returncode']))
            for name, code in group.get('module_returncodes', {}).items():
                tests[(suite, name, '<process>')] = dict(status='RC_' + str(code))
            for test, entry in group['tests'].items():
                tests[(suite, module or '-', test)] = entry
    return tests


def summary(report):
    counts = {}
    for (suite, _, test), entry in flat_tests(report).items():
        if test != '<process>':
            bucket = counts.setdefault(suite, {})
            bucket[entry['status']] = bucket.get(entry['status'], 0) + 1
    return dict(stage=report['stage'], head=report['head'], tests=counts,
                dev_check=(report.get('static') or {}).get('dev_check', {}).get('status') if isinstance(
                    (report.get('static') or {}).get('dev_check'), dict) else None,
                fingerprint={d: v['returncode'] for d, v in (report.get('fingerprint') or {}).items()},
                frontend=(report.get('frontend') or {}).get('totals'))


def over_budget(report, rules):
    """Modules of report over the configured [budget] rules (parsed map), longest first per suite.
    An integration module counts its recorded duration, a unit module the sum of its tests; modules in
    [budget.exceptions] or nightly on that profile ([l2].nightly, nightly_<profile>) are left out."""
    budget, l2 = rules.get('budget') or {}, rules.get('l2') or {}
    exceptions = budget.get('exceptions') or {}
    rows = []
    for suite, value in sorted(report.get('suites', {}).items()):
        kind, _, profile = suite.partition('-')
        nightly = set(l2.get('nightly', [])) | set(l2.get(f'nightly_{profile}', []))
        if kind == 'integration' and 'modules' in value:
            limit = budget.get(f'integration_{profile}')
            seconds = {module: group.get('duration') or 0 for module, group in value['modules'].items()}
        elif kind == 'unit':
            limit, seconds = budget.get('unit'), {}
            for test, entry in value.get('tests', {}).items():
                module = test.split('.')[0]
                seconds[module] = seconds.get(module, 0) + (entry.get('duration') or 0)
        else:
            continue
        if limit is None:
            continue
        for module, total in sorted(seconds.items(), key=lambda item: -item[1]):
            if total > limit and module not in exceptions and module not in nightly:
                rows.append(dict(suite=suite, module=module, seconds=round(total, 1), budget=limit))
    return rows


def budget_rules(repo):
    """Parsed test map config of repo ({} without one)."""
    import tomllib
    path = Path(repo) / 'tests' / 'test_map.toml'
    return tomllib.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


CUDA_STATE = ('state', 'continuation', 'fields', 'initial_fields')


def strip_cuda_state(value):
    """CUDA fingerprints compare identity/digest fields exactly; state numbers are reported separately."""
    if isinstance(value, dict):
        return {k: strip_cuda_state(v) for k, v in value.items() if k not in CUDA_STATE}
    if isinstance(value, list):
        return [strip_cuda_state(v) for v in value]
    return value


def compare(args):
    a = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
    b = json.loads(Path(args.candidate).read_text(encoding='utf-8'))
    # A reused full baseline may include RL failures absent from a blocking record.
    deferred = deferred_units(args.candidate)
    unit = a['suites'].get('unit-cpu')
    if deferred and unit:
        unit['tests'] = {t: v for t, v in unit['tests'].items() if deferred.isdisjoint(t.split('.'))}
        if unit['returncode'] in (0, 1):
            unit['returncode'] = int(any(v['status'] in ('FAIL', 'ERROR') for v in unit['tests'].values()))
    differences = []
    notes = []

    def diff(rule, item, before, after):
        differences.append(dict(rule=rule, item=item, baseline=before, candidate=after))

    # Rule 1 and 2: identical test ids, statuses, skip reasons and failure exception types.
    ta, tb = flat_tests(a), flat_tests(b)
    for key in sorted(ta.keys() | tb.keys()):
        name = ' :: '.join(key)
        for report, rows in ((a, ta), (b, tb)):
            # A unit module's return-code row exists only when its chunk timed out or crashed: absent means RC_0
            # when that side recorded the chunked unit suite, so a new hang reads RC_0 -> RC_TIMEOUT.
            suite = report.get('suites', {}).get(key[0])
            if key not in rows and key[2] == '<process>' and key[1] != '-' and suite is not None and 'chunks' in suite:
                rows[key] = dict(status='RC_0')
        if key not in tb or key not in ta:
            diff('1-test-set', name, ta.get(key, {}).get('status', 'ABSENT'), tb.get(key, {}).get('status', 'ABSENT'))
            continue
        x, y = ta[key], tb[key]
        if x['status'] != y['status']:
            diff('2-status', name, x['status'], y['status'])
        elif x['status'] == 'SKIP' and x.get('reason') != y.get('reason'):
            diff('2-skip-reason', name, x.get('reason'), y.get('reason'))
        elif x['status'] in ('FAIL', 'ERROR') and x.get('exception') != y.get('exception'):
            diff('2-exception', name, x.get('exception'), y.get('exception'))
        elif x['status'] in ('FAIL', 'ERROR') and x.get('message') != y.get('message'):
            notes.append(f'{name}: same exception type, message differs: {x.get("message")!r} -> {y.get("message")!r}')
    # Rule 3: behaviour fingerprint.
    fa, fb = a.get('fingerprint') or {}, b.get('fingerprint') or {}
    for device in sorted(fa.keys() | fb.keys()):
        x, y = (fa.get(device) or {}).get('result'), (fb.get(device) or {}).get('result')
        if x is None or y is None:
            diff('3-fingerprint', device, 'present' if x else 'ABSENT', 'present' if y else 'ABSENT')
            continue
        exact = device == 'cpu'
        cx, cy = (x, y) if exact else (strip_cuda_state(x), strip_cuda_state(y))
        for scene in sorted(cx['scenes'].keys() | cy['scenes'].keys()):
            sx, sy = cx['scenes'].get(scene), cy['scenes'].get(scene)
            if json.dumps(sx, sort_keys=True) != json.dumps(sy, sort_keys=True):
                keys = sorted(k for k in (sx or {}).keys() | (sy or {}).keys()
                              if json.dumps((sx or {}).get(k), sort_keys=True) != json.dumps((sy or {}).get(k), sort_keys=True))
                diff('3-fingerprint', f'{device}/{scene}', keys, 'differs')
        if not exact:
            for scene in sorted(x['scenes']):
                if json.dumps(x['scenes'][scene], sort_keys=True) != json.dumps(y['scenes'].get(scene), sort_keys=True):
                    notes.append(f'{device}/{scene}: CUDA state-dependent fields {CUDA_STATE} differ; compare with test tolerances')
                    if args.strict_cuda_state:
                        diff('3-cuda-state', f'{device}/{scene}', 'baseline', 'differs')
    # Rule 4: `ars dev check` only loses this stage's planned exceptions.
    da = ((a.get('static') or {}).get('dev_check') or {})
    db = ((b.get('static') or {}).get('dev_check') or {})
    if isinstance(da, dict) and isinstance(db, dict):
        if db.get('status') != 'PASS' and da.get('status') == 'PASS':
            diff('4-dev-check', 'status', da.get('status'), db.get('status'))
        new_issues = sorted(set(db.get('issues', [])) - set(da.get('issues', [])))
        if new_issues:
            diff('4-dev-check', 'new issues', [], new_issues)
        planned = set(args.planned_removals or ())
        ea, eb = set(da.get('layer_exceptions', [])), set(db.get('layer_exceptions', []))
        for added in sorted(eb - ea):
            diff('4-dev-check', 'exception added', None, added)
        for removed in sorted(ea - eb):
            if removed.split()[0] not in planned:
                diff('4-dev-check', 'unplanned exception removal', removed, None)
        for kept in sorted(eb):
            if kept.split()[0] in planned:
                diff('4-dev-check', 'planned exception still present', kept, kept)
    else:
        diff('4-dev-check', 'output', str(da)[:200], str(db)[:200])
    # Rule 5: frontend test count and results, bundle check.
    xa, xb = a.get('frontend') or {}, b.get('frontend') or {}
    if xa.get('tests') != xb.get('tests') or xa.get('totals') != xb.get('totals'):
        changed = sorted(k for k in (xa.get('tests') or {}).keys() | (xb.get('tests') or {}).keys()
                         if (xa.get('tests') or {}).get(k) != (xb.get('tests') or {}).get(k))
        diff('5-frontend', 'tests', xa.get('totals'), [xb.get('totals'), changed[:20]])
    if xb and (xb.get('build_returncode') != 0 or not xb.get('sources_match_remote')):
        diff('5-frontend', 'bundle check / source match', 0, [xb.get('build_returncode'), xb.get('sources_match_remote')])
    # Test sources: only import lines may change, and only for modules moved in this stage.
    sa, sb = a['sources']['tests'], b['sources']['tests']
    renames = [tuple(item.split('=', 1)) for item in args.renames or ()]
    test_changes = []
    for path in sorted(sa.keys() | sb.keys()):
        if sa.get(path) != sb.get(path):
            test_changes.append(path)
    if test_changes and args.repo:
        for path in test_changes:
            if path not in sa or path not in sb:
                diff('1-test-sources', path, 'present' if path in sa else 'ABSENT', 'present' if path in sb else 'ABSENT')
                continue
            old = git(args.repo, 'show', f'{a["head"]}:{path}') if path.endswith('.py') else None
            new = (Path(args.repo) / path).read_text(encoding='utf-8') if path.endswith('.py') else None
            if old is None or not imports_only(old, new, renames):
                diff('1-test-sources', path, 'baseline', 'non-import change')
            else:
                notes.append(f'{path}: import-only change')
    elif test_changes:
        diff('1-test-sources', 'changed test files (pass --repo to verify import-only)', None, test_changes)
    # Time budget: reported for visibility, not treated as a regression diff.
    slow = over_budget(b, budget_rules(args.repo or Path(__file__).resolve().parents[2]))
    notes += [f'over budget: {r["suite"]}/{r["module"]} {r["seconds"]} s > {r["budget"]} s' for r in slow]
    result = dict(baseline=args.baseline, candidate=args.candidate, baseline_head=a['head'], candidate_head=b['head'],
                  baseline_sources=a['sources']['src_ars_digest'], candidate_sources=b['sources']['src_ars_digest'],
                  planned_removals=sorted(args.planned_removals or ()), differences=differences, notes=notes,
                  over_budget=slow, test_changes=test_changes, verdict='PASS' if not differences else 'FAIL')
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    sys.exit(0 if not differences else 1)


def imports_only(old, new, renames=()):
    """True when only import statements, and module-path strings of moved modules, differ."""
    def strip(source, renames=()):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            # mock.patch('<module>.<name>') targets are import paths of the moved module.
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for before, after in renames:
                    if node.value == before or node.value.startswith(before + '.'):
                        node.value = after + node.value[len(before):]
            for field in ('body', 'orelse', 'finalbody'):
                body = getattr(node, field, None)
                if isinstance(body, list):
                    kept = [n for n in body if not isinstance(n, (ast.Import, ast.ImportFrom))]
                    setattr(node, field, kept or [ast.Pass()])
        return ast.dump(tree, include_attributes=False)
    return strip(old, renames) == strip(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    c = commands.add_parser('child')
    c.add_argument('--start', required=True)
    c.add_argument('--pattern', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--names', nargs='*', help='explicit test ids (a module shard) instead of discovery')
    c.add_argument('--list', action='store_true', help='write the discovered test ids to --out and exit')
    c.add_argument('--batch', nargs='+', help='CPU integration modules with separate discoveries and records')
    c.add_argument('--patterns', nargs='*', help='file patterns discovered one by one into one run (a unit chunk)')
    r = commands.add_parser('record')
    r.add_argument('--repo', type=Path, required=True)
    r.add_argument('--work', type=Path, required=True)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--stage', required=True)
    r.add_argument('--python')
    r.add_argument('--profiles', nargs='+', default=['cpu', 'cuda'], choices=sorted(PROFILES))
    r.add_argument('--suites', nargs='+', default=['unit', 'integration', 'static', 'fingerprint'],
                   choices=['unit', 'integration', 'static', 'fingerprint'])
    r.add_argument('--fingerprint-devices', nargs='+', default=['cpu', 'cuda:0'])
    r.add_argument('--modules', nargs='*', help='integration modules to record (default all)')
    r.add_argument('--cuda-modules', nargs='*', help='integration modules on the cuda profile instead of --modules')
    r.add_argument('--cuda-unit-modules', nargs='*', help='unit modules on the cuda profile (default all)')
    r.add_argument('--select', nargs='*', help='record only these items on every profile: modules, classes '
                   '(test_x.Class) or methods (test_x.Class.test_y), unit or integration by file (prefix unit/ or '
                   'integration/ to pin one); --cuda-modules / --cuda-unit-modules still narrow the cuda profile')
    r.add_argument('--frontend', type=Path)
    r.add_argument('--timeout', type=int, default=3600,
                   help='s per process; a unit chunk uses max(600 s, 4 x its estimate) instead')
    r.add_argument('--parallel', action='store_true', help='run the device profiles concurrently, one lane each')
    r.add_argument('--jobs-cpu', type=int, default=0, help='module-level parallel: concurrent CPU-profile processes')
    r.add_argument('--jobs-cuda', type=int, default=0, help='module-level parallel: concurrent CUDA-profile processes')
    r.add_argument('--durations', type=Path, help='earlier record whose durations order the jobs longest-first')
    r.add_argument('--shard-over', type=float, default=0, help='split modules slower than this (s) into shards')
    r.add_argument('--shard-by', choices=['auto', 'class', 'method'], default='auto',
                   help='auto: per method, except classes with setUpClass (and modules with setUpModule) stay whole')
    r.add_argument('--no-shard', nargs='*', help='modules kept whole (shared setUpClass state)')
    r.add_argument('--unit-chunk', type=float, default=300,
                   help='module-level parallel: unit modules packed into processes of about this many seconds '
                        '(estimates from --durations); 0 runs the unit suite as one process')
    r.add_argument('--exclusive', nargs='*', help=f'modules run alone after the parallel phase (default {EXCLUSIVE})')
    r.add_argument('--lane-caches', action=argparse.BooleanOptionalAction, default=True,
                   help='one persistent ARS/Warp cache per lane under <work>/cache/lanes')
    r.add_argument('--kernel-store', type=Path,
                   help='per-host store of compiled Warp modules that seeds the lane caches and keeps their new modules')
    r.add_argument('--ovrtx-cache', type=Path,
                   help='per-host OVRTX shader cache root (slots warmed by ars dev prewarm --ovrtx --ovrtx-slots N); '
                        'every test process locks one slot (ARS_OVRTX_CACHE_ROOT); default: ovrtx-cache beside --kernel-store')
    r.add_argument('--cuda-min-free-mib', type=int, default=1536)
    r.add_argument('--cuda-devices', nargs='+', help='physical GPUs (nvidia-smi indices or UUIDs, not indices into the '
                   "record's own CUDA_VISIBLE_DEVICES) for the CUDA lanes: lane i runs with CUDA_VISIBLE_DEVICES="
                   'devices[i %% n] and CUDA_DEVICE_ORDER=PCI_BUS_ID; default: every lane on the GPU of the record itself')
    r.add_argument('--cuda-stagger', type=float, default=3.0, help='seconds between CUDA process starts')
    r.add_argument('--gpu-lease', action=argparse.BooleanOptionalAction, default=True,
                   help='host-wide per-GPU lease: CUDA processes shared, [gpu] heavy modules and OOM retries alone '
                        '(Linux; ARS_GPU_LEASE=0 also turns it off)')
    r.add_argument('--host-lock', action=argparse.BooleanOptionalAction, default=None,
                   help='hold a host test slot (tools/dev/host_locks.py; yields to perf phases); default on Windows hosts')
    e = commands.add_parser('env', help='variables of one record test process, KEY=VALUE per line; the caller '
                                        'also drops its own ARS_* variables, as record does')
    e.add_argument('--repo', type=Path, required=True)
    e.add_argument('--work', type=Path, required=True)
    e.add_argument('--profile', choices=sorted(PROFILES), default='cpu')
    e.add_argument('--label', required=True)
    e.add_argument('--run', default='modules')
    f = commands.add_parser('frontend')
    f.add_argument('--repo', type=Path, required=True)
    f.add_argument('--output', type=Path, required=True)
    m = commands.add_parser('compare')
    m.add_argument('baseline')
    m.add_argument('candidate')
    m.add_argument('--planned-removals', nargs='*', help='exception groups removed in this stage, e.g. L1 L4')
    m.add_argument('--repo', type=Path, help='repository used to verify import-only test changes')
    m.add_argument('--output', type=Path)
    m.add_argument('--strict-cuda-state', action='store_true')
    m.add_argument('--renames', nargs='*', help='moved modules old=new; their dotted path strings may change in tests')
    args = parser.parse_args()
    if args.command == 'record':
        # A full record is a heavy job on a shared host: acquire one host test slot.
        import importlib.util
        spec = importlib.util.spec_from_file_location('ars_host_locks', Path(__file__).resolve().parent / 'host_locks.py')
        host_locks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host_locks)
        with host_locks.heavy_job(f'record {args.stage} -> {args.output}', use=args.host_lock):
            record(args)
        return
    dict(child=child, env=print_environment, frontend=frontend, compare=compare)[args.command](args)


if __name__ == '__main__':
    main()
