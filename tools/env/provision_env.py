"""Build, verify and derive the ARS main environment (stdlib only, Python >= 3.10, Windows or Linux x86-64).

    python tools/env/provision_env.py lock    [--platform windows|linux] [--output FILE] [--constraint FILE]... [--uv UV] [common]
    python tools/env/provision_env.py build   [--uv UV] [--force] [--find-links DIR] [common]
    python tools/env/provision_env.py verify  [--env DIR] [--repo DIR] [--no-nyx-frame] [--json FILE] [common]
    python tools/env/provision_env.py dev-venv WORKTREE OUT [--env DIR] [--force] [common]

    common options: --artifact-root DIR (default: the launchers' order in tools/launch/artifact_root.py; build
    creates the repository default rather than falling back to the legacy root), --cache-dir DIR (uv
    download/unpack cache, UV_CACHE_DIR; lock and build default to <ArtifactRoot>/cache/uv, a persistent cache)
    and --temp-dir DIR (TEMP/TMP for this tool and every process it starts).
    They apply to this invocation only; nothing machine- or user-wide is changed.

There is ONE ARS environment, <ArtifactRoot>/envs/main (see SETUP.md). It holds the editor server,
the physics worker, the test dependencies and the Nyx renderer; ARS itself is never installed in it.

lock      resolves requirements.in (CPython 3.12) for one platform with uv into that platform's lock, every line
          hashed, and appends requirements-nodeps.in pinned without its dependencies. Each platform has its own lock
          (PLATFORMS: main.lock.txt for Windows, main.linux.lock.txt for Linux; --platform, default this host), and
          a requirements line with a '; sys_platform == "..."' marker belongs to that platform only. Packages in the
          platform's indexes (torch) resolve only from their own index (an explicit uv index), everything else from
          PyPI. Existing pins are kept unless an input changed (uv reads the previous lock as preferences; a
          platform without a lock yet is seeded from the Windows lock, so shared packages keep their versions).
          --output writes the lock elsewhere (e.g. to compare a re-resolution with the committed lock).
build     installs uv-managed CPython PYTHON_VERSION into <ArtifactRoot>/python (no PATH shims, no registry
          entry), creates <ArtifactRoot>/envs/main.new with the standard venv module, installs the lock with
          --no-deps --require-hashes (PyPI lines, then each INDEXES package from its index only; --find-links
          may supply already downloaded wheels, which must still match the lock hashes), runs verify, writes
          ars-env.json (the completeness marker; keys a host added to the old one, such as "blender", are kept)
          and agent.md, then renames main.new to main (a previous main
          becomes main.prev). Nothing else is touched.
verify    checks an environment against the lock: exact distributions, imports, CUDA in Warp and PyTorch,
          no auto-imported .pth or site hooks, no installed ars, and (with --repo and CUDA) one real Nyx frame
          through the repository's render-stream test. Prints one JSON report; exit 1 when a check fails.
dev-venv  creates a small venv on the main environment's base Python whose only .pth puts WORKTREE/src first
          and the main environment's site-packages second, so "-I" child processes import that worktree.

Lock identity: launchers, ars_runtime.py and "ars dev check" compare the line-ending-normalised SHA-256 of this
platform's lock (tools/env/main.lock.txt on Windows, tools/env/main.linux.lock.txt on Linux) with lock.sha256 in
ars-env.json (checkouts are CRLF or LF depending on autocrlf).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote

SCHEMA = 'ars.env.v1'
DEV_VENV_SCHEMA = 'ars.dev-venv.v1'
TOOL_VERSION = 1
ENV_NAME = 'main'
PYTHON_VERSION = '3.12.15'
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REQUIREMENTS, NODEPS = HERE/'requirements.in', HERE/'requirements-nodeps.in'
# One lock per platform, all resolved from the same requirements*.in. Windows keeps PyTorch cu126: cu128 needs an
# NVIDIA driver >= 570. Linux takes cu128, the first CUDA build with sm_120 (RTX 50xx) kernels.
PLATFORMS = {
    'windows': {'sys_platform': 'win32', 'python_platform': 'x86_64-pc-windows-msvc', 'lock': 'main.lock.txt',
                'indexes': {'torch': 'https://download.pytorch.org/whl/cu126',
                            'torchvision': 'https://download.pytorch.org/whl/cu126'},
                'torch_source': 'https://download.pytorch.org/whl/cu126 only (explicit index, CUDA 12.6 build)'},
    # glibc >= 2.35 (Ubuntu 22.04+): gs-nyx 0.1.12 ships manylinux_2_35 wheels only.
    'linux': {'sys_platform': 'linux', 'python_platform': 'x86_64-manylinux_2_35', 'lock': 'main.linux.lock.txt',
              'indexes': {'torch': 'https://download.pytorch.org/whl/cu128',
                          'torchvision': 'https://download.pytorch.org/whl/cu128'},
              'torch_source': 'https://download.pytorch.org/whl/cu128 only (explicit index, CUDA 12.8 build)'},
}
HOST = 'windows' if sys.platform == 'win32' else 'linux' if sys.platform.startswith('linux') else None
_HOST = PLATFORMS[HOST or 'windows']
LOCK = HERE/_HOST['lock']
LOCK_RELATIVE = 'tools/env/' + _HOST['lock']
MARKER = 'ars-env.json'
MIN_FREE_BYTES = 16 * 1024**3  # env ~5.5 GB copied out of a ~3 GB download cache, plus headroom
PLATFORM = _HOST['python_platform']
NODEPS_BANNER = '# ---- installed without their declared dependencies (requirements-nodeps.in) ----'
# Wheels that ship an auto-imported .pth that ARS does not need; build removes them and records it.
REMOVABLE_PTH = {'distutils-precedence.pth': 'setuptools (torch dependency); only redirects "import distutils"',
                 'gs_nyx_preload.pth': 'gs-nyx; imports gs_nyx_preload, which preloads libdrm on Linux only (no-op on Windows)'}
# Import names checked in every environment (distribution -> module).
MODULES = {'aiohttp': 'aiohttp', 'numpy': 'numpy', 'warp-lang': 'warp', 'newton': 'newton', 'mujoco': 'mujoco',
           'mujoco-warp': 'mujoco_warp', 'scipy': 'scipy', 'trimesh': 'trimesh', 'pillow': 'PIL', 'mink': 'mink',
           'qpsolvers': 'qpsolvers', 'daqp': 'daqp', 'coacd': 'coacd', 'rtree': 'rtree',
           'superdex-physics': 'superdex', 'torch': 'torch', 'gs-nyx': 'gs_nyx'}
PATCH_MODULES = ('ars_basket_contact_demo',)  # scene patches that must never auto-load (ars_runtime.py)
# Packages resolved and installed only from their own index (never PyPI), by canonical name, on this host.
INDEXES = _HOST['indexes']
SOURCES = {
    'default': f'PyPI (https://pypi.org/simple), pinned by version and SHA-256 in {_HOST["lock"]}',
    'torch': _HOST['torch_source'],
    'torchvision': _HOST['torch_source'],
    'warp-lang': 'https://github.com/NVIDIA/warp/releases v1.19.0 (direct wheel URL, CUDA 12 build)',
    'gs-nyx': ('PyPI gs-nyx 0.1.12 (Genesis AI, https://github.com/Genesis-Embodied-AI/nyx-for-genesis); the '
               'wheel metadata has NO license field, so redistribution terms are unknown: do not vendor or re-host it'),
    'superdex-physics': 'PyPI superdex-physics 1.0.0 (Apache-2.0), installed without its declared dependencies',
    'newton-neural': ('github.com/newton-physics/newton-neural PR #8 commit 64911417 (Apache-2.0; source archive, Linux '
                      'only), installed without its declared dependencies; the NeDO weights in it are research-only'),
}
NAME_RE = re.compile(r'[-_.]+')
PLATFORM_MARKER_RE = re.compile(r"""^(.*?)\s*;\s*sys_platform\s*==\s*["']([^"']+)["']\s*$""")
SENTINEL = 'ARS-ENV-PROBE:'


class Failure(Exception):
    pass


def _utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def canonical(name):
    return NAME_RE.sub('-', name).lower()


def lock_digest(path):
    """SHA-256 of the lock with CRLF normalised to LF, or None when it does not exist."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def parse_lock(text):
    """{canonical name: version} for every requirement line of a uv-generated, hashed lock (None: source archive URL)."""
    pins = {}
    for raw in text.replace('\\\r\n', ' ').replace('\\\n', ' ').splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line or line.startswith('-'):
            continue
        requirement = line.split(';', 1)[0].split(' --hash', 1)[0].strip()
        if ' @ ' in requirement:
            name, url = (part.strip() for part in requirement.split(' @ ', 1))
            wheel = unquote(url.rsplit('/', 1)[-1])
            parts = wheel.split('-')
            if wheel.endswith(('.tar.gz', '.zip')):
                pins[canonical(name)] = None  # a source archive, pinned by its hash; the URL carries no version
            elif len(parts) < 3 or not wheel.endswith('.whl'):
                raise Failure(f'cannot read the version of direct URL requirement {name}: {url}')
            else:
                pins[canonical(name)] = parts[1]
        elif '==' in requirement:
            name, version = (part.strip() for part in requirement.split('==', 1))
            pins[canonical(name.split('[', 1)[0])] = version
        else:
            raise Failure(f'lock line is not an exact pin: {raw.strip()}')
    return pins


def env_python(env):
    return Path(env)/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def read_marker(env):
    try:
        return json.loads((Path(env)/MARKER).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def host_settings(env, marker):
    """Keys of env's existing ars-env.json that the build does not write: settings added on this host (e.g. "blender",
    "codex_api"), which a rebuild keeps instead of dropping."""
    return {key: value for key, value in (read_marker(env) or {}).items() if key not in marker}


def artifact_root(explicit=None, require_existing=True):
    """{'path', 'source', ...} from tools/launch/artifact_root.py (the launchers' resolution order).

    build passes require_existing=False: it creates the repository default instead of using the legacy root."""
    spec = importlib.util.spec_from_file_location('ars_artifact_root', REPO/'tools'/'launch'/'artifact_root.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        return module.resolve(explicit, require_existing=require_existing)
    except LookupError as error:
        raise Failure(str(error)) from None


def default_env(args):
    return Path(args.env) if args.env else Path(artifact_root(args.artifact_root)['path'])/'envs'/ENV_NAME


def _child_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', '__PYVENV_LAUNCHER__')}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run(command, *, timeout=None, check=True, env=None, cwd=None):
    started = time.monotonic()
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, encoding='utf-8',
                          errors='replace', timeout=timeout, env=env or _child_env(), cwd=cwd, stdin=subprocess.DEVNULL)
    done.seconds = round(time.monotonic() - started, 2)
    if check and done.returncode:
        tail = '\n'.join((done.stderr or done.stdout).strip().splitlines()[-15:])
        raise Failure(f'command failed (exit {done.returncode}): {" ".join(map(str, command))}\n{tail}')
    return done


def find_uv(given):
    uv = given or shutil.which('uv')
    if not uv or not Path(uv).is_file():
        raise Failure('uv not found on PATH; install uv (https://docs.astral.sh/uv/) or pass --uv')
    return str(Path(uv).resolve())


def probe(python, code, *args, timeout=600, env=None):
    done = run([python, '-I', '-B', '-c', code, *args], timeout=timeout, check=False, env=env)
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(SENTINEL):
            return json.loads(line[len(SENTINEL):]), done
    return None, done


# ---------------------------------------------------------------- lock

def requirement_lines(path, platform=None):
    """The requirement lines of a requirements*.in for one platform (default this host), markers removed.

    A line may end in a single '; sys_platform == "<win32|linux>"' marker: it then belongs to that platform only.
    Any other marker is rejected, so what each lock resolves stays readable from the file."""
    wanted = PLATFORMS[platform or HOST or 'windows']['sys_platform']
    known = {conf['sys_platform'] for conf in PLATFORMS.values()}
    lines = []
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if ';' in line:
            match = PLATFORM_MARKER_RE.match(line)
            if not match or match.group(2) not in known:
                raise Failure(f'{Path(path).name}: only one sys_platform == "{"|".join(sorted(known))}" marker is '
                              f'supported: {line}')
            if match.group(2) != wanted:
                continue
            line = match.group(1)
        lines.append(line)
    return lines


def compile_project(requirements, indexes=None):
    """A throwaway pyproject.toml whose explicit uv indexes pin the index packages (default INDEXES) to their index."""
    indexes = INDEXES if indexes is None else indexes
    names = [canonical(re.split(r'[\s=<>!~;@\[]', r, 1)[0]) for r in requirements]
    unknown = sorted(set(indexes) - set(names))
    if unknown:
        raise Failure(f'INDEXES names packages that requirements.in does not list: {", ".join(unknown)}')
    lines = ['[project]', 'name = "ars-main-env"', 'version = "0"', 'requires-python = ">=3.12,<3.13"',
             'dependencies = [', *(f'    {json.dumps(r)},' for r in requirements), ']', '', '[tool.uv.sources]']
    lines += [f'{name} = {{ index = "{name}-index" }}' for name in indexes]
    for name, url in indexes.items():
        lines += ['', '[[tool.uv.index]]', f'name = "{name}-index"', f'url = "{url}"', 'explicit = true']
    return '\n'.join(lines) + '\n'


def lock(args):
    uv = find_uv(args.uv)
    platform = args.platform or HOST
    if platform not in PLATFORMS:
        raise Failure(f'no lock platform for {sys.platform}; pass --platform {"|".join(PLATFORMS)}')
    conf = PLATFORMS[platform]
    target = Path(args.output).resolve() if args.output else HERE/conf['lock']
    # Previous pins are preferences, so unrelated packages do not drift; a new platform starts from the Windows pins.
    seed = next((p for p in (HERE/conf['lock'], HERE/PLATFORMS['windows']['lock']) if p.is_file()), None)
    with tempfile.TemporaryDirectory(prefix='ars-lock-') as temporary:
        main = Path(temporary)/'main.txt'
        nodeps = Path(temporary)/'nodeps.txt'
        project = Path(temporary)/'pyproject.toml'
        project.write_text(compile_project(requirement_lines(REQUIREMENTS, platform), conf['indexes']), encoding='utf-8')
        nodeps_in = Path(temporary)/'requirements-nodeps.in'
        nodeps_in.write_text(''.join(line + '\n' for line in requirement_lines(NODEPS, platform)), encoding='utf-8')
        if seed:
            main.write_text(seed.read_text(encoding='utf-8').split(NODEPS_BANNER, 1)[0], encoding='utf-8')
        common = ['pip', 'compile', '--generate-hashes', '--python-version', '3.12', '--python-platform',
                  conf['python_platform'], '--no-header', '--quiet']
        constraints = [x for c in args.constraint for x in ('--constraint', str(Path(c).resolve()))]
        run([uv, *common, *constraints, project, '-o', main], timeout=None, cwd=temporary)
        run([uv, *common, '--no-deps', '--no-annotate', nodeps_in, '-o', nodeps], timeout=None, cwd=temporary)
        indexes = ''.join(f'#   {name}: {url}\n' for name, url in conf['indexes'].items())
        header = ('# ARS main environment lock: generated by "python tools/env/provision_env.py lock" from\n'
                  '# tools/env/requirements.in and tools/env/requirements-nodeps.in. Do not edit by hand.\n'
                  '# Install only with "provision_env.py build" (uv pip install --no-deps --require-hashes): PyPI for every\n'
                  '# line except these, which come only from their own index:\n' + indexes)
        text = header + main.read_text(encoding='utf-8').rstrip() + '\n\n' + NODEPS_BANNER + '\n' + \
            nodeps.read_text(encoding='utf-8').strip() + '\n'
    pins = parse_lock(text)
    target.write_text(text, encoding='utf-8', newline='\n')
    return {'status': 'PASS', 'platform': platform, 'lock': str(target), 'sha256': lock_digest(target),
            'packages': len(pins), 'pins': pins}


# ---------------------------------------------------------------- verify

INVENTORY = r'''
import glob, importlib.metadata as md, importlib.util, json, os, site, sys
dists = {}
for d in md.distributions():
    name = d.metadata['Name']
    if name:
        dists[name] = d.version
pth = {}
for directory in site.getsitepackages():
    for f in sorted(glob.glob(os.path.join(glob.escape(directory), '*.pth'))):
        with open(f, 'rb') as h:
            lines = h.read().decode('utf-8', 'replace').splitlines()
        pth[f] = [l for l in lines if l.startswith(('import ', 'import\t'))]
spec = lambda m: importlib.util.find_spec(m) is not None
print(%r + json.dumps({'version': sys.version.split()[0], 'executable': sys.executable, 'prefix': sys.prefix,
    'base_prefix': sys.base_prefix, 'dists': dists, 'pth': pth,
    'hooks': {m: spec(m) for m in ('sitecustomize', 'usercustomize')},
    'patches': {m: spec(m) for m in sys.argv[1].split(',')}, 'ars': spec('ars'),
    'specs': {m: spec(m) for m in sys.argv[2].split(',')}}))
''' % SENTINEL

IMPORT_ONE = r'''
import importlib, json, sys, time
t = time.perf_counter(); importlib.import_module(sys.argv[1])
print(%r + json.dumps({'ms': round((time.perf_counter() - t) * 1000)}))
''' % SENTINEL

BYTECODE = r'''
import importlib.util, json, os, sys
out = {}
for m in sys.argv[1].split(','):
    s = importlib.util.find_spec(m)
    if s is None or not (s.origin or '').endswith('.py'):
        continue
    root = os.path.dirname(s.origin) if s.submodule_search_locations else None
    files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith('.py')] if root else [s.origin]
    out[m] = {'py': len(files), 'missing': sum(not os.path.exists(importlib.util.cache_from_source(f)) for f in files),
              'origin_compiled': os.path.exists(importlib.util.cache_from_source(s.origin))}
print(%r + json.dumps(out))
''' % SENTINEL

CUDA_WARP = r'''
import json, warp as wp
wp.config.quiet = True; wp.init()
count = wp.get_cuda_device_count()
print(%r + json.dumps({'warp': wp.config.version, 'cuda_devices': count,
    'device': wp.get_device('cuda:0').name if count else None}))
''' % SENTINEL

CUDA_TORCH = r'''
import json, torch
ok = torch.cuda.is_available()
print(%r + json.dumps({'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'cuda_available': ok,
    'device': torch.cuda.get_device_name(0) if ok else None}))
''' % SENTINEL


def verify_env(env, repo=None, nyx_frame=True, lock_path=LOCK):
    env = Path(env).resolve()
    python = env_python(env)
    checks = []

    def check(name, ok, **details):
        status = ok if isinstance(ok, str) else ('PASS' if ok else 'FAIL')
        checks.append({'name': name, 'status': status, **details})
        return status == 'PASS'

    if not python.is_file():
        check('interpreter', False, python=str(python))
        return _report(env, checks, None)
    pins = parse_lock(Path(lock_path).read_text(encoding='utf-8'))
    inventory, done = probe(python, INVENTORY, ','.join(PATCH_MODULES), ','.join(MODULES.values()))
    if inventory is None:
        check('inventory', False, error=(done.stderr or done.stdout)[-2000:])
        return _report(env, checks, None)
    check('python version', inventory['version'] == PYTHON_VERSION, found=inventory['version'], expected=PYTHON_VERSION)
    home = _pyvenv_home(env)
    check('base interpreter outside any checkout', not _inside_checkout(home), home=home)
    installed = {canonical(k): v for k, v in inventory['dists'].items()}
    missing = sorted(set(pins) - set(installed))
    extra = sorted(set(installed) - set(pins))
    wrong = {k: {'lock': pins[k], 'installed': installed[k]} for k in sorted(set(pins) & set(installed))
             if pins[k] is not None and pins[k] != installed[k]}
    check('distributions exactly match the lock', not (missing or extra or wrong), packages=len(installed),
          missing=missing, extra=extra, version_mismatch=wrong, lock_sha256=lock_digest(lock_path))
    auto = {Path(f).name: lines for f, lines in inventory['pth'].items() if lines}
    check('no auto-imported .pth files', not auto, auto_import_pth=auto, pth_files=[Path(f).name for f in inventory['pth']])
    hooks = sorted(m for m, found in {**inventory['hooks'], **inventory['patches']}.items() if found)
    check('no site hooks or scene patches importable', not hooks, found=hooks)
    check('ars is not installed (launchers run the checkout snapshot)', not inventory['ars'])
    absent = sorted(m for m, found in inventory['specs'].items() if not found)
    check('all main modules found', not absent, missing=absent)
    timings, failed = {}, {}
    for module in MODULES.values():
        if module in absent:
            continue
        out, done = probe(python, IMPORT_ONE, module, timeout=300)
        if out is None:
            failed[module] = (done.stderr or done.stdout).strip().splitlines()[-1:] or ['no output']
        else:
            timings[module] = out['ms']
    check('every main module imports in a fresh process', not failed, import_ms=timings, failed=failed)
    compiled, done = probe(python, BYTECODE, ','.join(m for m in MODULES.values() if m not in absent), timeout=300)
    stale = sorted(m for m, c in (compiled or {}).items() if not c['origin_compiled'])
    check('site-packages byte-compiled (launchers run python -B)', compiled is not None and not stale,
          not_compiled=stale, files=compiled or {'error': (done.stderr or done.stdout)[-500:]})
    warp, done = probe(python, CUDA_WARP, timeout=300)
    check('Warp sees a CUDA device', bool(warp and warp['cuda_devices']), **(warp or {'error': done.stderr[-500:]}))
    torch, done = probe(python, CUDA_TORCH, timeout=300)
    check('PyTorch CUDA available', bool(torch and torch['cuda_available']), **(torch or {'error': done.stderr[-500:]}))
    if repo and nyx_frame:
        _nyx_frame(env, Path(repo).resolve(), check, cuda=bool(torch and torch['cuda_available']))
    return _report(env, checks, inventory)


def _report(env, checks, inventory):
    failed = [c['name'] for c in checks if c['status'] == 'FAIL']
    return {'schema': 'ars.env-verify.v1', 'env': str(env), 'created_utc': _utc_now(),
            'status': 'FAIL' if failed else 'PASS', 'failed': failed, 'checks': checks,
            'packages': dict(sorted((inventory or {}).get('dists', {}).items(), key=lambda kv: kv[0].lower()))}


def _pyvenv_home(env):
    try:
        for line in (Path(env)/'pyvenv.cfg').read_text(encoding='utf-8').splitlines():
            key, sep, value = line.partition('=')
            if sep and key.strip() == 'home':
                return value.strip()
    except OSError:
        pass
    return None


def _inside_checkout(path):
    if not path:
        return True
    for parent in (Path(path), *Path(path).parents):
        if (parent/'.git').exists() or (parent/'pyproject.toml').exists():
            return True
    return False


def _nyx_frame(env, repo, check, cuda):
    """Render through the real Nyx renderer: tests/integration/test_render_stream.py Nyx, on cuda:0."""
    if not cuda:
        return check('one Nyx frame (render-stream Nyx test)', 'SKIP', reason='no CUDA in PyTorch')
    test = repo/'tests/integration/test_render_stream.py'
    if not test.is_file():
        return check('one Nyx frame (render-stream Nyx test)', 'SKIP', reason=f'{test} not found')
    with tempfile.TemporaryDirectory(prefix='ars-env-nyx-') as temporary:
        venv = Path(temporary)/'venv'
        make_dev_venv(repo, venv, env, agent_note=False, require_marker=False)
        done = run([env_python(venv), '-I', '-B', '-m', 'unittest', 'discover', '-s', repo/'tests/integration',
                    '-p', 'test_render_stream.py', '-k', 'Nyx', '-v'], timeout=1800, check=False, cwd=temporary,
                   env=_child_env(ARS_CAMERA_TEST_DEVICE='cuda:0', ARS_TEST_TMP=Path(temporary)/'tmp'))
        tail = done.stderr.strip().splitlines()[-6:]
        ran = re.search(r'Ran (\d+) test', done.stderr)
        ok = done.returncode == 0 and ran and int(ran.group(1)) > 0 and 'skipped' not in done.stderr.split('Ran', 1)[-1]
        return check('one Nyx frame (render-stream Nyx test)', bool(ok), seconds=done.seconds, output_tail=tail)


def verify(args):
    env = default_env(args)
    report = verify_env(env, args.repo or REPO, not args.no_nyx_frame)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return report


# ---------------------------------------------------------------- build

AGENT_ENV = '''# agent.md

- Path:`{path}`
- Kind: ARS main environment (the only dependency environment; see SETUP.md)
- Created:{created}, `python tools/env/provision_env.py build` (lock `tools/env/main.lock.txt`, SHA-256 `{lock}`, repository {head})
- Base interpreter:`{home}` (CPython {version})
- Use: default dependency environment of the editor server and worker, the CLI, the tests and Nyx rendering. ARS itself is not installed here; the launcher runs the current checkout with tools/launch/ars_runtime.py.
- Rules: do not pip install anything here; a dependency change goes requirements.in → lock → build. No .pth file with automatic imports (verify checks this).
- State: verified ({verify}). ars-env.json is the completion marker and identity record.

## Cleanup
A new main environment renames the old one to main.prev; once the new one works, main.prev can be deleted.
'''

AGENT_PYTHON = '''# agent.md

- Path:`{path}`
- Kind: CPython installation managed by uv (`uv python install {version} --install-dir`, --no-bin --no-registry)
- Created:{created}, `python tools/env/provision_env.py build`
- Use: base interpreter of the ARS main environment (envs\\main) and its dev-venvs; holds no third-party packages.
- Cleanup: do not delete it while envs\\main or a dev-venv uses it as home.
'''


def _install_python(uv, root):
    target = root/'python'
    run([uv, 'python', 'install', PYTHON_VERSION, '--install-dir', target, '--no-bin', '--no-registry'], timeout=1800)
    found = sorted(target.glob(f'cpython-{PYTHON_VERSION}-*/python.exe' if os.name == 'nt'
                               else f'cpython-{PYTHON_VERSION}-*/bin/python3'))
    if not found:
        raise Failure(f'uv did not install CPython {PYTHON_VERSION} under {target}')
    agent = target/'agent.md'
    if not agent.exists():
        agent.write_text(AGENT_PYTHON.format(path=target, version=PYTHON_VERSION, created=_utc_now()), encoding='utf-8')
    return found[-1]


def _remove_pth(env):
    removed = []
    for site_dir in (env/'Lib'/'site-packages',) if os.name == 'nt' else env.glob('lib/python*/site-packages'):
        for pth in sorted(site_dir.glob('*.pth')):
            lines = pth.read_text(encoding='utf-8', errors='replace').splitlines()
            if any(line.startswith(('import ', 'import\t')) for line in lines):
                if pth.name not in REMOVABLE_PTH:
                    raise Failure(f'{pth.name} would auto-import code on every start; add an explicit decision to '
                                  'REMOVABLE_PTH or drop the package that ships it')
                removed.append({'file': pth.name, 'sha256': hashlib.sha256(pth.read_bytes()).hexdigest(),
                                'reason': REMOVABLE_PTH[pth.name]})
                pth.unlink()
    return removed


def _git_head(repo):
    try:
        out = run(['git', '-c', 'safe.directory='+Path(repo).as_posix(), '-C', repo, 'rev-parse', 'HEAD'], timeout=60)
        dirty = run(['git', '-c', 'safe.directory='+Path(repo).as_posix(), '-C', repo, 'status', '--porcelain', '--',
                     'tools/env'], timeout=60)
        return out.stdout.strip(), bool(dirty.stdout.strip())
    except (Failure, OSError, subprocess.SubprocessError):
        return None, None


def split_lock(text, indexes=None):
    """(PyPI part, {index package name: its requirement block}) of a lock; comments stay with the PyPI part.

    indexes: the lock platform's index packages (default INDEXES, this host's)."""
    indexes = INDEXES if indexes is None else indexes
    rest, own, current = [], {}, None
    for line in text.splitlines(keepends=True):
        if line.strip() and not line[0].isspace() and not line.startswith('#'):
            name = canonical(re.split(r'[\s=<>!~;@\[]', line.strip(), 1)[0])
            current = own.setdefault(name, []) if name in indexes else rest
        elif not line.strip() or (line.startswith('#') and not line.startswith('#   ')):
            current = rest
        (current if current is not None else rest).append(line)
    missing = sorted(set(indexes) - set(own))
    if missing:
        raise Failure(f'the lock has no pinned line for {", ".join(missing)}')
    return ''.join(rest), {name: ''.join(lines) for name, lines in own.items()}


def install_lock(uv, python, find_links, temporary):
    """uv pip install the lock without dependency resolution: PyPI lines, then each INDEXES package from its index.

    --compile-bytecode: uv writes no .pyc by default and the launchers run python -B, so without it every start
    re-parses the sources (warp import 2.5 s instead of 0.5 s)."""
    rest, own = split_lock(LOCK.read_text(encoding='utf-8'))
    links = [x for d in find_links or () for x in ('--find-links', Path(d).resolve())]
    base = [uv, 'pip', 'install', '--python', python, '--no-deps', '--require-hashes', '--link-mode', 'copy',
            '--compile-bytecode', *links]
    parts = [(temporary/'lock-pypi.txt', rest, [])]
    parts += [(temporary/f'lock-{name}.txt', block, ['--index-url', INDEXES[name]]) for name, block in own.items()]
    for path, text, index in parts:
        path.write_text(text, encoding='utf-8')
        run([*base, *index, '-r', path], timeout=None)


def build(args):
    started = time.monotonic()
    uv = find_uv(args.uv)
    resolved = artifact_root(args.artifact_root, require_existing=False)
    root = Path(resolved['path']).resolve()
    envs = root/'envs'
    final, new, previous = envs/ENV_NAME, envs/(ENV_NAME+'.new'), envs/(ENV_NAME+'.prev')
    if not LOCK.is_file():
        raise Failure(f'lock missing: {LOCK}; run "provision_env.py lock" first')
    envs.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(envs).free
    if free < MIN_FREE_BYTES:
        raise Failure(f'only {free/1024**3:.1f} GiB free on {envs}; need {MIN_FREE_BYTES/1024**3:.0f} GiB')
    if new.exists():
        if not args.force:
            raise Failure(f'{new} exists (an earlier build stopped); inspect it, then rerun with --force to replace it')
        shutil.rmtree(new)
    timings = {}
    t = time.monotonic()
    base = _install_python(uv, root)
    timings['python'] = round(time.monotonic() - t, 1)
    t = time.monotonic()
    run([base, '-I', '-m', 'venv', '--without-pip', new], timeout=600)  # the standard venv writes no .pth
    # uv writes relative console-script launchers into a venv marked relocatable, so the rename keeps them working.
    with (new/'pyvenv.cfg').open('a', encoding='utf-8') as cfg:
        cfg.write('relocatable = true\n')
    install_lock(uv, env_python(new), args.find_links, Path(tempfile.gettempdir()))
    timings['install'] = round(time.monotonic() - t, 1)
    removed = _remove_pth(new)
    t = time.monotonic()
    report = verify_env(new, REPO, nyx_frame=not args.no_nyx_frame)
    timings['verify'] = round(time.monotonic() - t, 1)
    (new/'ars-env-verify.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if report['status'] != 'PASS':
        raise Failure(f'verification failed ({", ".join(report["failed"])}); {new} kept for inspection, '
                      f'report {new/"ars-env-verify.json"}')
    head, dirty = _git_head(REPO)
    uv_version = run([uv, '--version'], timeout=60).stdout.strip()
    digest = lock_digest(LOCK)
    marker = {'schema': SCHEMA, 'name': ENV_NAME, 'created_utc': _utc_now(), 'tool_version': TOOL_VERSION,
              'artifact_root': {'path': str(root), 'source': resolved['source']},
              'python': {'version': PYTHON_VERSION, 'home': _pyvenv_home(new), 'install_dir': str(root/'python')},
              'lock': {'path': LOCK_RELATIVE, 'sha256': digest, 'repo_head': head, 'lock_inputs_dirty': dirty},
              'uv': uv_version, 'sources': SOURCES, 'removed_pth': removed,
              'packages': report['packages'], 'verify': {'status': report['status'], 'report': 'ars-env-verify.json'},
              'build_seconds': timings}
    marker.update(host_settings(final, marker))
    (new/'agent.md').write_text(AGENT_ENV.format(path=final, created=marker['created_utc'], lock=digest[:16],
                                                 head=head or '?', home=marker['python']['home'],
                                                 version=PYTHON_VERSION, verify=report['created_utc']), encoding='utf-8')
    # ars-env.json is the completeness marker, so it is written last.
    (new/MARKER).write_text(json.dumps(marker, indent=2)+'\n', encoding='utf-8')
    if final.exists():
        if previous.exists():
            if read_marker(previous) is None:
                raise Failure(f'{previous} exists and is not a provisioned environment; move it away first')
            shutil.rmtree(previous)
        os.replace(final, previous)
    os.replace(new, final)
    marker['build_seconds']['total'] = round(time.monotonic() - started, 1)
    (final/MARKER).write_text(json.dumps(marker, indent=2)+'\n', encoding='utf-8')
    return {'status': 'PASS', 'env': str(final), 'python': str(env_python(final)), 'lock_sha256': digest,
            'previous': str(previous) if previous.exists() else None, 'removed_pth': removed,
            'build_seconds': marker['build_seconds'], 'size_bytes': _size(final)}


def _size(path):
    return sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())


# ---------------------------------------------------------------- dev-venv

AGENT_DEV = '''# agent.md

- Path:`{path}`
- Kind: dev-venv on the main environment (`python tools/env/provision_env.py dev-venv`); ars is imported from `{worktree}\\src` 
- Dependencies:`{env}` (lock SHA-256 {lock})
- Created:{created}
- Cleanup: the whole directory can be deleted once the worktree is no longer needed; the main environment is not affected.
'''


def make_dev_venv(worktree, out, env, force=False, agent_note=True, require_marker=True):
    worktree, out, env = Path(worktree).resolve(), Path(out).resolve(), Path(env).resolve()
    marker = read_marker(env) or ({} if not require_marker else None)  # build verifies main.new before its marker
    if marker is None:
        raise Failure(f'{env} is not a provisioned environment (no {MARKER}); run provision_env.py build')
    if not (worktree/'src'/'ars'/'__init__.py').is_file():
        raise Failure(f'not an ARS checkout (src/ars/__init__.py): {worktree}')
    if out == worktree or worktree in out.parents:
        raise Failure(f'the dev-venv must be outside the checkout: {out}')
    if out.exists():
        if not (force and (out/'ars-dev-venv.json').is_file()):
            raise Failure(f'{out} exists; pass --force to replace an earlier dev-venv')
        shutil.rmtree(out)
    home = _pyvenv_home(env)
    base = Path(home)/('python.exe' if os.name == 'nt' else 'python3')
    run([base, '-I', '-m', 'venv', '--without-pip', out], timeout=600)
    site_dir = out/'Lib'/'site-packages' if os.name == 'nt' else next(out.glob('lib/python*/site-packages'))
    main_site = env/'Lib'/'site-packages' if os.name == 'nt' else next(env.glob('lib/python*/site-packages'))
    # Path lines only: the worktree source first, then the main environment (which has no .pth of its own).
    (site_dir/'aa-ars-dev.pth').write_text(f'{worktree/"src"}\n{main_site}\n', encoding='utf-8')
    record = {'schema': DEV_VENV_SCHEMA, 'created_utc': _utc_now(), 'worktree': str(worktree), 'env': str(env),
              'env_lock_sha256': marker.get('lock', {}).get('sha256'), 'python': str(env_python(out))}
    (out/'ars-dev-venv.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    if agent_note:
        (out/'agent.md').write_text(AGENT_DEV.format(path=out, worktree=worktree, env=env, created=record['created_utc'],
                                                     lock=(record['env_lock_sha256'] or '?')[:16]), encoding='utf-8')
    return record


def dev_venv(args):
    env = default_env(args)
    return {'status': 'PASS', **make_dev_venv(args.worktree, args.out, env, force=args.force)}


# ---------------------------------------------------------------- cli

def parse(argv):
    parser = argparse.ArgumentParser(prog='provision_env.py', description='ARS main environment tool')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('lock', help="regenerate a platform's lock (main.lock.txt, main.linux.lock.txt)")
    p.add_argument('--platform', choices=sorted(PLATFORMS), help='lock platform (default: this host)')
    p.add_argument('--output', help="write the lock here instead of the platform's lock in tools/env")
    p.add_argument('--constraint', action='append', default=[], help='extra uv constraint file (one-off seeding)')
    p.add_argument('--uv')
    p = commands.add_parser('build', help='build <ArtifactRoot>/envs/main from the lock')
    p.add_argument('--uv')
    p.add_argument('--force', action='store_true', help='replace a leftover envs/main.new')
    p.add_argument('--no-nyx-frame', action='store_true', help='skip the Nyx render check during verify')
    p.add_argument('--find-links', action='append', default=[], help='directory of already downloaded wheels')
    p = commands.add_parser('verify', help='verify an environment against the lock')
    p.add_argument('--env', help='environment directory (default <ArtifactRoot>/envs/main)')
    p.add_argument('--repo', help='checkout for the Nyx frame check (default: this checkout)')
    p.add_argument('--no-nyx-frame', action='store_true')
    p.add_argument('--json', help='also write the report here')
    p = commands.add_parser('dev-venv', help='venv on the main environment that imports WORKTREE/src')
    p.add_argument('worktree')
    p.add_argument('out')
    p.add_argument('--env')
    p.add_argument('--force', action='store_true')
    for sub in commands.choices.values():
        sub.add_argument('--artifact-root', help='ARS artifact root (default: tools/launch/artifact_root.py order)')
        sub.add_argument('--cache-dir', help='uv cache for this run (UV_CACHE_DIR; lock/build default <ArtifactRoot>/cache/uv)')
        sub.add_argument('--temp-dir', help='TEMP/TMP for this tool and its child processes')
    return parser.parse_args(argv)


def configure(args):
    """Per-invocation cache and temp locations; inherited by every child process, nothing persistent is changed."""
    cache = args.cache_dir
    if not cache and args.command in ('lock', 'build'):
        cache = Path(artifact_root(args.artifact_root, require_existing=False)['path'])/'cache'/'uv'
    if cache:
        os.environ['UV_CACHE_DIR'] = str(Path(cache).resolve())
    if args.temp_dir:
        temp = Path(args.temp_dir).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        os.environ['TEMP'] = os.environ['TMP'] = os.environ['TMPDIR'] = str(temp)
        tempfile.tempdir = str(temp)


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        configure(args)
        result = {'lock': lock, 'build': build, 'verify': verify, 'dev-venv': dev_venv}[args.command](args)
    except Failure as failure:
        print(json.dumps({'status': 'FAIL', 'error': str(failure)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result.get('status') == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
