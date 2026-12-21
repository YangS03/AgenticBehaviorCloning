"""Exact reuse of a checker module's verdicts while nothing it reads changed (`checks.run --reuse`: the agent's
ars_checks tool, the driver's pre-trial run and seal gate).

A module run records, in its verdict file, what its verdicts depend on: the module key (phase, rubric content,
checker code, workspace config, installed package versions, the committed scene files outside UNREAD by content) and,
while it ran, the sha256 of each file it read, the type and size of each path it probed (stat) and the names in each
directory it listed. Paths in
the check run's output folder are kept relative to it (another commit's run reads its own folder); files the run made
itself under the output root (newer than its start) and the files of the editor worker's check world job it read
(ctx.world: the worker's lanes for this commit and tree, written outside the output root; only when that folder is
neither in nor around the scene or the check run's folder) are its products, not inputs. In the check run's folder only
inputs/ (the driver's trial and robot files) is input state: whether other paths there exist (products of earlier
modules, or of earlier runs on the commit) is not recorded; what a module reads there still is. Nor are the listings of
import path entries (sys.path), which the import system makes, or reads inside a folder of installed packages (the
key holds their versions). scope.subjects records the scene objects the Goals name (`note`) instead of the check-run
inputs file, which the driver rewrites at the seal with the same Goals. An object's evidence sidecar, which the check context loads before
any module runs, is recorded by field in the modules that read it (common.Sidecar).

A module that reads the commit itself is bound to it, and its key holds the commit and tree: it read ctx.commit or
ctx.tree (the trial bindings), or ran git that may be on the scene repository (history, file lists; _git_on_scene).
Its record matches on that
commit only.

With --reuse, a module whose record (this commit's, or another commit's of the scene when the module is not bound)
still matches all of these is not run again. Another commit's verdicts are copied into this run's folder with its
commit and tree; paths into the old folder name this one, and the files the module made there are copied along. Any
difference, a missing record or a framework error row that another run could clear (a checker crash, a stall, a device
this host lacks: common.rerun_error) runs it; a row of a threshold the rubric leaves unset is kept, the rubric is in
the key.

Not seen: reads inside the processes a module starts and native (C library) reads. They read the committed scene
outside UNREAD (what the worker never reads: base.contracts.scene.repo.worker_unread), the checker code and the
workspace config, which the key holds; and, as before content keys, the catalogue (ARS_CATALOGUE_ROOT) and
sources outside the scene. One process reads UNREAD files: the physical identity probe (evidence/<entity>.json fields
outside provenance, base.project.bundle.evidence_identity); a module that depends on it records its value
(common.physical_identity).
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import time

SCHEMA = "scene-recon.check-reuse.v2"
PACKAGE = Path(__file__).resolve().parents[2]  # src/ars: its files are the code digest, not reads
RUN = "@run/"  # a recorded path inside the check run's output folder (ctx.run_dir)
CANDIDATES = 64  # other commits' verdict files of a module tried, newest first
NOTES = {}  # note name -> function(ctx) giving the value again when a record is matched
_state = None  # {"reads", "probed", "listed", "bound": set, "notes": dict, "started": ns, "root": str} while a module runs
_hooked = False
_code = None
_packages = None
NOTES["event"] = lambda ctx, source: event(ctx, source)
_stat, _lstat = os.stat, os.lstat


def unread(name):
    """Scene files outside the key (repository-relative): those the worker never reads (the process log, the final
    records, the exception record, the evidence sidecars and the files they cite). A checker that reads one reads it in
    Python, where its content is recorded."""
    from ars.base.contracts.scene.repo import worker_unread
    return worker_unread(name)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o)).encode("utf-8")


def _path(value):
    return None if isinstance(value, int) or value is None else os.fsdecode(value)


def _norm(path):
    return os.path.normcase(os.path.realpath(path))  # a path through a symbolic link is the folder it names


def _inside(path, folder):
    return folder is not None and (_norm(path) + os.sep).startswith(_norm(folder).rstrip(os.sep) + os.sep)


def _windows_argv(line):
    """The arguments of a Windows command line (subprocess passes the audit event the string list2cmdline made), split
    the way the started program splits them (CommandLineToArgvW)."""
    if not line:
        return []  # CommandLineToArgvW("") gives this program's path
    with untracked():  # the hook's own imports are no reads of the module
        import ctypes
        from ctypes import wintypes
    split = ctypes.WinDLL("shell32").CommandLineToArgvW
    split.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))
    split.restype = ctypes.POINTER(wintypes.LPWSTR)
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes = (ctypes.c_void_p,)
    count = ctypes.c_int()
    argv = split(line, ctypes.byref(count))
    if not argv:
        return [line]
    try:
        return [argv[i] for i in range(count.value)]
    finally:
        free(argv)


SHELLS = ("sh", "bash", "dash", "zsh", "cmd", "powershell", "pwsh")


def _git_on_scene(args, state):
    """Whether a started process (audit event subprocess.Popen) may be git on the scene repository. Only git started
    outside the scene (its working directory, or the folder of a single -C) and not told of another repository
    (--git-dir, --work-tree, GIT_DIR, GIT_WORK_TREE) is not; any other git, a shell whose command line names git, a
    program started with git among its arguments (env git, timeout 5 git) and any git when the scene is not known are
    counted as git on the scene."""
    executable, argv, cwd, env = args[0], args[1], args[2], args[3]
    words = [os.fsdecode(a) for a in argv] if isinstance(argv, (list, tuple)) else _windows_argv(os.fsdecode(argv))
    if not words:
        return False
    program = os.path.basename(os.fsdecode(executable or words[0])).lower()
    if os.path.splitext(program)[0] in SHELLS:
        return any("git" in word.lower() for word in words[1:])
    if not program.startswith("git"):
        return any(os.path.splitext(os.path.basename(word))[0].lower() == "git" for word in words[1:])
    variables = {os.fsdecode(name).upper() for name in (os.environ if env is None else env)}
    if (state["root"] is None or words.count("-C") > 1 or {"GIT_DIR", "GIT_WORK_TREE"} & variables
            or any(word.startswith(("--git-dir", "--work-tree")) for word in words)):
        return True
    where = os.fsdecode(cwd) if cwd is not None else os.getcwd()
    if "-C" in words[:-1]:
        where = os.path.join(where, words[words.index("-C") + 1])
    return _inside(where, state["root"])


def _hook(event, args):
    state = _state
    if state is None:
        return
    if event == "subprocess.Popen":
        if _git_on_scene(args, state):
            state["bound"].add("git")
        return
    if event not in ("open", "os.listdir", "os.scandir") or (path := _path(args[0])) is None:
        return
    if event != "open":
        state["listed"].add(path)
        return
    mode, flags = args[1], args[2]
    writes = any(c in mode for c in "wax") and "+" not in mode if isinstance(mode, str) else bool(
        flags & (os.O_WRONLY | os.O_CREAT | os.O_TRUNC))
    if not writes:
        state["reads"].add(path)


def _probe(real):
    def stat(path, *args, **kwargs):
        if _state is not None and (name := _path(path)) is not None:
            _state["probed"].add(name)
        return real(path, *args, **kwargs)
    return stat


@contextmanager
def track(ctx=None):
    """Records what the module run inside the block reads; write_module stores it (record)."""
    global _state, _hooked
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked = True
    ws = getattr(ctx, "ws", None)
    root = str(ws.root) if getattr(ws, "root", None) is not None else None
    outer, _state = _state, {"reads": set(), "probed": set(), "listed": set(), "bound": set(), "notes": {},
                             "started": time.time_ns(), "root": root}
    os.stat, os.lstat = _probe(_stat), _probe(_lstat)
    try:
        yield
    finally:
        _state = outer
        if outer is None:
            os.stat, os.lstat = _stat, _lstat


@contextmanager
def untracked():
    global _state
    outer, _state = _state, None
    try:
        yield
    finally:
        _state = outer


def note(name, value):
    """Records `value` (JSON) as the dependency `name` instead of the reads that produced it (NOTES[name], or
    NOTES[base](ctx, arg) for a name `base:arg`)."""
    if _state is not None:
        _state["notes"][name] = _sha(_canonical(value))


def _noted(ctx, name):
    base, colon, arg = name.partition(":")
    return NOTES[base](ctx, arg) if colon else NOTES[base](ctx)


def event_ids(ctx):
    """The trajectory event ids (evt-<seq>), read untracked: a check depends on the answers of event(), not on the
    trajectory file, which every rec commit appends to."""
    if getattr(ctx, "_reuse_events", None) is None:
        with untracked():
            ctx._reuse_events = frozenset(f"evt-{e['seq']}" for e in ctx.ws.events())
    return ctx._reuse_events


def event(ctx, source):
    """Whether `source` is a recorded trajectory event id; the module record keeps this answer."""
    known = source in event_ids(ctx)
    note(f"event:{source}", known)
    return known


def bind(reason):
    """The module run now reads the commit itself (`reason`): its record matches on this commit only."""
    if _state is not None:
        _state["bound"].add(reason)


RACY_NS = 2 * 10 ** 9  # a file modified this close to the digest file's write may change within its time tick


def _code_files(folder=None):
    """(relative path, path, [size, mtime_ns, ctime_ns, inode]) of the ARS package files in the order code_digest hashes
    them (os.walk top-down, names sorted, no __pycache__). os.scandir: on Windows the stat comes with the directory
    listing, without opening a file."""
    with os.scandir(folder or PACKAGE) as entries:
        entries = sorted(entries, key=lambda entry: entry.name)
    files = []
    for e in entries:
        if not e.is_dir():
            st = e.stat()
            files.append((Path(e.path).relative_to(PACKAGE).as_posix(), e.path, [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]))
    for entry in entries:
        if entry.is_dir() and entry.name != "__pycache__":
            files += _code_files(entry.path)
    return files


def code_digest(ctx=None):
    """sha256 over the ARS package files (relative path and content), once per process. With `ctx` the digest is kept
    in <output root>/reuse/code-digest.json with every file's stat and sha256, so another check process of the same
    code reads it there instead of every file again (T31 on Windows: 14 s a process, twice per ars_checks call). The
    stat only selects the files to read again: one whose stat changed, or whose mtime falls within RACY_NS of the
    digest file's write, is hashed, and any content change makes the whole digest again. On Windows DirEntry.stat gives
    the birth time as ctime and inode 0, so there a same-size edit that keeps its old mtime (outside the racy window)
    is not seen; editors and git checkouts set the mtime, so this is accepted."""
    global _code
    if _code is None:
        with untracked():
            files = _code_files()
            cache = Path(ctx.ws.output_root) / "reuse" / "code-digest.json" if ctx is not None else None
            try:
                stored = json.loads(cache.read_text(encoding="utf-8")) if cache is not None else None
            except (OSError, ValueError):
                stored = None
            if not (isinstance(stored, dict) and stored.get("package") == str(PACKAGE) and isinstance(stored.get("digest"), str)
                    and isinstance(stored.get("files"), dict) and isinstance(stored.get("written_ns"), int)
                    and all(isinstance(row, list) and len(row) == 5 for row in stored["files"].values())):
                stored = None
            known = stored["files"] if stored else {}
            same = stored is not None and set(known) == {rel for rel, _, _ in files}
            hashes, read = {}, False
            for rel, path, stat in files if same else ():
                row = known[rel]
                if not (row[:4] == stat and stat[1] < stored["written_ns"] - RACY_NS):
                    read = True
                    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != row[4]:
                        same = False  # the content changed: the whole digest again
                        break
                hashes[rel] = row[4]
            if same:
                _code = stored["digest"]
            else:
                digest = hashlib.sha256()
                for rel, path, _ in files:
                    content = Path(path).read_bytes()
                    hashes[rel] = hashlib.sha256(content).hexdigest()
                    digest.update(rel.encode() + b"\0" + content + b"\0")
                _code = digest.hexdigest()
            if cache is not None and (read or not same):
                temporary = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    temporary.write_text(json.dumps(dict(package=str(PACKAGE), digest=_code, written_ns=time.time_ns(),
                                                         files={rel: [*stat, hashes[rel]] for rel, _, stat in files})),
                                         encoding="utf-8")
                    os.replace(temporary, cache)
                except OSError:
                    temporary.unlink(missing_ok=True)
    return _code


def packages():
    """(the sys.path folders that hold installed packages, sha256 over their *.dist-info / *.egg-info names, which
    carry the versions), once per process."""
    global _packages
    if _packages is None:
        folders, names = [], []
        for entry in dict.fromkeys(_norm(p or os.getcwd()) for p in sys.path):
            try:
                found = sorted(n for n in os.listdir(entry) if n.endswith((".dist-info", ".egg-info")))
            except OSError:
                continue
            if found:
                folders.append(entry)
                names += found
        _packages = tuple(folders), _sha("\0".join(names).encode("utf-8"))
    return _packages


def scene_inputs(ctx):
    """sha256 over the committed scene files outside UNREAD (mode, object id and path of each; the checks run on a
    clean tree, so these are the files on disk), once per check run."""
    if getattr(ctx, "_reuse_inputs", None) is None:
        from ars.agent_workflows_verified.scene_tools.workspace import git
        digest = hashlib.sha256()
        with untracked():
            listing = git(ctx.ws.root, "ls-tree", "-r", "-z", "--full-tree", "HEAD", binary=True)
        for entry in listing.split(b"\0"):
            if entry and not unread(entry.partition(b"\t")[2].decode("utf-8", "surrogateescape")):
                digest.update(entry + b"\0")
        ctx._reuse_inputs = digest.hexdigest()
    return ctx._reuse_inputs


def key(ctx, module, bound=False):
    with untracked():
        rubric = [ctx.items, ctx.thresholds, ctx.rubric.not_applicable(ctx.ws.profile)]
        commit = dict(commit=ctx.commit, tree=ctx.tree) if bound else {}
        if module == 'ars' and 'probe_s' in ctx.thresholds.get('ARS-03', {}):
            from ars.agent_workflows_verified.checks.ars import target_devices
            commit['devices'] = target_devices(ctx)
        return _sha(_canonical(dict(module=module, phase=getattr(ctx, "phase", "all"), inputs=scene_inputs(ctx),
                                    **commit, rubric=_sha(_canonical(rubric)), code=code_digest(ctx), config=ctx.ws.config,
                                    catalogue=os.environ.get("ARS_CATALOGUE_ROOT"),
                                    python=[sys.executable, sys.version], packages=packages()[1])))


def _skipped():
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, str(PACKAGE), *packages()[0],
             *(p for p in sysconfig.get_paths().values() if p)}
    return tuple(_norm(r).rstrip(os.sep) + os.sep for r in roots)


def _content(path):
    try:
        return _sha(Path(path).read_bytes())
    except OSError:
        return None


def _kind(path):
    try:
        info = _stat(path)
    except (OSError, ValueError):
        return None
    return f"file:{info.st_size}" if os.path.isfile(path) else "dir" if os.path.isdir(path) else "other"


def _names(path):
    try:
        return _sha("\0".join(sorted(os.listdir(path))).encode("utf-8"))
    except OSError:
        return None


def _run_dir(ctx):
    return str(ctx.run_dir) if getattr(ctx, "run_dir", None) is not None else None


def _outputs(ctx):
    ws = getattr(ctx, "ws", None)
    try:
        return str(ws.output_root)
    except (AttributeError, KeyError, TypeError):
        return None


def record(ctx, module):
    """The reuse record of the module run now ending (inside track()), else None."""
    if _state is None:
        return None
    state = _state
    with untracked():
        skipped, run_dir, outputs = _skipped(), _run_dir(ctx), _outputs(ctx)
        world = getattr(getattr(ctx, "world", None), "out", None)
        if world is not None and any(_inside(world, f) or _inside(f, world) for f in (state["root"], run_dir) if f):
            world = None  # a job folder in or around the scene or the check run's folder: its files may be inputs

        def made(path):  # a file or folder the run made (or changed) under the output root: a product, not an input
            if _inside(path, world):
                return True
            try:
                return _inside(path, outputs) and _stat(path).st_mtime_ns >= state["started"]
            except (OSError, ValueError):
                return False

        def keep(paths):
            return sorted(p for p in paths if not _norm(p).startswith(skipped) and not made(p))

        def present(paths):  # probes and listings: in the run folder only its inputs/ folder counts
            return [p for p in keep(paths) if not _inside(p, run_dir) or _inside(p, inputs)]
        inputs = os.path.join(run_dir, "inputs") if run_dir else None
        imports = {_norm(p or os.getcwd()) for p in sys.path}  # listed by the import system (importlib.metadata)

        def name(path):
            return RUN + Path(os.path.relpath(_norm(path), _norm(run_dir))).as_posix() if _inside(path, run_dir) else path
        return dict(schema=SCHEMA, key=key(ctx, module, bool(state["bound"])), bound=sorted(state["bound"]),
                    started=state["started"], reads={name(p): _content(p) for p in keep(state["reads"])},
                    probed={name(p): _kind(p) for p in present(state["probed"] - state["reads"])},
                    listed={name(p): _names(p) for p in present(state["listed"]) if _norm(p) not in imports},
                    notes=dict(state["notes"]))


def _resolve(ctx, name):
    return str(Path(_run_dir(ctx), name[len(RUN):])) if name.startswith(RUN) else name


def matches(ctx, module, previous):
    """Whether `previous` (a verdict file of the module) was written on what a run now would read."""
    from ars.agent_workflows_verified.checks import scope  # noqa: F401 - registers its NOTES
    from ars.agent_workflows_verified.checks.common import rerun_error
    saved = (previous or {}).get("reuse")
    if (not isinstance(saved, dict) or saved.get("schema") != SCHEMA
            or saved.get("key") != key(ctx, module, bool(saved.get("bound")))
            or any(rerun_error(row) for row in previous.get("verdicts", []))):
        return False
    with untracked():
        return (all(name.partition(":")[0] in NOTES and _sha(_canonical(_noted(ctx, name))) == value
                    for name, value in saved["notes"].items())
                and all(_kind(_resolve(ctx, p)) == kind for p, kind in saved["probed"].items())
                and all(_names(_resolve(ctx, p)) == names for p, names in saved["listed"].items())
                and all(_content(_resolve(ctx, p)) == sha for p, sha in saved["reads"].items()))


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find(ctx, module, suffix=""):
    """(verdict file, its data) of the module whose record matches now: this run's own file first, then other
    commits' of the scene, newest first; None when the module has to run."""
    name = f"{module}{suffix}.json"
    with untracked():
        own = Path(_run_dir(ctx), "verdicts", name)
        others = sorted((p for p in Path(_run_dir(ctx)).parent.glob(f"*/verdicts/{name}") if p != own),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)[:CANDIDATES]
        unbound = key(ctx, module)
        for path in ([own] if own.is_file() else []) + others:
            data = _load(path)
            saved = (data or {}).get("reuse")
            if not isinstance(saved, dict) or (path != own and saved.get("key") != unbound):
                continue
            if matches(ctx, module, data):
                return path, data
    return None


def _rewrite(value, old, new, copies):
    """`value` with the folder `old` named `new` in its strings; a string that is a path inside `old` is listed in
    `copies`."""
    if isinstance(value, dict):
        return {k: _rewrite(v, old, new, copies) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite(v, old, new, copies) for v in value]
    if isinstance(value, str) and old in value:
        if value.startswith(old + os.sep) or value.startswith(old + "/"):
            copies.add(value)
        return value.replace(old, new)
    return value


def adopt(ctx, module, path, data, suffix=""):
    """Puts a matching verdict file of another commit (`path`, `data`; find) into this run's folder as its own: this
    commit and tree, paths into the old folder naming this one, the files the module made there copied along. The
    path written, or None when the old details file is gone (the module then runs)."""
    from ars.agent_workflows_verified.scene_tools.workspace import dump_json
    with untracked():
        old, new = str(Path(path).parent.parent), _run_dir(ctx)
        details = _load(data.get("details")) if data.get("details") else None
        if details is None:
            return None
        copies = set()
        rows = {k: _rewrite(v, old, new, copies) for k, v in data.items() if k != "reuse"}
        details = _rewrite(details, old, new, copies)
        started = data["reuse"].get("started", 0)
        for source in sorted(copies):
            target = new + source[len(old):]
            try:
                if os.path.exists(target) or _norm(source) == _norm(old) or _stat(source).st_mtime_ns < started:
                    continue
            except OSError:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.isdir(source):
                shutil.copytree(source, target, symlinks=True)
            else:
                shutil.copy2(source, target)
        detail_path = Path(new, "details", f"{module}{suffix}.json")
        dump_json(detail_path, details)
        out = Path(new, "verdicts", f"{module}{suffix}.json")
        dump_json(out, {**rows, "commit": ctx.commit, "tree": ctx.tree, "details": str(detail_path),
                        "reused_from": str(path), "reuse": data["reuse"]})
    return out
