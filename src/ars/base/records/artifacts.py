"""One path authority for run evidence, cache and temporary data."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid


def source_checkout(folder):
    """pyproject.toml, or a git repository (.git/HEAD) or worktree (.git file). An empty .git folder is not one: Codex's
    Linux sandbox mounts an empty read-only .git in every writable root, and the run's cache root is one (pipeline)."""
    git = folder / ".git"
    return (folder / "pyproject.toml").exists() or git.is_file() or (git / "HEAD").exists()


DATA_REGISTRY_TABLES = ("datasets", "entries")


def data_store(folder):
    """The experiment-data store: a folder whose registry.json is a dataset registry, a JSON object with a
    ``datasets`` (or ``entries``) table. It holds raw datasets and their derived products; runs never write there
    (their records, temporaries and caches go under the artifact root)."""
    try:
        registry = json.loads((Path(folder) / "registry.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(registry, dict) and any(isinstance(registry.get(key), (list, dict)) for key in DATA_REGISTRY_TABLES)


def inside_data_store(value):
    """The experiment-data store holding ``value`` (or ``value`` itself), else None."""
    path = Path(value).expanduser().resolve()
    return next((parent for parent in (path, *path.parents) if data_store(parent)), None)


def checked_root(value, *, repository=None):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("artifact/cache root must be absolute; cwd outputs are forbidden")
    path = path.resolve()
    if repository is not None and path.is_relative_to(Path(repository).resolve()):
        raise ValueError("artifact/cache root must be outside the repository")
    for parent in (path, *path.parents):
        if source_checkout(parent):
            raise ValueError("artifact/cache root cannot be inside a source checkout")
        if data_store(parent):
            raise ValueError(f"artifact/cache root cannot be inside the experiment-data store {parent}; "
                             "runtime outputs go under ARS_ARTIFACT_ROOT")
    return path


def runtime_root(variable, name, environ=None):
    """The run (``ARS_DATA_ROOT``, name 'data') or cache (``ARS_CACHE_ROOT``, 'cache') root from the environment:
    the variable when set, else ``<artifact root>/<name>``. A variable naming the experiment-data store (set to read
    datasets) is not a place for run outputs: the artifact-root default is used instead, with a warning."""
    environ = os.environ if environ is None else environ
    if variable not in environ:
        return _default_root(environ, name)
    value = environ[variable]
    store = inside_data_store(value) if value else None
    if store is None:
        return value
    import warnings
    warnings.warn(f"{variable}={value} lies in the experiment-data store {store}; run {name} goes under the "
                  "artifact root instead", stacklevel=3)
    return _default_root(environ, name)


SHARED_KERNEL_CACHE_ENV = "ARS_SHARED_KERNEL_CACHE"
KERNEL_CACHE_ROOT_ENV = "ARS_KERNEL_CACHE_ROOT"
# A shared kernel cache this process may read but not write (an agent sandbox, pipeline.agent_sandbox): its modules are
# copied into this process's own ARS_KERNEL_CACHE_ROOT (seed_kernel_cache).
KERNEL_CACHE_SEED_ENV = "ARS_KERNEL_CACHE_SEED"
ARTIFACT_ROOT_ENV = "ARS_ARTIFACT_ROOT"
CHECKOUT = Path(__file__).resolve().parents[4]


def legacy_home(environ):
    """The per-user home used before the artifact root: <LOCALAPPDATA>/AgenticReal2Sim."""
    return Path(environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "AgenticReal2Sim"


def artifact_home(environ=None, *, checkout=CHECKOUT):
    """{'path', 'source', 'warning'}: the root under which unspecified data/, cache/ and kernel-cache/ go.

    The launchers' order (tools/launch/artifact_root.py): ARS_ARTIFACT_ROOT, which the launchers set for their
    children because a launch snapshot holds no tools/ > that checkout's resolver (local file > repository
    default > legacy C: root). When neither resolves (an installed package outside a checkout, or no root
    on this machine) the per-user legacy home is used with a warning.
    """
    environ = os.environ if environ is None else environ
    if environ.get(ARTIFACT_ROOT_ENV):
        return {"path": Path(environ[ARTIFACT_ROOT_ENV]), "source": "env:" + ARTIFACT_ROOT_ENV, "warning": None}
    tool = Path(checkout) / "tools" / "launch" / "artifact_root.py"
    reason = f"{tool} not found"
    if tool.is_file() and (Path(checkout) / "pyproject.toml").is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("ars_artifact_root", tool)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            found = module.resolve(environ=environ)
            return {"path": Path(found["path"]), "source": found["source"], "warning": found["warning"]}
        except (LookupError, OSError, ValueError) as error:
            reason = str(error)
    home = legacy_home(environ)
    return {"path": home, "source": "legacy-home", "warning": f"no ARS artifact root ({reason}); using {home}"}


def _default_root(environ, name):
    home = artifact_home(environ)
    if home["warning"]:
        import warnings
        warnings.warn(f"ARS {name} root: {home['warning']}", stacklevel=3)
    return home["path"] / name


def shared_kernel_cache_enabled(environ=None):
    """True only for ARS_SHARED_KERNEL_CACHE=1; unset, empty or 0 is off, anything else is an error."""
    value = (os.environ if environ is None else environ).get(SHARED_KERNEL_CACHE_ENV, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{SHARED_KERNEL_CACHE_ENV} must be 1 (on) or 0/unset (off), got {value!r}")
    return value == "1"


def kernel_cache_root(environ=None):
    """Machine-wide shared kernel cache root: ARS_KERNEL_CACHE_ROOT or <artifact root>/kernel-cache."""
    environ = os.environ if environ is None else environ
    return checked_root(environ.get(KERNEL_CACHE_ROOT_ENV) or _default_root(environ, "kernel-cache"))


def seed_kernel_cache(directory, environ=None):
    """Copy the Warp modules missing from ``directory`` (a kernel_cache_dir under ARS_KERNEL_CACHE_ROOT) from the same
    place under ARS_KERNEL_CACHE_SEED; return how many. The seed cache is only read, and what this process compiles
    stays in its own cache. A module is copied under a temporary name and renamed, as Warp publishes one, so a
    concurrent seeder or Warp never sees a partial module; Warp's own unfinished builds (*_p<pid>_t<tid>) are skipped."""
    import shutil
    environ = os.environ if environ is None else environ
    if not environ.get(KERNEL_CACHE_SEED_ENV):
        return 0
    directory = Path(directory)
    source = checked_root(environ[KERNEL_CACHE_SEED_ENV]) / directory.relative_to(kernel_cache_root(environ))
    if not source.is_dir():
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    copied = 0
    for module in source.iterdir():
        target = directory / module.name
        if not module.is_dir() or target.exists() or re.search(r"_p\d+_t\d+$", module.name):
            continue
        temporary = directory / f".seed-{module.name}-{os.getpid()}"
        shutil.copytree(module, temporary, dirs_exist_ok=True)
        try:
            os.rename(temporary, target)
            copied += 1
        except OSError:  # published meanwhile by another seeder or by Warp
            shutil.rmtree(temporary, ignore_errors=True)
    return copied


def kernel_cache_key(warp_version, newton_version):
    # Warp names every module directory by a hash of its kernel source and options and every binary
    # by the CUDA arch or the CPU/LLVM target, and appends its own version below this key. The key
    # only separates dependency generations so a stale generation can be removed as one directory.
    for value in (warp_version, newton_version):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9A-Za-z.+_-]{1,64}", value):
            raise ValueError(f"invalid dependency version for the kernel cache key: {value!r}")
    return f"warp-{warp_version}_newton-{newton_version}"


def shared_kernel_cache_dir(*, warp_version, newton_version, environ=None):
    """Warp kernel_cache_dir used when the shared cache is on: <root>/<key>."""
    return kernel_cache_root(environ) / kernel_cache_key(warp_version, newton_version)


def dependency_version(distribution, fallback):
    """Installed distribution version (what the launch tool reads from *.dist-info), else ``fallback``."""
    from importlib import metadata
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return fallback


def atomic_json(path, value, *, compact=False, durable=True, newline=os.linesep):
    """Write through a temporary file and an atomic rename; return the bytes written.

    The default format is UTF-8 with platform line endings and a final newline.
    ``durable=False`` skips the per-file fsync. Use it only for files whose durability point is
    another store that records their SHA-256 (the operation journal), so a file torn by a power
    loss is detected by its digest instead of trusted.
    """
    path = Path(path)
    encoded = json.dumps(value, ensure_ascii=False, indent=None if compact else 2, separators=(",", ":") if compact else None, allow_nan=False)
    data = (encoded + "\n").replace("\n", newline).encode("utf-8")
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return data


@dataclass(frozen=True)
class RunContext:
    path: Path
    cache: Path
    temporary: Path
    task_id: str
    run_id: str
    candidate_commit: str

    @classmethod
    def create(cls, *, task_id, candidate_commit, root=None, cache=None, repository=None):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
            raise ValueError("invalid task_id")
        if not re.fullmatch(r"[0-9a-f]{40}", candidate_commit):
            raise ValueError("candidate_commit must be a full Git SHA")
        # Explicit argument > ARS_DATA_ROOT / ARS_CACHE_ROOT (a set but empty one is still rejected) >
        # <artifact root>/data|cache (artifact_home).
        # A variable inside the experiment-data store falls back to the artifact root (runtime_root).
        root = checked_root(root or runtime_root("ARS_DATA_ROOT", "data"), repository=repository)
        cache = checked_root(cache or runtime_root("ARS_CACHE_ROOT", "cache"), repository=repository)
        run_id = uuid.uuid4().hex
        path = root / "runs" / task_id / run_id
        temporary = path / "tmp"
        temporary.mkdir(parents=True, exist_ok=False)
        cache.mkdir(parents=True, exist_ok=True)
        return cls(path, cache, temporary, task_id, run_id, candidate_commit)

    def write(self, name, value, *, compact=False, durable=True, digest=False):
        """Write one run file; return its path, or (path, SHA-256 of the bytes written) with ``digest``.

        The digest comes from the written bytes, not a read-back: opening a just-renamed file can
        wait for an on-access antivirus scan (1-7 ms measured with Windows Defender real-time on).
        """
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("artifact name must be a single filename")
        path = self.path / name
        if path.exists():
            raise FileExistsError(path)
        data = atomic_json(path, value, compact=compact, durable=durable)
        return (path, hashlib.sha256(data).hexdigest()) if digest else path

    def identity(self):
        return {"task_id": self.task_id, "run_id": self.run_id, "candidate_commit": self.candidate_commit}
