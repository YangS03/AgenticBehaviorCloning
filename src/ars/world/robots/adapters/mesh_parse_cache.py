"""Per-run cache of Newton's MJCF mesh-file parse (one cache per run, under the run
directory, deleted when the run ends).

Newton's MJCF importer parses each mesh file with trimesh in `newton._src.utils.mesh.load_meshes_from_file` (the
62 MB sofa OBJ of the mobile scene: 12.8 s), and every worker startup of a run parses the same files again.
`install()` replaces that name in `newton._src.utils.import_mjcf`, a private Newton symbol, with `load`, which keeps
the returned `list[Mesh]` as a pickle in `$ARS_STARTUP_CACHE/mesh-parse/v1/`:
- only for the pinned Newton (NEWTON); any other version keeps Newton's own function;
- only while ARS_STARTUP_CACHE is set: pipeline.run_settings sets it to `<run dir>/startup-cache`, which the pipeline
  deletes when the run ends. A standalone editor, tests and tools have no run directory and parse as before;
- key: sha256 of the file bytes, its name, the call's scale, maxhullvert, override_color and override_texture (a
  texture path also by its content), the newton/trimesh/numpy/pillow versions and FORMAT. Copies of one file under
  one name share an entry (the mobile scene holds six copies of the sofa);
- an entry also lists every other file the parse opened (an OBJ's .mtl and textures, a glTF's buffers), by path
  relative to the mesh file with its sha256 (None: absent); a hit needs all of them unchanged. A result that holds a
  path string (a texture Newton loads later) is stored for that directory only;
- written to a temporary file and renamed, with a sha256 of the pickle in front: concurrent workers never read a
  partial entry and a damaged one is a miss. Nothing evicts entries; the run's deletion bounds them.
"""
import hashlib
from importlib import metadata
import os
from pathlib import Path
import pickle
import sys
import threading
import uuid

NEWTON = '1.9.0rc1'  # the Newton whose load_meshes_from_file signature and Mesh fields this wrapper was checked against
FORMAT = 1
ENV = 'ARS_STARTUP_CACHE'
_local = threading.local()  # .opened: the paths this thread opened while a parse is recorded
_original = None
_hooked = False
_versions = None


def directory(environ=None):
    """The entry directory, or None without a run directory (ARS_STARTUP_CACHE unset or empty)."""
    root = (os.environ if environ is None else environ).get(ENV)
    return Path(root) / 'mesh-parse' / f'v{FORMAT}' if root else None


def install():
    """Wrap Newton's MJCF mesh loader once per process; True when the cached loader is in place."""
    global _original
    import newton
    if newton.__version__ != NEWTON or directory() is None:
        return False
    if _original is None:  # once: a later wrapper of the name (a profiler) must not become our _original
        from newton._src.utils import import_mjcf
        _original = import_mjcf.load_meshes_from_file
        import_mjcf.load_meshes_from_file = load
    return True


def _sha(path):
    """sha256 hex of a regular file, None when it is absent or not a file."""
    try:
        with open(path, 'rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    except OSError:  # absent, a directory, or no file name at all (a texture URL)
        return None


def _audit(event, args):
    opened = getattr(_local, 'opened', None)
    if opened is None or event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    mode, flags = args[1], args[2]
    writes = any(c in mode for c in 'wax+') if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    if not writes:
        opened.append(os.fsdecode(args[0]))


def _key(path, digest, scale, maxhullvert, color, texture, compute_inertia=True):
    import numpy as np
    global _versions
    if _versions is None:
        _versions = []
        for name in ('newton', 'trimesh', 'numpy', 'pillow'):
            try:
                _versions.append(metadata.version(name))
            except metadata.PackageNotFoundError:
                _versions.append(None)
    if isinstance(texture, (str, os.PathLike)):
        texture = ['path', os.fspath(texture), _sha(texture)]
    elif texture is not None:
        texture = np.ascontiguousarray(texture)
        texture = ['array', texture.dtype.str, texture.shape, hashlib.sha256(texture.tobytes()).hexdigest()]
    if color is not None:
        color = np.asarray(color)
        color = [color.dtype.str, color.tolist()]
    scale = np.asarray(scale, dtype=np.float32)  # what Newton computes with
    parts = [FORMAT, _versions, digest, os.path.basename(path), scale.shape, scale.tobytes().hex(), int(maxhullvert), color, texture, bool(compute_inertia)]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def _read(path):
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data[32:]).digest() != data[:32]:
        return None
    return pickle.loads(data[32:])


def _write(path, entry):
    temporary = path.with_name(f'{path.name}.{os.getpid()}-{uuid.uuid4().hex}.tmp')
    try:
        data = pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, 'xb') as stream:
            stream.write(hashlib.sha256(data).digest() + data)
        os.replace(temporary, path)
    except OSError:  # read-only (an agent sandbox), disk full, or Windows refusing to replace an entry being read
        try:
            os.unlink(temporary)
        except OSError:
            pass


def load(filename, *, scale=(1.0, 1.0, 1.0), maxhullvert, override_color=None, override_texture=None, compute_inertia=True):
    """Newton's load_meshes_from_file through the run's cache (module docstring); same arguments and result."""
    global _hooked
    call = dict(scale=scale, maxhullvert=maxhullvert, override_color=override_color, override_texture=override_texture,
                compute_inertia=compute_inertia)
    folder = directory()
    path = os.path.abspath(os.fspath(filename))
    digest = _sha(path) if folder is not None else None
    if digest is None:  # no run directory, or a missing mesh file: Newton reports that itself
        return _original(filename, **call)
    key = _key(path, digest, scale, maxhullvert, override_color, override_texture, compute_inertia)
    base = os.path.dirname(path)
    here = f'{key}-{hashlib.sha256(os.path.normcase(base).encode()).hexdigest()[:16]}'
    for name in (key, here):
        entry = _read(folder / f'{name}.pkl')
        if entry is not None and all(_sha(os.path.join(base, rel)) == sha for rel, sha in entry['deps']):
            return entry['meshes']
    if not _hooked:
        sys.addaudithook(_audit)
        _hooked = True
    _local.opened = opened = []
    try:
        meshes = _original(filename, **call)
    finally:
        _local.opened = None
    skipped = tuple(os.path.normcase(os.path.join(p, '')) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix})
    deps, bound = {}, any(isinstance(getattr(m, 'texture', None), str) for m in meshes)
    for name in opened:
        full = os.path.abspath(name)
        if os.path.normcase(full) == os.path.normcase(path) or os.path.normcase(full).startswith(skipped) \
                or full.endswith(('.py', '.pyc')) or os.path.isdir(full):
            continue
        try:
            rel = os.path.relpath(full, base)
        except ValueError:  # another Windows drive
            rel, bound = full, True
        deps[rel] = _sha(full)
    _write(folder / f'{here if bound else key}.pkl', dict(deps=sorted(deps.items()), meshes=meshes))
    return meshes
