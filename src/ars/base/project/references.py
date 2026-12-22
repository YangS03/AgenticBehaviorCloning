"""Read digest-checked external references in legacy sealed scenes."""
import hashlib
import os
from pathlib import Path

SCHEMA = "ars.scene-references.v1"
PATH = "identity/references.json"


class SceneReferenceError(ValueError):
    """A referenced scene file is missing from its source or has other bytes there."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _line_endings(raw):
    if b"\0" in raw[:8192]:
        return [raw]
    lf = raw.replace(b"\r\n", b"\n")
    return list(dict.fromkeys((raw, lf, lf.replace(b"\n", b"\r\n"))))


def catalogue_root():
    """${ARS_CATALOGUE_ROOT}, else the ARS checkout this package runs from when it is one (it has .gitmodules)."""
    from ars.base.contracts.scene.repo import FRAMEWORK_ROOT
    if os.environ.get(FRAMEWORK_ROOT):
        return Path(os.environ[FRAMEWORK_ROOT])
    checkout = Path(__file__).resolve().parents[4]
    return checkout if (checkout / ".gitmodules").is_file() else None


def _catalogue(ref):
    from ars.base.contracts.scene.repo import FRAMEWORK, FRAMEWORK_ROOT, _catalogue_path, catalogue_roots
    where = f"{FRAMEWORK}/{ref['catalogue']}"
    root = catalogue_root()
    if root is None:
        return where, None, f"{FRAMEWORK_ROOT} is unset and this ARS is not a checkout"
    relative = Path(ref["catalogue"])
    path = root.resolve().joinpath(relative).resolve()
    if relative.is_absolute() or _catalogue_path(path, catalogue_roots(root)) is None:
        raise SceneReferenceError(f"catalogue reference {ref['catalogue']!r} leaves the catalogue")
    if not path.is_file():
        return where, None, f"no file at {path}"
    candidates = _line_endings(path.read_bytes())
    if ref.get("transform") == "mjcf-mesh":
        from ars.base.project.mesh_files import mjcf_mesh_bytes
        candidates = (mjcf_mesh_bytes(path, raw) for raw in candidates)  # lazily: read stops at the first match
    elif ref.get("transform") is not None:
        raise SceneReferenceError(f"unknown reference transform {ref['transform']!r}")
    return f"{where} ({path})", candidates, None


def _library(ref, *, remote):
    from ars.base.records import library_files as library
    where = f"asset library record {ref['library']['id']} file {ref['library']['path']}"
    try:
        config = library.settings()
        path = library.cached_file(config, ref["library"]["path"])
        if (path is None or not path.is_file()) and remote:
            path = library.fetch(config, [ref["library"]["path"]])[ref["library"]["path"]]
    except library.LibraryError as error:
        return where, None, str(error)
    if path is None or not path.is_file():
        return where, None, "not in the local library or its cache"
    return f"{where} ({path})", [Path(path).read_bytes()], None


def read(name, ref, digest, *, remote=True):
    """The bytes of scene file `name` whose manifest sha256 is `digest`, from the source `ref` names; raises
    SceneReferenceError naming the hash and where it looked. remote=False (seal) never contacts a library host."""
    if "catalogue" in ref:
        where, candidates, problem = _catalogue(ref)
    elif "library" in ref:
        where, candidates, problem = _library(ref, remote=remote)
    else:
        raise SceneReferenceError(f"{name}: unknown reference {sorted(ref)}")
    seen = set()
    for data in candidates or ():
        if (found := _sha(data)) == digest:
            return data
        seen.add(found[:16])
    if problem is None:
        problem = "its bytes have sha256 " + ", ".join(sorted(seen)) + "…"
    raise SceneReferenceError(
        f"scene file {name} (sha256 {digest}) is a reference to {where}: {problem}. Open the scene with the ARS "
        "catalogue and asset library it was sealed with (the code commit is in the scene manifest links)")
