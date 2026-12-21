"""Explicit, content-identified robot definitions without executable entrypoints."""
import hashlib
from pathlib import Path
from ars.base.contracts.scene.robots import RobotDefinition
from ars.base.contracts.validate import identifier, object_fields, read_json


def load_pack(path, expected_sha256=None):
    path=Path(path).resolve()
    if expected_sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError("robot manifest hash mismatch")
    manifest=read_json(path)
    object_fields(manifest,{"schema_version","definition","sha256"},"robot manifest")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"]!=1:raise ValueError("unsupported robot manifest")
    ref=manifest.get("definition")
    if not isinstance(ref,str) or Path(ref).is_absolute():raise ValueError("definition must be pack-relative")
    definition=(path.parent/ref).resolve()
    if not definition.is_relative_to(path.parent):raise ValueError("definition escapes pack")
    if hashlib.sha256(definition.read_bytes()).hexdigest()!=manifest.get("sha256"):raise ValueError("robot definition hash mismatch")
    return RobotDefinition.from_dict(read_json(definition))


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _contained(root, relative):
    # The rule of world.assets.sources.contained, which contracts may not import.
    root = Path(root).resolve()
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("asset path must be source-relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("asset path escapes source")
    return path


def read_manifest(path, expected_sha256=None):
    """A v2 model pack manifest and its semantics, both hash-checked."""
    path = Path(path).resolve()
    if expected_sha256 is not None and _digest(path) != expected_sha256:
        raise ValueError("robot manifest hash mismatch")
    manifest = read_json(path)
    object_fields(manifest, {"schema_version", "id", "source", "entry", "semantics", "semantics_sha256", "overrides"}, "robot pack v2")
    if manifest.get("schema_version") != 2:
        raise ValueError("unsupported model pack")
    identifier(manifest.get("id"))
    identifier(manifest.get("source"))
    if not isinstance(manifest.get("entry"), str) or len(Path(manifest["entry"]).parts) < 2:
        raise ValueError("model-local entry required")
    if not isinstance(manifest.get("overrides", []), list):
        raise ValueError("overrides must be a list")
    semantics_path = _contained(path.parent, manifest["semantics"])
    if _digest(semantics_path) != manifest["semantics_sha256"]:
        raise ValueError("robot semantics hash mismatch")
    return manifest, read_json(semantics_path)
