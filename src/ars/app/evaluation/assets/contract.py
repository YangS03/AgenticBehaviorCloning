"""ARS-readable asset contract (build mode): the checks `ars assets check` and the agent tool `ars_asset_check` run.

An object is a model directory inside a scene root (rec layout: ``<root>/<name>/<name>.xml`` plus ``meshes/``), an
optional pack (``packs/<name>/manifest.json`` + ``semantics.json``) and optional look file. The rules (codes in
INTERFACES.md "Asset contract") restate what ARS loading already enforces, measured on Newton 1.7 / MuJoCo 3.15:

- every path the MJCF references is relative, inside the model directory, a regular file; mesh files are OBJ or STL
  (MuJoCo 3.15 has no PLY/GLB/GLTF/OFF decoder);
- bodies, joints and geoms are uniquely named identifiers; joints are hinge, slide or free (ball is rejected) and
  hinge/slide joints carry a range;
- visibility: Newton hides every collider of an MJCF that holds any visual-only geom, so either every body with a
  collider also has a visual geom, or there are no visual-only geoms at all;
- every visual geom has an rgba or an OBJ whose MTL has Kd; a textured OBJ (map_Kd) has no rgba (it would drop the
  texture);
- at most 64 collision geoms (COL-05); MuJoCo compiles the file; every movable body has positive mass; objects are
  passive (no actuators, tendons, equalities);
- with ``load=True`` (the default; ``load=False`` skips it): ARS ``RobotManager.prepare`` (in a throwaway Git copy) and Newton ``add_mjcf`` with no warning.

Pure checks, no scene state; only the load imports newton/warp (call it in a worker interpreter).
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from ars.world.assets.limits import (ALLOWED_SUFFIXES, EXTENT_RANGE_M, FILE_TAGS, MAX_BYTES, MAX_COLLIDERS, MAX_FILES,
                               MESH_FORMATS, NAME, mtl_colour)

SCHEMA = "ars.asset-check.v1"


class Report:
    def __init__(self):
        self.errors, self.warnings, self.stats = [], [], {}

    def error(self, code, message):
        self.errors.append({"code": code, "message": message})

    def warn(self, code, message):
        self.warnings.append({"code": code, "message": message})

    def to_dict(self, **extra):
        return {"schema": SCHEMA, "ok": not self.errors, **extra, "errors": self.errors, "warnings": self.warnings,
                "stats": self.stats}


def _inside(root, relative):
    path = (Path(root) / relative).resolve()
    return path if path.is_relative_to(Path(root).resolve()) else None



def check_files(root, model_dir, report):
    folder = _inside(root, model_dir)
    if folder is None or not folder.is_dir():
        report.error("AC-01", f"model directory {model_dir} missing or outside the scene root")
        return []
    files, total = [], 0
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            report.error("AC-01", f"symlink {path.relative_to(root).as_posix()} (only regular files)")
            continue
        if path.is_file():
            files.append(path)
            total += path.stat().st_size
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                report.error("AC-01", f"file type {path.suffix or '(none)'} not allowed: {path.relative_to(root).as_posix()}")
    if len(files) > MAX_FILES or total > MAX_BYTES:
        report.error("AC-01", f"model directory holds {len(files)} files / {total} bytes (limit {MAX_FILES} / {MAX_BYTES})")
    report.stats.update(files=len(files), bytes=total)
    return files


def check_mjcf(root, entry, report):
    """Static XML rules; returns the parsed tree or None."""
    root = Path(root).resolve()
    if not isinstance(entry, str) or Path(entry).is_absolute() or ".." in Path(entry).parts or len(Path(entry).parts) < 2:
        report.error("AC-01", f"entry {entry!r} must be <model_dir>/<file>.xml, relative, without '..'")
        return None
    path = _inside(root, entry)
    model = (root / Path(entry).parts[0]).resolve()
    if path is None or not path.is_file():
        report.error("AC-01", f"entry {entry} does not exist")
        return None
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        report.error("AC-09", f"entry is not valid XML: {exc}")
        return None
    document = tree.getroot()
    compiler = document.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    names = {}
    for element in document.iter():
        if element.tag == "include":
            report.error("AC-02", "MJCF <include> is not supported for build-mode objects (one self-contained file)")
        if element.tag in FILE_TAGS and "file" in element.attrib:
            ref = Path(element.attrib["file"])
            if ref.is_absolute() or ".." in ref.parts:
                report.error("AC-02", f"<{element.tag} file={element.attrib['file']!r}> must be relative without '..'")
                continue
            base = meshdir if element.tag in {"mesh", "skin", "hfield"} else texturedir
            target = (path.parent / base / ref).resolve()
            if not target.is_relative_to(model):
                report.error("AC-02", f"<{element.tag} file={element.attrib['file']!r}> leaves the model directory")
            elif not target.is_file():
                report.error("AC-02", f"<{element.tag} file={element.attrib['file']!r}> does not exist")
            if element.tag == "mesh" and ref.suffix.lower() not in MESH_FORMATS:
                report.error("AC-03", f"mesh {ref.name}: MuJoCo 3.15 decodes only OBJ/STL; convert it with "
                                      "ars.world.assets.build.gltf_import (PLY/GLB/GLTF/OFF have no decoder)")
        if element.tag in {"body", "joint", "geom", "freejoint", "site"}:
            name = element.get("name")
            if element.tag in {"body", "joint", "geom"} and not name:
                report.error("AC-04", f"unnamed <{element.tag}> (every body, joint and geom needs a unique name)")
            elif name is not None:
                if not NAME.fullmatch(name):
                    report.error("AC-04", f"name {name!r} is not an identifier [A-Za-z][A-Za-z0-9_]*")
                if name in names.get(element.tag, set()):
                    report.error("AC-04", f"duplicate {element.tag} name {name!r}")
                names.setdefault(element.tag, set()).add(name)
        if element.tag == "joint":
            kind = element.get("type", "hinge")
            if kind not in {"hinge", "slide", "free"}:
                report.error("AC-05", f"joint {element.get('name')!r} type {kind}: only hinge, slide and free are supported")
            elif kind in {"hinge", "slide"}:
                if "range" not in element.attrib:
                    report.error("AC-05", f"{kind} joint {element.get('name')!r} needs a range")
                if "axis" not in element.attrib:
                    report.warn("AC-05", f"{kind} joint {element.get('name')!r} has no explicit axis (MuJoCo default 0 0 1)")
        if element.tag in {"actuator", "tendon", "equality"} and len(element):
            report.error("AC-11", f"<{element.tag}> found: scene objects are passive (no actuators, tendons or equalities)")
    if compiler is None or compiler.get("angle") != "radian":
        report.warn("AC-05", "no <compiler angle=\"radian\"/>: MuJoCo reads angles in degrees")
    return tree


def check_compiled(root, entry, report):
    """MuJoCo compile + per-geom rules (visibility, colour, collider count, mass, extent)."""
    import mujoco
    import numpy as np
    path = Path(root).resolve() / entry
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:
        report.error("AC-09", f"MuJoCo cannot compile the entry: {exc}")
        return
    names = lambda kind, i: mujoco.mj_id2name(model, kind, i) or f"#{i}"
    visual = [bool(model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0) for i in range(model.ngeom)]
    colliders = [i for i in range(model.ngeom) if not visual[i]]
    visuals = [i for i in range(model.ngeom) if visual[i]]
    report.stats.update(bodies=int(model.nbody - 1), joints=int(model.njnt), geoms=int(model.ngeom),
                        collision_geoms=len(colliders), visual_geoms=len(visuals),
                        mass_kg=round(float(model.body_mass[1:].sum()), 6))
    if len(colliders) > MAX_COLLIDERS:
        report.error("AC-08", f"{len(colliders)} collision geoms (COL-05 limit {MAX_COLLIDERS}); decompose with fewer pieces")
    if not colliders:
        report.warn("AC-08", "no collision geom: the object is visual only (it cannot be touched or supported)")
    if visuals:
        bare = sorted({names(mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) for i in colliders}
                      - {names(mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) for i in visuals})
        if bare:
            report.error("AC-06", "visual-only geoms present, so Newton hides every collider of this MJCF; bodies "
                                  f"{bare} have colliders but no visual twin (give each a visual geom, or drop all visual-only geoms)")
    document = ET.parse(path).getroot()
    authored = {g.get("name"): g for g in document.iter("geom") if g.get("name")}
    mesh_files = {}
    compiler = document.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    for mesh in document.iter("mesh"):
        if "file" in mesh.attrib:
            mesh_files[mesh.get("name") or Path(mesh.attrib["file"]).stem] = path.parent / meshdir / mesh.attrib["file"]
    # Shown geoms: the visual ones, or every geom when there are no visual-only geoms.
    for i in (visuals or colliders):
        name = names(mujoco.mjtObj.mjOBJ_GEOM, i)
        node = authored.get(name)
        has_rgba = node is not None and "rgba" in node.attrib
        kd = texture = False
        if node is not None and node.get("mesh") in mesh_files and mesh_files[node.get("mesh")].suffix.lower() == ".obj":
            kd, texture = mtl_colour(mesh_files[node.get("mesh")])
        if texture and has_rgba:
            report.error("AC-07", f"geom {name}: textured OBJ (map_Kd) with an rgba; Newton turns rgba into a uniform "
                                  "override that drops the texture")
        elif not has_rgba and not kd and node is not None and node.get("material") is None:
            report.warn("AC-07", f"geom {name}: no rgba and no MTL Kd; it is drawn in the default grey")
    for body in range(1, model.nbody):
        movable = model.body_jntnum[body] > 0 or any(model.body_jntnum[b] > 0 for b in _ancestors(model, body))
        if movable and model.body_mass[body] <= 0:
            report.error("AC-09", f"movable body {names(mujoco.mjtObj.mjOBJ_BODY, body)} has no mass (give collision "
                                  "geoms a density or an <inertial>)")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if model.ngeom:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for i in range(model.ngeom):
            centre = data.geom_xpos[i] + data.geom_xmat[i].reshape(3, 3) @ model.geom_aabb[i][:3]
            half = np.abs(data.geom_xmat[i].reshape(3, 3)) @ model.geom_aabb[i][3:]
            lo, hi = np.minimum(lo, centre - half), np.maximum(hi, centre + half)
        extent = hi - lo
        report.stats["bbox_m"] = {"min": [round(float(v), 5) for v in lo], "max": [round(float(v), 5) for v in hi]}
        largest = float(extent.max())
        if not EXTENT_RANGE_M[0] <= largest <= EXTENT_RANGE_M[1]:
            report.warn("AC-10", f"largest extent {largest:.4g} m is outside {EXTENT_RANGE_M[0]}-{EXTENT_RANGE_M[1]} m "
                                 "(a cm or mm export? units are metres)")


def _ancestors(model, body):
    out = []
    while body > 0:
        body = int(model.body_parentid[body])
        if body > 0:
            out.append(body)
    return out


def check_pack(root, pack, entry, report):
    from ars.base.contracts.robots.pack import read_manifest
    path = _inside(root, pack)
    if path is None or not path.is_file():
        report.error("AC-13", f"pack {pack} missing or outside the scene root")
        return
    try:
        manifest, semantics = read_manifest(path)
    except (ValueError, OSError) as exc:
        report.error("AC-13", f"pack manifest: {exc}")
        return
    if manifest["entry"] != entry:
        report.error("AC-13", f"pack entry {manifest['entry']} differs from {entry}")
    if set(semantics) - {"home"}:
        report.error("AC-13", "object semantics may only hold 'home'")


def check_load(root, entry, pack, report):
    """ARS prepare (MuJoCo IR import, semantics) in a throwaway clean Git copy of the model, then Newton add_mjcf."""
    import tempfile
    root = Path(root).resolve()
    model_dir = Path(entry).parts[0]
    temp = tempfile.mkdtemp(prefix="ars-asset-check-")
    try:
        _load(root, model_dir, entry, pack, report, temp)
    finally:
        remove_tree(temp)


def remove_tree(path):
    """shutil.rmtree that also removes read-only files (Git objects on Windows)."""
    import os
    import shutil
    import stat
    import sys

    def retry(function, target, _):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    shutil.rmtree(path, onexc=retry) if sys.version_info >= (3, 12) else shutil.rmtree(path, onerror=retry)


def stage_source(root, model_dir, entry, pack, temp):
    import shutil
    import subprocess
    repo = Path(temp) / "src"
    shutil.copytree(root / model_dir, repo / model_dir)
    manifest = Path(temp) / "pack" / "manifest.json"
    manifest.parent.mkdir()
    if pack:
        shutil.copyfile(root / pack, manifest)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        shutil.copyfile((root / pack).parent / data["semantics"], manifest.parent / data["semantics"])
    else:
        import hashlib
        (manifest.parent / "semantics.json").write_bytes(b"{}\n")
        manifest.write_text(json.dumps({"schema_version": 2, "id": "check", "source": "check", "entry": entry,
                                        "semantics": "semantics.json",
                                        "semantics_sha256": hashlib.sha256(b"{}\n").hexdigest()}), encoding="utf-8")
    from ars.base.contracts.scene.repo import git_command
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=check", "-c", "user.email=check@ars.invalid", "commit", "-q", "-m", "check"]):
        subprocess.run([*git_command(repo), *args], check=True, capture_output=True, creationflags=flags)
    return repo, manifest


def _load(root, model_dir, entry, pack, report, temp):
    import warnings
    from ars.world.robots.manager import RobotManager
    repo, manifest = stage_source(root, model_dir, entry, pack, temp)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepared = RobotManager(repo, Path(temp) / "cache").prepare(manifest, passive=True)
        for item in caught:
            report.warn("AC-12", f"prepare: {item.message}")
    except (ValueError, OSError) as exc:
        report.error("AC-12", f"ARS prepare refused the object: {exc}")
        return
    # The editor's own import path (ars.world.robots.adapters.newton.add_model): any importer warning is an error.
    import types
    import newton
    from ars.world.robots.adapters.newton import add_model
    instance = types.SimpleNamespace(name="check", position=(0., 0., 0.), quaternion=(0., 0., 0., 1.), attachments=())
    try:
        add_model(newton.ModelBuilder(), instance, prepared, "mujoco")
    except Exception as exc:
        report.error("AC-12", f"Newton import refused the object: {type(exc).__name__}: {str(exc)[:1500]}")


def check(root, entry, *, pack=None, load=True, initial_joints=None):
    """Check one object in a scene-root-shaped directory; returns an ars.asset-check.v1 dict (never raises on content)."""
    report = Report()
    root = Path(root).resolve()
    if not isinstance(entry, str) or len(Path(entry).parts) < 2:
        report.error("AC-01", f"entry {entry!r} must be <model_dir>/<file>.xml")
        return report.to_dict(root=str(root), entry=entry)
    check_files(root, Path(entry).parts[0], report)
    if check_mjcf(root, entry, report) is not None:
        check_compiled(root, entry, report)
    if pack:
        check_pack(root, pack, entry, report)
    normalized = None
    if initial_joints is not None and not report.errors:
        import mujoco
        from ars.base.contracts.scene.initial_state import initial_keyframe
        from ars.base.contracts.robots.pack import read_manifest
        semantics = read_manifest(root / pack)[1] if pack else {}
        model = mujoco.MjModel.from_xml_path(str(root / entry))
        try:
            state = initial_keyframe(model, semantics.get("home"), initial_joints)
            default = initial_keyframe(model, semantics.get("home"))
            normalized = {n: float(state.qpos[model.joint(n).qposadr[0]]) for n in initial_joints
                          if abs(state.qpos[model.joint(n).qposadr[0]] - default.qpos[model.joint(n).qposadr[0]]) > 1e-6}
        except ValueError as exc:
            report.error("AC-12", str(exc))
    if load and not report.errors:
        check_load(root, entry, pack, report)
    return report.to_dict(root=str(root), entry=entry, pack=pack, load=bool(load), **({"initial_joints": normalized} if initial_joints is not None else {}))
