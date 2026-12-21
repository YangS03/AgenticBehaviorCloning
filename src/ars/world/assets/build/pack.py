"""Build-mode pack wrapper: turn primitives, an OBJ/STL folder, an agent-authored MJCF folder or an imported glTF into
one ARS-readable scene object (INTERFACES.md "Asset packing").

``build(out, name, spec)`` writes, into the empty directory ``out``, the scene-root layout of one object:

- ``<name>/<name>.xml`` (or the authored entry) and its ``meshes/`` / ``textures/``: one body ``<name>`` with an optional
  ``<freejoint name="<name>_free"/>``;
- ``packs/<name>/manifest.json`` + ``semantics.json`` (pack v2, source ``agent``, no home);
- ``evidence/<name>.json``: the rec sidecar, every GEN-02 parameter at level ``assumed``;
- ``evidence/look/<name>.json`` when the glTF importer wrote one;
- ``<name>.pack-report.json`` (``ars.asset-pack-report.v1``), outside the model directory and never committed;
- ``<name>.collision-fidelity.json`` (``ars.collision-fidelity.v1``) when the fit loop ran, same place, internal.

Visibility follows the Newton rule (contract AC-06): primitives are colliders that are also drawn (no visual-only geom);
generated primitives (``ars.world.assets.shapes.primitives``: cone, torus, ...) are mesh geoms in the same list: a convex one is one
drawn collider mesh; a non-convex one (torus, tube, cup) is a visual mesh plus its convex sector pieces (group 3,
density scaled so their mass is that of the solid); then every other geom of the object gets a visual twin too and the
body an ``<inertial>`` computed from the solids (the pieces overshoot inside the bend);
meshes get visual geoms (contype 0, conaffinity 0, density 0, group 1, ``inertia="shell"``) plus convex collision pieces
(group 3, ``density``, at most 64) in the same body, so every collider body has a visual twin. The pieces come from the
collision fidelity loop (``ars.world.assets.collision.fidelity``: hulls of the loose parts, then finer fits, CoACD with the spec's
options among them, until they follow the visual surface); its measurements go to ``<name>.collision-fidelity.json``
beside the pack report, internal bookkeeping that the report and the agent tools never carry. An import with
``pieces`` (an asset-library record's qualified collision) uses those pieces as they are. Visual geoms without an
MTL colour get an rgba fallback; textured ones never get an rgba. Paths stay relative and inside the model directory.

Heavy imports (trimesh, coacd, the importer) happen on call; run build() in a worker interpreter, never in the editor
server. preflight(name, spec) uses the standard library only: the editor tools call it before they queue a build.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from ars.world.assets.sources import contained, digest
from ars.world.assets.limits import ALLOWED_SUFFIXES, MAX_COLLIDERS, NAME, mtl_colour

SCHEMA = "ars.asset-pack-report.v1"
SOURCE = "agent"
PRIMITIVE_SIZES = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2, "ellipsoid": 3}
DEFAULT_RGBA = (0.7, 0.7, 0.7, 1.0)
DEFAULT_DENSITY = 500.0
MESH_SUFFIXES = {".obj", ".stl"}
IMPORT_SUFFIXES = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}
MAX_NAME = 40
COACD = {"threshold": 0.05,"max_pieces": 16, "resolution": 1000, "preprocess_resolution": 30, "mcts_iterations": 60,
         "mcts_nodes": 10, "mcts_max_depth": 3}
COACD_RANGES = {"max_pieces": (1, MAX_COLLIDERS), "resolution": (100, 10000), "preprocess_resolution": (10, 200),
                "mcts_iterations": (10, 1000), "mcts_nodes": (1, 100), "mcts_max_depth": (1, 10)}
SPEC_KEYS = {
    "primitives": ({"geoms"}, {"free", "density"}),
    "mesh": ({"dir"}, {"free", "density", "mass", "friction", "rgba", "collision", "scale", *COACD}),
    "mjcf": ({"dir", "entry"}, {"blender"}),
    "import": (set(), {"file", "dir", "free", "density", "mass", "friction", "collision", "scale", "up", "max_texture", "pieces",
                       *COACD}),
}
PRIMITIVE_KEYS = {"type", "size", "pos", "quat", "rgba", "name", "density", "friction"}
PLACEMENT_KEYS = PRIMITIVE_KEYS - {"type", "size"}


class PackError(ValueError):
    """The spec cannot become an object (bad argument, missing input, importer unavailable)."""


def _num(values, count, label):
    if not isinstance(values, (list, tuple)) or len(values) != count or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e6 for v in values):
        raise PackError(f"{label} must be {count} finite numbers")
    return [float(v) for v in values]


def _fmt(values):
    return " ".join("%.6g" % v for v in values)


def _wxyz(xyzw):
    x, y, z, w = _num(xyzw, 4, "quat (xyzw)")
    norm = (x * x + y * y + z * z + w * w) ** .5
    if norm < 1e-9:
        raise PackError("quat must be non-zero")
    return [w / norm, x / norm, y / norm, z / norm]


def _positive(value, label, default):
    value = default if value is None else value
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1e5:
        raise PackError(f"{label} must be a positive number")
    return float(value)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _document(name, free):
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian", meshdir="meshes", autolimits="true")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
    if free:
        ET.SubElement(body, "freejoint", name=f"{name}_free")
    return root, asset, body


def _save(root, path):
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ET.tostring(root, encoding="unicode").encode("utf-8") + b"\n")


# ---------- primitives ----------
def _shape_params(k, item):
    """The parameter keys of generated geoms[k] (the item's keys besides the placement keys), checked."""
    from ars.world.assets.shapes.primitives import SHAPES
    required, optional, _, _ = SHAPES[item["type"]]
    extra = set(item) - PLACEMENT_KEYS - {"type"}
    if not required <= extra <= required | optional:
        raise PackError(f"geoms[{k}] ({item['type']}): parameters required {sorted(required)}, optional {sorted(optional)}, "
                        f"placement {sorted(PLACEMENT_KEYS)}; got {sorted(extra)}")
    return extra


def _generated(k, item):
    """The ars.world.assets.shapes.primitives Shape of geoms[k] (its parameters are the item's keys besides the placement keys)."""
    from ars.world.assets.shapes.primitives import ShapeError, shape
    extra = _shape_params(k, item)
    try:
        return shape(item["type"], {key: item[key] for key in extra})
    except ShapeError as exc:
        raise PackError(f"geoms[{k}]: {exc}") from None


def _solid_inertial(root, meshdir, densities):
    """<inertial> attributes of the object body from its visual geoms alone, each at `densities[name]` and every mesh
    taken as the solid it encloses (MuJoCo inertia="exact"); the colliders weigh nothing in this probe."""
    import copy
    import mujoco
    probe = copy.deepcopy(root)
    probe.find("compiler").set("meshdir", str(meshdir))
    for mesh in probe.iter("mesh"):
        mesh.set("inertia", "exact")
    for geom in probe.iter("geom"):
        geom.set("density", "%.9g" % densities.get(geom.get("name"), 0.))
    body = mujoco.MjModel.from_xml_string(ET.tostring(probe, encoding="unicode")).body(1)
    return dict(pos=_fmt(body.ipos), quat=_fmt(body.iquat), mass="%.9g" % body.mass[0], diaginertia=_fmt(body.inertia))


def _primitive_rows(name, geoms, density, generate=True):
    """(rows, geom names) of a primitives spec, every value checked; generate=False checks a generated shape's
    parameter keys without building it (its row holds None)."""
    from ars.world.assets.shapes.primitives import SHAPES
    if not isinstance(geoms, list) or not 1 <= len(geoms) <= MAX_COLLIDERS:
        raise PackError(f"geoms must be a list of 1..{MAX_COLLIDERS} primitives")
    density = _positive(density, "density", DEFAULT_DENSITY)
    rows, names = [], set()
    for k, item in enumerate(geoms):
        kind = item.get("type") if isinstance(item, dict) else None
        if kind in SHAPES:
            generated, size = _generated(k, item) if generate else None, None
            if not generate:
                _shape_params(k, item)
        else:
            if not isinstance(item, dict) or set(item) - PRIMITIVE_KEYS or "type" not in item or "size" not in item:
                raise PackError(f"geoms[{k}] must be an object with type and size (optional {sorted(PLACEMENT_KEYS)})")
            if kind not in PRIMITIVE_SIZES:
                raise PackError(f"geoms[{k}].type must be one of {sorted(PRIMITIVE_SIZES)} or generated {sorted(SHAPES)}")
            generated, size = None, _num(item["size"], PRIMITIVE_SIZES[kind], f"geoms[{k}].size ({kind})")
            if min(size) <= 0:
                raise PackError(f"geoms[{k}].size must be positive (half extents / radius / half length, metres)")
        geom_name = item.get("name") or f"{name}_g{k}"
        if not isinstance(geom_name, str) or not NAME.fullmatch(geom_name) or geom_name in names:
            raise PackError(f"geoms[{k}].name {geom_name!r} must be a unique identifier")
        names.add(geom_name)
        pos = _fmt(_num(item.get("pos", [0, 0, 0]), 3, f"geoms[{k}].pos"))
        rgba = _fmt(_num(item.get("rgba", DEFAULT_RGBA), 4, f"geoms[{k}].rgba"))
        extra = {"quat": _fmt(_wxyz(item["quat"]))} if "quat" in item else {}
        if "friction" in item:
            extra["friction"] = _fmt(_num(item["friction"], 3, f"geoms[{k}].friction"))
        rows.append((geom_name, kind, size, generated, pos, rgba, extra,
                     _positive(item.get("density"), f"geoms[{k}].density", density)))
    return rows, names


def primitives(out, name, geoms, *, free=True, density=None):
    """Colliders that are also drawn: every geom collides (default group 0) and carries an rgba. Generated shapes
    (ars.world.assets.shapes.primitives) write their meshes to meshes/; a non-convex one switches the object to visual twins: every
    collider in group 3 and a visual-only copy of every geom in group 1 (density 0), with the body's <inertial> from the
    solids (_solid_inertial)."""
    from ars.world.assets.collision.convex import obj_text
    rows, names = _primitive_rows(name, geoms, density)
    root, asset, body = _document(name, free)
    model_dir = Path(out) / name
    twins = any(g is not None and not g.convex for _, _, _, g, _, _, _, _ in rows)
    pieces_of, used, solid_density = {}, set(names), {}

    def derived(stem):  # a geom/mesh name the pack makes up next to the authored ones
        if stem in used:
            raise PackError(f"generated geom name {stem!r} clashes with another geom name")
        used.add(stem)
        return stem

    def mesh(stem, solid):
        (model_dir / "meshes").mkdir(parents=True, exist_ok=True)
        (model_dir / "meshes" / f"{stem}.obj").write_bytes(obj_text(solid).encode("ascii"))
        ET.SubElement(asset, "mesh", name=stem, file=f"{stem}.obj")
        return dict(type="mesh", mesh=stem)

    for geom_name, kind, size, generated, pos, rgba, extra, mass_density in rows:
        visual_name = derived(f"{geom_name}_vis") if twins else geom_name
        if generated is None:
            shape_attrs = dict(type=kind, size=_fmt(size))
            colliders = [(geom_name, shape_attrs, mass_density)]
        else:
            shape_attrs = mesh(visual_name, generated.visual)
            if generated.convex:
                colliders = [(geom_name, shape_attrs, mass_density)]  # the same mesh, drawn or twinned
            else:  # the sector pieces carry the solid's mass: density scaled by solid volume / piece volume
                scaled = mass_density * generated.visual.volume / sum(p.volume for p in generated.pieces)
                colliders = [(derived(f"{geom_name}_c{j}"), mesh(f"{geom_name}_c{j}", piece), scaled)
                             for j, piece in enumerate(generated.pieces)]
            pieces_of[geom_name] = len(colliders)
        for collider_name, attrs, value in colliders:
            geom = dict(name=collider_name, **attrs, pos=pos, **({"group": "3"} if twins else {"rgba": rgba}),
                        density="%g" % value, **extra)
            ET.SubElement(body, "geom", geom)
        if twins:
            ET.SubElement(body, "geom", dict(name=visual_name, **shape_attrs, pos=pos, rgba=rgba, contype="0",
                                             conaffinity="0", density="0", group="1",
                                             **({"quat": extra["quat"]} if "quat" in extra else {})))
            solid_density[visual_name] = mass_density
    total = sum(pieces_of.values()) + sum(1 for row in rows if row[3] is None)
    if total > MAX_COLLIDERS:
        raise PackError(f"{total} collision geoms (limit {MAX_COLLIDERS}); lower the generated shapes' pieces")
    if twins:  # sector pieces overshoot inside the bend: the body's mass and inertia come from the solids
        body.insert(1 if free else 0, ET.Element("inertial", _solid_inertial(root, model_dir / "meshes", solid_density)))
    entry = f"{name}/{name}.xml"
    _save(root, Path(out) / entry)
    detail = {"geoms": len(geoms)}
    if pieces_of:
        detail["collision"] = {"mode": "generated", "pieces": total, "visual_twins": twins, "shapes": pieces_of}
    return entry, detail


# ---------- meshes ----------
def _copy_folder(source, target):
    """Copy a staged mesh folder (allowed suffixes, regular files, no '..' in MTL/OBJ references)."""
    source = Path(source).resolve()
    files, meshes = _mesh_folder(source)
    for path in files:
        out = target / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
    return [target / p.relative_to(source) for p in meshes]


def _mesh_folder(source):
    """(files, mesh files) of a staged mesh folder, checked."""
    if not source.is_dir():
        raise PackError(f"mesh folder {source.name} does not exist")
    files = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise PackError(f"symlink {path.relative_to(source).as_posix()} in the mesh folder")
        if path.is_file():
            if path.suffix.lower() not in ALLOWED_SUFFIXES - {".xml", ".json"}:
                raise PackError(f"file type {path.suffix or '(none)'} not allowed in a mesh folder: {path.relative_to(source).as_posix()}")
            if path.suffix.lower() in {".obj", ".mtl"}:
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.split(None, 1)
                    if parts and parts[0] in {"mtllib", "map_Kd", "map_Ka", "map_Ks", "map_Bump", "bump", "map_d", "norm",
                                              "map_Pr", "map_Pm", "map_Ke", "map_Ns"} and len(parts) == 2:
                        ref = Path(parts[1].split()[-1])
                        if ref.is_absolute() or not (path.parent / ref).resolve().is_relative_to(source):
                            raise PackError(f"{path.name}: reference {parts[1].strip()} leaves the mesh folder")
            files.append(path)
    meshes = [p for p in files if p.suffix.lower() in MESH_SUFFIXES]
    if not meshes:
        raise PackError("mesh folder holds no .obj or .stl file (convert other formats with kind 'import')")
    return files, meshes


def _coacd(mesh, coacd, seed):
    """CoACD pieces of `mesh`: every loose part gets its own pieces within what is left of max_pieces; only more parts
    than max_pieces send the whole mesh to CoACD at once (there small parts can vanish into one hull)."""
    from ars.world.assets.collision.convex import components, decompose_parts
    options = {key: value for key, value in coacd.items() if key != "max_pieces"} | {"seed": seed}
    closed = {key: value for key, value in WATERTIGHT.items() if options.get(key, COACD.get(key)) == COACD.get(key)}
    max_pieces = coacd["max_pieces"]
    groups = components(mesh)
    if len(groups) > max_pieces:
        parts = decompose_parts(mesh, split=False, **options, max_hulls=max_pieces, watertight=closed)
    else:
        parts = []
        for index, part in enumerate(groups):
            # What is left of the cap, keeping one hull for each later part.
            budget = max_pieces - sum(len(hulls) for _, hulls, _ in parts) - (len(groups) - index - 1)
            parts += decompose_parts(part, split=False, **options, max_hulls=budget, watertight=closed)
    pieces = [p for _, hulls, _ in parts for p in hulls]
    if len(pieces) > max_pieces:
        raise PackError(f"convex decomposition gave {len(pieces)} pieces (limit {max_pieces}); raise threshold")
    return pieces


from ars.world.assets.collision.convex_cache import (
    WATERTIGHT,
    CACHE_SCHEMA,
    cache_identity_base,
    canonical_geometry_key,
    convex_cache_dirs,
    fit_identity_hash,
    convex_cache_lookup,
    convex_cache_store,
    file_cache_key,
    file_cache_lookup,
    file_cache_store,
)


def _collision(mesh_paths, scale, collision, coacd, seed=0, budget=MAX_COLLIDERS, *, explicit_budget=None, baseline_pieces=None):
    """Convex pieces (trimesh) of the union of the meshes and the agent-facing collision info: 'coacd' (default: the
    collision fidelity loop, starting from CoACD with `coacd` = COACD options, at most `budget` pieces), 'hull' (one
    hull) or 'none'. The fidelity record rides in info["fidelity"]; build() moves it to its internal file."""
    if collision == "none":
        return [], {"mode": "none"}
    if explicit_budget is None:
        explicit_budget = (budget != MAX_COLLIDERS)
    import trimesh
    from ars.world.assets.collision import fidelity
    from ars.world.assets.collision.convex import components, weld

    identity_base = cache_identity_base(coacd, seed, budget, explicit_budget) if collision == "coacd" else None
    identity_hash = fit_identity_hash(identity_base) if identity_base is not None else ""
    file_ref_key = None

    # Level-1 fast file-digest cache lookup: skips trimesh.load() completely on repeat hits (< 5 ms vs 300-650 ms).
    if collision == "coacd" and baseline_pieces is None:
        file_ref_key = file_cache_key(mesh_paths, scale, identity_base)
        hit_pieces, hit_info = file_cache_lookup(file_ref_key, identity_base=identity_base, scale=scale)
        if hit_pieces is not None:
            return hit_pieces, hit_info

    meshes = []
    for path in mesh_paths:
        loaded = trimesh.load(str(path), force="mesh", process=True)
        if len(loaded.faces):
            meshes.append(loaded)
    if not meshes:
        raise PackError("meshes have no faces")
    mesh = trimesh.util.concatenate(meshes)
    if scale != 1:
        mesh.apply_scale(scale)
    if collision == "hull":
        return [mesh.convex_hull], {"mode": "hull"}

    # Weld coincident UV/normal-split vertices on the collision working mesh (zero geometric distortion; fixes
    # broken watertightness and eliminates 10k+ bogus loose components on textured GLB/OBJ meshes).
    welded = weld(mesh)

    # Level-2 canonical geometry-content cache lookup (translation + uniform-scale invariant across scenes & library).
    canon_key, center, diag = None, None, None
    if baseline_pieces is None:
        hit_pieces, hit_info, canon_key, fit_id, center, diag = convex_cache_lookup(
            welded, coacd, seed=seed, budget=budget, explicit_budget=explicit_budget)
        if hit_pieces is not None:
            if file_ref_key is not None and fit_id is not None:
                hfid = hit_info["fidelity"]
                file_cache_store(file_ref_key, canon_key, fit_id, center, diag, scale=scale,
                                 identity_hash=identity_hash, target_m=hfid["target_m"], eff_budget=hfid["budget"])
            return hit_pieces, hit_info
    else:
        canon_key, center, diag = canonical_geometry_key(welded, identity_base)

    # More loose parts than max_pieces: the requested CoACD run takes the whole mesh at once, and the finer runs (one
    # CoACD run per part) cost minutes on many parts (L2b balcony sofa, 14 parts): they are left out.
    parts = components(welded)  # after the cache lookup: csgraph takes ~15 ms
    strategies = fidelity.STRATEGIES if len(parts) <= coacd["max_pieces"] else tuple(
        s for s in fidelity.STRATEGIES if s not in dict(fidelity.coacd_ladder(coacd, budget)))
    pieces, record = fidelity.fit(welded, functools.partial(_coacd, welded, seed=seed), coacd, budget,  # pickles for spawn
                                  strategies=strategies, parts=parts, baseline_pieces=baseline_pieces,
                                  explicit_budget=explicit_budget)
    # Agent-facing: how the pieces were made, never how close they are (asset quality is internal).
    info = {"mode": "fitted", "strategy": record["strategy"], **coacd, "seed": seed}
    if baseline_pieces is None:
        rec_target = record.get("target_m", fidelity.target(welded))
        rec_budget = record.get("budget", len(pieces) or 1)
        store_rec = record if ("target_m" in record and "budget" in record) else {**record, "target_m": rec_target, "budget": rec_budget}
        fit_id = convex_cache_store(canon_key, center, diag, pieces, info, store_rec,
                                    identity_base=identity_base, identity_hash=identity_hash)
        if file_ref_key is not None:
            file_cache_store(file_ref_key, canon_key, fit_id, center, diag, scale=scale,
                             identity_hash=identity_hash, target_m=rec_target, eff_budget=rec_budget)
    return pieces, {**info, "fidelity": {**record, "cache_hit": False}, "cache_hit": False}


def _piece_files(folder):
    """The OBJ files of a pieces folder, checked."""
    files = sorted(Path(folder).glob("*.obj"))
    if not 1 <= len(files) <= MAX_COLLIDERS:
        raise PackError(f"pieces folder must hold 1..{MAX_COLLIDERS} OBJ files")
    return files


def _given_pieces(folder, scale):
    """Convex pieces read from the OBJ files of `folder` (an asset-library record's stored collision), scaled."""
    import trimesh
    pieces = []
    for path in _piece_files(folder):
        piece = trimesh.load(str(path), force="mesh", process=True).convex_hull
        if scale != 1:
            piece.apply_scale(scale)
        pieces.append(piece)
    return pieces, {"mode": "given", "pieces_from": "supplied OBJ files"}


def _add_colliders(asset, body, model_dir, name, pieces, options):
    """Collision geoms; a total `mass` becomes the density that gives it over the summed piece volumes."""
    from ars.world.assets.collision.convex import obj_text
    density = options["mass"] / sum(p.volume for p in pieces) if options["mass"] else options["density"]
    for k, piece in enumerate(pieces):
        stem = f"{name}_col_{k}"
        (model_dir / "meshes").mkdir(parents=True, exist_ok=True)
        (model_dir / "meshes" / f"{stem}.obj").write_bytes(obj_text(piece).encode("ascii"))
        ET.SubElement(asset, "mesh", name=stem, file=f"{stem}.obj")
        geom = ET.SubElement(body, "geom", name=stem, type="mesh", mesh=stem, group="3", density="%g" % density)
        if options["friction"]:
            geom.set("friction", _fmt(options["friction"]))


def _options(spec):
    collision = spec.get("collision", "coacd")
    if collision not in {"coacd", "hull", "none"}:
        raise PackError("collision must be coacd, hull or none")
    coacd = {key: spec.get(key, default) for key, default in COACD.items()}
    for key, (low, high) in COACD_RANGES.items():
        if type(coacd[key]) is not int or not low <= coacd[key] <= high:
            raise PackError(f"{key} must be an integer {low}..{high}")
    if not isinstance(coacd["threshold"], (int, float)) or not 0.01 <= coacd["threshold"] <= 1:
        raise PackError("threshold must be in 0.01..1 (CoACD concavity)")
    coacd["threshold"] = float(coacd["threshold"])
    if "mass" in spec and ("density" in spec or collision == "none"):
        raise PackError("mass sets the collider density: give mass or density, not both, and keep colliders")
    friction = spec.get("friction")
    if friction is not None and (not isinstance(friction, list) or not 1 <= len(friction) <= 3
                                 or not all(isinstance(v, (int, float)) and v >= 0 for v in friction)):
        raise PackError("friction is 1 to 3 non-negative MuJoCo coefficients [sliding, torsional, rolling]")
    # An explicit max_pieces caps the fit loop; otherwise it may use every collider the object is allowed.
    explicit_budget = "max_pieces" in spec
    budget = coacd["max_pieces"] if explicit_budget else MAX_COLLIDERS
    return dict(collision=collision, coacd=coacd, budget=budget, explicit_budget=explicit_budget, mass=spec.get("mass") and _positive(spec["mass"], "mass", None), friction=friction,
                scale=_positive(spec.get("scale"), "scale", 1.0), density=_positive(spec.get("density"), "density", DEFAULT_DENSITY),
                free=bool(spec.get("free", True)))


def meshes(out, name, folder, spec):
    """Visual geoms from every OBJ/STL of a staged folder + collision pieces in the same body."""
    options = _options(spec)
    model_dir = Path(out) / name
    copied = _copy_folder(folder, model_dir / "meshes")
    root, asset, body = _document(name, options["free"])
    rgba = _fmt(_num(spec.get("rgba", DEFAULT_RGBA), 4, "rgba"))
    for k, path in enumerate(copied):
        stem = f"{name}_vis_{k}"
        attrs = dict(name=stem, file=path.relative_to(model_dir / "meshes").as_posix(), inertia="shell")
        if options["scale"] != 1:
            attrs["scale"] = _fmt([options["scale"]] * 3)
        ET.SubElement(asset, "mesh", attrs)
        geom = dict(name=stem, type="mesh", mesh=stem, contype="0", conaffinity="0", density="0", group="1")
        kd, texture = mtl_colour(path) if path.suffix.lower() == ".obj" else (False, False)
        if not kd and not texture:
            geom["rgba"] = rgba
        ET.SubElement(body, "geom", geom)
    pieces, info = _collision(copied, options["scale"], options["collision"], options["coacd"], budget=options["budget"], explicit_budget=options["explicit_budget"])
    _add_colliders(asset, body, model_dir, name, pieces, options)
    entry = f"{name}/{name}.xml"
    _save(root, Path(out) / entry)
    return entry, {"visual_meshes": len(copied), "collision": {**info, "pieces": len(pieces)}}


# ---------- agent-authored MJCF ----------
def authored(out, name, folder, entry):
    """Copy an agent-authored model folder unchanged; the contract check decides whether it loads."""
    source = _authored_source(folder, entry)
    shutil.copytree(source, Path(out) / name)
    return f"{name}/{Path(entry).as_posix()}", {}


def _authored_source(folder, entry):
    source = Path(folder).resolve()
    if not isinstance(entry, str) or Path(entry).is_absolute() or ".." in Path(entry).parts or not entry.endswith(".xml"):
        raise PackError("entry must be a relative .xml path inside the folder")
    if not (source / entry).is_file():
        raise PackError(f"entry {entry} not found in the folder")
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise PackError(f"symlink {path.relative_to(source).as_posix()} in the model folder")
    return source


# ---------- glTF / mesh import (a779's importer) ----------
def importer_available():
    try:
        from ars.world.assets.build import gltf_import  # noqa: F401
    except ImportError:
        return False
    return True


def _import_source(file, spec):
    """(options, source file) of an import spec, checked."""
    options = _options(spec)
    source = Path(file).resolve()
    if source.suffix.lower() not in IMPORT_SUFFIXES or not source.is_file():
        raise PackError(f"import file must be one of {sorted(IMPORT_SUFFIXES)}")
    if spec.get("pieces") is not None and (options["collision"] != "coacd" or set(spec) & set(COACD)):
        raise PackError("pieces is the collision: give no collision mode or CoACD options with it")
    return options, source


def imported(out, name, file, spec):
    """ars.world.assets.build.gltf_import into `out`, then the freejoint and collision pieces appended inside body <name>."""
    if not importer_available():
        raise PackError("kind 'import' needs ars.world.assets.build.gltf_import, which this ARS checkout does not have; stage OBJ/STL "
                        "files and use kind 'mesh'")
    from ars.world.assets.build.gltf_import import import_asset
    options, source = _import_source(file, spec)
    kwargs = {"name": name, "scale": options["scale"]}
    if spec.get("up") is not None:
        kwargs["up"] = spec["up"]
    if spec.get("max_texture") is not None:
        kwargs["max_texture"] = int(spec["max_texture"])
    try:
        result = import_asset(source, out, **kwargs)
    except Exception as exc:
        raise PackError(f"import failed: {type(exc).__name__}: {exc}") from exc
    model_dir = Path(out) / name
    entry_path = model_dir / f"{name}.xml"
    tree = ET.parse(entry_path)
    document = tree.getroot()
    body = next((b for b in document.iter("body") if b.get("name") == name), None)
    asset = document.find("asset")
    if body is None or asset is None:
        raise PackError("importer output has no body/asset named after the object")
    if options["free"]:
        body.insert(0, ET.Element("freejoint", name=f"{name}_free"))
    meshdir = (document.find("compiler").get("meshdir", "") if document.find("compiler") is not None else "")
    visuals = [model_dir / meshdir / m.get("file") for m in asset.iter("mesh") if m.get("file")]
    # Importer meshes already carry scale (baked); the collision is computed from them unscaled. Given pieces (a
    # library record's collision, made in the record's unscaled import frame) take the scale here.
    if spec.get("pieces") is not None:  # _import_source checked its options
        pieces, info = _given_pieces(spec["pieces"], options["scale"])
    else:
        pieces, info = _collision(visuals, 1.0, options["collision"], options["coacd"], budget=options["budget"], explicit_budget=options["explicit_budget"])
    _add_colliders(asset, body, model_dir, name, pieces, options)
    _save(document, entry_path)
    report = result if isinstance(result, dict) else {}
    return f"{name}/{name}.xml", {"importer": {k: report.get(k) for k in ("schema", "warnings", "counts", "bbox_m") if k in report},
                                  "collision": {**info, "pieces": len(pieces)}}


def blender_export(folder, name):
    """(script, GLB, asset_source) of a verified ars.world.assets.build.blender export directory."""
    model, glb = contained(folder, "model.py"), contained(folder, "asset.glb")
    record = json.loads(contained(folder, "blender.json").read_text(encoding="utf-8"))
    if digest(model) != record["sha256"] or digest(glb) != record["glb_sha256"]:
        raise PackError("Blender export differs from its recorded SHA256")
    source = dict(script=f"evidence/blender/{name}.py", sha256=record["sha256"],
                  blender_version=record["blender_version"])
    if "collision_sha256" in record:
        from .blender import collider_digests
        folder = Path(folder)
        if collider_digests(folder) != record["collision_sha256"]:
            raise PackError("Blender colliders differ from their recorded SHA256")
        _piece_files(folder / "collision")
        source["collision_sha256"] = record["collision_sha256"]
    return model, glb, source


def _import_inputs(name, spec):
    if "dir" not in spec:
        return None, spec["file"], None, spec
    model, file, record = blender_export(spec["dir"], name)
    record["scale"] = spec.get("scale", 1.0)
    if "pieces" in spec:
        record.pop("collision_sha256", None)
    elif "collision_sha256" in record:
        spec = dict(spec, pieces=str(Path(spec["dir"]) / "collision"))
    return model, file, record, spec


def provenance_warnings(folder):
    """A hand-written MJCF folder with meshes and no "blender" key: name the Blender exports next to it."""
    folder = Path(folder)
    if not any(p.suffix.lower() in MESH_SUFFIXES for p in folder.rglob("*")):
        return []
    exports = sorted(p.parent.name for p in folder.parent.glob("*/blender.json"))
    hint = f' ({", ".join(exports)} next to it {"is a Blender export" if len(exports) == 1 else "are Blender exports"})' if exports else ""
    return [{"code": "PACK-01", "message": "meshes without asset_source: if they come from a Blender export, add "
             f'"blender":"<export dir>" to the spec{hint}; for a downloaded model record asset_source with its licence'}]


# ---------- pack, sidecar, report ----------
def write_pack(out, name, entry):
    """packs/<name>/{manifest,semantics}.json; returns the manifest's SHA-256 (the scene's pack_sha256)."""
    pack = Path(out) / "packs" / name
    semantics = _write_json(pack / "semantics.json", {})
    return _write_json(pack / "manifest.json", {"schema_version": 2, "id": name, "source": SOURCE, "entry": entry,
                                               "semantics": "semantics.json", "semantics_sha256": semantics})


def write_sidecar(out, name, entry, note, source_record=None):
    from ars.base.contracts.scene.repo import mjcf_params
    params = mjcf_params((Path(out) / entry).read_text(encoding="utf-8"))
    return _write_json(Path(out) / "evidence" / f"{name}.json", {
        **({"asset_source": source_record} if source_record else {}),
        "object": name, "params": {key: {"level": "assumed", "value": value, "note": note} for key, value in sorted(params.items())},
        "limitations": ["built by the editor agent in build mode; dimensions, mass and friction are assumed, not measured"]})


def collision_guidance(collision):
    if collision and collision["mode"] in ("fitted", "given") and collision["pieces"] > 1:
        return {**collision, "reminder": (
            f"The collision is {collision['pieces']} hulls. Thin bottoms or walls can leak between adjacent hulls: "
            "an 8 mm ball passed through a 9 mm mug bottom at a shared hull face. Verify task-relevant cavities "
            "and gaps by dropping a sphere or placing the object and stepping physics. Optional packed-object probe: "
            "ars assets drop-probe ENTRY --radius R --point X Y START_Z INNER_Z (metres, repeat --point).")}
    return collision


def _check_spec(name, spec):
    if not isinstance(name, str) or not NAME.fullmatch(name) or len(name) > MAX_NAME:
        raise PackError(f"name must be an identifier [A-Za-z][A-Za-z0-9_]* of at most {MAX_NAME} characters")
    if not isinstance(spec, dict) or spec.get("kind") not in SPEC_KEYS:
        raise PackError(f"spec.kind must be one of {sorted(SPEC_KEYS)}")
    required, optional = SPEC_KEYS[spec["kind"]]
    keys = set(spec) - {"kind"}
    if not required <= keys <= required | optional:
        raise PackError(f"spec kind {spec['kind']}: required {sorted(required)}, optional {sorted(optional)}; got {sorted(keys)}")
    if spec["kind"] == "import" and len(keys & {"dir", "file"}) != 1:
        raise PackError("import requires file or a Blender export dir")


def preflight(name, spec):
    """The checks of build() that read only `name`, `spec` and its input files: no build, no heavy import, no writes.
    build() raises the same PackError for these; the editor tools call this before they queue for a build slot (T31:
    refusals after 113-326 s)."""
    _check_spec(name, spec)
    kind = spec["kind"]
    if kind == "primitives":
        _primitive_rows(name, spec["geoms"], spec.get("density"), generate=False)
    elif kind == "mesh":
        _options(spec)
        _mesh_folder(Path(spec["dir"]).resolve())
        _num(spec.get("rgba", DEFAULT_RGBA), 4, "rgba")
    elif kind == "mjcf":
        if "blender" in spec:
            blender_export(spec["blender"], name)
        _authored_source(spec["dir"], spec["entry"])
    else:
        _, file, _, spec = _import_inputs(name, spec)
        _import_source(file, spec)
        if spec.get("pieces") is not None:
            _piece_files(spec["pieces"])


def build(out, name, spec, *, note="editor agent build"):
    """One object from `spec` ({"kind": primitives|mesh|mjcf|import, ...}) into the empty directory `out`; returns the
    ars.asset-pack-report.v1 dict (files relative to `out`). Raises PackError for a bad spec."""
    _check_spec(name, spec)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise PackError(f"output directory {out.name} must be empty")
    out.mkdir(parents=True, exist_ok=True)
    kind = spec["kind"]
    source_record = None
    if kind == "primitives":
        entry, detail = primitives(out, name, spec["geoms"], free=bool(spec.get("free", True)), density=spec.get("density"))
    elif kind == "mesh":
        entry, detail = meshes(out, name, spec["dir"], spec)
    elif kind == "mjcf":
        if "blender" in spec:
            model, _, source_record = blender_export(spec["blender"], name)
        entry, detail = authored(out, name, spec["dir"], spec["entry"])
        if not source_record:
            detail["warnings"] = provenance_warnings(spec["dir"])
    else:
        model, file, source_record, spec = _import_inputs(name, spec)
        entry, detail = imported(out, name, file, spec)
    if source_record:
        (out / source_record["script"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, out / source_record["script"])
    fidelity_file = None
    if "collision" in detail:
        record = detail["collision"].pop("fidelity", None)
        if record is not None:  # internal bookkeeping: never in the report the agent tools return
            fidelity_file = f"{name}.collision-fidelity.json"
            _write_json(out / fidelity_file, {**record, "name": name, "kind": kind})
        detail["collision"] = collision_guidance(detail["collision"])
    pack_sha = write_pack(out, name, entry)
    write_sidecar(out, name, entry, note, source_record)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    report = {"schema": SCHEMA, "name": name, "kind": kind, "entry": entry, "pack": f"packs/{name}/manifest.json",
              "pack_sha256": pack_sha, "files": [f for f in files if not f.endswith(".import-report.json") and f != fidelity_file],
              **detail}
    _write_json(out / f"{name}.pack-report.json", report)
    return report


def scene_files(report):
    """Files of a built object that belong in the scene repository (the reports stay outside)."""
    name = report["name"]
    return [f for f in report["files"] if f.split("/")[0] in {name, "packs", "evidence"}]
