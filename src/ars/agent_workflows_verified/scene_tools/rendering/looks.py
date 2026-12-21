"""Per-object look files ``evidence/look/<object>.json``: named render materials assigned to the object's geoms,
so appearance can be refined without touching the MJCF. Docs: refs/look.md (agent), docs/specs/offline-render.md.

Schema ``scene-recon.look.v2`` (ars/base/contracts/render/look.py, written by the asset importer and by agents): the
renderer-neutral glTF-named fields of ``ars.render-appearance.v2`` with texture paths relative to the scene root.
Texture slots (``base_color_texture``, ``orm_texture``, ``normal_texture``, ``emission_texture``,
``occlusion_texture``) share one mapping {path, file, repo_path, projection, tile_m, offset, transform?}, applied by
recon.rendering.uv.

Render materials are built per geom as MJCF -> look (later wins field by field; a look texture replaces the MJCF
material texture, which ARS reads from the MJCF itself).
``ars_profile`` turns the result into an ARS render-appearance profile (``ars.render-appearance.v2``) so the
ARS front end's Nyx renderer shows the same materials. Unknown fields are errors, so a typo never renders silently.
"""
import filecmp
import json
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path

from PIL import Image

from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod
from ars.agent_workflows_verified.scene_tools.rendering import uv as uv_mod
from ars.base.contracts.render import look as look_contract
from ars.base.contracts.render.appearance import APPEARANCE_SCHEMA, LM_PER_W, TEXTURE_SLOTS, effective_material

SCHEMA = look_contract.LOOK_SCHEMA
LOOK_DIR = Path("evidence") / "look"
ARS_SCHEMA = APPEARANCE_SCHEMA
ARS_TEXTURE_KINDS = ("box", "cylinder", "capsule")  # geoms ARS draws as meshes in the geom frame, so planar UVs agree


class LookError(ValueError):
    pass


def few(labels):
    return f"{len(labels)} geom(s): " + ", ".join(labels[:6]) + (" ..." if len(labels) > 6 else "")


def _uv_form(look):
    """A normalized look (base.contracts.render.look) in this module's form: lists for vectors, texture slots with the
    uv-module mapping (planar ``size`` is ``tile_m``; mesh UVs keep their ``transform``)."""
    materials = {}
    for name, fields in look["materials"].items():
        m = {k: list(v) if isinstance(v, tuple) else v for k, v in fields.items() if k not in ("source", "note")}
        for slot in TEXTURE_SLOTS:
            if slot in m:
                t = m[slot]
                mesh = t["projection"] == "mesh"
                m[slot] = {"path": t["path"], "file": t.get("file"), "repo_path": t["path"], "projection": t["projection"],
                           "tile_m": [1.0, 1.0] if mesh else list(t["size"]),
                           "offset": [0.0, 0.0] if mesh else list(t["offset"])}
                if "transform" in t:
                    m[slot]["transform"] = t["transform"]
                if m[slot]["file"] is not None:
                    _verify_image(m[slot]["file"], f"{look['file']}.materials.{name}.{slot}")
        materials[name] = m
    return {**look, "materials": materials}


def _verify_image(file, where):
    try:
        with Image.open(file) as im:
            im.verify()
    except (OSError, SyntaxError) as exc:
        raise LookError(f"{where}.path: not a readable image ({exc})") from None


def mapping(m):
    """The texture mapping a material's texture slots share, or None (looks and the ARS contract keep one)."""
    return next((m[slot] for slot in TEXTURE_SLOTS if m.get(slot)), None)


def normalize(raw, stem, where=None, scene_root=None):
    """The look file checked; returns {"object", "file", "materials": {name: fields}, "assign": [{geoms, material}]}.
    ``scene_root`` resolves and checks texture images."""
    where = where or (LOOK_DIR / f"{stem}.json").as_posix()
    try:
        return _uv_form(look_contract.normalize_look(raw, stem, where, scene_root))
    except ValueError as exc:
        raise LookError(str(exc)) from None


def read(scene_root, names):
    """Object name -> normalized look for every look file; ``names`` are the scene's object names."""
    folder = Path(scene_root) / LOOK_DIR
    out = {}
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        where = (LOOK_DIR / path.name).as_posix()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LookError(f"{where}: not readable JSON ({exc})") from None
        if path.stem not in names:
            raise LookError(f"{where}: scene.json has no object {path.stem!r}")
        out[path.stem] = normalize(raw, path.stem, where, scene_root)
    return out


def texture_paths(raw):
    """Scene-root-relative texture paths a look file names (for GEN-06; no validation)."""
    return look_contract.texture_paths(raw)


def attach(geometry, looks):
    """Set ``g.look`` (fields) and ``g.extra["look"]`` (material name) on the shown geoms; the first matching
    assignment wins. Returns problems: assignments that reach no shown geom (objects not shown are skipped) and
    "mesh" textures on geoms without texture coordinates (those fall back to the box projection)."""
    problems = []
    for obj, look in looks.items():
        shown = [g for g in geometry.geoms if g.object == obj]
        if not shown:
            continue
        reached, no_uv = set(), {}
        for g in shown:
            local = g.label.split("/", 1)[1] if "/" in g.label else g.label
            for i, a in enumerate(look["assign"]):
                if fnmatchcase(local, a["geoms"]):
                    g.look = dict(look["materials"][a["material"]])
                    g.extra["look"] = a["material"]
                    reached.add(i)
                    texture = mapping(g.look)
                    if texture and texture["projection"] == "mesh" and g.texcoord is None:
                        for slot in TEXTURE_SLOTS:
                            if slot in g.look:
                                g.look[slot] = {k: v for k, v in g.look[slot].items() if k != "transform"}
                                g.look[slot]["projection"] = "box"
                        no_uv.setdefault(i, []).append(g.label)
                    break
        names = geometry.geom_names.get(obj, [])
        for i, labels in no_uv.items():
            problems.append(f"{look['file']}: assign[{i}] {look['assign'][i]['geoms']!r}: material "
                            f"{look['assign'][i]['material']!r} uses projection 'mesh' but these geoms have no texture "
                            f"coordinates (box projection used): {few(labels)}")
        for i, a in enumerate(look["assign"]):
            if i in reached:
                continue
            at = f"{look['file']}: assign[{i}] {a['geoms']!r}"
            if not any(fnmatchcase(n, a["geoms"]) for n in names):
                problems.append(f"{at} matches no geom of {obj} (geoms: {', '.join(names[:8])}{' ...' if len(names) > 8 else ''})")
            elif not any(fnmatchcase(g.label.split("/", 1)[1] if "/" in g.label else g.label, a["geoms"]) for g in shown):
                problems.append(f"{at} matches only geoms that are not shown")
            else:
                problems.append(f"{at} is shadowed: earlier assignments already take all its geoms")
    return problems


def _glob_literal(text):
    """Glob matching ``text`` literally; '-' and '_' match either (ARS may spell one as the other)."""
    return "".join(f"[{c}]" if c in "*?[" else "[-_]" if c in "-_" else c for c in text)


def ars_label(g):
    """The Newton shape label ARS gives a geom ("<object>/" + ars_tail); None for unnamed geoms."""
    if g.label == "ground":
        return "ground"
    tail = g.extra.get("ars_tail")
    return f"{g.object}/{tail}" if tail else None


def same_file(a, b):
    """Same file content: ARS reads MJCF textures from its prepared copy of the pack."""
    return filecmp.cmp(a, b, shallow=False)


def ars_effective(rule, shape_color, mesh=None):
    """What ARS's Nyx renderer draws for a shape given its first matching rule, its shape colour and the material
    its own mesh carries (``base.contracts.render.appearance.effective_material``), in a comparable form: emission as
    luminance in nit and one entry per texture slot {path, projection, size?, offset?, transform?}."""
    m = effective_material(rule, shape_color, mesh)
    out = {"base_color": [float(c) for c in m["base_color"]], "roughness": float(m["roughness"]),
           "metallic": float(m["metallic"]), "double_sided": bool(m["double_sided"]),
           "emission": [float(c) * float(m["emission_strength"]) * LM_PER_W for c in m["emission_color"]],
           "alpha_mode": m["alpha_mode"], "textures": {}}
    for slot in TEXTURE_SLOTS:
        t = m.get(slot)
        if t:
            out["textures"][slot] = {"path": str(t["path"]), "projection": t["projection"],
                                     **{k: [float(x) for x in t[k]] for k in ("size", "offset") if k in t},
                                     **({"transform": t["transform"]} if "transform" in t else {})}
    return out


def ars_texture_exact(g, texture):
    """True when ARS maps the texture as the render does: a planar projection on a geom ARS draws in its frame, or
    the mesh's own texture coordinates on a mesh geom that has them."""
    if texture["projection"] == "mesh":
        return g.kind == "mesh" and g.texcoord is not None
    return texture["projection"] in ("planar_xy", "planar_xz", "planar_yz") and (g.kind in ARS_TEXTURE_KINDS or g.label == "ground")


# Material fields copied into ARS rules unchanged when set (the v2 contract names them the same).
_PASS = ("alpha_mode", "alpha_cutoff", "normal_scale", "occlusion_strength", "transmission", "ior", "thickness",
         "attenuation_color", "attenuation_distance", "clearcoat", "clearcoat_roughness", "sheen_color", "sheen_roughness",
         "specular", "specular_color", "anisotropy", "anisotropy_rotation_deg", "extensions", "ir_albedo")


def _ars_texture(t):
    if t["projection"] == "mesh":
        return {"path": t["file"], "projection": "mesh", **({"transform": t["transform"]} if "transform" in t else {})}
    return {"path": t["file"], "projection": t["projection"], "size": list(t["tile_m"]), "offset": list(t["offset"])}


def _body(g, m):
    """The ARS rule body (v2 fields) for geom ``g`` with render material ``m``; a texture ARS cannot map the same
    way is dropped and its base colour texture becomes its mean colour times the base colour. An MJCF texture
    stays out of the rule (ARS reads it from the MJCF), so the colour is compared with the MJCF rgba it multiplies."""
    body = {"roughness": m["roughness"], "metallic": m["metallic"], "double_sided": True}
    color = [float(c) for c in m["base_color"]]
    texture = mapping(m)
    mjcf = bool(texture and texture.get("mjcf"))
    if mjcf:
        texture = None
    elif texture and ars_texture_exact(g, texture):
        for slot in TEXTURE_SLOTS:
            if m.get(slot):
                body[slot] = _ars_texture(m[slot])
    elif m.get("base_color_texture"):
        color = [c * t for c, t in zip(color, uv_mod.mean_linear(m["base_color_texture"]["file"]))]
    shape = g.rgba[:3] if mjcf else g.extra.get("ars_color")
    if g.label == "ground" or texture or shape is None or max(abs(a - b) for a, b in zip(color, shape)) > 1e-6:
        body["base_color"] = color  # otherwise ARS takes the shape colour Newton imported
    if m["emission_strength"] > 0:
        body["emission_color"] = list(m["emission_color"])
        body["emission_strength"] = m["emission_strength"]
    body.update({k: m[k] for k in _PASS if k in m})
    return body


def _round(v):
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return round(v, 6) if isinstance(v, float) else v


def _key(body):
    return json.dumps(_round(body), sort_keys=True)


def ars_profile(geometry, mats):
    """ARS render-appearance profile for ``geometry`` with render materials ``mats`` (bundle.materials).

    Returns (profile, expected, notes); ``expected`` maps each predicted ARS label to ``ars_effective`` of the
    material it must get. Rule order: ground, per-geom exceptions, one "<object>/*" default per object. Robot meshes keep their source materials."""
    bodies = [(g, _body(g, m)) for g, m in zip(geometry.geoms, mats)]
    objects = [(g, b) for g, b in bodies if g.label != "ground"]
    by_key = {_key(b): b for _, b in bodies}
    exact, per_object, unnamed = [], [], []
    for obj in geometry.objects:
        mine = [(g, b) for g, b in objects if g.object == obj]
        if not mine:
            continue
        counts = Counter(_key(b) for _, b in mine)
        default = counts.most_common(1)[0][0]
        per_object.append({"shapes": _glob_literal(obj) + "/*", **by_key[default]})
        for g, b in mine:
            if _key(b) == default:
                continue
            if ars_label(g) is None:
                unnamed.append(g.label)
                continue
            exact.append({"shapes": _glob_literal(obj) + "/" + _glob_literal(g.extra["ars_tail"]), **b})
    rules = [{"shapes": "ground", **b} for g, b in bodies if g.label == "ground"] + exact + per_object
    expected = {}
    for g, b in bodies:
        label = ars_label(g)
        if label is None:
            continue
        rule = next((r for r in rules if fnmatchcase(label, r["shapes"])), None)
        if rule is None or _key({k: v for k, v in rule.items() if k != "shapes"}) != _key(b):
            raise RuntimeError(f"internal: no ARS rule reproduces the material of {label} (first match {rule and rule['shapes']!r})")
        # an MJCF texture's own colour replaces the shape colour (a palette colour when Newton imported none)
        expected[label] = ars_effective(b, g.extra.get("ars_color") or b.get("base_color", g.rgba[:3]), bundle_mod.mjcf_material(g))
    notes = []
    if unnamed:
        notes.append(f"unnamed geoms cannot be addressed in ARS and get their object's material: {few(unnamed)}")
    clear = [g.label for g, m in zip(geometry.geoms, mats) if m["alpha"] < 1 and m.get("alpha_mode", "opaque") != "mask"]
    if clear:
        notes.append(f"alpha < 1 without alpha_mode 'mask' is shown opaque by ARS (Nyx): {few(clear)}")
    fallback = [f"{g.label} ({g.extra['texture_fallback']})" for g in geometry.geoms if "texture_fallback" in g.extra]
    if fallback:
        notes.append(f"MJCF textures ARS cannot map show their mean colour times rgba: {few(fallback)}")
    mean = [g.label for g, m in zip(geometry.geoms, mats) if mapping(m) and not ars_texture_exact(g, mapping(m))]
    if mean:
        notes.append("ARS maps look textures only with planar_xy/xz/yz projections on box, cylinder and capsule geoms "
                     "and with the 'mesh' projection on meshes with texture coordinates; it shows the base colour "
                     f"texture's mean colour times the base colour (other texture slots dropped) on {few(mean)}")
    return {"schema": ARS_SCHEMA, "materials": rules}, expected, notes
