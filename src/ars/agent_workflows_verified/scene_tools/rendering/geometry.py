"""What the scene shows, as world-space triangles per geom (MuJoCo compile of scene.json, working tree).

Display rule mirrors ARS (Newton MJCF import): a geom with contype=conaffinity=0 is visual; any other geom
is a collider, shown only when its body has no visual geom. ``show`` selects 'visual' (that rule),
'collision' (colliders only) or 'all'.
"""
from ars.base.contracts.scene.repo import resolve_reference
from ars.base.contracts.render.scene import srgb_to_linear
import json
import xml.etree.ElementTree as ET
from tempfile import gettempdir
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

import mujoco
import numpy as np

from ars.world.assets.mjcf.surface import material_records
from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.source_material import render_record
from ars.base.contracts.scene.config import implicit_ground_height

from ars.agent_workflows_verified.checks.model import HINGE, SLIDE, geom_local_mesh, load_spec
from ars.agent_workflows_verified.scene_tools.lib import xyzw_to_wxyz

SHOW = ("visual", "collision", "all")


GROUND_DROP_M = 0.002  # the stand-in ground square sits this far below ground_height
JOINT_KINDS = {HINGE: "hinge", SLIDE: "slide"}  # plain ints: jnt_type entries are numpy ints, not mjtJoint members


def joint_kind(jnt_type):
    """'hinge', 'slide' or None for one ``MjModel.jnt_type`` entry (numpy int, int or mjtJoint member).

    Compared as int: a numpy int32 does not equal, or hash like, a mujoco.mjtJoint member on every platform
    (Linux mujoco builds), so ``in (mjtJoint...)`` and a dict keyed by members silently found nothing there."""
    return JOINT_KINDS.get(int(jnt_type))


@dataclass
class Geom:
    label: str           # "<object>/<geom name>" (unnamed geoms get "<object>/<body>#<index>")
    object: str
    body: str
    vertices: np.ndarray  # world frame
    faces: np.ndarray
    rgba: list           # linear RGB + alpha: the written MJCF rgba is sRGB (source_material), decoded here
    visual: bool
    extra: dict = field(default_factory=dict)     # rgba_source ("geom"|"material"), ars_tail (Newton label after the instance), ars_color,
                                                  # texture_fallback (why an MJCF texture shows its mean colour)
    look: dict = field(default_factory=dict)      # fields from the object's look file (recon.rendering.looks)
    kind: str = ""                                # MuJoCo geom type: box, sphere, capsule, cylinder, ellipsoid, mesh
    local: np.ndarray = None                      # vertices in the geom frame as written (a mesh in file coordinates)
    texcoord: np.ndarray = None                   # (F, 3, 2) mesh texture coordinates, OBJ convention; None if absent
    source: dict = None                           # the MJCF/MTL material as ARS keeps it (source_material.render_record), or None


@dataclass
class SceneGeometry:
    geoms: list
    objects: list         # object names in scene order
    ground_height: float | None
    joints: dict          # "<object>/<joint>" -> value used
    geom_names: dict = field(default_factory=dict)  # object -> names of all its geoms (without "<object>/"), shown or not
    look_problems: list = field(default_factory=list)  # look assignments that reach no shown geom (looks.attach)
    axes: list = field(default_factory=list)  # hinge/slide joints: name, object, type, world anchor and axis, moving bodies

    def object_aabbs(self):
        out = {}
        for g in self.geoms:
            lo, hi = g.vertices.min(0), g.vertices.max(0)
            if g.object in out:
                out[g.object] = (np.minimum(out[g.object][0], lo), np.maximum(out[g.object][1], hi))
            else:
                out[g.object] = (lo, hi)
        return out

    def targets(self):
        """Object name -> AABB centre, for look_at by name."""
        return {name: ((lo + hi) / 2).tolist() for name, (lo, hi) in self.object_aabbs().items()}

    def bounds(self):
        if not self.geoms:
            return np.zeros(3), np.zeros(3)
        allv = np.concatenate([g.vertices for g in self.geoms])
        return allv.min(0), allv.max(0)


def _objects(scene_root, robots=False):
    scene_json = Path(scene_root) / "scene.json"
    scene = json.loads(scene_json.read_text(encoding="utf-8"))
    out = []
    for item in scene.get("objects", []) + (scene.get("robots", []) if robots else []):
        pack = resolve_reference(scene_json.parent, item["pack"])
        manifest = json.loads(pack.read_text(encoding="utf-8"))
        semantics = json.loads((pack.parent / manifest["semantics"]).read_text(encoding="utf-8"))
        entry = resolve_reference(scene_json.parent, item["source_root"]) / manifest["entry"]
        out.append({"name": item["name"], "entry": entry, "position": item["position"],
                    "quaternion": item["quaternion"], "home": semantics.get("home"), "initial_joints": item.get("initial_joints")})
    return scene, out


def load(scene_root, show="visual", only=None, state="closed", joints=None, ground=True, robots=False, texture_cache=None):
    """Compile the working-tree scene and return its display geometry.

    only: glob over object names; state: 'closed' (home keyframe) or 'open' (each limited hinge/slide at the
    range end farther from home); joints: {"<object>/<joint>": value} overrides applied last.
    robots: also the scene's robot instances (at their initial joints), named like objects.
    texture_cache: where packed material images go (base.contracts.render.source_material).
    """
    if show not in SHOW:
        raise ValueError(f"show must be one of {SHOW}")
    scene, objects = _objects(scene_root, robots)
    world = mujoco.MjSpec()
    home_values = {}  # "<object>/<joint>" -> home qpos of a hinge/slide joint
    models = {}  # object -> the entry MJCF's <mujoco model="...">, which Newton puts into shape labels (None: absent)
    sources = {}  # object -> its MJCF materials and textures by name, mesh files by name, package folder
    for obj in objects:
        models[obj["name"]] = ET.parse(obj["entry"]).getroot().get("model") or None
        frame = world.worldbody.add_frame(pos=[float(x) for x in obj["position"]],
                                          quat=xyzw_to_wxyz([float(x) for x in obj["quaternion"]]))
        alone = load_spec(obj["entry"]).compile()
        from ars.base.contracts.scene.initial_state import initial_keyframe
        qpos = initial_keyframe(alone, obj["home"], obj["initial_joints"]).qpos
        for j in range(alone.njnt):
            if joint_kind(alone.jnt_type[j]):
                home_values[f"{obj['name']}/{alone.joint(j).name}"] = float(qpos[alone.jnt_qposadr[j]])
        child = load_spec(obj["entry"])
        textures = {t.name: dict(path=str((Path(child.texturedir) / t.file).resolve()) if t.file else None, type=int(t.type))
                    for t in child.textures}
        # MuJoCo names an unnamed mesh after its file
        meshes = {mesh.name or Path(mesh.file).stem: Path(child.meshdir) / mesh.file for mesh in child.meshes if mesh.file}
        sources[obj["name"]] = ({mat["name"]: mat for mat in material_records(child)}, textures, meshes, Path(obj["entry"]).parent)
        world.attach(child, frame=frame, prefix=f"{obj['name']}/")
    m = world.compile()
    d = mujoco.MjData(m)
    used = {}
    for j in range(m.njnt):
        if not joint_kind(m.jnt_type[j]):
            continue
        name, adr = m.joint(j).name, m.jnt_qposadr[j]
        if name in home_values:
            d.qpos[adr] = home_values[name]
        if state == "open" and m.jnt_limited[j]:
            lo, hi = (float(x) for x in m.jnt_range[j])
            closed = float(d.qpos[adr])
            d.qpos[adr] = hi if abs(hi - closed) >= abs(lo - closed) else lo
        if joints and name in joints:
            d.qpos[adr] = float(joints[name])
        used[name] = float(d.qpos[adr])
    unknown = sorted(set(joints or {}) - set(used))
    if unknown:
        raise ValueError(f"unknown joints {unknown}; names are '<object>/<joint>'")
    mujoco.mj_kinematics(m, d)
    axes = []
    for j in range(m.njnt):
        jtype = joint_kind(m.jnt_type[j])
        name = m.joint(j).name
        obj = name.split("/", 1)[0] if "/" in name else ""
        if not jtype or not obj or (only and not fnmatchcase(obj, only)):
            continue
        root = int(m.jnt_bodyid[j])
        moving = []
        for b in range(m.nbody):
            a = b
            while a > 0 and a != root:
                a = int(m.body_parentid[a])
            if a == root:
                moving.append(m.body(b).name)
        axes.append({"name": name, "object": obj, "type": jtype, "anchor": d.xanchor[j].tolist(),
                     "axis": d.xaxis[j].tolist(), "bodies": moving})
    body_visual = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            body_visual[int(m.geom_bodyid[g])] = True
    geoms, geom_names = [], {}
    for g in range(m.ngeom):
        body_id = int(m.geom_bodyid[g])
        body = m.body(body_id).name
        obj = body.split("/", 1)[0] if "/" in body else ""
        if not obj or (only and not fnmatchcase(obj, only)):
            continue
        if m.geom(g).name:
            geom_names.setdefault(obj, []).append(m.geom(g).name.split("/", 1)[1])
        visual = not (m.geom_contype[g] or m.geom_conaffinity[g])
        shown = {"visual": visual or not body_visual.get(body_id, False), "collision": not visual, "all": True}[show]
        if not shown:
            continue
        local = _finite_plane(m.geom_size[g]) if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_PLANE else geom_local_mesh(m, g)
        if local is None:
            continue
        v, f = local
        verts = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        kind = mujoco.mjtGeom(int(m.geom_type[g])).name[len("mjGEOM_"):].lower()
        written, texcoord = _as_written(m, g, v) if kind == "mesh" else (v, None)
        mat = int(m.geom_matid[g])
        authored = [float(c) for c in (mjcf_texture.rgba(m.geom_rgba[g], m.mat_rgba[mat]) if mat >= 0 else m.geom_rgba[g])]
        # MuJoCo's default rgba without a material is left as is, as source_material leaves it to the renderer
        rgba = ([*srgb_to_linear(authored[:3]), authored[3]] if mat >= 0 or authored != list(mjcf_texture.DEFAULT_RGBA)
                else authored)
        name = m.geom(g).name or f"{obj}/{body.split('/', 1)[1]}#{g}"
        extra = {"rgba_source": "geom" if mat < 0 or authored == [float(c) for c in m.geom_rgba[g]] else "material",
                 "ars_color": _ars_color(m, g, mat)}
        mats, textures, meshes, package = sources[obj]
        source = render_record(mats[m.mat(mat).name.split("/", 1)[1]] if mat >= 0 else {}, textures,
                               meshes.get(m.mesh(m.geom_dataid[g]).name.split("/", 1)[1]) if kind == "mesh" else None,
                               m.geom_rgba[g], m.geom_size[g].tolist(), package,
                               texture_cache or Path(gettempdir()) / "ars-render-textures")
        why = source and "path" in source and mjcf_texture.unsupported(source, kind.upper(), texcoord is not None)
        if why:  # ARS (world.physics.core.render_export) shows the texture's mean colour times rgba
            extra["texture_fallback"] = why
            source = mjcf_texture.fallback(source)
            rgba = [*source["fields"]["base_color"], rgba[3]]
            extra["ars_color"] = rgba[:3]
        if m.geom(g).name:
            extra["ars_tail"] = _ars_tail(m, body_id, name.split("/", 1)[1], models[obj])
        geoms.append(Geom(name, obj, body, np.asarray(verts, dtype=np.float64), np.asarray(f, dtype=np.int64), rgba, visual,
                          extra, kind=kind, local=np.asarray(written, dtype=np.float64), texcoord=texcoord, source=source))
    ground_height = implicit_ground_height(scene)
    if ground and ground_height is not None:
        lo, hi = (np.concatenate([g.vertices for g in geoms]).min(0), np.concatenate([g.vertices for g in geoms]).max(0)) if geoms else (np.full(3, -5.0), np.full(3, 5.0))
        pad = 0.5
        x0, y0, x1, y1 = lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad
        z = float(ground_height) - GROUND_DROP_M  # below a modelled floor at ground_height: no z-fighting
        verts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        geom_names["ground"] = ["ground"]
        geoms.append(Geom("ground", "ground", "ground", verts, np.array([[0, 1, 2], [0, 2, 3]]), [0.5, 0.5, 0.5, 1.0], True))
    return SceneGeometry(geoms, [o["name"] for o in objects], ground_height, used, geom_names, axes=axes)


def _finite_plane(size):
    """A finite MJCF plane as MuJoCo draws it: the size[0] x size[1] half-extent quad at z = 0 (None if infinite)."""
    if min(size[:2]) <= 0:
        return None
    x, y = float(size[0]), float(size[1])
    return np.array([[-x, -y, 0.], [x, -y, 0.], [x, y, 0.], [-x, y, 0.]]), np.array([[0, 1, 2], [0, 2, 3]])


def _as_written(m, g, v):
    """A mesh geom's vertices in its file's coordinates (MuJoCo moves meshes to their inertia frame and records
    the move in mesh_pos/mesh_quat) and its per-corner texture coordinates (v flipped back: MuJoCo stores
    1 - v of the OBJ value); texcoord is None without coordinates."""
    mid = int(m.geom_dataid[g])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.mesh_quat[mid])
    written = v @ R.reshape(3, 3).T + m.mesh_pos[mid]
    adr = int(m.mesh_texcoordadr[mid])
    if adr < 0:
        return written, None
    fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
    uv = m.mesh_texcoord[adr + m.mesh_facetexcoord[fa:fa + fn]].astype(np.float64)
    uv[..., 1] = 1.0 - uv[..., 1]
    return written, uv


def _ars_color(m, g, mat):
    """The linear shape colour ARS draws without a look (newton import_mjcf, decoded from sRGB as
    base.contracts.render.source_material does): the geom's rgba, else its material's, else None (ARS then picks a
    palette colour). A value equal to MuJoCo's default counts as not written."""
    if not np.allclose(m.geom_rgba[g], (0.5, 0.5, 0.5, 1.0)):
        return list(srgb_to_linear(m.geom_rgba[g][:3]))
    if mat >= 0 and not np.allclose(m.mat_rgba[mat], (1.0, 1.0, 1.0, 1.0)):
        return list(srgb_to_linear(m.mat_rgba[mat][:3]))
    return None


def _ars_tail(m, body_id, geom, model):
    """Newton shape label after "<instance>/": "<model>/worldbody/<body path>/<geom>", where <model> is the MJCF's
    model attribute and the segment is left out without one (newton import_mjcf; body paths checked against ARS
    on a 783-geom scene, the model segment by tests/test_integration_ars.py)."""
    chain = []
    while body_id > 0:
        chain.append(m.body(body_id).name.split("/", 1)[1])
        body_id = int(m.body_parentid[body_id])
    return "/".join([*([model] if model else []), "worldbody", *reversed(chain), geom])
