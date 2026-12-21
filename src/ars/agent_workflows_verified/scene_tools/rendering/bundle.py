"""Engine-neutral scene bundle: geometry grouped by material, plus the Nyx job and the Blender bundle built from it."""
import json
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from ars.agent_workflows_verified.scene_tools.rendering import camera as cam_mod
from ars.agent_workflows_verified.scene_tools.rendering import lights as light_mod
from ars.agent_workflows_verified.scene_tools.rendering import uv as uv_mod
from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.appearance import DEFAULTS, TEXTURE_SLOTS

DEFAULT_ROUGHNESS = DEFAULTS["roughness"]


def materials(geometry):
    """One material per geom, built field by field: the MJCF/MTL material as ARS reads it (``mjcf_material``: rgba,
    PBR fields and textures, mapped as MuJoCo does; unset fields take the defaults), then the geom's look-file
    material (``g.look``); a look texture replaces the MJCF ones. MJCF emission glows in the MJCF colour; a look
    emission_strength without an emission_color glows in the final base colour. A look base colour texture
    multiplies the base colour, which is white unless the look gives one. Look v2 fields (alpha_mode, normal_scale,
    transmission, ... and the texture slots) pass through unchanged."""
    out = []
    for g in geometry.geoms:
        mat = {"base_color": [float(c) for c in g.rgba[:3]], "alpha": float(g.rgba[3]), "roughness": DEFAULT_ROUGHNESS,
               "metallic": 0.0, "emission_color": [0.0, 0.0, 0.0], "emission_strength": 0.0}
        for k, v in (mjcf_material(g) or {}).items():
            mat[k] = {**v, "file": v["path"], "mjcf": True} if k in TEXTURE_SLOTS else list(v) if isinstance(v, tuple) else v
        if g.look.keys() & TEXTURE_SLOTS.keys():
            mat = {k: v for k, v in mat.items() if not (isinstance(v, dict) and v.get("mjcf"))}
        mat.update(g.look)
        if "base_color_texture" in g.look and "base_color" not in g.look:
            mat["base_color"] = [1.0, 1.0, 1.0]
        if "emission_strength" in g.look and "emission_color" not in g.look:
            mat["emission_color"] = list(mat["base_color"])
        out.append(mat)
    return out


def mjcf_material(g):
    """The material fields ARS's own mesh material gives geom ``g`` (world.render.scene.mesh_material), or None."""
    return None if g.source is None else mjcf_texture.material(g.source, g.kind.upper(), g.texcoord is not None)


def hidden_geom(g, hide):
    """True when a ``hide`` glob matches the geom's object name or its "object/geom" label."""
    return any(fnmatchcase(g.object or "", h) or fnmatchcase(g.label, h) for h in hide)


def groups(geometry, mats, by_object=False, hide=()):
    """Merge geoms sharing a material into one mesh (fewer Nyx instances). With ``by_object`` (Blender export) meshes
    are also split per object, per body (so every moving link is its own mesh) and by whether a ``hide`` glob
    matches, so the hierarchy and hidden parts survive."""
    keyed = {}
    for g, mat in zip(geometry.geoms, mats):
        obj, body, hidden = (g.object, g.body, hidden_geom(g, hide)) if by_object else (None, None, False)
        key = json.dumps([obj, body, hidden, mat], sort_keys=True)
        keyed.setdefault(key, {"object": obj, "body": body, "hidden": hidden, "material": mat, "parts": []})["parts"].append(g)
    out = []
    for i, item in enumerate(keyed.values()):
        verts, faces, base = [], [], 0
        for g in item["parts"]:
            verts.append(g.vertices)
            faces.append(g.faces + base)
            base += len(g.vertices)
        texture = next((item["material"][s] for s in TEXTURE_SLOTS if item["material"].get(s)), None)
        name = f"{item['object']}_{i}" if by_object else f"group_{i}"
        out.append({"name": name, "object": item["object"], "body": item["body"], "hidden": item["hidden"],
                    "material": item["material"],
                    "vertices": np.concatenate(verts), "faces": np.concatenate(faces), "labels": [g.label for g in item["parts"]],
                    "uvs": np.concatenate([uv_mod.corner_uvs(g, texture) for g in item["parts"]]) if texture else None})
    return out


def write_obj(path, vertices, faces, uvs=None):
    """OBJ with per-face normals and, with ``uvs`` (F, 3, 2), one texture coordinate per triangle corner."""
    # Per-face normals: without `vn` Nyx smooths normals over shared vertices, which tilts box faces and
    # darkened them by up to 0.6 EV against Blender (flat shading).
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in vertices))
        f.write("".join(f"vn {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in n))
        if uvs is None:
            f.write("".join(f"f {a + 1}//{i} {b + 1}//{i} {c + 1}//{i}\n" for i, (a, b, c) in enumerate(faces, 1)))
            return
        f.write("".join(f"vt {u:.6f} {v:.6f}\n" for u, v in np.asarray(uvs, dtype=float).reshape(-1, 2)))
        f.write("".join(f"f {a + 1}/{3 * i - 2}/{i} {b + 1}/{3 * i - 1}/{i} {c + 1}/{3 * i}/{i}\n"
                        for i, (a, b, c) in enumerate(faces, 1)))


def nyx_job(folder, mesh_groups, views, spec):
    """Job file for nyx_engine.py under the inspection lighting; returns its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meshes = []
    for g in mesh_groups:
        obj = folder / f"{g['name']}.obj"
        write_obj(obj, g["vertices"], g["faces"], g.get("uvs"))
        # The material in ars.render-appearance.v2 fields, texture paths absolute (nyx_material.py maps it);
        # Blender shades both sides of every face, Nyx materials are one-sided unless told otherwise.
        material = {k: v for k, v in g["material"].items() if k not in TEXTURE_SLOTS}
        material.update({s: {"path": g["material"][s]["file"]} for s in TEXTURE_SLOTS if g["material"].get(s)})
        material["double_sided"] = True
        meshes.append({"obj": str(obj), "material": material})
    cams = []
    for v in views:
        if v.get("ortho"):
            raise ValueError(f"camera {v['name']}: ORTHO is not available in the NYX engine (use WORKBENCH)")
        cams.append({"name": v["name"], "width": v["width"], "height": v["height"], "K": np.asarray(v["K"]).tolist(),
                     "c2w": np.asarray(v["c2w"]).tolist(), "clip_start": v["clip_start"], "clip_end": v["clip_end"],
                     "out": str(folder / f"{v['name']}.png")})
    job = {"meshes": meshes, "cameras": cams, "sun": light_mod.nyx_sun(), "sky": light_mod.nyx_sky(),
           "sensor": light_mod.nyx_sensor(), "samples": spec["render"]["samples"], "denoise": spec["render"]["denoise"]}
    path = folder / "job.json"
    path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    return path


def blender_bundle(folder, mesh_groups, cameras, spec, targets, percentage):
    """bundle.json + meshes.npz for blender_scene.py. Cameras keep their Blender fields; look_at is resolved to
    rotation_euler_deg so Blender needs no constraint. The lights are the inspection sun and sky."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meshes = []
    for i, g in enumerate(mesh_groups):
        arrays[f"v{i}"], arrays[f"f{i}"] = g["vertices"].astype(np.float64), g["faces"].astype(np.int64)
        if g.get("uvs") is not None:
            arrays[f"uv{i}"] = g["uvs"].astype(np.float64)
        meshes.append({"name": g["name"], "object": g["object"], "body": g["body"], "hidden": g["hidden"],
                       "material": g["material"],
                       "labels": g["labels"]})
    np.savez_compressed(folder / "meshes.npz", **arrays)

    def resolved(item):
        out = {k: v for k, v in item.items() if k not in ("look_at", "frame", "note", "evidence")}
        out["rotation_euler_deg"] = cam_mod.matrix_to_euler_xyz(cam_mod.object_rotation(item, targets))
        return out

    bundle = {"render": spec["render"], "meshes": meshes, "cameras": [resolved(c) for c in cameras],
              "sun": light_mod.SUN, "sky": light_mod.SKY, "resolution_percentage": percentage}
    path = folder / "bundle.json"
    path.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    return path
