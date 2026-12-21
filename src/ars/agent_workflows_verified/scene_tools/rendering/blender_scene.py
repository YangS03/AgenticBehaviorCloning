"""Build the scene in Blender from bundle.json (runs inside Blender, tested with 5.2):

  blender -b --factory-startup -P blender_scene.py -- <bundle.json> --save <out.blend> [--render <dir>]

Field names in the bundle are bpy names (angles in degrees with a _deg suffix), so this script is a direct copy.
NYX scenes render with Cycles; WORKBENCH scenes keep Blender's Workbench engine.
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from ars.base.process.watched import emit_progress

import bpy
import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:]
    bundle = Path(argv[0])
    save = Path(argv[argv.index("--save") + 1]) if "--save" in argv else None
    render = Path(argv[argv.index("--render") + 1]) if "--render" in argv else None
    return bundle, save, render


def _clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):  # the factory scene's empty "Collection"
        bpy.data.collections.remove(coll)


def _rot(deg):
    return [math.radians(a) for a in deg]


def _set(bsdf, name, value):
    """Set a Principled BSDF input when this Blender has it (names as in Blender 4.x/5.x)."""
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def _image_node(nodes, links, file, colour):
    """Repeating image on the mesh's "UVMap"; ``colour`` False reads it as Non-Color data."""
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(file, check_existing=True)
    if not colour:
        image.image.colorspace_settings.name = "Non-Color"
    image.extension = "REPEAT"
    coord = nodes.new("ShaderNodeUVMap")
    coord.uv_map = "UVMap"
    links.new(coord.outputs["UV"], image.inputs["Vector"])
    return image


def _multiply(nodes, links, output, factor, vector=False):
    node = nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.operation = "MULTIPLY"
    links.new(output, node.inputs[0])
    node.inputs[1].default_value = factor
    return node.outputs["Vector" if vector else "Value"]


def _material(name, m):
    """Principled BSDF for one render material (ars.render-appearance.v2 field names; base/contracts/README.md maps
    them to the Principled inputs as Blender's glTF importer does). Textures use the mesh's "UVMap" (look
    transforms are already in the UVs): base colour and emission sRGB, ORM / normal Non-Color."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*m["base_color"], 1.0)
    alpha_mode = m.get("alpha_mode")  # None: a look without alpha_mode or a plain MJCF material, whose rgba alpha blends
    alpha = 1.0 if alpha_mode == "opaque" else m.get("alpha", 1.0)
    base = m.get("base_color_texture")
    alpha_out = None
    if base:  # image times the base colour
        image = _image_node(nodes, links, base["file"], True)
        links.new(_multiply(nodes, links, image.outputs["Color"], m["base_color"], vector=True), bsdf.inputs["Base Color"])
        if alpha_mode in ("mask", "blend"):
            alpha_out = _multiply(nodes, links, image.outputs["Alpha"], alpha)
    bsdf.inputs["Roughness"].default_value = m["roughness"]
    bsdf.inputs["Metallic"].default_value = m["metallic"]
    orm = m.get("orm_texture")
    if orm:  # glTF ORM: G roughness, B metal, times the factors
        image = _image_node(nodes, links, orm["file"], False)
        split = nodes.new("ShaderNodeSeparateColor")
        links.new(image.outputs["Color"], split.inputs["Color"])
        links.new(_multiply(nodes, links, split.outputs["Green"], m["roughness"]), bsdf.inputs["Roughness"])
        links.new(_multiply(nodes, links, split.outputs["Blue"], m["metallic"]), bsdf.inputs["Metallic"])
    normal = m.get("normal_texture")
    if normal:  # glTF tangent-space normals (OpenGL +Y), as Blender expects
        image = _image_node(nodes, links, normal["file"], False)
        node = nodes.new("ShaderNodeNormalMap")
        node.uv_map = "UVMap"
        node.inputs["Strength"].default_value = m.get("normal_scale", 1.0)
        links.new(image.outputs["Color"], node.inputs["Color"])
        links.new(node.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Emission Color"].default_value = (*m["emission_color"], 1.0)
    bsdf.inputs["Emission Strength"].default_value = m["emission_strength"]
    emission = m.get("emission_texture")
    if emission:
        image = _image_node(nodes, links, emission["file"], True)
        links.new(_multiply(nodes, links, image.outputs["Color"], m["emission_color"], vector=True), bsdf.inputs["Emission Color"])
    if alpha_out is not None and alpha_mode == "mask":  # hard cut-out as Blender's glTF importer builds it
        cut = nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        links.new(alpha_out, cut.inputs[0])
        cut.inputs[1].default_value = m.get("alpha_cutoff", 0.5)
        alpha_out = cut.outputs["Value"]
    if alpha_out is not None:
        links.new(alpha_out, bsdf.inputs["Alpha"])
    elif alpha_mode == "mask":
        bsdf.inputs["Alpha"].default_value = 1.0 if alpha >= m.get("alpha_cutoff", 0.5) else 0.0
    else:
        bsdf.inputs["Alpha"].default_value = alpha
    _set(bsdf, "Transmission Weight", m.get("transmission", 0.0))
    _set(bsdf, "IOR", m.get("ior", 1.5))
    _set(bsdf, "Coat Weight", m.get("clearcoat", 0.0))
    _set(bsdf, "Coat Roughness", m.get("clearcoat_roughness", 0.03))
    if "sheen_color" in m:
        _set(bsdf, "Sheen Weight", 1.0)
        _set(bsdf, "Sheen Tint", (*m["sheen_color"], 1.0))
        _set(bsdf, "Sheen Roughness", m.get("sheen_roughness", 0.0))
    if "specular" in m:
        _set(bsdf, "Specular IOR Level", 0.5 * m["specular"])  # glTF 1 = Blender 0.5 (no change)
    if "specular_color" in m:
        _set(bsdf, "Specular Tint", (*m["specular_color"], 1.0))
    if "anisotropy" in m:
        _set(bsdf, "Anisotropic", m["anisotropy"])
        _set(bsdf, "Anisotropic Rotation", (m.get("anisotropy_rotation_deg", 0.0) / 360.0) % 1.0)
    mat.diffuse_color = (*m["base_color"], alpha)  # Workbench "Material" colour
    return mat


def _collection(name, parent=None):
    coll = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(coll)
    return coll


def _meshes(bundle, folder):
    """One collection per scene object under "Objects"; parts hidden with export --hide go to a child collection
    "<object> hidden" that is off in viewport and render (kept, not deleted)."""
    arrays = np.load(folder / "meshes.npz")
    root, colls = _collection("Objects"), {}
    started = time.monotonic()
    for i, item in enumerate(bundle["meshes"]):
        v, f = arrays[f"v{i}"], arrays[f"f{i}"]
        mesh = bpy.data.meshes.new(item["name"])
        mesh.from_pydata(v.tolist(), [], f.tolist())
        if f"uv{i}" in arrays:  # one (u, v) per triangle corner, in face order (= loop order of from_pydata)
            mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", arrays[f"uv{i}"].reshape(-1))
        mesh.update()
        mesh.materials.append(_material(item["name"], item["material"]))
        obj = bpy.data.objects.new(item["name"], mesh)
        obj["scene_recon_labels"] = ",".join(item["labels"])
        if item.get("body"):
            obj["scene_recon_body"] = item["body"]  # MJCF body "<object>/<body>": one mesh per moving link
        name = item.get("object") or "meshes"
        if name not in colls:
            colls[name] = _collection(name, root)
        if item.get("hidden"):
            key = (name, "hidden")
            if key not in colls:
                colls[key] = _collection(f"{name} hidden", colls[name])
                colls[key].hide_viewport = colls[key].hide_render = True
            name = key
        colls[name].objects.link(obj)
        emit_progress("mesh", i + 1, len(bundle["meshes"]), started)


def _camera(c, coll):
    data = bpy.data.cameras.new(c["name"])
    data.type = c["type"]
    for key in ("lens", "sensor_width", "sensor_height", "sensor_fit", "shift_x", "shift_y", "clip_start",
                "clip_end", "ortho_scale"):
        setattr(data, key, c[key])
    obj = bpy.data.objects.new(c["name"], data)
    obj.location = c["location"]
    obj.rotation_euler = _rot(c["rotation_euler_deg"])
    for key in ("resolution_x", "resolution_y", "pixel_aspect_x", "pixel_aspect_y"):
        obj[key] = c[key]
    coll.objects.link(obj)
    return obj


def _inspection_light(sun, sky, coll):
    """The inspection sun and a uniform grey world (rendering/lights.py), the same as the NYX shots."""
    data = bpy.data.lights.new(sun["name"], "SUN")
    data.energy = sun["energy"]
    data.angle = 0.0  # Nyx sun shadows are hard
    obj = bpy.data.objects.new(sun["name"], data)
    obj.rotation_euler = _rot(sun["rotation_euler_deg"])
    coll.objects.link(obj)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (sky, sky, sky, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    bpy.context.scene.world = world


def _use_camera(scene, obj, percentage):
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = obj["resolution_x"], obj["resolution_y"]
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = obj["pixel_aspect_x"], obj["pixel_aspect_y"]
    scene.render.resolution_percentage = int(round(percentage))


def main():
    path, save, render_dir = _args()
    bundle = json.loads(path.read_text(encoding="utf-8"))
    _clear()
    scene = bpy.context.scene
    _meshes(bundle, path.parent)
    cam_coll, light_coll = _collection("Cameras"), _collection("Lights")
    cams = [_camera(c, cam_coll) for c in bundle["cameras"]]
    _inspection_light(bundle["sun"], bundle["sky"], light_coll)
    r = bundle["render"]
    if r["engine"] == "NYX":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = r["samples"]
        scene.cycles.use_denoising = r["denoise"]
    else:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    if cams:
        _use_camera(scene, cams[0], bundle["resolution_percentage"])
    scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", 1.0  # 1 Blender unit = 1 m, Z up
    if save:
        bpy.ops.file.pack_all()  # e.g. look textures: the .blend stays valid when copied elsewhere
        bpy.ops.wm.save_as_mainfile(filepath=str(save.resolve()))
    if render_dir:
        render_dir.mkdir(parents=True, exist_ok=True)
        scene.render.image_settings.file_format = "PNG"
        started = time.monotonic()
        for index, obj in enumerate(cams, 1):
            _use_camera(scene, obj, bundle["resolution_percentage"])
            scene.render.filepath = str((render_dir / f"{obj.name}.png").resolve())
            bpy.ops.render.render(write_still=True)
            emit_progress("frame", index, len(cams), started)


main()
