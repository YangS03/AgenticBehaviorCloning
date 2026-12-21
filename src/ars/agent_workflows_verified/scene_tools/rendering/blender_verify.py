"""Run inside Blender on a saved .blend: write what a fresh process sees to a JSON file.

blender -b scene.blend --factory-startup --python-exit-code 1 -P blender_verify.py -- <out.json>
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from ars.base.process.watched import emit_progress

import bpy


def _walk(coll, rows):
    for child in coll.children:
        rows.append({"name": child.name, "parent": coll.name, "hide_viewport": child.hide_viewport,
                     "hide_render": child.hide_render, "objects": len(child.objects)})
        _walk(child, rows)
    return rows


def main():
    out = Path(sys.argv[sys.argv.index("--") + 1])
    scene = bpy.context.scene
    external = [i.filepath for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
    external += [lib.filepath for lib in bpy.data.libraries]
    cameras, lights, meshes = [], [], 0
    started = time.monotonic()
    for index, obj in enumerate(bpy.data.objects, 1):
        if obj.type == "CAMERA":
            cameras.append(obj.name)
        elif obj.type == "LIGHT":
            lights.append(obj.name)
        elif obj.type == "MESH":
            meshes += 1
        emit_progress("verify object", index, len(bpy.data.objects), started)
    report = {"file": bpy.data.filepath, "units": {"system": scene.unit_settings.system, "scale_length": scene.unit_settings.scale_length},
              "engine": scene.render.engine, "view_transform": scene.view_settings.view_transform,
              "exposure": scene.view_settings.exposure, "active_camera": scene.camera.name if scene.camera else None,
              "cameras": sorted(cameras), "lights": sorted(lights), "meshes": meshes,
              "collections": _walk(scene.collection, []), "external_files": external}
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")


main()
