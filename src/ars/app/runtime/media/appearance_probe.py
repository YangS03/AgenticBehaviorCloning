"""Run in ARS's Python (PYTHONPATH=<ars src>): compile a scene on CPU and write, for every shape ARS shows, its
colour, the material its own mesh carries (``source_material``: it comes from the MJCF/MTL material) and the appearance
rule its Nyx renderer applies (the renderer draws
``base.contracts.render.appearance.effective_material(rule, shape_color, mesh)``). Only ARS is imported, so this checks ARS itself.
The real2sim agent's VIS-05 check (agent_workflows_verified/checks/ars.py) runs it as a subprocess.

Usage: python -m ars.app.runtime.media.appearance_probe <scene.json> <appearance profile> <ARS cache root> <out.json>
"""
import json
import sys
from pathlib import Path

from ars.base.records.artifacts import checked_root
from ars.base.contracts.render.appearance import load_appearance, material_for
from ars.base.contracts.render.scene import linear_color
from ars.base.project.loading import load_project
from ars.world.render.scene import mesh_material, render_scene
from ars.world.scene.compiler import compile_scene


def main(scene, profile, cache, out):
    config, _ = load_project(Path(scene))
    execution = compile_scene(config, device="cpu", use_cuda_graph=False, cache=checked_root(Path(cache)))
    appearance = load_appearance(profile)
    shapes = {}
    description = render_scene(execution)
    for shape in description.shapes:
        if shape.visual:  # what runtime/nyx.py draws
            rule = material_for(appearance, shape.label)
            shapes[shape.label] = {"shape_color": list(linear_color(shape)), "rule": rule,
                                   "mesh": mesh_material(description.meshes, shape),
                                   "source_material": shape.material is not None}
    Path(out).write_text(json.dumps({"profile": str(profile), "shapes": shapes}, default=list), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:5])
