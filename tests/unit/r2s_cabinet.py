"""Hand-made test cabinet (0.5 deep x 0.6 wide x 0.8 high): a door below, a drawer above, a divider.

Variants break exactly one property so a known checker must fail.
"""
import json
from pathlib import Path

import numpy as np

PANEL = 600.0  # kg/m3


def boxes(variant):
    carcass = {
        "bottom": ((0, 0, 0.01), (0.25, 0.3, 0.01)),
        "top": ((0, 0, 0.79), (0.25, 0.3, 0.01)),
        "side_l": ((0, -0.29, 0.4), (0.25, 0.01, 0.38)),
        "side_r": ((0, 0.29, 0.4), (0.25, 0.01, 0.38)),
        "back": ((-0.24, 0, 0.4), (0.01, 0.28, 0.38)),
        "divider": ((0, 0, 0.55), (0.24, 0.28, 0.01)),
    }
    if variant == "blocked_cavity":
        carcass["filler"] = ((0.01, 0, 0.28), (0.24, 0.28, 0.26))
    door = {"door_panel": ((0.01, 0.3, 0.271), (0.01, 0.298, 0.267))}
    handle = {"door_grip": ((0.05, 0.55, 0.36), (0.005, 0.005, 0.06)),
              "door_post_a": ((0.0325, 0.55, 0.31), (0.0125, 0.004, 0.004)),
              "door_post_b": ((0.0325, 0.55, 0.41), (0.0125, 0.004, 0.004))}
    drawer = {"drawer_front": ((0.26, 0, 0.67), (0.01, 0.298, 0.128)),
              "drawer_bottom": ((0.01, 0, 0.575), (0.24, 0.26, 0.005)),
              "drawer_side_l": ((0, -0.255, 0.66), (0.23, 0.005, 0.08)),
              "drawer_side_r": ((0, 0.255, 0.66), (0.23, 0.005, 0.08)),
              "drawer_back": ((-0.225, 0, 0.66), (0.005, 0.25, 0.08))}
    if variant == "no_drawer_bottom":
        drawer.pop("drawer_bottom")
    return carcass, door, handle, drawer


def geom_xml(name, pos, size):
    p = " ".join(f"{x:g}" for x in pos)
    s = " ".join(f"{x:g}" for x in size)
    return f'<geom name="{name}" type="box" pos="{p}" size="{s}" density="{PANEL:g}" friction="0.5 0.005 0.0001"/>'


def mjcf(variant="good"):
    carcass, door, handle, drawer = boxes(variant)
    hinge_y = 0.3 if variant == "hinge_at_center" else 0.0
    lines = ['<mujoco model="k01">', '  <compiler angle="radian"/>', "  <worldbody>", '    <body name="carcass">']
    lines += [f"      {geom_xml(n, *v)}" for n, v in carcass.items()]
    lines += ['      <body name="door" pos="0.25 -0.3 0">',
              f'        <joint name="door_hinge" type="hinge" pos="0 {hinge_y:g} 0" axis="0 0 1" range="-1.75 0" damping="0.5" frictionloss="0.01"/>']
    lines += [f"        {geom_xml(n, *v)}" for n, v in {**door, **handle}.items()]
    lines += ["      </body>", '      <body name="drawer" pos="0 0 0">',
              '        <joint name="drawer_slide" type="slide" pos="0 0 0" axis="1 0 0" range="0 0.36" damping="2" frictionloss="0.05"/>']
    lines += [f"        {geom_xml(n, *v)}" for n, v in drawer.items()]
    lines += ["      </body>", "    </body>", "  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


def sidecar(entry, drop=None):
    from ars.agent_workflows_verified.checks.static import parameters
    keys, _ = parameters(entry)
    params = {}
    for k in keys:
        if k.endswith(".friction"):
            params[k] = {"level": "prior", "material": "laminated particle board"}
        elif k.endswith((".damping", ".frictionloss")):
            params[k] = {"level": "prior"}
        elif k.endswith(".density"):
            params[k] = {"level": "prior", "note": "particle board"}
        else:
            params[k] = {"level": "measured", "source": "evt-0", "uncertainty_m": 0.01}
    for j in ("door_hinge", "drawer_slide"):
        for a in ("pos", "axis", "range"):
            params.setdefault(f"{j}.{a}", {"level": "inferred", "cue": "test"})
    if drop:
        params.pop(drop)
    return {"object": "K01", "label": "test cabinet", "support": "floor", "fixed": True,
            "parts": {"carcass": "carcass", "door": "door", "drawer": "drawer", "door_panel": "front", "drawer_front": "front",
                      "door_grip": "handle", "door_post_a": "handle", "door_post_b": "handle"},
            "cavities": [{"name": "lower", "link": "carcass", "aabb_local": [[-0.23, -0.28, 0.02], [0.25, 0.28, 0.54]]},
                         {"name": "drawer_box", "link": "drawer", "aabb_local": [[-0.22, -0.25, 0.58], [0.25, 0.25, 0.74]]}],
            "params": params, "views": {}, "limitations": ["synthetic test object"]}


def write_scene(scene_root, variant="good", drop=None, position=(1.0, 0.5, 0.0)):
    from ars.agent_workflows_verified.scene_tools import lib
    scene_root = Path(scene_root)
    (scene_root / "k01").mkdir(exist_ok=True)
    entry = scene_root / "k01" / "k01.xml"
    entry.write_bytes(mjcf(variant).encode())
    lib.write_pack(scene_root, "k01", "k01/k01.xml")
    (scene_root / "evidence").mkdir(exist_ok=True)
    (scene_root / "evidence" / "k01.json").write_bytes(json.dumps(sidecar(entry, drop), indent=1).encode())
    scene = json.loads((scene_root / "scene.json").read_text())
    scene.pop("bodies", None)
    scene["implicit_ground"] = True  # legacy cabinet fixture rests on the framework plane
    scene["bodies"] = []
    scene["objects"] = [{"name": "K01", "pack": "packs/k01/manifest.json", "pack_sha256": "0" * 64, "source_root": ".",
                         "position": list(position), "quaternion": [0, 0, 0, 1]}]
    (scene_root / "scene.json").write_bytes(json.dumps(scene, indent=1).encode())
    lib.refresh_scene_hashes(scene_root / "scene.json")


def scan_mesh(position=(1.0, 0.5, 0.0)):
    """Synthetic scan: the good cabinet's outer surfaces (closed) plus a floor patch, ~1 cm vertex spacing."""
    import trimesh
    parts = []
    carcass, door, _, drawer = boxes("good")
    offset = np.asarray(position, float)
    for name, (pos, size) in {**carcass, "door_panel": ((0.26, 0, 0.271), door["door_panel"][1]),
                              "drawer_front": drawer["drawer_front"]}.items():
        if name in ("divider", "back"):
            continue
        box = trimesh.creation.box(extents=2 * np.asarray(size))
        box.apply_translation(np.asarray(pos) + offset)
        parts.append(box.subdivide_to_size(0.01))
    floor = trimesh.creation.box(extents=[3.0, 3.0, 0.02])
    floor.apply_translation(offset + [0, 0, -0.01])
    parts.append(floor.subdivide_to_size(0.05))
    return trimesh.util.concatenate(parts)
