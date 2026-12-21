"""Scene object "T" with the MJCF texture cases (base.contracts.render.mjcf_texture): a texrepeat'd finite plane, a
texuniform box whose geom rgba overrides its material's, a textured mesh with its own UVs, and a builtin texture
(shown as rgba). Shared by tests/unit/test_mjcf_textures.py and tests/integration/test_mjcf_textures_render.py."""
import json
from pathlib import Path

import numpy as np

POSITION = (0.0, 0.0, 0.1)  # above the scene's ground plane
QUADRANTS = ((220, 40, 40), (40, 200, 60), (40, 60, 220), (235, 235, 235))  # sRGB: top left, top right, bottom left, bottom right

XML = """<mujoco model="tex">
  <compiler texturedir="textures"/>
  <default><geom contype="0" conaffinity="0"/></default>  <!-- visual geoms: the agent renders show them all -->
  <asset>
    <texture name="quad" type="2d" file="quad.png"/>
    <texture name="dots" type="2d" builtin="checker" width="8" height="8" rgb1="1 0 0" rgb2="0 0 1"/>
    <mesh name="tile" file="tile.obj"/>
    <material name="floor" texture="quad" texrepeat="4 2"/>
    <material name="crate" texture="quad" texrepeat="10 10" texuniform="true" rgba=".2 .2 .2 1"/>
    <material name="decal" texture="quad" texrepeat="2 3"/>
    <material name="dots" texture="dots" rgba=".2 .4 .6 1"/>
  </asset>
  <worldbody>
    <body name="base">
      <geom name="floor" type="plane" size="1 .5 .01" material="floor"/>
      <geom name="crate" type="box" size=".2 .1 .05" pos="-.3 0 .3" material="crate" rgba=".9 .6 .6 1"/>
      <geom name="decal" type="mesh" mesh="tile" pos=".5 0 .3" material="decal"/>
      <geom name="dots" type="sphere" size=".05" pos=".5 .3 .3" material="dots"/>
    </body>
  </worldbody>
</mujoco>
"""

# A 0.2 x 0.2 x 0.02 m tile; every face carries the whole image (v up, OBJ convention).
OBJ = """v -.1 -.1 -.01
v .1 -.1 -.01
v .1 .1 -.01
v -.1 .1 -.01
v -.1 -.1 .01
v .1 -.1 .01
v .1 .1 .01
v -.1 .1 .01
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 5/1 6/2 7/3 8/4
f 1/1 4/2 3/3 2/4
f 1/1 2/2 6/3 5/4
f 3/1 4/2 8/3 7/4
f 2/1 3/2 7/3 6/4
f 4/1 1/2 5/3 8/4
"""


def write(scene_root):
    """Add object T to an initialised scene workspace (r2s_support.Sandbox.init); commit with ``rec edit``."""
    from PIL import Image
    from ars.agent_workflows_verified.scene_tools import lib
    scene_root = Path(scene_root)
    folder = scene_root / "tex"
    (folder / "textures").mkdir(parents=True)
    image = np.zeros((64, 64, 3), np.uint8)
    image[:32, :32], image[:32, 32:], image[32:, :32], image[32:, 32:] = QUADRANTS
    Image.fromarray(image).save(folder / "textures" / "quad.png")
    (folder / "tile.obj").write_text(OBJ, encoding="ascii")
    (folder / "tex.xml").write_text(XML, encoding="ascii")
    lib.write_pack(scene_root, "tex", "tex/tex.xml")
    scene = json.loads((scene_root / "scene.json").read_text(encoding="utf-8"))
    scene["objects"] = [{"name": "T", "pack": "packs/tex/manifest.json", "pack_sha256": "0" * 64, "source_root": ".",
                         "position": list(POSITION), "quaternion": [0, 0, 0, 1]}]
    (scene_root / "scene.json").write_bytes(json.dumps(scene, indent=1).encode())
    lib.refresh_scene_hashes(scene_root / "scene.json")
    return folder / "tex.xml"
