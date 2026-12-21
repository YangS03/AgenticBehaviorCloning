"""Drawer dimensions from workbench b3f1128; one box substitutes the soup cans."""
import hashlib
import json
from pathlib import Path
import subprocess

CABINET = """<mujoco model="cabinet"><compiler angle="radian"/><worldbody>
<body name="carcass"><geom name="bottom" type="box" pos="0 0 0.01" size="0.2 0.25 0.01" mass="1" rgba=".6 .4 .2 1"/></body>
<body name="drawer" pos="0 0 0.03">
<joint name="drawer_slide" type="slide" axis="1 0 0" range="0 0.3" damping="2"/>
<geom name="drawer_front" type="box" pos="0.19 0 0.12" size="0.01 0.22 0.11" mass=".3"/>
<geom name="drawer_bottom" type="box" pos="0.01 0 0.005" size="0.17 0.21 0.005" mass=".25"/>
<geom name="drawer_back" type="box" pos="-0.16 0 0.06" size="0.01 0.21 0.05" mass=".1"/>
<geom name="drawer_left" type="box" pos="0.01 -0.205 0.06" size="0.17 0.005 0.05" mass=".075"/>
<geom name="drawer_right" type="box" pos="0.01 0.205 0.06" size="0.17 0.005 0.05" mass=".075"/>
</body></worldbody></mujoco>"""
BOX = {"kind": "primitives", "free": True, "geoms": [{"type": "box", "size": [.025, .025, .025], "rgba": [.8, .2, .1, 1]}]}

def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@ars.invalid", "-C", str(root), *args],
                          capture_output=True, text=True, check=True).stdout.strip()

def build(root):
    root = Path(root)
    (root / "cabinet").mkdir(parents=True)
    (root / "cabinet/cabinet.xml").write_text(CABINET)
    pack = root / "packs/cabinet"
    pack.mkdir(parents=True)
    (pack / "semantics.json").write_bytes(b"{}")
    manifest = dict(schema_version=2, id="cabinet", source="fixture", entry="cabinet/cabinet.xml",
                    semantics="semantics.json", semantics_sha256=hashlib.sha256(b"{}").hexdigest())
    data = json.dumps(manifest).encode()
    (pack / "manifest.json").write_bytes(data)
    item = dict(name="cabinet", pack="packs/cabinet/manifest.json", pack_sha256=hashlib.sha256(data).hexdigest(),
                source_root=".", position=[0, 0, 0], quaternion=[0, 0, 0, 1])
    scene = dict(schema_version=1, solver="mujoco", bodies=[], control_hz=100, substeps=4,
                 solver_iterations=50, contact_gap=0, objects=[item])
    (root / "scene.json").write_text(json.dumps(scene))
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "fixture")
    return root / "scene.json"
