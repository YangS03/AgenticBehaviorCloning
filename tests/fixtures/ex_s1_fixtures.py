"""Neutral EX-S1 fixtures: synthetic MJCF sources in a temporary Git checkout.

Production code never sees these names as special. Models are generated here so
pack hashes do not depend on checkout line endings; callers pass a directory
outside the repository (a RunContext temporary folder or tempfile directory).
"""
import hashlib
import json
from pathlib import Path
import subprocess

# Fixed-base three-hinge arm with one-to-one position servos and a TCP site.
ARM = """<mujoco model="neutral_arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <geom name="base_geom" type="cylinder" size="0.05 0.05" mass="2"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3 3" damping="2" armature="0.01"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0 0 0.3" size="0.03" mass="1"/>
        <body name="link2" pos="0 0 0.3">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2 2" damping="2" armature="0.01"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.025" mass="0.5"/>
          <body name="link3" pos="0.3 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2 2" damping="2" armature="0.01"/>
            <geom name="link3_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
            <site name="tool" pos="0.2 0 0" size="0.005"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="200" ctrlrange="-3 3"/>
    <position name="a2" joint="j2" kp="200" ctrlrange="-2 2"/>
    <position name="a3" joint="j3" kp="200" ctrlrange="-2 2"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0.4 0.6" ctrl="0 0.4 0.6"/>
  </keyframe>
</mujoco>
"""

# Floating rigid box: one free joint, collision box, explicit density.
BOX = """<mujoco model="free_box">
  <worldbody>
    <body name="box" pos="0 0 0.05">
      <freejoint name="root"/>
      <geom name="shell" type="box" size="0.05 0.04 0.03" density="500"/>
    </body>
  </worldbody>
</mujoco>
"""

# Floating convex mesh (triangular prism), metres.
WEDGE = """<mujoco model="mesh_wedge">
  <compiler meshdir="."/>
  <asset>
    <mesh name="wedge_mesh" file="wedge.obj"/>
  </asset>
  <worldbody>
    <body name="wedge" pos="0 0 0.05">
      <freejoint name="root"/>
      <geom name="wedge_geom" type="mesh" mesh="wedge_mesh" density="400"/>
    </body>
  </worldbody>
</mujoco>
"""

WEDGE_OBJ = """# triangular prism, metres
v -0.04 -0.03 -0.02
v 0.04 -0.03 -0.02
v 0.0 0.03 -0.02
v -0.04 -0.03 0.02
v 0.04 -0.03 0.02
v 0.0 0.03 0.02
f 1 3 2
f 4 5 6
f 1 2 5
f 1 5 4
f 2 3 6
f 2 6 5
f 3 1 4
f 3 4 6
"""

# Fixed frame with a passive hinged door (articulated, no actuators).
DOOR = """<mujoco model="hinge_door">
  <compiler angle="radian"/>
  <worldbody>
    <body name="frame">
      <geom name="post" type="box" pos="0 0 0.15" size="0.01 0.01 0.15" mass="1"/>
      <body name="door" pos="0 0 0.15">
        <joint name="hinge" type="hinge" axis="0 0 1" range="-1.5 1.5" damping="0.05"/>
        <geom name="panel" type="box" pos="0.1 0 0" size="0.1 0.005 0.12" mass="0.4"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# Ball joint is not part of S1 support; used only as a rejection fixture.
BALL = """<mujoco model="ball_top">
  <worldbody>
    <body name="top" pos="0 0 0.3">
      <joint name="pivot" type="ball"/>
      <geom name="top_geom" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""

# Explicit home keyframes: free pose (x y z, qw qx qy qz) and a hinge angle.
BOX_KEYED = BOX.replace("</worldbody>", """</worldbody>
  <keyframe>
    <key name="home" qpos="0.2 0.1 0.8 0.9238795325 0 0 0.3826834324"/>
  </keyframe>""")
DOOR_KEYED = DOOR.replace("</worldbody>", """</worldbody>
  <keyframe>
    <key name="home" qpos="0.7"/>
  </keyframe>""")

MODELS = {
    "neutral_arm/arm.xml": ARM,
    "free_box/box.xml": BOX,
    "mesh_wedge/wedge.xml": WEDGE,
    "mesh_wedge/wedge.obj": WEDGE_OBJ,
    "hinge_door/door.xml": DOOR,
    "ball_top/top.xml": BALL,
    "free_box_keyed/box.xml": BOX_KEYED,
    "hinge_door_keyed/door.xml": DOOR_KEYED,
}

ARM_SEMANTICS = {
    "home": "home",
    "joint_groups": {"arm": ["j1", "j2", "j3"]},
    "tcp": {"site": "tool"},
    "channels": {"arm": {"actuators": ["a1", "a2", "a3"], "meaning": "joint position servo"}},
}

# Keyless models expose MuJoCo's generated "default" keyframe (qpos0).
PACKS = {
    "neutral-arm": ("neutral_arm/arm.xml", ARM_SEMANTICS),
    "free-box": ("free_box/box.xml", {}),
    "free-box-home": ("free_box/box.xml", {"home": "default"}),
    "mesh-wedge": ("mesh_wedge/wedge.xml", {}),
    "hinge-door": ("hinge_door/door.xml", {}),
    "hinge-door-home": ("hinge_door/door.xml", {"home": "default"}),
    "ball-top": ("ball_top/top.xml", {"home": "default"}),
    "free-box-keyed": ("free_box_keyed/box.xml", {"home": "home"}),
    "hinge-door-keyed": ("hinge_door_keyed/door.xml", {"home": "home"}),
}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def build(root):
    """Create the source checkout and v2 packs under root; returns their identities."""
    root = Path(root).resolve()
    source = root / "source"
    for name, text in MODELS.items():
        _write(source / name, text)
    from ars.base.contracts.scene.repo import git_command
    git = git_command(source)
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "config", "core.autocrlf", "false"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "-c", "user.name=ars-fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-q", "-m", "neutral fixtures"], check=True)
    packs = {}
    for pack_id, (entry, semantics) in PACKS.items():
        folder = root / "packs" / pack_id
        _write(folder / "semantics.json", json.dumps(semantics, indent=2, sort_keys=True) + "\n")
        semantics_sha = hashlib.sha256((folder / "semantics.json").read_bytes()).hexdigest()
        manifest = {"schema_version": 2, "id": pack_id, "source": "ex-s1-fixture", "entry": entry,
                    "semantics": "semantics.json", "semantics_sha256": semantics_sha}
        _write(folder / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        packs[pack_id] = (str(folder / "manifest.json"), hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest())
    return {"source_root": str(source), "packs": packs}


def instance(fixture, pack_id, name, position=(0., 0., 0.), quaternion=(0., 0., 0., 1.)):
    pack, sha = fixture["packs"][pack_id]
    return {"name": name, "pack": pack, "pack_sha256": sha, "source_root": fixture["source_root"],
            "position": list(position), "quaternion": list(quaternion)}


def scene(**fields):
    """A MuJoCo scene with explicit numerics; callers add entities."""
    return {"schema_version": 1, "bodies": [], "solver": "mujoco", "control_hz": 100, "substeps": 2,
            "solver_iterations": 50, "contact_gap": 0, **fields}
