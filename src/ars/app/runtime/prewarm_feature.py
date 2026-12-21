"""Generated feature scenes for ``ars dev prewarm``: one geometry/joint type per object, no robot.

MuJoCo-Warp builds one convex-collision kernel per geometry-pair type that a model contains
(``ccd_kernel_builder``, about 15 s to compile each on a laptop CPU), keyed by the pair and solver
options, not by the scene. A scene revision that adds an object of a new shape (a cylinder pot, a
capsule handle, a mesh) therefore pays those compiles in its first worker. The first scene contains every
common convex pair under the default options, so a prewarm puts them in the shared kernel cache:
cylinder, capsule, sphere and two convex-mesh objects on free joints, a fixed cabinet with a hinge door
and a slide drawer, a free scene box and static box/cylinder/sphere supports on the ground. The repo
defaults (the Franka arm) already cover box-box, box-mesh and mesh-mesh. MuJoCo-Warp compiles box-box
differently (16 EPA iterations) when it is the only convex pair, as in scenes built from boxes alone, so
a second scene has only boxes: a free scene box, a static box and the ground.

Kernels sized by the scene (the solver's per-``nv`` kernels, the primitive narrowphase specialised on
the exact set of primitive pairs) stay per scene; only an exact ``--scene`` prewarm covers those.

The MJCF sources are a small Git checkout written under the prewarm work directory with a fixed
author, date and message, so the same files give the same revision (packs are keyed by source
revision); building again over an unchanged directory rewrites nothing.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ars.base.contracts.scene.repo import git_command

SCENE_NAMES = ('features.json', 'boxes.json')

# Free bodies, one convex geometry type each; densities like small household objects.
_FREE = """<mujoco model="{name}">
  <worldbody>
    <body name="{name}">
      <freejoint name="root"/>
      <geom name="{name}_geom" {geom} density="{density}"/>
    </body>
  </worldbody>
</mujoco>
"""

# Convex mesh: an octagonal prism, metres (a closed convex hull).
_PRISM_OBJ = '\n'.join(
    ['# octagonal prism, metres'] +
    [f'v {x:.6f} {y:.6f} {z:.3f}' for z in (-0.03, 0.03)
     for x, y in ((0.04, 0.0), (0.028284, 0.028284), (0.0, 0.04), (-0.028284, 0.028284),
                  (-0.04, 0.0), (-0.028284, -0.028284), (0.0, -0.04), (0.028284, -0.028284))] +
    ['f 1 3 2', 'f 1 4 3', 'f 1 5 4', 'f 1 6 5', 'f 1 7 6', 'f 1 8 7',
     'f 9 10 11', 'f 9 11 12', 'f 9 12 13', 'f 9 13 14', 'f 9 14 15', 'f 9 15 16'] +
    [f'f {i} {i % 8 + 1} {i % 8 + 9}' for i in range(1, 9)] +
    [f'f {i} {i % 8 + 9} {i + 8}' for i in range(1, 9)]) + '\n'

_PRISM = """<mujoco model="prism">
  <compiler meshdir="."/>
  <asset>
    <mesh name="prism_mesh" file="prism.obj"/>
  </asset>
  <worldbody>
    <body name="prism">
      <freejoint name="root"/>
      <geom name="prism_geom" type="mesh" mesh="prism_mesh" density="400"/>
    </body>
  </worldbody>
</mujoco>
"""

# Fixed cabinet: a hinge door and a slide drawer (articulated object, no actuators).
_CABINET = """<mujoco model="cabinet">
  <compiler angle="radian"/>
  <worldbody>
    <body name="carcass">
      <geom name="side" type="box" pos="0 0 0.15" size="0.01 0.1 0.15" mass="2"/>
      <body name="door" pos="0 0.1 0.15">
        <joint name="hinge" type="hinge" axis="0 0 1" range="-1.5 1.5" damping="0.05"/>
        <geom name="panel" type="box" pos="0.1 0 0" size="0.1 0.005 0.12" mass="0.4"/>
      </body>
      <body name="drawer" pos="0.1 0 0.05">
        <joint name="slide" type="slide" axis="1 0 0" range="0 0.15" damping="0.5"/>
        <geom name="tray" type="box" size="0.08 0.08 0.03" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

MODELS = {
    'cylinder/cylinder.xml': _FREE.format(name='cylinder', geom='type="cylinder" size="0.04 0.05"', density=500),
    'capsule/capsule.xml': _FREE.format(name='capsule', geom='type="capsule" size="0.025 0.05"', density=500),
    'sphere/sphere.xml': _FREE.format(name='sphere', geom='type="sphere" size="0.035"', density=500),
    'prism/prism.xml': _PRISM,
    'prism/prism.obj': _PRISM_OBJ,
    'cabinet/cabinet.xml': _CABINET,
}

PACKS = {'cylinder': 'cylinder/cylinder.xml', 'capsule': 'capsule/capsule.xml', 'sphere': 'sphere/sphere.xml',
         'prism': 'prism/prism.xml', 'cabinet': 'cabinet/cabinet.xml'}

# (name, pack, position); two prisms give the mesh-mesh pair.
OBJECTS = (('cylinder', 'cylinder', (0.3, 0.0, 0.06)), ('capsule', 'capsule', (0.3, 0.3, 0.03)),
           ('sphere', 'sphere', (0.0, 0.3, 0.04)), ('prism_a', 'prism', (-0.3, 0.3, 0.04)),
           ('prism_b', 'prism', (-0.3, 0.0, 0.04)), ('cabinet', 'cabinet', (0.0, -0.4, 0.0)))

_GIT_ENV = {'GIT_AUTHOR_NAME': 'ars-prewarm', 'GIT_AUTHOR_EMAIL': 'prewarm@example.invalid',
            'GIT_COMMITTER_NAME': 'ars-prewarm', 'GIT_COMMITTER_EMAIL': 'prewarm@example.invalid',
            'GIT_AUTHOR_DATE': '2000-01-01T00:00:00Z', 'GIT_COMMITTER_DATE': '2000-01-01T00:00:00Z'}


def _write(path, data):
    """Write bytes only when they differ (an unchanged rebuild touches nothing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def _git(source, *args):
    env = {**os.environ, **_GIT_ENV, 'GIT_CONFIG_NOSYSTEM': '1'}
    return subprocess.run([*git_command(source, '-c', 'core.autocrlf=false', '-c', 'commit.gpgsign=false'), *args],
                          check=True, capture_output=True, text=True, env=env).stdout.strip()


def _source(source):
    for name, text in MODELS.items():
        _write(source / name, text.encode('utf-8'))
    if not (source / '.git').exists():
        _git(source, 'init', '-q')
    if _git(source, 'status', '--porcelain', '--untracked-files=all'):
        _git(source, 'add', '-A')
        _git(source, 'commit', '-q', '-m', 'ars prewarm feature models')
    return _git(source, 'rev-parse', 'HEAD')


def _pack(folder, pack_id, entry):
    _write(folder / 'semantics.json', b'{}\n')
    manifest = {'schema_version': 2, 'id': pack_id, 'source': 'ars-prewarm-feature', 'entry': entry,
                'semantics': 'semantics.json',
                'semantics_sha256': hashlib.sha256((folder / 'semantics.json').read_bytes()).hexdigest()}
    _write(folder / 'manifest.json', (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    return folder / 'manifest.json', hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest()


def _numerics():
    return {'schema_version': 1, 'solver': 'mujoco', 'control_hz': 100, 'substeps': 4, 'solver_iterations': 50,
            'ground_height': 0.0, 'contact_gap': 0, 'robots': []}


_BOX = {'name': 'box', 'position': [0.0, 0.0, 0.05], 'half_extents': [0.04, 0.04, 0.04], 'density': 500.0,
        'friction': 0.5}
_BLOCK = {'name': 'block', 'kind': 'box', 'position': [0.6, 0.0, 0.05], 'half_extents': [0.05, 0.05, 0.05],
          'friction': 0.5}


def build(root):
    """Write (or confirm) the feature scenes under ``root``; returns their paths (SCENE_NAMES order)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    source = root / 'source'
    _source(source)
    packs = {pack_id: _pack(root / 'packs' / pack_id, pack_id, entry) for pack_id, entry in PACKS.items()}
    objects = [{'name': name, 'pack': packs[pack][0].as_posix(), 'pack_sha256': packs[pack][1],
                'source_root': source.as_posix(), 'position': list(position), 'quaternion': [0.0, 0.0, 0.0, 1.0]}
               for name, pack, position in OBJECTS]
    features = {**_numerics(), 'bodies': [_BOX],
                'statics': [_BLOCK,
                            {'name': 'post', 'kind': 'cylinder', 'position': [0.6, 0.3, 0.1], 'radius': 0.04,
                             'half_height': 0.1, 'friction': 0.5},
                            {'name': 'knob', 'kind': 'sphere', 'position': [0.6, -0.3, 0.05], 'radius': 0.05,
                             'friction': 0.5}],
                'objects': objects}
    boxes = {**_numerics(), 'bodies': [_BOX], 'statics': [_BLOCK]}
    paths = []
    for name, scene in zip(SCENE_NAMES, (features, boxes)):
        path = root / name
        _write(path, (json.dumps(scene, indent=1) + '\n').encode('utf-8'))
        paths.append(path)
    return tuple(paths)
