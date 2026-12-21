"""Embroidery test rig: a hooped fabric, a needle with thread and a three-axis gantry with two slide fingers that hold
the needle by contact. The gantry and fingers are position-driven MJCF slides (actuators x, y, z, a, b, in metres from
the rig origin), so the needle push is set by where the fingers go, as with a robot hand."""
import json
from pathlib import Path

from ars.base.project.loading import load_project
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene

PAD = (.006, .003, .008)          # finger pad half extents: x along the needle's side, y closing axis, z
NEEDLE_DIAMETER = 6.4e-4
TOUCH = PAD[1] + NEEDLE_DIAMETER * 3 ** .5 / 4 + 4e-5  # finger centre offset that touches the needle (inside d_hat)


def rig(root, position, *, friction=.9):
    """Object entry of the rig (a local pack under `root`) with its origin at `position`; fingers start touching a
    needle on the rig's Z axis."""
    source = root / 'rig'
    source.mkdir(parents=True, exist_ok=True)
    pad = ' '.join(map(str, PAD))
    slide = 'damping="40" armature=".05"'
    finger = ('<body name="finger_{n}" pos="0 {y} 0"><joint name="{n}" type="slide" axis="0 1 0" damping="8" '
              'armature=".01" range="-.02 .02"/><geom name="pad_{n}" type="box" size="' + pad + '" mass=".03" '
              'friction="' + str(friction) + ' .005 .0001"/></body>')
    xml = source / 'model.xml'
    xml.write_text(
        '<mujoco model="embroidery_rig"><worldbody>'
        + ''.join(f'<body name="gantry_{j}"><joint name="{j}" type="slide" axis="{a}" {slide}/>'
                  '<geom type="box" size=".003 .003 .003" pos="0 0 .03" mass=".1" contype="0" conaffinity="0"/>'
                  for j, a in (('x', '1 0 0'), ('y', '0 1 0'), ('z', '0 0 1')))
        + finger.format(n='a', y=-TOUCH) + finger.format(n='b', y=TOUCH) +
        '</body></body></body></worldbody><actuator>'
        + ''.join(f'<position name="{j}" joint="{j}" kp="3000" kv="80" ctrlrange="-.2 .2"/>' for j in 'xyz')
        + ''.join(f'<position name="{j}" joint="{j}" kp="400" kv="4" ctrlrange="-.02 .02"/>' for j in 'ab')
        + '</actuator><keyframe><key name="home" qpos="0 0 0 0 0" ctrl="0 0 0 0 0"/></keyframe></mujoco>')
    semantics = root / 'semantics.json'
    semantics.write_text(json.dumps(dict(home='home')))
    (root / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',
                                                          files={'rig/model.xml': digest(xml)})))
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id='embroidery-rig', source='local_robot',
                                        entry='rig/model.xml', semantics='semantics.json',
                                        semantics_sha256=digest(semantics))))
    return dict(name='rig', pack=str(manifest), source_root=str(root),
                position=list(position))


def scene(root, *, z=.1, clearance=.002, hold=.024, pierce_force=.3, **extra):
    """Scene dict: a 45 mm linen disk hooped at height z with a line along local X, a 36 mm needle pointing down with
    its tip `clearance` above the fabric, 80 mm of thread with a knot, and the rig holding the needle `hold` above its
    tip."""
    tip = z + clearance
    needle = dict(name='needle', position=[0., 0., tip + .036], quaternion=[1., 0., 0., 0.], length=.036,
                  diameter=NEEDLE_DIAMETER)
    raw = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=4, ground_height=0., gravity=-9.81,
               bodies=[], statics=[dict(name='hoop', kind='box', position=[0, 0, z - .004], half_extents=[.055, .055, .002])],
               robots=[rig(root / 'rig-pack', [0., 0., tip + hold])],
               cloth_uipc=dict(max_dt=1 / 300, d_hat=8e-5,
                               cloths=[dict(name='linen', position=[0, 0, z], radius=.045, edge=.003, fabric='linen',
                                            hoop='hoop', pretension=.015, pierce_force=pierce_force,
                                            pattern=[[-.02, 0.], [.02, 0.]], color=[.92, .9, .85])],
                               colliders=[dict(body='rig/finger_a', friction=.9), dict(body='rig/finger_b', friction=.9)],
                               needles=[needle],
                               threads=[dict(name='floss', needle='needle', length=.08, direction=[-1., 0., .3],
                                             color=[.9, .3, .5])], **extra))
    return raw


def compile_at(root, raw, device, cache):
    """Compile `raw` from `root`/scene.json."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'scene.json'
    path.write_text(json.dumps(raw))
    return compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=cache)
