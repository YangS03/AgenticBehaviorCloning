"""Writes the two-hand embroidery robot pack (packs/embroidery-hands) and scene.json of this example.

Each hand is a Cartesian arm: X, Y, Z slides, a wrist hinge about X and two slide fingers closing along Y with flat
pads. The wrist turns the needle across the pads, so they carry it by contact rather than by friction alone. The hands
hold the needle by contact and friction only; the top hand works above the hooped fabric, the bottom hand below it.
Run it after changing the robot or the scene; it rewrites both files and their digests."""
import json
import math
from pathlib import Path

from ars.world.assets.sources import digest

HERE = Path(__file__).resolve().parent
PAD = (.006, .003, .004)            # pad half extents: across the needle, closing axis, along the needle
NEEDLE = dict(length=.036, diameter=6.4e-4)
TOUCH = PAD[1] + NEEDLE['diameter'] * 3 ** .5 / 4 + 4e-5   # finger centre offset that touches the needle
Z = .15                             # fabric height
HOLES = [-.008, -.004, 0., .004, .008, .012]   # stitch holes along the drawn line, up/down alternating
GRIP = .031                         # bottom hand's grip, measured from the tip (near the eye)
FINGER = dict(mass=.03, damping=30., armature=.01, kp=400., kv=4.)
ORIGINS = dict(top=(HOLES[0], 0., Z + .03), bottom=(HOLES[0], 0., Z - .003 - GRIP))


def hand(name, origin, below):
    lift = -.03 if below else .03
    pad = ' '.join(map(str, PAD))
    slides = ''.join(
        f'<body name="{name}_{j}"{" pos=%s" % repr(" ".join(map(str, origin))).replace(chr(39), chr(34)) if j == "x" else ""}>'
        f'<joint name="{name}_{j}" type="slide" axis="{a}" damping="40" armature=".05"/>'
        f'<geom type="box" size=".003 .003 .003" pos="0 0 {lift}" mass=".1" contype="0" conaffinity="0"/>'
        for j, a in (('x', '1 0 0'), ('y', '0 1 0'), ('z', '0 0 1')))
    wrist = (f'<body name="{name}_wrist"><joint name="{name}_w" type="hinge" axis="1 0 0" damping=".01" '
             f'armature=".001" range="-3.3 3.3"/><geom type="box" size=".002 .009 .002" pos="0 0 {lift / 3}" '
             'mass=".02" contype="0" conaffinity="0"/>')
    fingers = ''.join(
        f'<body name="{name}_finger_{n}" pos="0 {y} 0"><joint name="{name}_{n}" type="slide" axis="0 1 0" '
        f'damping="{FINGER["damping"]}" armature="{FINGER["armature"]}" range="-.02 .02"/>'
        f'<geom name="{name}_pad_{n}" type="box" size="{pad}" mass="{FINGER["mass"]}" '
        'friction=".9 .005 .0001" rgba=".25 .27 .3 1"/></body>' for n, y in (('a', -TOUCH), ('b', TOUCH)))
    return slides + wrist + fingers + '</body></body></body></body>'


def actuators(name):
    out = ''.join(f'<position name="{name}_{j}" joint="{name}_{j}" kp="3000" kv="80" ctrlrange="-.2 .2"/>' for j in 'xyz')
    out += f'<position name="{name}_w" joint="{name}_w" kp=".5" kv=".03" ctrlrange="-3.3 3.3"/>'
    return out + ''.join(f'<position name="{name}_{j}" joint="{name}_{j}" kp="{FINGER["kp"]}" kv="{FINGER["kv"]}" '
                         'ctrlrange="-.02 .02"/>' for j in 'ab')


def write_pack(here=HERE):
    root = here / 'packs' / 'embroidery-hands'
    (root / 'rig').mkdir(parents=True, exist_ok=True)
    xml = root / 'rig' / 'model.xml'
    xml.write_text('<mujoco model="embroidery_hands"><compiler angle="radian"/><worldbody>' + hand('top', ORIGINS['top'], False)
                   + hand('bottom', ORIGINS['bottom'], True) + '</worldbody><actuator>' + actuators('top')
                   + actuators('bottom') + '</actuator><keyframe><key name="home" qpos="' + ' '.join(['0'] * 12)
                   + '" ctrl="' + ' '.join(['0'] * 12) + '"/></keyframe></mujoco>\n', newline='\n')
    semantics = root / 'semantics.json'
    semantics.write_text(json.dumps(dict(home='home')) + '\n', newline='\n')
    (root / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',
                                                          files={'rig/model.xml': digest(xml)})) + '\n', newline='\n')
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id='embroidery-hands', source='local_robot',
                                        entry='rig/model.xml', semantics='semantics.json',
                                        semantics_sha256=digest(semantics)), indent=1) + '\n', newline='\n')
    return manifest


def hoop(segments=16, radius=.0475):
    """A ring of thin boxes around the fabric (the hoop is drawn; the rim clamp is the cloth's `hoop: world`)."""
    half = radius * math.tan(math.pi / segments) + 5e-4
    out = []
    for k in range(segments):
        a = 2 * math.pi * k / segments
        out.append(dict(name=f'hoop_{k}', kind='box', position=[radius * math.cos(a), radius * math.sin(a), Z],
                        quaternion=[0., 0., math.sin(a / 2), math.cos(a / 2)], half_extents=[.0025, half, .003]))
    return out


def write_scene(manifest, here=HERE):
    eye = ORIGINS['bottom'][2] + GRIP - NEEDLE['length']   # tip at Z - 3 mm, pointing up, eye below
    raw = dict(
        schema_version=1, solver='mujoco', control_hz=100, substeps=4, solver_iterations=4, ground_height=0., gravity=-9.81, bodies=[],
        statics=hoop(),
        robots=[dict(name='hands', pack=str(manifest.relative_to(here)),
                     source_root=str(manifest.parent.relative_to(here)), position=[0., 0., 0.])],
        cloth_uipc=dict(
            max_dt=1 / 300, d_hat=8e-5,
            cloths=[dict(name='linen', position=[0., 0., Z], radius=.045, edge=.003, fabric='linen', hoop='world',
                         pretension=.015, pierce_force=.3, pattern=[[-.01, 0.], [.014, 0.]], color=[.92, .9, .85])],
            colliders=[dict(body=f'hands/{h}_finger_{n}', friction=.9) for h in ('top', 'bottom') for n in 'ab'],
            needles=[dict(name='needle', position=[HOLES[0], 0., eye], quaternion=[0., 0., 0., 1.], **NEEDLE)],
            threads=[dict(name='floss', needle='needle', length=.3, segments=100, direction=[-1., 0., -.2],
                          color=[.85, .2, .35])]))
    (here / 'scene.json').write_text(json.dumps(raw, indent=1) + '\n', newline='\n')


if __name__ == '__main__':
    write_scene(write_pack())
