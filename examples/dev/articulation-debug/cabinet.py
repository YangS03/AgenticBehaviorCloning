"""Articulation-handle test scene: a correct cabinet and a deliberately misconfigured copy, as MuJoCo object packs.

Writes, outside the checkout, a pinned Git source with two MJCF cabinets, their v2 packs and an ARS scene
(`scene.json`), then prints one JSON line with the paths. Units are metres, world Z up, the fronts face +X.

Each cabinet has a drawer on a slide joint and two doors on hinges. The misconfigured copy differs only in three
joint definitions, each a typical import mistake:

* the drawer slide axis is ``0 0 1`` instead of ``1 0 0`` (the drawer moves up and down, not out);
* the left door hinge anchor sits at the panel centre instead of its outer edge (the panel spins about its middle
  and sweeps into the carcass);
* the right door range has the wrong sign (``-1.6 0``): it cannot open outwards and swings into the side wall.

The carcass is a body without a joint and the moving parts are its siblings, so MuJoCo collides them with the
carcass (parent-child contact filtering does not apply). Scene objects are passive and may not carry equality
constraints (ARS refuses them rather than dropping them). The Franka Panda that the scene adds unless ``--no-robot``
is given is driven through its TCP target and gripper, so the articulation handles neither describe nor drag it.
Nothing in ARS knows these names; the editor's articulation handles read every joint, limit, actuator and
equality from the loaded model.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

EXAMPLE = Path(__file__).resolve().parent
# Carcass: depth 0.40 (x), width 0.50 (y), height 0.70 (z); 2 cm walls; a shelf splits drawer and door bays.
CARCASS = [('bottom', (0, 0, .01), (.2, .25, .01)), ('top', (0, 0, .69), (.2, .25, .01)),
           ('left_side', (0, -.24, .35), (.2, .01, .35)), ('right_side', (0, .24, .35), (.2, .01, .35)),
           ('back', (-.19, 0, .35), (.01, .23, .33)), ('shelf', (0, 0, .30), (.19, .23, .01))]
# Drawer, relative to its body at (0, 0, 0.03): front, bottom, back and two sides with 1 cm clearance.
DRAWER = [('drawer_front', (.19, 0, .12), (.01, .22, .11), .3), ('drawer_bottom', (.01, 0, .005), (.17, .21, .005), .25),
          ('drawer_back', (-.16, 0, .06), (.01, .21, .05), .1), ('drawer_left', (.01, -.205, .06), (.17, .005, .05), .075),
          ('drawer_right', (.01, .205, .06), (.17, .005, .05), .075)]
DOOR_HALF = (.01, .1225, .175)  # door panel half sizes; panels stand 3 mm in front of the carcass
DOOR_Z = .495
ROBOT = [.85, 0., 0., 0., 0., 1., 0.]  # Franka base in front of the cabinets, facing -X (x y z, quaternion xyzw)


def fmt(values):
    return ' '.join('%.6g' % v for v in values)


def cabinet(name, *, drawer_axis, left_anchor, right_range):
    """One cabinet MJCF; the three keyword arguments are the joint definitions the misconfigured copy changes."""
    lines = [f'<mujoco model="{name}">', '  <compiler angle="radian"/>', '  <worldbody>', '    <body name="carcass">']
    for geom, pos, size in CARCASS:
        lines.append(f'      <geom name="{geom}" type="box" pos="{fmt(pos)}" size="{fmt(size)}" mass="1" rgba="0.55 0.55 0.58 1"/>')
    lines += ['    </body>', '    <body name="drawer" pos="0 0 0.03">',
              f'      <joint name="drawer_slide" type="slide" axis="{fmt(drawer_axis)}" range="0 0.3" damping="2"/>']
    for geom, pos, size, mass in DRAWER:
        lines.append(f'      <geom name="{geom}" type="box" pos="{fmt(pos)}" size="{fmt(size)}" mass="{mass}" rgba="0.72 0.52 0.3 1"/>')
    lines.append('    </body>')
    for side, y, sign, limits in (('left', -.25, 1, '-1.6 0'), ('right', .25, -1, fmt(right_range))):
        anchor = left_anchor if side == 'left' else (0, 0, 0)
        lines += [f'    <body name="{side}_door" pos="{fmt((.213, y, DOOR_Z))}">',
                  f'      <joint name="{side}_door_hinge" type="hinge" pos="{fmt(anchor)}" axis="0 0 1" range="{limits}" damping="0.05"/>',
                  f'      <geom name="{side}_door_panel" type="box" pos="{fmt((0, sign * DOOR_HALF[1] + sign * .001, 0))}" size="{fmt(DOOR_HALF)}" mass="0.4" rgba="0.33 0.45 0.6 1"/>',
                  '    </body>']
    lines += ['  </worldbody>', '</mujoco>', '']
    return '\n'.join(lines)


MODELS = {
    'cabinet': dict(drawer_axis=(1, 0, 0), left_anchor=(0, 0, 0), right_range=(0, 1.6)),
    'cabinet_misconfigured': dict(drawer_axis=(0, 0, 1), left_anchor=(0, DOOR_HALF[1] + .001, 0), right_range=(-1.6, 0)),
}


def write_source(source):
    for model, joints in MODELS.items():
        path = source / model / f'{model}.xml'
        path.parent.mkdir(parents=True)
        path.write_text(cabinet(model, **joints), encoding='utf-8')
    # core.longpaths: Git for Windows otherwise fails to write objects below a deep run directory (MAX_PATH).
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-c', 'core.longpaths=true', '-C', str(source)]
    subprocess.run([*git, 'init', '-q'], check=True)
    subprocess.run([*git, 'config', 'core.autocrlf', 'false'], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, '-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m',
                    'articulation debug cabinets'], check=True)


def write_pack(folder, model):
    folder.mkdir(parents=True)
    (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
    manifest = dict(schema_version=2, id=model.replace('_', '-'), source='articulation-debug-example', entry=f'{model}/{model}.xml',
                    semantics='semantics.json', semantics_sha256=hashlib.sha256((folder / 'semantics.json').read_bytes()).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return folder / 'manifest.json'


def build(out, repo=None):
    """Source, packs and scene under ``out``; returns the scene path. ``repo`` adds the checkout's Franka Panda."""
    write_source(out / 'source')
    objects = []
    for model, y in (('cabinet', .45), ('cabinet_misconfigured', -.45)):
        pack = write_pack(out / 'packs' / model, model)
        objects.append(dict(name=model, pack=pack.as_posix(), pack_sha256=hashlib.sha256(pack.read_bytes()).hexdigest(),
                            source_root=(out / 'source').as_posix(), position=[0., y, 0.], quaternion=[0., 0., 0., 1.]))
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=4, solver_iterations=50,
                 ground_height=0., contact_gap=0, objects=objects)
    if repo is not None:
        scene['robots'] = [dict(name='arm', pack=(repo / 'content/robots/arms/franka-panda/manifest.json').as_posix(),
                                source_root=(repo / 'third_party/mujoco_menagerie').as_posix(),
                                position=ROBOT[:3], quaternion=ROBOT[3:])]
    (out / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    return out / 'scene.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    external = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.cache')) / 'AgenticReal2Sim' / 'articulation-debug'
    parser.add_argument('--output-root', type=Path, default=external)
    parser.add_argument('--repo-root', type=Path, default=EXAMPLE.parents[2])
    parser.add_argument('--no-robot', action='store_true', help='cabinets only, without the Franka Panda')
    args = parser.parse_args()
    repo, root = args.repo_root.resolve(), args.output_root.resolve()
    if root.is_relative_to(repo):
        parser.error('--output-root must be outside the checkout')
    out = root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    scene = build(out, None if args.no_robot else repo)
    print(json.dumps(dict(schema='ars.articulation-debug.v1', scene=str(scene), folder=str(out))))


if __name__ == '__main__':
    main()
