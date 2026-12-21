"""Record one bottle wipe on CPU and render two top views of a generated bowl."""
import argparse
import csv
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ars.base.contracts.physics.effects import effect
from ars.world.assets.build.pack import build
from ars.base.records.samples import write_samples
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.media.recording import timeline

PLAY = Path(__file__).resolve().parents[1]
ROOT = PLAY.parents[1]


def render(out, scene, camera, name, *options):
    cmd = [sys.executable, '-m', 'ars', 'video', '--scene', str(scene), '--camera', camera,
           '--device', 'cuda:0', '--cache-root', str(out / 'cache'), '--out', str(out / name), *options]
    report = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv'],
                            check=True, capture_output=True, text=True)
    used, total = next(csv.reader(report.stdout.splitlines()[1:]))
    if int(total.split()[0]) - int(used.split()[0]) >= 3072:
        subprocess.run(cmd, check=True)
    else:
        with (out / 'run' / 'render-todo.txt').open('a', encoding='utf-8') as f:
            print(subprocess.list2cmdline(cmd), file=f)


def bottle(out, third_party):
    scene_for = runpy.run_path(str(PLAY / 'stain-shapes/stains.py'))['scene_for']
    mask = dict(projection='surface', side='-', plane='xz', anchor=[0., .03],
                shapes=[dict(kind='disc', center=[0., .03], radius=.02),
                        dict(kind='streak', points=[[-.014, .013], [.014, .045]], width=.006)])
    scene = scene_for(mask, third_party=third_party)
    scene['statics'] = [s for s in scene['statics'] if s['name'] != 'back']
    scene['statics'].append(dict(name='bottle', kind='cylinder', radius=.04, half_height=.10,
                                 position=[.55, .225, .593], friction=.5))
    surface = scene['contaminated_surfaces'][0]
    del surface['region']
    surface.update(name='bottle', shape='bottle')
    path = out / 'bottle.json'
    path.write_text(json.dumps(scene, indent=2), encoding='utf-8')
    execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=out / 'cache')
    try:
        samples = [execution.snapshot()]
        before = effect(execution, 'wiping').read()['surfaces'][0]['remaining']
        ik = TcpSolver(execution, 'arm')
        home = pose(execution, ik.description)
        down = Rotation.from_quat(home[3:])
        # Pointing down, the wrist (links 6 and 7) hits the tall bottle long before the sponge reaches its side, so
        # point the gripper at the bottle. Yaw first: a pitch about the grip axis would leave the sponge turning
        # on finger friction alone, and it slips out.
        yawed = Rotation.from_euler('z', 90, degrees=True) * down
        side = Rotation.from_euler('x', 90, degrees=True) * yawed
        previous = [np.array(home[:3]), down]
        grip = ik.description['channels']['gripper']['actuators'][0]
        execution.robots.set_actuator_controls('arm', {grip: 100.})
        execution.step(150)  # each finger closes at 40 mm/s (the default 80 % of the Franka Hand speed): 0.45 s to the sponge

        def drive(position, rotation):
            execution.robots.set_actuator_controls('arm', ik.solve([*position, *rotation.as_quat()])['inputs'])
            execution.step(3)
            if execution.step_count % 12 == 0:
                samples.append(execution.snapshot())

        def move(target, rotation=None):
            position, start = previous
            rotation = start if rotation is None else rotation
            turn = Slerp([0., 1.], Rotation.concatenate([start, rotation]))
            steps = max(5, math.ceil(math.dist(position, target)/.003),
                        math.ceil(np.degrees((start.inv()*rotation).magnitude())/1.5))
            for t in np.arange(1, steps + 1)/steps:
                drive(position + (np.asarray(target) - position)*t, turn(t))
            previous[:] = np.asarray(target, dtype=float), rotation

        move([.5545, 0., .62])
        move([.5545, 0., .64], yawed)
        move([.55, .06, .66], side)
        move([.55, .13, .60])
        y = .13
        # Establish contact, then slide upward once while regulating normal load.
        for height in np.r_[np.full(90, .60), np.linspace(.60, .67, 130)]:
            with execution.read_state() as state:
                contacts = read_contact_forces(execution, state)['contacts']
            load = sum(c['force_normal_N'] for c in contacts
                       if {s['shape'].split('/')[-1] for s in c['shapes']} == {'bottle', 'foam'})
            y = np.clip(y + np.clip((3. - load)*.00022, -.001, .00045), .12, .175)
            drive([.55, y, height], side)
        previous[0] = np.array([.55, y, .67])
        move([.55, .10, .69])
        move([.51, .08, .66])
        samples.append(execution.snapshot())
        after = effect(execution, 'wiping').read()['surfaces'][0]['remaining']
        print(f'bottle remaining {before:.6f} -> {after:.6f}', flush=True)
        recording = out / 'run' / 'bottle.npz'
        write_samples(recording, samples)
        end = timeline(samples)[-1]
    finally:
        execution.close()
    render(out, path, 'work_surface', 'bottle.mp4', str(recording), '--still', '0', '--still', str(end))


def bowl(out):
    source = out / 'source'
    report = build(source, 'bowl', dict(kind='primitives', free=False, geoms=[
        dict(name='cup', type='cup', radius=.06, height=.05, wall=.004, bottom=.005)]))
    git = ['git', '-C', str(source)]
    for args in (['init', '-q'], ['add', '-A'], ['-c', 'user.name=ars-example',
                 '-c', 'user.email=example@invalid', 'commit', '-qm', 'generated cup']):
        subprocess.run([*git, *args], check=True)
    camera = dict(id='above', model='pinhole', width=480, height=360,
                  intrinsics=dict(fx=440., fy=440., cx=239.5, cy=179.5),
                  mount=dict(kind='world', position=[0., 0., .62], quaternion=[1., 0., 0., 0.]))
    for mode in ('flat', 'surface'):
        mask = dict(projection=mode, shapes=[dict(kind='disc', center=[0, 0], radius=.07)])
        scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=60, substeps=4,
                     statics=[dict(name='table', kind='box', half_extents=[.32,.25,.02], position=[0,0,.38])],
                     objects=[dict(name='bowl', source_root=str(source), pack=str(source / report['pack']),
                                   pack_sha256=report['pack_sha256'], position=[0, 0, .425])],
                     camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera]),
                     contaminated_surfaces=[dict(name='bowl', shape='bowl/cup_vis', tools=[], mask=mask)])
        path = out / f'bowl-{mode}.json'
        path.write_text(json.dumps(scene, indent=2), encoding='utf-8')
        render(out, path, 'above', f'bowl-{mode}', '--still', '0', '--no-video')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--third-party', type=Path, help='model sources for a checkout without submodules')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        parser.error('--out must be a new or empty directory outside the checkout')
    (out / 'run').mkdir(parents=True)
    bottle(out, args.third_party)
    bowl(out)


if __name__ == '__main__':
    main()

