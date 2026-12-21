"""Cut a broccoli crown with a slide-actuated chef's knife."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mesh_pack import write_pack


def build(out, mode):
    cross = mode == 'crosswise'
    origin = '-.095 0 .077' if cross else '0 0 .162'
    rotation = '-1.57079632679' if cross else '0'
    thickness = .0004 if cross else .00025
    blade_scale = '.87 .18 .24' if cross else '.87 .87 .87'
    blade_position = '.0016 -.051 -.0205' if cross else '.008 -.051 -.021'
    # A narrow slicing blade lets the detached floret tip off its back edge.
    blade_depth = .0045 if cross else .025
    lateral = 0 if cross else .0225
    height = .015 if cross else .007
    guide = ''.join(
        f'<geom type="box" size=".003 .009 {height}" pos="{x} {y} {.016+height}" euler="0 0 {a}" rgba=".40 .22 .10 1"/>'
        for a in np.arange(8)*np.pi/4 for x, y in [(.0245*np.cos(a), .0245*np.sin(a))])
    xml = f'''<mujoco model="prep"><compiler angle="radian" fusestatic="false"/>
    <asset><mesh name="knife" file="meshes/knife.obj" scale="{blade_scale}"/>
    <mesh name="board" file="meshes/board.obj" scale="1 .85 .75"/></asset>
    <worldbody><body name="board">
    <geom type="mesh" mesh="board" pos="-.1425 0 .009" quat=".70710678 0 .70710678 0" contype="0" conaffinity="0" rgba=".52 .27 .11 1"/>
    <geom type="box" size=".1425 .0935 .008" pos="0 0 .008" group="3" rgba="0 0 0 0"/>
    {guide}</body><body name="stage" pos="{origin}" euler="0 {rotation} 0">
    <joint name="turn" type="hinge" axis="0 0 1" damping="1"/>
    <inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
    <body name="knife" pos="{lateral} 0 0">
    <joint name="feed" type="slide" axis="0 0 1" range="-.18 .02" damping="3"/>
    <geom type="mesh" mesh="knife" pos="{blade_position}" quat=".5 -.5 -.5 .5" mass="0" contype="0" conaffinity="0" rgba=".68 .72 .74 1"/>
    <geom type="box" pos="0 0 {-.025 + blade_depth}" size="{thickness} .066 {blade_depth}" mass=".12" group="3" rgba="0 0 0 0"/>
    </body></body></worldbody><actuator><position name="turn" joint="turn" kp="120" ctrlrange="-6 6"/>
    <position name="feed" joint="feed" kp="1800" ctrlrange="-.18 .02"/></actuator>
    <keyframe><key name="default" qpos="0 0" ctrl="0 0"/></keyframe></mujoco>'''
    meshes = {name: HERE/'meshes'/f'lib_{asset}.obj' for name, asset in
              [('board', 'cutting_board'), ('knife', 'chef_knife')]}
    pack = write_pack(out/'pack', 'prep', xml, meshes)
    scene = json.loads((HERE.parent/'radish-cut/scene.json').read_text())
    mesh = HERE/'broccoli.npz'
    part = scene['cuttables'][0]
    part.update(name='broccoli', position=[0,0,.0163], density=940., color=[.10,.34,.065],
                cut_color=[.64,.79,.43], entry_force_n=.012, cutting_force_n_per_m=1.5,
                material_source='Broccoli simulation prior: hydrated tissue, low branch cutting resistance.')
    part['surface'].update(root=str(HERE), path=mesh.name, sha256=hashlib.sha256(mesh.read_bytes()).hexdigest())
    if cross:
        # Present the four junctions at distinct feed coordinates.
        part['quaternion'] = [0, 0, float(np.sin(.14)), float(np.cos(.14))]
    scene.update(bodies=[], statics=[], substeps=32 if cross else 16, contact_gap=.0005,
                 robots=[dict(name='prep', pack=str(pack), source_root=str(pack.parent))])
    scene['blades'][0].update(body='prep/prep/worldbody/stage/knife', half_thickness=thickness,
                              edge=[[0,-.066,-.025],[0,.066,-.025]])
    path = out/'scene.json'
    path.write_text(json.dumps(scene))
    return load_project(path)[0]


def forward(mode, depth):
    if mode == 'stems':
        return np.linspace(0, depth, 160)
    travel = np.linspace(0, -.148, 320)
    return np.r_[travel[travel > depth], depth]


def strokes(ex, mode, observe, depth=None):
    angles = [0] if mode == 'crosswise' else np.arange(4)*np.pi/2
    if depth is None:
        depth = -.148 if mode == 'crosswise' else -.103
    for i, angle in enumerate(angles):
        for feed, turn in (
            [(0, v) for v in np.linspace(angles[max(i-1,0)], angle, 36)]
            + [(v, angle) for v in forward(mode, depth)]
            + [(v, angle) for v in np.linspace(depth, 0, 60)]
        ):
            ex.robots.set_actuator_controls('prep', dict(feed=float(feed), turn=float(turn)))
            ex.step()
            observe(ex)
        print('stroke', i+1, list(ex.geometry.parts), flush=True)
        yield i
    for _ in range(70):
        ex.step()
        observe(ex)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['crosswise','stems'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    e = compile_scene(build(args.out.resolve(), args.mode), device='cpu', use_cuda_graph=False,
                      cache=Path(os.environ['ARS_CACHE_ROOT']))
    try:
        from clip import record
        record(e, args.mode, args.out, strokes)
    finally:
        e.close()
