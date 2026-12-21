"""Run a slide-actuated knife and release both halves into two-way PBF water."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import av
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.project.loading import load_project
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mesh_pack import write_pack


def build(out):
    shared = HERE.parent / 'broccoli-cut/meshes'
    meshes = dict(fruit_bowl=HERE / 'meshes/lib_fruit_bowl.obj', cutting_board=shared / 'lib_cutting_board.obj',
                  chef_knife=shared / 'lib_chef_knife.obj')
    walls = []
    for angle in np.arange(16) * np.pi / 8:
        x, y = .054*np.cos(angle), .054*np.sin(angle)
        quat = (Rotation.from_euler('z', angle) * Rotation.from_euler('y', .32)).as_quat()
        q = ' '.join(map(str, quat[[3,0,1,2]]))
        walls.append(f'<geom type="box" pos="{x} {y} .032" quat="{q}" size=".004 .015 .032" group="3" rgba="0 0 0 0"/>')
    xml = f'''<mujoco model="prep"><compiler angle="radian" fusestatic="false"/>
    <asset><mesh name="board" file="meshes/cutting_board.obj" scale="1 .85 .75"/>
    <mesh name="bowl" file="meshes/fruit_bowl.obj"/><mesh name="knife" file="meshes/chef_knife.obj" scale=".65 .65 .65"/></asset>
    <worldbody><body name="board">
    <geom name="wood" type="mesh" mesh="board" pos="-.1425 0 .009" quat=".70710678 0 .70710678 0" rgba=".52 .27 .11 1" contype="0" conaffinity="0"/>
    <geom name="board_contact" type="box" size=".1425 .0935 .008" pos="0 0 .008" group="3" rgba="0 0 0 0"/>
    </body><body name="bowl" pos=".215 0 0"><geom type="mesh" mesh="bowl" rgba=".72 .81 .83 1" contype="0" conaffinity="0"/>
    <geom type="cylinder" size=".049 .003" pos="0 0 .004" group="3" rgba="0 0 0 0"/>{''.join(walls)}</body>
    <body name="knife" pos="-.012 0 .1"><joint name="feed" type="slide" axis="0 0 1" range="-.091 .18" damping="3"/>
    <geom type="mesh" mesh="knife" pos=".006 -.038 -.017" quat=".5 -.5 -.5 .5" mass="0" contype="0" conaffinity="0" rgba=".68 .72 .74 1"/>
    <geom type="box" size=".0005 .045 .02" mass=".12" group="3" rgba="0 0 0 0"/></body></worldbody>
    <actuator><position name="feed" joint="feed" kp="1000" ctrlrange="-.091 .18"/></actuator><keyframe><key name="default" qpos="0" ctrl="0"/></keyframe></mujoco>'''
    pack = write_pack(out/'pack', 'prep', xml, meshes)
    base = json.loads((HERE.parent/'radish-cut/scene.json').read_text())
    part = base['cuttables'][0]
    part.update(name='cucumber', position=[0,0,.03], color=[.08,.32,.06], cut_color=[.75,.87,.51], density=1020.)
    part['surface'].update(path='cucumber.npz',root=str(HERE),sha256=hashlib.sha256((HERE/'cucumber.npz').read_bytes()).hexdigest())
    base['blades'][0]['body']='prep/prep/worldbody/knife'
    base.update(bodies=[],statics=[],robots=[dict(name='prep',pack=str(pack),source_root=str(pack.parent))],
        cloth_uipc=dict(cloths=[dict(name='towel',position=[-.13,.045,.026],size=[.11,.075],cells=[14,9],color=[.14,.49,.67])],
                        colliders=[dict(body='prep/board')]),
        particles=[dict(name='water', material='water', spacing_m=.006,fill=dict(volume_ml=100,region=[[.178,-.032,.011],[.251,.033,.044]]))],
        particle_options=dict(coupling='two_way', min_rtf=.001))
    path=out/'scene.json'
    path.write_text(json.dumps(base))
    return load_project(path)[0]


def run(out):
    config = build(out)
    e = compile_scene(config,device='cuda:0',use_cuda_graph=False,cache=Path(os.environ['ARS_CACHE_ROOT']))
    view = dict(width=512,height=320,intrinsics=dict(fx=530,fy=530,cx=255.5,cy=159.5),
                world_from_optical=look_at_matrix((.26,-.46,.38),(.065,.008,.026)).tolist(),options=dict(spp=8,denoise=True))
    movie = av.open(str(out/'cucumber-water.mp4'),'w')
    stream=movie.add_stream('libx264',rate=24)
    stream.width,stream.height,stream.pix_fmt=512,320,'yuv420p'
    renderer,revision=None,-1
    def step():
        nonlocal renderer,revision
        e.step()
        if e.step_count % 3:
            return
        if revision != e.revision:
            if renderer:
                renderer.close()
            renderer=renderers(os.environ)['nyx_fast'].create(e.execution,out/f'nyx-{e.revision}')
            revision=e.revision
        with e.read_state() as state:
            data=renderer.capture(state,view)[0]['color']
            frame=np.asarray(data.cpu() if hasattr(data,'cpu') else data)[...,:3]
        if frame.dtype != np.uint8:
            frame=(np.clip(frame,0,1)*255).astype(np.uint8)
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame),format='rgb24')):
            movie.mux(packet)
    try:
        for feed in np.r_[np.linspace(0,-.087,125),np.full(10,-.087),np.linspace(-.087,.15,45)]:
            e.robots.set_actuator_controls('prep',dict(feed=float(feed)))
            step()
        if len(e.geometry.parts)!=2:
            raise RuntimeError(f'knife stroke produced {len(e.geometry.parts)} pieces')
        for index,name in enumerate(e.geometry.parts):
            pose=e.state_0.body_q.numpy()[e.ids[name]]
            center=e.model.body_com.numpy()[e.ids[name]]
            target=np.array([.215,.016*(2*index-1),.11])-Rotation.from_quat(pose[3:]).apply(center)
            for end in (pose[:3]+[0,0,.09],target):
                for pos in np.linspace(pose[:3],end,36):
                    e.drag_body(name,pos.tolist(),pose[3:].tolist())
                    step()
                pose=e.state_0.body_q.numpy()[e.ids[name]]
            for _ in range(15):
                step()
            e.release_body()
            for _ in range(24):
                step()
            pose = e.state_0.body_q.numpy()[e.ids[name]]
            com = pose[:3] + Rotation.from_quat(pose[3:]).apply(center)
            print('released', name, 'center', com, flush=True)
            if np.linalg.norm(com[:2]-[.215,0]) > .066 or com[2] > .065:
                raise RuntimeError(f'{name} missed the bowl')
    finally:
        for packet in stream.encode():
            movie.mux(packet)
        movie.close()
        if renderer:
            renderer.close()
        e.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    run(args.output.resolve())
