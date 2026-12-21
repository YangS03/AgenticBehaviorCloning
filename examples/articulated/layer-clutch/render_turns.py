"""Render synchronized perspective, face-on and seam views; measure the geometry sent to Nyx."""
import argparse
import csv
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ars.base.project.loading import load_project
from ars.world.render.cameras import look_at_matrix
from ars.world.render.contract import pinhole_view
from ars.world.render.registry import RENDERERS
from ars.world.scene.compiler import compile_scene
from push import CENTER, pads

WIDTH, HEIGHT = 384, 300


def camera(eye, focal, target=CENTER, up=(0,0,1)):
    intrinsics = dict(fx=focal, fy=focal, cx=(WIDTH-1)/2, cy=(HEIGHT-1)/2)
    return pinhole_view(dict(width=WIDTH, height=HEIGHT, intrinsics=intrinsics,
                             world_from_optical=look_at_matrix(eye, target, up).tolist(),
                             options=dict(spp=16, denoise=False)))


def measure(renderer, state, pieces, members, axis, rest, center, frame):
    session = renderer.session
    model = renderer.execution.model
    shapes = session.ids.numpy()
    body = model.shape_body.numpy()[shapes]
    labels = [model.shape_label[s] for s in shapes]
    boxes = [labels.index(f'piece{i}') for i in range(26)]
    pos = session.pos.numpy()[:len(shapes)].astype(float)
    rot = Rotation.from_quat(session.rot.numpy()[:len(shapes)], scalar_first=True)
    q = state.body_q.numpy()[pieces].astype(float)
    orbit = center + Rotation.from_quat(q[:,3:]).apply(rest)
    physical = np.linalg.norm(q[:,:3]-center,axis=1)
    visible = np.linalg.norm(pos[boxes]-center,axis=1)

    # Support planes of the actual oriented cubie and sticker boxes on opposite sides of the seam.
    extent = np.abs((frame.inv()*rot).as_matrix()[:,axis,:]) * model.shape_scale.numpy()[shapes]
    axial = frame.inv().apply(pos-center)[:,axis]
    low = axial - extent.sum(axis=1)
    high = axial + extent.sum(axis=1)
    active = np.isin(body,pieces[members])
    fixed = np.isin(body,pieces[~members])
    gap = low[active].min() - high[fixed].max()

    local = model.shape_transform.numpy()[shapes]
    body_pose = state.body_q.numpy()[body[active|fixed]]
    body_rot = Rotation.from_quat(body_pose[:,3:])
    expected_pos = body_pose[:,:3] + body_rot.apply(local[active|fixed,:3])
    expected_rot = body_rot * Rotation.from_quat(local[active|fixed,3:])
    pose_error = np.linalg.norm(expected_pos-pos[active|fixed],axis=1).max()
    angle_error = (expected_rot.inv()*rot[active|fixed]).magnitude().max()
    return physical, visible, gap, pose_error, angle_error, np.linalg.norm(q[:,:3]-orbit,axis=1).max()


def render(free=False):
    out = Path(os.environ['ARS_ARTIFACT_ROOT'])/('round3' if free else 'round2')
    out.mkdir(parents=True,exist_ok=True)
    cfg,_ = load_project(Path(__file__).with_name('free-scene.json' if free else 'scene.json'))
    ex = compile_scene(cfg,device='cuda:0',use_cuda_graph=False,cache=Path(os.environ['ARS_CACHE_ROOT']))
    renderer = RENDERERS['nyx_fast'].create(ex,out/'render')
    pieces = np.array([ex.model.body_label.index(f'piece{i}') for i in range(26)])
    solved = ex.state_0.body_q.numpy()[pieces,:3].astype(float)
    core = ex.model.body_label.index('core') if free else None
    def core_frame(state):
        if free:
            pose = state.body_q.numpy()[core]
            return pose[:3].astype(float), Rotation.from_quat(pose[3:])
        return CENTER, Rotation.identity()

    origin, initial = core_frame(ex.state_0)
    solved = initial.inv().apply(solved-origin)
    frames = []
    rows = []
    try:
        for face,axis in [('R',0),('U',2)]:
            start = ex.state_0.body_q.numpy()[pieces,:3].astype(float)
            center, frame = core_frame(ex.state_0)
            start = frame.inv().apply(start-center)
            members = start[:,axis] > .01
            for i in range(160):
                if i<129:pads(ex,face,3*i/cfg.control_hz,-1)
                elif i==129:pads(ex,face,0,-1,parked=True)
                if i%5==0:
                    with ex.read_state() as state:
                        center, rotation = core_frame(state)
                        up = rotation.apply(np.eye(3)[1 if axis==2 else 2])
                        views = [camera((.112,-.151,.202),570),
                                 camera(center+rotation.apply(np.eye(3)[axis]),3000,center,up),
                                 camera(center+rotation.apply([0,-1,0]),3000,center,rotation.apply([0,0,1]))]
                        images = renderer.render(state,views,{'color'})
                        physical,visible,gap,pos_err,rot_err,orbit_err = measure(renderer,state,pieces,members,axis,solved,center,rotation)
                        centers = state.body_q.numpy()[pieces,:3].astype(float)
                        centers = rotation.inv().apply(centers-center)
                        hub_err = np.linalg.norm(centers[members].mean(axis=0)-start[members].mean(axis=0))
                        axial_err = abs(centers[members,axis]-start[members,axis]).max()
                        for j,(p,v) in enumerate(zip(physical,visible)):
                            rows.append((face,i,j,int(members[j]),1000*p,1000*v,1000*gap,1000*hub_err,
                                         1000*axial_err,1000*orbit_err,1000*pos_err,rot_err,*center,*rotation.as_quat()))
                        frame = Image.new('RGB',(WIDTH*3,HEIGHT+52),(28,32,36))
                        draw = ImageDraw.Draw(frame)
                        for j,(image,title) in enumerate(zip(images,['Perspective','Along turn axis','Across seam'])):
                            frame.paste(Image.fromarray(np.asarray(image['color']).copy()),(j*WIDTH,24))
                            draw.text((j*WIDTH+10,6),title,fill='white')
                        draw.text((10,HEIGHT+32),f'{face} turn     {i/cfg.control_hz:.2f} s     0.5x playback',fill='white')
                        draw.text((WIDTH+10,HEIGHT+32),'Camera tracks the core',fill='white')
                        draw.text((2*WIDTH+10,HEIGHT+32),f'Seam clearance   {1000*gap:.3f} mm',fill='white')
                        frames.append(frame)
                ex.step()
    finally:
        renderer.close()
        ex.close()
    with (out/'rendered-cubies.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('face','step','cubie','active','physics_radius_mm','nyx_radius_mm','seam_mm',
                         'hub_drift_mm','axial_drift_mm','orbit_error_mm','shape_export_error_mm','shape_rotation_error_rad',
                         'core_x_m','core_y_m','core_z_m','core_qx','core_qy','core_qz','core_qw'))
        writer.writerows(rows)
    with av.open(str(out/'layer-clutch.mp4'),'w') as video:
        stream = video.add_stream('libx264',rate=25)
        stream.width,stream.height = frames[0].size
        stream.pix_fmt = 'yuv420p'
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_image(frame)):video.mux(packet)
        for packet in stream.encode():video.mux(packet)
    sheet = Image.new('RGB',(frames[0].width,frames[0].height*6))
    for j,i in enumerate((0,13,31,32,45,63)):
        sheet.paste(frames[i],(0,j*frames[i].height))
    sheet.save(out/'layer-clutch-frames.jpg',quality=92)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--free', action='store_true')
    render(parser.parse_args().free)
