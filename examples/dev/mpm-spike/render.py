"""Step-matched particle/surface comparison through ARS NewtonTiledRenderer."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import newton
import warp as wp
from PIL import Image, ImageDraw
from ars.world.render.cameras import look_at_matrix
from ars.world.render.newton_warp.tiled import NewtonTiledRenderer
from pour import make


def particle_mesh(q, radius):
    offsets = np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]], np.float32)
    faces = np.array([[0,2,4], [2,1,4], [1,3,4], [3,0,4], [2,0,5], [1,2,5], [3,1,5], [0,3,5]])
    return newton.Mesh((q[:,None,:]+offsets[None,:,:]*radius).reshape(-1,3),
        (faces[None,:,:]+np.arange(len(q))[:,None,None]*6).reshape(-1), compute_inertia=False)


def render_mesh(model, body_q, mesh, optical):
    builder = newton.ModelBuilder()
    shape_body = model.shape_body.numpy()
    shape_q = model.shape_transform.numpy()
    kinds = model.shape_type.numpy()
    flags = model.shape_flags.numpy()
    colors = model.shape_color.numpy()
    scales = model.shape_scale.numpy()
    for i in range(model.shape_count):
        if not flags[i] & int(newton.ShapeFlags.VISIBLE):
            continue
        xform = wp.transform(shape_q[i,:3], shape_q[i,3:])
        if shape_body[i] >= 0:
            pose = body_q[shape_body[i]]
            xform = wp.transform_multiply(wp.transform(pose[:3], pose[3:]), xform)
        builder.add_shape(body=-1, type=int(kinds[i]), xform=xform,
            scale=scales[i], src=model.shape_source[i], color=colors[i])
    builder.add_shape_mesh(body=-1, mesh=mesh, color=(.72, .48, .15))
    scene = builder.finalize(device='cuda:0')
    state = scene.state()
    renderer = NewtonTiledRenderer(scene)
    renderer.refit(state)
    rgb = renderer.render(state, 640, 480, (610.,610.,319.5,239.5), optical,
        depth=False, supersample_2x=True)['rgb']
    renderer.close()
    return rgb


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wp.config.kernel_cache_dir = str(out.parent/'warp-cache')
    wp.set_device('cuda:0')
    report = json.loads(Path(args.input).read_text())
    config = SimpleNamespace(**report['config'])
    model, _, _, _, _, _, bowl, origin, _, _ = make(config)
    data = np.load(Path(args.input).with_suffix('.npz'))
    surface = newton.geometry.ParticleSurface(voxel_size=.0025, kernel_radius=.006,
        threshold=.25, anisotropic=False, mesh_smooth_iterations=1, device='cuda:0',
        max_grid_cells=300000 if args.surface_graph else None)
    radii = model.particle_radius
    centre = (origin+bowl)/2+np.array([0.,0.,.06])
    optical = look_at_matrix(centre+np.array([.36,-.55,.43]), centre, (0.,0.,1.))
    points = wp.array(data['particles'][0], dtype=wp.vec3, device='cuda:0')
    graph=None
    if args.surface_graph:
        surface.extract(points,radii)
        with wp.ScopedCapture() as capture:
            extracted=surface.extract(points,radii)
        graph=capture.graph
    container = av.open(str(out/'particles-surface.mp4'), mode='w')
    stream = container.add_stream('libx264', rate=max(1, round(60/config.save_every/args.every)))
    stream.width, stream.height, stream.pix_fmt = 1280, 480, 'yuv420p'
    stream.options = {'crf':'19'}
    timing = []
    selected = list(range(0,len(data['steps']),args.every))
    if args.limit:
        selected=selected[:args.limit]
    for index in selected:
        step = int(data['steps'][index])
        q = data['particles'][index]
        body = data['bodies'][index]
        points.assign(q)
        wp.synchronize()
        begin = time.perf_counter()
        if graph is None:
            extracted = surface.extract(points, radii)
        else:
            wp.capture_launch(graph)
        vertices, indices, normals = extracted.to_arrays()
        wp.synchronize()
        extraction_ms = (time.perf_counter()-begin)*1000
        begin = time.perf_counter()
        mesh = newton.Mesh(vertices.numpy(), indices.numpy(), normals=normals.numpy(), compute_inertia=False)
        right = render_mesh(model, body, mesh, optical)
        wp.synchronize()
        render_ms = (time.perf_counter()-begin)*1000
        left = render_mesh(model, body, particle_mesh(q, .0008), optical)
        image = Image.fromarray(np.concatenate([left,right], axis=1))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0,0,1280,28), fill=(20,24,30))
        draw.text((12,8), f'Particles | generation 0 | step {step}', fill='white')
        draw.text((652,8), f'Opaque ParticleSurface | generation 0 | step {step}', fill='white')
        if index in (selected[0],selected[len(selected)//2],selected[-1]):
            image.save(out/f'step-{step:06d}.png')
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.array(image), format='rgb24')):
            container.mux(packet)
        timing.append(dict(generation=0,step=step,surface_source_step=step,rigid_source_step=step,
            surface_ms=extraction_ms,mesh_upload_build_render_ms=render_ms,triangles=len(indices)//3))
        print(json.dumps(timing[-1]), flush=True)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    (out/'timing.json').write_text(json.dumps(timing, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--surface-graph', action='store_true')
    run(p.parse_args())
