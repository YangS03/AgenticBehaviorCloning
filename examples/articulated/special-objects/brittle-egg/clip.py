"""Render the drop at half speed into ARS_ARTIFACT_ROOT."""
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ars.base.project.loading import load_project
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene


def record():
    out = Path(os.environ['ARS_ARTIFACT_ROOT'])
    scene = load_project(Path(__file__).with_name('scene.json'))[0]
    ex = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
    view = dict(width=640, height=400, intrinsics=dict(fx=620, fy=620, cx=319.5, cy=199.5),
                options=dict(spp=16, denoise=True))
    revision, renderer = -1, None
    sheet = Image.new('RGB', (960, 400))
    selected = (0, 13, 15, 17, 22, 40)
    try:
        with av.open(str(out/'fracture.mp4'), 'w') as movie:
            stream = movie.add_stream('libx264', rate=25)
            stream.width, stream.height, stream.pix_fmt = 640, 400, 'yuv420p'
            for i in range(45):
                if ex.revision != revision:
                    if renderer:
                        renderer.close()
                    renderer = renderers(os.environ)['nyx_fast'].create(ex.execution, out/'nyx')
                    revision = ex.revision
                with ex.read_state() as state:
                    pose = state.body_q.numpy()
                    centers = pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(ex.cut_bodies.local_centers)
                    center = (centers.max(axis=0) + centers.min(axis=0)) / 2
                    distance = max(.17, 2.1 * (np.ptp(centers, axis=0).max() + .045))
                    view['world_from_optical'] = look_at_matrix(center + distance*np.array([.18,-.70,.70]), center).tolist()
                    rgb = renderer.capture(state, view)[0]['color']
                if i in selected:
                    n = selected.index(i)
                    sheet.paste(Image.fromarray(rgb).resize((320, 200)), (320*(n%3), 200*(n//3)))
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format='rgb24')):
                    movie.mux(packet)
                ex.step(2)
            for packet in stream.encode():
                movie.mux(packet)
        sheet.save(out/'frames.png')
    finally:
        if renderer:
            renderer.close()
        ex.close()


if __name__ == '__main__':
    record()
