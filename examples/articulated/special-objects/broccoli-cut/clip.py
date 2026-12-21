"""Nyx close-up of the CPU rigid simulation, with poses copied to the render GPU."""
from dataclasses import replace
import os
from types import SimpleNamespace

import av
import numpy as np

from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers


def record(ex, mode, out, strokes):
    view = dict(width=640, height=400, intrinsics=dict(fx=560, fy=560, cx=319.5, cy=199.5),
                world_from_optical=look_at_matrix((.20,-.25,.20),(0,0,.064)).tolist(),
                options=dict(spp=8, denoise=True))
    revision, renderer = -1, None
    with av.open(str(out/f'{mode}.mp4'), 'w') as movie:
        stream = movie.add_stream('libx264', rate=25)
        stream.width, stream.height, stream.pix_fmt = 640, 400, 'yuv420p'

        def frame(e):
            nonlocal revision, renderer
            if mode != 'crosswise' and e.step_count % 3:
                return
            if renderer is None or revision != e.revision:
                if renderer:
                    renderer.close()
                renderer = renderers(os.environ)['nyx_fast'].create(e.execution, out/'nyx')
                renderer.scene = replace(renderer.scene, device='cuda:0')
                model = SimpleNamespace(shape_body=e.model.shape_body.to('cuda:0'),
                                        shape_transform=e.model.shape_transform.to('cuda:0'))
                renderer.execution = SimpleNamespace(model=model)
                revision = e.revision
            if mode == 'crosswise':
                zoom = np.clip((e.step_count-280)/70, 0., 1.)
                eye = np.array([.20,-.25,.20]) + zoom*np.array([.15,-.22,.25])
                view['world_from_optical'] = look_at_matrix(eye,(0,0,.064-.035*zoom)).tolist()
            with e.read_state() as state:
                gpu = SimpleNamespace(body_q=state.body_q.to('cuda:0'))
                rgb = renderer.capture(gpu, view)[0]['color']
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format='rgb24')):
                movie.mux(packet)
        try:
            list(strokes(ex, mode, frame))
            for packet in stream.encode():
                movie.mux(packet)
        finally:
            if renderer:
                renderer.close()
