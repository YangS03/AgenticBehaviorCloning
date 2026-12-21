"""Record every third 60 Hz simulation step."""
from contextlib import contextmanager
import os
from pathlib import Path

import av
import numpy as np

from ars.world.render import registry


@contextmanager
def movie(execution, path, mode):
    spec = registry.renderers()['nyx_fast']
    backend = spec.create(execution, Path(os.environ['ARS_CACHE_ROOT']) / path.stem)
    target, offset = {
        'pouch': ([.305,-.04,.16], [.34,-.48,.23]),
        'sack': ([.21,0,.25], [.59,-.72,.37]),
        'drag': ([.24,0,.32], [1.02,-1.48,.86]),
    }.get(mode, ([0,0,.31], [.94,-1.28,.78]))
    eye = np.add(target, offset)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3] = np.column_stack((right, np.cross(forward, right), forward, eye))
    view = dict(width=960, height=540, intrinsics=dict(fx=840., fy=840., cx=479.5, cy=269.5),
                world_from_optical=pose.tolist(), options={o.name: o.default for o in spec.options})
    with av.open(str(path), mode='w') as container:
        stream = container.add_stream('h264', rate=20)
        stream.width, stream.height, stream.pix_fmt = 960, 540, 'yuv420p'
        stream.options = {'crf': '19', 'preset': 'fast'}

        def capture(state):
            if mode == 'drag':
                tip = state.body_q.numpy()[2,:3]
                centre = tip + [-.035,-.05,.0]
                pose[:3,3] = centre - .81*forward
                view['world_from_optical'] = pose.tolist()
            pixels = np.asarray(backend.capture(state, view)[0]['color'], dtype=np.uint8)[..., :3]
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format='rgb24')):
                container.mux(packet)

        yield capture
        for packet in stream.encode():
            container.mux(packet)
    backend.close()
