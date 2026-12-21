"""Live Nyx capture of the scripted scene."""
import os
from contextlib import contextmanager

import av
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import effect
from ars.world.scene.compiler import compile_scene

from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers


@contextmanager
def movie(sim, root, hand, cache):
    # Use the simulation trajectory unchanged for the CUDA render scene.
    e = compile_scene(sim.config, device='cuda:0', use_cuda_graph=False, cache=cache, warmup=False)
    # The surface the clip copies: the hand's cloth, or the peeled rind's ribbons.
    src, dst = (effect(x, 'cloth_uipc' if hand else 'peeling') for x in (sim, e))
    renderer = renderers(os.environ)['nyx_fast'].create(e, root/'nyx')
    width, height = 1440, 1080
    eye, at = ((.30,-.465,.46),(0,0,.185)) if hand else ((.113,.36,.202),(.018,0,.109))
    if hand and os.environ.get('PEEL_CLOSE'):
        z = .20 if sim.config.cloth_uipc.rind.roundness else .26
        eye, at = (.11,-.18,z+.08), (0,0,z)
    if not hand and os.environ.get('PEEL_CLOSE'):
        eye, at = (.077,.133,.179), (.045,.008,.148)
    view = dict(width=width, height=height, intrinsics=dict(fx=1870.,fy=1870.,cx=719.5,cy=539.5),
                world_from_optical=look_at_matrix(eye, at).tolist(), options=dict(spp=10 if hand else 18, denoise=True))
    try:
        with av.open(str(root/'peeling.mp4'), 'w') as video:
            stream = video.add_stream('libx264', rate=20)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'

            def frame():
                with sim.read_state() as live:
                    wp.copy(e.state_0.body_q, live.body_q)
                    if hand:
                        wp.copy(dst.render()['vertices'], src.render()['vertices'])
                    else:
                        source = src.render()['cut']
                        shape = src.render()['ribbons'][1]
                        if dst.render()['ribbons'][1] != shape:
                            dst.ribbons.resize(*shape)
                            dst.refresh()
                        target = dst.render()['cut']
                        for out, data in zip(target[:-1], source[:-1]):
                            np.copyto(out, data)
                        wp.copy(target[-1], source[-1])
                with e.read_state() as state:
                    image = renderer.capture(state, view)[0]['color']
                    rgb = np.asarray(image.cpu() if hasattr(image, 'cpu') else image)[..., :3]
                if rgb.dtype != np.uint8:
                    rgb = (rgb.clip(0, 1)*255).astype('uint8')
                video.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format='rgb24')))
            yield frame
            video.mux(stream.encode())
    finally:
        renderer.close()
        e.close()
