"""Nyx replay of recorded solver vertices and robot transforms."""
from pathlib import Path

import av
import numpy as np

from ars.world.physics.core.render_export import RecordedPoses
from ars.world.render.cameras import look_at_matrix
from ars.world.render.nyx.renderer import NyxStreamRenderer


def movie(execution, effect, out, poses, shot):
    hdr = Path(__file__).resolve().parents[3]/'content/environments/photo_studio_loft_hall_2k.hdr'
    appearance = dict(environment=dict(hdr=str(hdr), multiplier=1., rotation_deg=35.), key_light=True,
                      view=dict(tone_mapper='Neutral', exposure_ev=.15))
    renderer = NyxStreamRenderer(execution, out/'nyx', id='nyx_fast', mode='FastPathTracer',
                                 anti_aliasing='Off', appearance=appearance)
    view = dict(width=960, height=540, intrinsics=dict(fx=640., fy=640., cx=479.5, cy=269.5),
                options=dict(spp=12, denoise=True))
    try:
        with av.open(str(out/f'{shot}.mp4'), mode='w') as output:
            stream = output.add_stream('libx264', rate=30 if shot == 'carry' else 20)
            stream.width, stream.height, stream.pix_fmt = 960, 540, 'yuv420p'
            replay = RecordedPoses(execution)
            for index, (q, vertices) in enumerate(poses):
                if shot == 'exit':
                    target = vertices[effect.extension('bags').bags['bag'][0][0]] + [0., 0., .024]
                    eye = target + [.086, -.073, .049]
                elif shot == 'detail' and effect.extension('bags').cords:
                    rim = vertices[effect.extension('bags').bags['bag'][0]]
                    target = rim.mean(0)
                    eye = target + [.035, -.105, .19+np.ptp(rim[:, 0])*.66]
                elif shot == 'detail':
                    target = vertices[0] + [0., 0., .113]
                    eye = target + [.223, -.245, .16]
                else:
                    target = np.array([.92*q[-1, 0]+.045, 0., .02+.7*q[-1, 2]])
                    eye = target + [.25, -.55, .4]
                    if effect.extension('bags').cords:
                        target[2] = .64*q[-1, 2]
                        eye = target + [.32, -.77, .4]
                view['world_from_optical'] = look_at_matrix(eye, target).tolist()
                replay.set(q, particle_q=vertices)
                frame = renderer.capture(replay.state, view)[0]['color']
                rgb = np.asarray(frame.cpu() if hasattr(frame, 'cpu') else frame)[..., :3]
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb*255., 0, 255).astype(np.uint8)
                hold = 18 if index == 0 and shot != "carry" else 1
                for _ in range(hold):
                    for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
    finally:
        renderer.close()
