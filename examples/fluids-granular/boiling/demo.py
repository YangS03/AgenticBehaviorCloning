"""Render two seconds of prescribed atmospheric boiling at half speed."""
import json
import os
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from ars.base.contracts.scene.config import SceneConfig
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path(__file__).with_name('scene.json').read_text())
    ex = compile_scene(SceneConfig.from_dict(raw), device='cuda:0', use_cuda_graph=False,
                       cache=Path(os.environ['ARS_CACHE_ROOT']))
    renderer = renderers(os.environ)['nyx_fast'].create(ex, out / 'nyx')
    view = dict(width=480, height=320, intrinsics=dict(fx=510., fy=510., cx=240., cy=160.),
                world_from_optical=look_at_matrix(np.array([.035, -.055, .090]), np.array([0., 0., .01])),
                options=dict(spp=8, denoise=True))
    ledger = ex.solver.lifecycle
    ledger.extensions['water'].temperature_c.fill_(100.)
    sheet = Image.new('RGB', (960, 640))
    try:
        with av.open(str(out / 'water-phase.mp4'), 'w') as video:
            stream = video.add_stream('libx264', rate=15)
            stream.width, stream.height, stream.pix_fmt = 480, 320, 'yuv420p'
            for frame in range(61):
                rgb = renderer.capture(ex.state_0, view)[0]['color']
                image = Image.fromarray(rgb).convert('RGB')
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 286, 480, 320), fill=(24, 31, 39))
                vapor = int(ledger.evaporated_q.numpy()[0]) / 1e6
                draw.text((12, 296), f'{frame / 30:.2f} s   |   Water at 100 C   |   {vapor:.2f} mL vaporized', fill='white')
                if frame % 20 == 0:
                    i = frame // 20
                    sheet.paste(image, (480 * (i % 2), 320 * (i // 2)))
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    video.mux(packet)
                if frame < 60:
                    ex.step()
                    ex.step()
            for packet in stream.encode():
                video.mux(packet)
        sheet.save(out / 'water-phase-sheet.png')
    finally:
        renderer.close()
        ex.close()


if __name__ == '__main__':
    render(Path(sys.argv[1]))
