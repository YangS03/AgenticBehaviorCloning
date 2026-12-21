"""Render the gravity-fed serving tray, partial squeeze and free rebound at half speed."""
import os
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene
from motion import advance, pin, DIP, SQUEEZE


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    scene = load_project(Path(__file__).with_name('scene.json'))[0]
    execution = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
    bath = effect(execution, 'porous_absorption')
    renderer = renderers(os.environ)['nyx_fast'].create(execution, out/'nyx')
    width, height = 720, 480
    view = dict(width=width, height=height, intrinsics=dict(fx=740., fy=740., cx=360., cy=240.),
                world_from_optical=look_at_matrix(np.array([.105,-.16,.125]), np.array([0.,0.,.037])),
                options=dict(spp=8, denoise=True))
    font = ImageFont.truetype('DejaVuSans.ttf', 17)
    samples = []
    try:
        with av.open(str(out/'dip-squeeze.mp4'), mode='w') as movie:
            stream = movie.add_stream('libx264', rate=25)
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            pin(execution)
            for label, last in advance(execution, DIP+SQUEEZE):
                pixels = renderer.capture(execution.state_0, view)[0]['color']
                img = Image.fromarray(np.asarray(pixels, dtype=np.uint8)[:,:,:3]).convert('RGB')
                ml = bath.diagnostics()['absorbed_ml']
                h = np.ptp(execution.state_0.particle_q.numpy()[bath.nodes,2])*1000
                lame = execution.model.tet_materials.numpy()[bath.rows,0]
                ratio = np.average(lame/bath.dry_material[:,0], weights=bath.pores.rest_nl)
                draw = ImageDraw.Draw(img)
                draw.rectangle((0,0,width,38), fill=(28,34,40))
                draw.text((12,9), f'{label}    |    {ml:.2f} mL retained    |    {h:.1f} mm tall    |    E / dry E  {ratio:.2f}',
                          font=font, fill='white')
                if last and label in ('Dry','Wet','Squeeze 1','Squeeze 2','Squeeze 3','Rebound'):
                    samples.append(img.copy())
                for packet in stream.encode(av.VideoFrame.from_image(img)):
                    movie.mux(packet)
            for packet in stream.encode():
                movie.mux(packet)
        sheet = Image.new('RGB', (3*width,2*height))
        for i,img in enumerate(samples):
            sheet.paste(img, (width*(i%3),height*(i//3)))
        sheet.save(out/'dip-squeeze.png')
    finally:
        renderer.close()
        execution.close()


if __name__ == '__main__':
    run(Path(sys.argv[1]))
