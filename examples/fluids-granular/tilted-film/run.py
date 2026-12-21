"""Tilt a marked latte surface from upright to forty degrees."""
import argparse
from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene


def cup(device, cache, hz=60):
    config = load_project(Path(__file__).with_name('scene.json'))[0]
    execution = compile_scene(replace(config, control_hz=hz), device=device, use_cuda_graph=device.startswith('cuda'),
                              cache=cache, checkpoints='boundaries')
    layer = effect(execution, 'surface_fluid').render().layers[0]
    y, x = np.mgrid[-1:1:complex(layer.spec.dye_n), -1:1:complex(layer.spec.dye_n)] / .33
    layer.foam.assign((((x*x+y*y-1)**3 - x*x*y**3) <= 0).astype(np.float32))
    return execution, layer


def drive(execution, frame):
    angle = math.radians(40)*min(frame/(3*execution.config.control_hz), 1.)
    execution.robots.set_actuator_controls('rig', {'tilt': angle})
    execution.step()


def record(out):
    from PIL import Image
    from ars.world.render.nyx.renderer import NyxStreamRenderer
    import av

    out.mkdir(parents=True, exist_ok=True)
    e, layer = cup('cuda:0', out/'cache')
    camera = np.eye(4)
    camera[:3, 3] = [.085, -.15, .235]
    forward = np.array([0., 0., .095])-camera[:3, 3]
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    camera[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    view = dict(width=480, height=360, intrinsics=dict(fx=590., fy=590., cx=239.5, cy=179.5),
                world_from_optical=camera, options=dict(spp=8, denoise=True))
    renderer = NyxStreamRenderer(e, out/'nyx', id='nyx_fast', mode='FastPathTracer', anti_aliasing='MSAA_2X')
    sheet = Image.new('RGB', (480*3, 360))
    try:
        with av.open(str(out/'tilt.mp4'), 'w') as video:
            stream = video.add_stream('libx264', rate=15)
            stream.width, stream.height, stream.pix_fmt = 480, 360, 'yuv420p'
            for frame in range(241):
                drive(e, frame)
                if frame % 2:
                    continue
                rgb = renderer.capture(e.state_0, view)[0]['color'][:, :, :3]
                if frame in (0, 90, 240):
                    sheet.paste(Image.fromarray(rgb), ((0,90,240).index(frame)*480, 0))
                    print(frame, layer.snapshot(), flush=True)
                for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')):
                    video.mux(pkt)
            for pkt in stream.encode():
                video.mux(pkt)
        sheet.save(out/'tilt-sheet.png')
    finally:
        renderer.close()
        e.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    record(parser.parse_args().output)
