"""Close the two opposed jaws over a fixed interval."""
from pathlib import Path
from ars.base.project.loading import load_project


PINCH_SECONDS = 32 / 60


def scene():
    config, _ = load_project(Path(__file__).with_name('scene.json'))
    return config


def pinch(execution, step):
    travel = .013 * min(1., (step + 1) / execution.config.control_hz / PINCH_SECONDS)
    execution.robots.set_actuator_controls('jaw', dict(left=travel, right=travel))
    execution.step()


def record(output):
    import av
    import os
    import numpy as np
    from PIL import Image, ImageDraw
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import renderers
    from ars.world.scene.compiler import compile_scene

    output.mkdir(parents=True, exist_ok=True)
    e = compile_scene(scene(), device='cuda:0', use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
    renderer = renderers(os.environ)['nyx_fast'].create(e, output.parent/'nyx')
    w, h = 480, 384
    view = dict(width=w, height=h, intrinsics=dict(fx=530, fy=530, cx=(w-1)/2, cy=(h-1)/2),
                world_from_optical=look_at_matrix((.055, -.17, .12), (0, 0, .105)).tolist(),
                options=dict(spp=8, denoise=True))
    sheet = Image.new('RGB', (2*w, 2*h))
    try:
        with av.open(str(output/'pinch.mp4'), 'w') as movie:
            hz = e.config.control_hz
            steps = round(PINCH_SECONDS * hz)
            samples = (0, steps//2 - 1, 3*steps//4 - 1, steps - 1)
            stream = movie.add_stream('libx264', rate=hz//2)
            stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
            for i in range(steps):
                pinch(e, i)
                with e.read_state() as state:
                    image = renderer.capture(state, view)[0]['color']
                rgb = np.asarray(image.cpu() if hasattr(image, 'cpu') else image)[..., :3]
                if rgb.dtype != np.uint8:
                    rgb = (np.clip(rgb, 0, 1)*255).astype(np.uint8)
                frame = Image.fromarray(rgb)
                dose = e.snapshot()['particle_regions']['dose']['emitter']['emitted_ml']
                draw = ImageDraw.Draw(frame)
                draw.rectangle((6, 6, 158, 30), fill='#202731')
                draw.text((12, 12), f'{(i+1)/hz:.3f} s   {dose:.3f} mL out', fill='white')
                for packet in stream.encode(av.VideoFrame.from_image(frame)):
                    movie.mux(packet)
                if i in samples:
                    k = samples.index(i)
                    sheet.paste(frame, (w*(k%2), h*(k//2)))
            for packet in stream.encode():
                movie.mux(packet)
        sheet.save(output/'pinch-sheet.jpg', quality=92)
    finally:
        renderer.close()
        e.close()


if __name__ == '__main__':
    import sys
    record(Path(sys.argv[1]))
