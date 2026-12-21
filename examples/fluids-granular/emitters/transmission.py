"""Fixed-camera Nyx comparison on the valve rig. Each measurement is one synchronized camera batch."""
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image

from ars.base.project.loading import load_project
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene
from run import drive


def render(execution, folder, scene, enabled, height, count, frames):
    spec = renderers()['nyx_fast']
    renderer = spec.create(execution, folder)
    glass = dict(shapes='*/glass/*_11', transmission=1., ior=1.48, roughness=.045,
                 attenuation_color=(.83, .96, .99), attenuation_distance=.045)
    materials = [glass]
    if scene == 'water':
        renderer.shapes = tuple(s for s in renderer.shapes if '/glass/' not in s.label)
        materials = []
    if scene == 'three':
        materials.append(dict(glass, shapes='*/glass/*_12', ior=1.4, roughness=.15))
    renderer.appearance = dict(materials=materials)
    width = height*16//9
    views = [dict(width=width, height=height, fx=1.6*height, fy=1.6*height, cx=(width-1)/2, cy=(height-1)/2,
                  world_from_optical=look_at_matrix((x, -.28, .2), (0., 0., .1)),
                  options=spec.resolve_options(dict(transmission=enabled))) for x in (.08, -.12, .23, -.25)[:count]]
    try:
        with execution.read_state() as state:
            for _ in range(3):
                renderer.render(state, views, {'color'})
            if frames > 1:
                begin = perf_counter()
            for _ in range(frames):
                images = renderer.render(state, views, {'color'})
            if frames > 1:
                elapsed = perf_counter()-begin
        if frames > 1:
            print(scene, height, count, enabled, round(1000*elapsed/frames, 2), 'ms/batch')
        Image.fromarray(images[0]['color']).save(folder/f'{scene}-{height}-{count}-{enabled}.png')
    finally:
        renderer.close()


if __name__ == '__main__':
    path, scene, mode, height, cameras, frames = sys.argv[1:]
    folder = Path(path)
    config, _ = load_project(Path(__file__).parent/'tap'/'scene.json')
    execution = compile_scene(config, device='cuda:0', use_cuda_graph=True, cache=folder)
    try:
        if scene != 'glass':
            for i in range(120):
                drive(execution, 'tap', i)
        render(execution, folder, scene, mode == 'on', int(height), int(cameras), int(frames))
    finally:
        execution.close()
