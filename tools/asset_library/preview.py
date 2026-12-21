"""Render six views of a normalized GLB and label the contact sheet."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TILE = 256
VIEWS = [('Front', (0, -1, 0)), ('Back', (0, 1, 0)), ('Left', (-1, 0, 0)),
         ('Right', (1, 0, 0)), ('Top', (0, 0, 1)), ('Three-quarter', (1.25, -1.9, 1.2))]


def tiles(source, folder, device):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    corners = [obj.matrix_world @ Vector(p) for obj in scene.objects if obj.type == 'MESH' for p in obj.bound_box]
    low = Vector(tuple(min(p[i] for p in corners) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in corners) for i in range(3)))
    center = (low + high) / 2
    extent = high - low
    radius = extent.length
    world = bpy.data.worlds.new('Studio')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (.24, .27, .31, 1)
    scene.world = world
    for direction, power in [((1, -1, 2), 3.), ((-1, .4, 1), 1.5)]:
        bpy.ops.object.light_add(type='SUN')
        light = bpy.context.object
        light.rotation_euler = (-Vector(direction)).to_track_quat('-Z', 'Y').to_euler()
        light.data.energy = power
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = 'ORTHO'
    camera.data.clip_start = max(radius / 1000, .000001)
    camera.data.clip_end = max(radius * 10, 1)
    scene.camera = camera
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 6
    if device == 'GPU':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.refresh_devices()
        for item in prefs.devices:
            item.use = item.type == 'CUDA'
        if not any(item.use for item in prefs.devices):
            raise RuntimeError('No assigned Cycles CUDA device')
    scene.cycles.device = device
    scene.render.resolution_x = scene.render.resolution_y = TILE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    # Reserve space for the labels and keep a common scale across views.
    camera.data.ortho_scale = radius * 1.28
    for name, axis in VIEWS:
        direction = Vector(axis).normalized()
        camera.location = center + direction * radius * 2
        camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler() if name != 'Top' else (0, 0, 0)
        scene.render.filepath = str(folder / (name + '.png'))
        bpy.ops.render.render(write_still=True)
    (folder / 'size.json').write_text(json.dumps(list(extent)))


def sheet(source, blender, device='CPU', target=None, timeout=None):
    from PIL import Image, ImageDraw, PngImagePlugin

    source = Path(source).resolve()
    target = Path(target) if target else source.with_name('six-views.png')
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if target.is_file():
        with Image.open(target) as previous:
            if previous.info.get('glb_sha256') == digest:
                return target
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        threads = os.environ.get('ARS_BLENDER_THREADS')
        thread_args = ['-t', threads] if threads else []
        subprocess.run([str(blender), '-b', '--factory-startup', '-noaudio', '--disable-autoexec',
                        *thread_args, '--python-exit-code', '1', '--python', str(Path(__file__).resolve()),
                        '--', str(source), str(folder), device], check=True, timeout=timeout, stdout=subprocess.DEVNULL)
        size = ' x '.join(f'{v:.3g}' for v in json.loads((folder / 'size.json').read_text())) + ' m'
        canvas = Image.new('RGB', (3*TILE, 2*TILE))
        draw = ImageDraw.Draw(canvas)
        for i, (name, _) in enumerate(VIEWS):
            x, y = i % 3 * TILE, i // 3 * TILE
            with Image.open(folder / (name + '.png')) as tile:
                canvas.paste(tile.convert('RGB'), (x, y))
            draw.rectangle((x, y, x+TILE-1, y+18), fill='#202329')
            draw.text((x+6, y+2), name+'   Up +Z / Front -Y', fill='white')
            draw.rectangle((x, y+TILE-18, x+TILE-1, y+TILE-1), fill='#202329')
            draw.text((x+6, y+TILE-16), 'XYZ  '+size, fill='white')
        meta = PngImagePlugin.PngInfo()
        meta.add_text('glb_sha256', digest)
        meta.add_text('views', ','.join(name for name, _ in VIEWS))
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.png', delete=False) as f:
            canvas.save(f, format='PNG', pnginfo=meta)
        os.chmod(f.name, 0o644)
        os.replace(f.name, target)
    return target


if __name__ == '__main__':
    if '--' in sys.argv:
        src, folder, device = sys.argv[sys.argv.index('--')+1:]
        tiles(Path(src), Path(folder), device)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('glb', type=Path)
        parser.add_argument('--blender', required=True)
        parser.add_argument('--device', choices=['CPU','GPU'], default='CPU')
        parser.add_argument('--out', type=Path)
        args = parser.parse_args()
        print(sheet(args.glb, args.blender, args.device, args.out))
