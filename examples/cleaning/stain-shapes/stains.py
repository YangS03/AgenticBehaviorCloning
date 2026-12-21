"""Stain-shape test points (capability 3.1.1) on the panda-wipe panel: read or draw the test points through the shared
tree core, turn each into a shape mask with ars.world.physics.effects.common.wiping.stain_shapes, render its start state with Nyx (`ars video`),
and with --wipe let the Panda wipe one of them. See README.md."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WIPE = ROOT / 'examples' / 'cleaning' / 'panda-wipe'
TREE = ROOT / 'content' / 'capabilities'
LEAF = '3.1.1'
SIZE = (640, 360)


def test_points(draw=0, seed=0):
    """[(id, title, params)] of the stain test points: all of them in tree order, or `draw` drawn (balanced)."""
    from ars.agent_workflows_verified.knowledge import index as ix
    with ix.open_index(TREE) as idx:
        if draw:  # the group test points carry no params: draw more, keep the first `draw` variants
            ids = [h['id'] for h in ix.sample(idx, count=200, under=LEAF, kinds=['testpoint'], seed=seed,
                                               weight='balanced')[0]]
        else:
            ids, todo = [], [LEAF]
            while todo:
                rows = ix.browse(idx, todo.pop(0), limit=200)['rows']
                ids += [r['id'] for r in rows]
                todo = [r['id'] for r in rows if r['children']] + todo
            ids.sort(key=lambda i: [int(p) for p in i.split('.')])
        nodes = [ix.get(idx, i) for i in ids]
    rows = [(n['id'], n['title'], n['params']) for n in nodes if 'params' in n]
    return rows[:draw] if draw else rows


def scene_for(mask, size=SIZE, third_party=None):
    """The panda-wipe scene with only the panel stained by `mask` and its camera at `size` (paths made absolute;
    `third_party` replaces this checkout's third_party/ for model sources, e.g. in a worktree without submodules)."""
    scene = json.loads((WIPE / 'scene.json').read_text(encoding='utf-8'))
    for row in [*scene['robots'], *scene['objects']]:
        for key in ('pack', 'source_root'):
            path = (WIPE / row[key]).resolve()
            if third_party and path.is_relative_to(ROOT / 'third_party'):
                path = Path(third_party) / path.relative_to(ROOT / 'third_party')
            row[key] = str(path)
    scene['contaminated_surfaces'] = [dict(s, mask=mask) for s in scene['contaminated_surfaces'] if s['name'] == 'panel']
    for camera in scene['camera_rig']['cameras']:
        scale = size[0] / camera['width']
        camera.update(width=size[0], height=size[1])
        camera['intrinsics'] = {'fx': camera['intrinsics']['fx'] * scale, 'fy': camera['intrinsics']['fy'] * scale,
                                'cx': size[0] / 2, 'cy': size[1] / 2}
    return scene


def panel_bounds():
    """The panel's stain region on its top plane: [[u0, v0], [u1, v1]] in panel-local metres."""
    scene = json.loads((WIPE / 'scene.json').read_text(encoding='utf-8'))
    lo, hi = next(s for s in scene['contaminated_surfaces'] if s['name'] == 'panel')['region']
    return [lo[:2], hi[:2]]


def ars(*args):
    subprocess.run([sys.executable, '-m', 'ars', *args], check=True, cwd=ROOT)


def main():
    from ars.world.physics.effects.common.wiping import stain_shapes
    from ars.world.physics.effects.common.wiping.contamination import ATLAS_TEXEL_MAX, texel_atlas
    from ars.world.assets.geometry.tessellate import tessellate
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draw', type=int, default=0, help='draw this many test points (default: every one)')
    p.add_argument('--seed', type=int, default=0, help='seed of the draw and of each shape')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--wipe', help='also record the Panda wiping the panel stained by this test point id')
    p.add_argument('--video', type=Path, help='slideshow of the stills (mp4, 640x360)')
    p.add_argument('--speed', type=float, default=1., help='recorded seconds per video second of the wipe video')
    p.add_argument('--third-party', type=Path, help='checkout of third_party/ to load models from (default: this one)')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bounds, rows = panel_bounds(), []
    for node_id, title, params in test_points(args.draw, args.seed):
        mask = stain_shapes.sample(params, bounds, seed=args.seed)
        folder = args.out / node_id
        folder.mkdir(parents=True, exist_ok=True)
        scene = scene_for(mask, third_party=args.third_party)
        (folder / 'scene.json').write_text(json.dumps(scene, indent=1), encoding='utf-8')
        ars('video', '--scene', str(folder / 'scene.json'), '--camera', 'work_surface', '--still', '0', '--no-video',
            '--device', args.device, '--out', str(folder / 'start'))  # --out is a file prefix
        panel = next(s for s in scene['statics'] if s['name'] == 'panel')
        atlas = texel_atlas(*tessellate('BOX', panel['half_extents']), texel=min(ATLAS_TEXEL_MAX, stain_shapes.texel_size(mask)))
        region = scene['contaminated_surfaces'][0]['region']
        rows.append({'id': node_id, 'title': title, 'mask': mask,
                     'coverage_m2': stain_shapes.coverage(mask, atlas, region),
                     'still': sorted(str(p) for p in folder.glob('*.png'))})
        print(node_id, title['en'], rows[-1]['coverage_m2'])
    (args.out / 'stains.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    if args.video:
        slideshow(rows, args.video)
    if args.wipe:
        wipe(args, bounds)


def slideshow(rows, path, seconds=9.6, fps=10):
    """One still per test point with its title, at most `seconds` long."""
    import numpy as np
    from PIL import Image, ImageDraw
    from ars.base.project.media import Video
    video, each = Video(path, SIZE, fps), max(1, int(seconds * fps / max(1, len(rows))))
    for row in rows:
        image = Image.open(row['still'][0]).convert('RGB').resize(SIZE)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, SIZE[0], 26), fill=(0, 0, 0))
        draw.text((8, 6), f"{row['id']}  {row['title']['en']}  (cover {row['coverage_m2']:.5f} m2)", fill=(255, 255, 255))
        for _ in range(each):
            video.write(np.asarray(image))
    video.close()


def wipe(args, bounds):
    """Record the Panda wiping the panel stained by test point `args.wipe` (panda-wipe/wipe.py, panel only)."""
    sys.path.insert(0, str(WIPE))
    from wipe import wipe as run_wipe
    from ars.base.contracts.physics.effects import effect
    from ars.base.records.samples import write_samples
    from ars.world.physics.effects.common.wiping import stain_shapes
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    params = next(p for i, _, p in test_points() if i == args.wipe)
    folder = args.out / f'wipe-{args.wipe}'
    folder.mkdir(parents=True, exist_ok=True)
    scene = folder / 'scene.json'
    scene.write_text(json.dumps(scene_for(stain_shapes.sample(params, bounds, seed=args.seed), third_party=args.third_party),
                                indent=1), encoding='utf-8')
    config, _ = load_project(scene)
    execution = compile_scene(config, device=args.device, use_cuda_graph=False, cache=folder / 'cache')
    try:
        samples = [execution.snapshot()]
        run_wipe(execution, panel_only=True, samples=samples)
        write_samples(folder / 'samples.npz', samples)
        print(effect(execution, 'wiping').read())
    finally:
        execution.close()
    ars('video', str(folder / 'samples.npz'), '--scene', str(scene), '--camera', 'work_surface', '--device',
        args.device, '--width', str(SIZE[0]), '--height', str(SIZE[1]), '--speed', str(args.speed), '--out', str(folder / 'wipe.mp4'))


if __name__ == '__main__':
    main()
