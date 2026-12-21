"""Build, run and render one special-objects example.

    python special_objects.py <example> [--out DIR] [--device cuda:0] [--no-video]

Copies `<example>/` outside the checkout, turns every `*.xml` there (plus the shared `pusher.xml`, and the model's
look from `meshes/<xml stem>/` when there is one) into a pinned Git source and v2 object packs, resolves `scene.json`,
then plays `interaction.json` (drive-target keyframes for the pusher, linearly interpolated) through the ordinary
Execution with the scene's behaviour script, writes `run/episode-samples.npz` and renders it with `ars video`. Prints
one JSON line with paths and timings.
The pusher touches objects only through contact; nothing is welded to it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def build(example, out):
    shutil.copytree(HERE / example, out, ignore=shutil.ignore_patterns('*.md', 'capabilities.json'))
    source = out / 'source'
    for xml in [*sorted(out.glob('*.xml')), HERE / 'pusher.xml']:
        (source / xml.stem).mkdir(parents=True)
        shutil.copy(xml, source / xml.stem / xml.name)
        if (out / 'meshes' / xml.stem).is_dir():  # the model's look, next to it (its <compiler meshdir="meshes"/>)
            shutil.copytree(out / 'meshes' / xml.stem, source / xml.stem / 'meshes')
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-c', 'core.longpaths=true', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', example]):
        subprocess.run([*git, *args], check=True)
    for model in (p.name for p in source.iterdir() if p.is_dir() and p.name != '.git'):
        folder = out / 'packs' / model
        folder.mkdir(parents=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        manifest = dict(schema_version=2, id=model.replace('_', '-'), source='special-objects-example', entry=f'{model}/{model}.xml',
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    scene = json.loads((out / 'scene.json').read_text(encoding='utf-8'))
    for item in scene['objects']:
        item['pack_sha256'] = hashlib.sha256((out / item['pack']).read_bytes()).hexdigest()
    view = json.loads((out / 'interaction.json').read_text(encoding='utf-8'))['view']
    scene['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
        id='closeup', model='pinhole', width=640, height=480, intrinsics=dict(fx=600, fy=600, cx=319.5, cy=239.5),
        mount=dict(kind='world', position=view['eye'], quaternion=look_at(view['eye'], view['target'])))])
    (out / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    return out / 'scene.json'


def look_at(eye, target):
    """xyzw quaternion of an optical camera (x right, y down, z forward) at eye looking at target, world Z up."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1)); right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward))).as_quat().tolist()


def keyframes(interaction, t):
    keys = interaction['keys']
    if t <= keys[0][0]:return keys[0][1]
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            w = (t - t0) / (t1 - t0) if t1 > t0 else 1.
            return {k: a[k] + w * (b[k] - a[k]) for k in a}
    return keys[-1][1]


def run(scene, device, every):
    from ars.base.records.artifacts import RunContext
    from ars.base.contracts.scene.rules import resolve
    from ars.base.records.samples import write_samples
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    config, _ = load_project(scene)
    interaction = json.loads((scene.parent / 'interaction.json').read_text(encoding='utf-8'))
    ctx = RunContext.create(task_id='special-objects', candidate_commit='0' * 40)
    clock = time.perf_counter()
    e = compile_scene(config, device=device, use_cuda_graph=device != 'cpu', cache=ctx.cache)
    compile_s = time.perf_counter() - clock
    start = e.model.joint_target_q_start.numpy()
    index = {name: int(start[resolve(e.model.joint_label, name)]) for name in interaction['keys'][0][1]}
    samples, steps = [e.snapshot()], round(interaction['duration'] * config.control_hz)
    clock = time.perf_counter()
    for step in range(steps):
        targets = e.control.joint_target_q.numpy()
        for name, value in keyframes(interaction, (step + 1) / config.control_hz).items():targets[index[name]] = value
        e.control.joint_target_q.assign(targets)
        e.step(1)
        if (step + 1) % every == 0:samples.append(e.snapshot())
    step_ms = (time.perf_counter() - clock) / steps * 1e3
    timing = dict(compile_s=compile_s, step_ms_with_io=step_ms, steps=steps)
    if config.cuts_topology and hasattr(e, 'rebuild_seconds'):  # cable cutting: one model rebuild per cut
        timing['rebuild_s'] = [round(s, 3) for s in e.rebuild_seconds]
    (scene.parent / 'run').mkdir(exist_ok=True)
    path = scene.parent / 'run' / 'episode-samples.npz'
    write_samples(path, samples)
    e.close()
    return path, samples[-1], timing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('example')
    parser.add_argument('--out', type=Path, default=Path(os.environ.get('ARS_DATA_ROOT', Path.home() / '.cache')) / 'special-objects')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--every', type=int, default=2, help='keep every n-th control step in the samples')
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve() / f'{args.example}-{time.strftime("%Y%m%dT%H%M%S")}'
    if out.is_relative_to(HERE.parents[2]):parser.error('--out must be outside the checkout')
    scene = build(args.example, out)
    samples, last, timing = run(scene, args.device, args.every)
    result = dict(example=args.example, folder=str(out), samples=str(samples), object_states=last.get('object_states'), **timing)
    if not args.no_video:
        video = out / f'{args.example}.mp4'
        subprocess.run([sys.executable, '-m', 'ars', 'video', str(samples), '--scene', str(scene), '--out', str(video),
                        '--camera', 'closeup', '--height', '480', '--device', args.device], check=True)
        result['video'] = str(video)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
