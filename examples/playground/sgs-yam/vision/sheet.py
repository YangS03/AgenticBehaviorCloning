# SPDX-License-Identifier: Apache-2.0
"""Contact sheets of the randomised camera images: one PNG per camera and size with ``--worlds`` tiles (one per
world, fresh draws), plus sheet-dr<on|off>.json with the look_at acceptance rate (fraction of drawn third-camera candidates
that framed the baseplate: all four corners inside, three near an edge) and the fallback count. With
``--trajectory`` (an ars.trajectory.v1 directory of the same task) world ``i`` shows the recorded state at ``i / worlds``
of the episode (approach, grasp, carry, insert), else every world shows the start state after ``--settle`` steps.

    python examples/playground/sgs-yam/vision/sheet.py <task.json> <cache> <out> [--worlds 24] [--sizes 224x126 848x480]
        [--trajectory <runs/.../trajectories/trial-0>]
"""
import argparse
import json
import math
from pathlib import Path

import zipfile
import io

import numpy as np
from PIL import Image

from rig import build, reset_all


def tile(images, columns):
    n, h, w = images.shape[:3]
    rows = math.ceil(n / columns)
    sheet = np.full((rows * (h + 2), columns * (w + 2), 3), 255, np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, columns)
        sheet[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = image
    return sheet


def recorded_states(directory, count):
    """(body names, body_q (count, bodies, 7)) at ``count`` evenly spaced samples of a recorded trajectory."""
    with zipfile.ZipFile(Path(directory) / 'samples.npz') as archive:
        keys = json.loads(archive.read('header.json'))['keys']
        names = json.loads(archive.read(f'{keys.index("body_names")}.json'))[0][1]
        body_q = np.lib.format.read_array(io.BytesIO(archive.read(f'{keys.index("body_q")}.npy')))
    picks = np.linspace(0, len(body_q) - 1, count).round().astype(int)
    return names, body_q[picks]


def write_states(execution, names, body_q):
    """World ``w`` takes ``body_q[w]`` (bodies matched by label; bodies the recording lacks keep their pose)."""
    import torch
    model = execution.model
    labels, worlds = list(model.body_label), model.body_world.numpy()
    q = execution.state_0.body_q.numpy()
    for w in range(len(body_q)):
        slot = {labels[i]: i for i in np.flatnonzero(worlds == w)}
        for j, name in enumerate(names):
            if name in slot:
                q[slot[name]] = body_q[w, j]
    execution.state_0.body_q.assign(q.astype(np.float32))
    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task'), p.add_argument('cache'), p.add_argument('out')
    p.add_argument('--worlds', type=int, default=24)
    p.add_argument('--sizes', nargs='+', default=['224x126', '848x480'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dr', choices=('on', 'off'), default='on')
    p.add_argument('--settle', type=int, default=20, help='physics steps before the capture')
    p.add_argument('--trajectory', help='recorded trajectory directory: world i shows its state at i / worlds')
    p.add_argument('--show-collision', action='store_true',
                   help='debug overlay: also draw every collider (never use these images for training)')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for size in a.sizes:
        w, h = (int(v) for v in size.split('x'))
        fleet, cameras = build(a.task, a.worlds, a.cache, size=(w, h), dr=a.dr == 'on', seed=a.seed,
                               show_collision=a.show_collision)
        if a.trajectory:
            write_states(fleet.execution, *recorded_states(a.trajectory, a.worlds))
        else:
            fleet.execution.step(a.settle)
        reset_all(fleet, cameras)
        images = cameras.capture()
        for field, frames in images.items():
            name = f'{field.split(".")[1]}-{size}-dr{a.dr}.png'
            Image.fromarray(tile(frames.cpu().numpy(), 6)).save(out / name)
        report[size] = cameras.stats()
        print(size, report[size], flush=True)
        cameras.close()
        fleet.close()
    (out / f'sheet-dr{a.dr}.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
