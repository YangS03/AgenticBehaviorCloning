# SPDX-License-Identifier: Apache-2.0
"""``background`` of ``task.randomization.render``: where a camera ray hits no shape (or hits one of the
``background.shapes``, e.g. the ground plane), the image shows an environment map (content/environments,
equirectangular Radiance .hdr) in that ray's world direction, tone-mapped to sRGB.

The maps are decoded once (``read_hdr``: the new-style run-length Radiance format the Poly Haven files use, no extra
dependency), averaged down and stacked into one device atlas; ``Backgrounds.composite`` writes the environment into a
BatchedCamera's colour buffer in place (one Warp kernel) for the environment drawn per world at reset (or none, with
1 - probability).
"""
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp


@wp.func
def _atlas(atlas: wp.array3d(dtype=wp.float32), row: int, x: int, y: int):
    width = atlas.shape[1]
    i = ((x % width) + width) % width
    return wp.vec3f(atlas[row + y, i, 0], atlas[row + y, i, 1], atlas[row + y, i, 2])


@wp.kernel
def _composite(color: wp.array3d(dtype=wp.uint32), seg: wp.array3d(dtype=wp.uint32), replace: wp.array(dtype=wp.int32),
               environment: wp.array(dtype=wp.int32), views: wp.array(dtype=wp.transformf),
               pinhole: wp.array(dtype=wp.vec4f), atlas: wp.array3d(dtype=wp.float32), map_height: int):
    w, y, x = wp.tid()
    e = environment[w]
    if e < 0:
        return
    s = seg[w, y, x]
    if s != wp.uint32(0xFFFFFFFF):  # a hit: only shapes listed in background.shapes are replaced
        if int(s) >= replace.shape[0]:
            return
        if replace[int(s)] == 0:
            return
    p = pinhole[w]
    u = (float(x) + .5) / float(color.shape[2])
    v = (float(y) + .5) / float(color.shape[1])
    local = wp.normalize(wp.vec3f((u - .5) * p[0] + p[2], (.5 - v) * p[1] + p[3], -1.))  # Newton right/up/back
    d = wp.quat_rotate(wp.transform_get_rotation(views[w]), local)
    width = atlas.shape[1]
    # equirectangular, +Z up, longitude from +X; pixel centres at half-integers
    fx = (wp.atan2(d[1], d[0]) / 3.14159265 + 1.) * .5 * float(width) - .5
    fy = wp.clamp((.5 - wp.asin(wp.clamp(d[2], -1., 1.)) / 3.14159265) * float(map_height) - .5, 0.,
                  float(map_height - 1))
    x0, y0 = wp.floor(fx), wp.floor(fy)
    ax, ay = fx - x0, fy - y0
    i, j = int(x0), int(y0)
    j1 = wp.min(j + 1, map_height - 1)
    row = e * map_height
    c = (_atlas(atlas, row, i, j) * (1. - ax) + _atlas(atlas, row, i + 1, j) * ax) * (1. - ay) +         (_atlas(atlas, row, i, j1) * (1. - ax) + _atlas(atlas, row, i + 1, j1) * ax) * ay
    r = wp.uint32(int(wp.clamp(c[0], 0., 1.) * 255. + .5))
    g = wp.uint32(int(wp.clamp(c[1], 0., 1.) * 255. + .5))
    b = wp.uint32(int(wp.clamp(c[2], 0., 1.) * 255. + .5))
    color[w, y, x] = r | (g << wp.uint32(8)) | (b << wp.uint32(16)) | wp.uint32(0xFF000000)


def read_hdr(path):
    """float32 (height, width, 3) linear radiance of a Radiance RGBE .hdr file (new-style RLE or flat scanlines)."""
    data = Path(path).read_bytes()
    end = data.index(b'\n\n') + 2
    size_end = data.index(b'\n', end)
    fields = data[end:size_end].split()
    if fields[0] != b'-Y' or fields[2] != b'+X':
        raise ValueError(f'{path}: only -Y H +X W orientation is supported')
    height, width = int(fields[1]), int(fields[3])
    buffer, pos = np.frombuffer(data, np.uint8), size_end + 1
    out = np.empty((height, width, 4), np.uint8)
    for y in range(height):
        if buffer[pos] == 2 and buffer[pos + 1] == 2 and (int(buffer[pos + 2]) << 8 | int(buffer[pos + 3])) == width:
            pos += 4
            for c in range(4):
                x, row = 0, out[y, :, c]
                while x < width:
                    count = int(buffer[pos])
                    if count > 128:
                        count -= 128
                        row[x:x + count] = buffer[pos + 1]
                        pos += 2
                    else:
                        row[x:x + count] = buffer[pos + 1:pos + 1 + count]
                        pos += 1 + count
                    x += count
        else:
            out[y] = buffer[pos:pos + width * 4].reshape(width, 4)
            pos += width * 4
    scale = np.where(out[..., 3] > 0, np.ldexp(1., out[..., 3].astype(np.int32) - 136), 0.).astype(np.float32)
    return out[..., :3].astype(np.float32) * scale[..., None]


def _tone_map(radiance):
    """Reinhard on a map scaled to mean luminance 0.18, then sRGB encoding: float (h, w, 3) in [0, 1]."""
    luminance = radiance @ np.array([.2126, .7152, .0722], np.float32)
    x = radiance * (.18 / max(float(luminance.mean()), 1e-6))
    x = x / (1. + x)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - .055).clip(0., 1.)


def load_environments(root, ids, size=(256, 128)):
    """Atlas (len * h, w, 3) float32 of the tone-mapped environments ``ids`` ('all' = every one in index.json)."""
    index = json.loads((Path(root) / 'index.json').read_text(encoding='utf-8'))
    rows = {e['id']: e for e in index['environments']}
    chosen = list(rows) if ids == 'all' else list(ids)
    unknown = [i for i in chosen if i not in rows]
    if unknown:
        raise ValueError(f'render.background.environments: unknown ids {unknown}')
    width, height = size
    maps = []
    for environment in chosen:
        radiance = read_hdr(Path(root) / rows[environment]['file'])
        h, w = radiance.shape[:2]
        small = radiance[:h - h % height, :w - w % width].reshape(height, h // height, width, w // width, 3).mean((1, 3))
        maps.append(_tone_map(small))
    return chosen, np.concatenate(maps, 0).astype(np.float32)


class Backgrounds:
    """Per-world environment draws and the composite into a camera's colour buffer."""

    def __init__(self, spec, root, worlds, generator, device, index=None):
        """``index``: the cameras' SceneIndex, to resolve ``spec['shapes']`` (shapes shown as background)."""
        from ars.app.learning.render_randomization.scene import _matches
        self.spec, self.generator, self.device = spec, generator, torch.device(device)
        self.ids, atlas = load_environments(root, spec['environments'])
        self.map_height = atlas.shape[0] // len(self.ids)
        self.atlas = wp.array(atlas, dtype=wp.float32, device=str(device))
        replace = np.zeros(max(len(index.shape_label) if index is not None else 0, 1), np.int32)
        if spec.get('shapes'):
            replace[_matches(index, spec['shapes'], 'render.background.shapes')] = 1
        self.replace = wp.array(replace, dtype=wp.int32, device=str(device))
        self.environment = torch.full((worlds,), -1, dtype=torch.int32, device=device)  # -1 = none shown

    def reset_where(self, mask):
        n = len(self.environment)
        index = torch.randint(len(self.ids), (n,), generator=self.generator, device=self.device, dtype=torch.int32)
        shown = torch.rand(n, generator=self.generator, device=self.device) < self.spec['probability']
        self.environment.copy_(torch.where(mask, torch.where(shown, index, -1), self.environment))

    def composite(self, camera):
        """Environment colour into the empty (and replaced-shape) pixels of the worlds that show one, in place in
        ``camera.color_buffer`` (a BatchedCamera rendered with ``segment``)."""
        color = camera.color_buffer
        wp.launch(_composite, dim=color.shape, device=str(color.device),
                  inputs=[color, camera.seg_buffer, self.replace, wp.from_torch(self.environment, dtype=wp.int32),
                          camera.view_buffer, camera.pinhole_buffer, self.atlas, self.map_height])
