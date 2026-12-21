# SPDX-License-Identifier: Apache-2.0
"""Per-world scene appearance of ``task.randomization.render``: shape colours, table textures, render-only
distractors and grouped lighting, written into ``world.render.newton_warp.batched.BatchedCamera`` tensors.

One ``SceneAppearance`` serves every camera of a task, so a world looks the same from each of them. Draws happen at
``reset_where`` (the episode's worlds) and, for lighting, round robin over groups in ``advance``.
"""
from fnmatch import fnmatch
import math
from pathlib import Path

import numpy as np
import torch


def _matches(index, patterns, where):
    """Shape indices whose label, or whose body's label, matches one of ``patterns`` (``index``: a SceneIndex)."""
    names = [(label, index.body_label[b] if b >= 0 else '') for label, b in zip(index.shape_label, index.shape_body)]
    found = [i for i, pair in enumerate(names) if any(fnmatch(n, p) for n in pair for p in patterns)]
    if not found:
        raise ValueError(f'{where}: no shape or body label matches {patterns}')
    return found


def _hsv_jitter(rgb, amount, generator):
    """``rgb`` (n, 3) sRGB in [0, 1] with hue, saturation, value moved by up to +- ``amount`` (3,) (hue in turns)."""
    amount = torch.as_tensor(amount, dtype=rgb.dtype, device=rgb.device).expand(3)
    if not bool((amount > 0).any()):
        return rgb
    r, g, b = rgb.unbind(1)
    high, low = rgb.max(1).values, rgb.min(1).values
    span = (high - low).clamp_min(1e-6)
    hue = torch.where(high == r, ((g - b) / span) % 6, torch.where(high == g, (b - r) / span + 2, (r - g) / span + 4)) / 6
    hue = torch.where(high == low, torch.zeros_like(hue), hue)
    sat = torch.where(high > 0, (high - low) / high.clamp_min(1e-6), torch.zeros_like(high))
    shift = (torch.rand((len(rgb), 3), generator=generator, device=rgb.device) * 2 - 1) * amount
    hue, sat, val = (hue + shift[:, 0]) % 1., (sat * (1 + shift[:, 1])).clamp(0, 1), (high * (1 + shift[:, 2])).clamp(0, 1)
    k = torch.stack(((5 + hue * 6) % 6, (3 + hue * 6) % 6, (1 + hue * 6) % 6), 1)
    return val[:, None] - val[:, None] * sat[:, None] * torch.clamp(torch.minimum(k, 4 - k), 0, 1)


def kelvin_rgb(kelvin):
    """Linear RGB of a black body at ``kelvin`` (n,), normalised to max 1 (Tanner Helland's fit of the sRGB values)."""
    t = kelvin / 100.
    r = torch.where(t <= 66, torch.full_like(t, 255.), 329.698727446 * (t - 60).clamp_min(1e-3) ** -.1332047592)
    g = torch.where(t <= 66, 99.4708025861 * torch.log(t.clamp_min(1e-3)) - 161.1195681661,
                    288.1221695283 * (t - 60).clamp_min(1e-3) ** -.0755148492)
    b = torch.where(t >= 66, torch.full_like(t, 255.),
                    torch.where(t <= 19, torch.zeros_like(t), 138.5177312231 * torch.log((t - 10).clamp_min(1e-3)) - 305.0447927307))
    rgb = (torch.stack((r, g, b), 1).clamp(0, 255) / 255.)
    rgb = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return rgb / rgb.max(1, keepdim=True).values


# The cameras auto-expose and auto-white-balance like real ones. Light and ambient are scaled so a white surface facing
# up is at full scale (``intensity`` and ``ambient`` then set the direct-to-ambient ratio and image.exposure the
# brightness), and a light keeps AWB_RESIDUAL of its colour temperature's cast (log space): without that a 2700 K
# light tints the whole image deep orange and drives saturated albedos into per-channel clipping.
AWB_RESIDUAL = .3
LUMA = (.2126, .7152, .0722)  # Rec. 709 / sRGB luminance of linear RGB

# Natural tones (sRGB 0..1) of the procedural kinds: a texture picks one and varies it by +-12 % per channel, then its
# HSV saturation is capped at MAX_SATURATION (real tables, mats and floors are low-to-moderately saturated).
WOOD = ((.62, .45, .28), (.45, .30, .18), (.30, .19, .11), (.72, .58, .40), (.55, .33, .22))  # oak, teak, walnut, maple, cherry
LAMINATE = ((.85, .84, .80), (.72, .70, .66), (.55, .54, .52), (.80, .74, .62), (.62, .52, .40), (.35, .35, .36),
            (.90, .90, .88))  # white / grey lab benches, beige, light wood decors, dark grey
MAT = ((.12, .12, .13), (.20, .21, .22), (.14, .20, .16), (.16, .18, .24), (.30, .30, .30))  # rubber / cutting mats
CLOTH = ((.45, .45, .47), (.25, .28, .36), (.70, .64, .54), (.36, .38, .28), (.42, .26, .25), (.80, .80, .78))
CONCRETE = ((.55, .55, .53), (.66, .65, .62), (.45, .45, .44), (.60, .58, .54))  # concrete / stone / epoxy floors
MAX_SATURATION = .5
# Random-tone textures: any hue, saturation up to MAX_SATURATION, VIVID_SHARE of them up to VIVID_SATURATION.
VIVID_SHARE, VIVID_SATURATION = .15, .7


def _value_noise(rng, x, y, scale):
    """Smooth value noise with ``scale`` cells per texture side, periodic so the tiled texture has no seams."""
    grid = rng.random((scale, scale))
    gx, gy = x * scale, y * scale
    i, j = gx.astype(int) % scale, gy.astype(int) % scale
    fx, fy = gx - np.floor(gx), gy - np.floor(gy)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    i1, j1 = (i + 1) % scale, (j + 1) % scale
    top = grid[j, i] * (1 - fx) + grid[j, i1] * fx
    bottom = grid[j1, i] * (1 - fx) + grid[j1, i1] * fx
    return top * (1 - fy) + bottom * fy


def _cap_saturation(rgb, cap):
    """``rgb`` (3,) with its HSV saturation limited to ``cap`` (value and hue kept)."""
    high, low = rgb.max(), rgb.min()
    if high <= 0 or (high - low) / high <= cap:
        return rgb
    return high - (high - rgb) * cap * high / (high - low)


def _tone(rng, palette):
    rgb = np.asarray(palette[rng.integers(len(palette))]) * rng.uniform(.88, 1.12, 3)
    return _cap_saturation(rgb.clip(0, 1), MAX_SATURATION)


def _random_tone(rng):
    import colorsys
    cap = VIVID_SATURATION if rng.random() < VIVID_SHARE else MAX_SATURATION
    return np.asarray(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0., cap), rng.uniform(.2, .85)))


def procedural_textures(count, rng, random_fraction=.25, size=256):
    """``count`` RGB uint8 (size, size, 3) textures (one tile each): ``random_fraction`` of them in random tones, the
    rest cycling wood, laminate, rubber mat, cloth and concrete in natural tones. Band-limited for a renderer that
    samples without mipmaps: high-contrast structure (wood rings, planks, mat grid) has at most 6 cycles per tile and
    is smooth or a few texels wide; finer detail (grain, weave, speckle) is low contrast, so minified tiles stay free
    of moire stripes."""
    y, x = np.mgrid[0:size, 0:size] / size
    noise = lambda scale: _value_noise(rng, x, y, scale)
    randoms = int(round(count * random_fraction))
    out = []
    for k in range(count):
        kind = k % 5
        base = _random_tone(rng) if k >= count - randoms else _tone(rng, (WOOD, LAMINATE, MAT, CLOTH, CONCRETE)[kind])
        if kind == 0:  # wood: a few warped rings, fine grain
            other = base * rng.uniform(.7, .85)
            rings = rng.integers(2, 6)
            t = .5 + .4 * np.sin((x * rings + noise(4) * 1.5) * 2 * np.pi) + (noise(32) - .5) * .2
        elif kind == 1:  # laminate / bench top: planks or panels, faint mottling
            other = base * rng.uniform(.88, .97)
            plank = np.floor(y * rng.integers(1, 5))
            t = (np.sin(plank * 12.9898 + 1.) * 43758.5453 % 1) * .4 + noise(8) * .4 + noise(64) * .2
        elif kind == 2:  # mat: flat colour, faint grid lines, speckle
            other = base * rng.uniform(1.15, 1.4)
            cells = rng.integers(2, 7)
            line = lambda u: np.clip(1 - np.abs((u * cells) % 1 - .5) * 2 / .06, 0, 1)  # ~6 % of a cell, soft edges
            t = np.maximum(line(x + .5 / cells), line(y + .5 / cells)) * .5 + noise(64) * .2
        elif kind == 3:  # cloth / desk mat: low-contrast weave over soft blotches
            other = base * rng.uniform(.75, .9)
            f = rng.integers(20, 60)
            t = .5 + .08 * np.sin(x * f * 2 * np.pi) * np.sin(y * f * 2 * np.pi) + (noise(8) - .5) * .5
        else:  # concrete: blotches and speckle
            other = base * rng.uniform(.8, .92)
            t = noise(6) * .5 + noise(24) * .3 + noise(96) * .2
        image = base[None, None] * (1 - t[..., None]) + other[None, None] * t[..., None]
        out.append((image.clip(0, 1) * 255 + .5).astype(np.uint8))
    return out


def directory_textures(directory, count, rng, random_fraction=.25, size=256):
    """``count`` RGB uint8 (size, size, 3) textures: images of ``directory`` (png/jpg, sorted, drawn with
    replacement, centre-cropped square) plus ``random_fraction`` random-colour procedural ones."""
    from PIL import Image
    files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not files:
        raise ValueError(f'render.textures.directory {directory}: no png/jpg images')
    randoms = int(round(count * random_fraction))
    out = []
    for k in rng.integers(len(files), size=count - randoms):
        with Image.open(files[k]) as image:
            image = image.convert('RGB')
            side = min(image.size)
            left, top = (image.size[0] - side) // 2, (image.size[1] - side) // 2
            out.append(np.asarray(image.crop((left, top, left + side, top + side)).resize((size, size))))
    return out + procedural_textures(randoms, rng, random_fraction=1., size=size)


class SceneAppearance:
    """Draws the ``colors``, ``textures``, ``distractors`` and ``lighting`` groups of a checked render block for
    every world and writes them into every camera in ``cameras`` (BatchedCamera, all of one execution)."""

    def __init__(self, render, cameras, generator, *, seed=0, root=None):
        self.render, self.cameras, self.generator = render, list(cameras), generator
        first = self.cameras[0]
        self.worlds, self.device, index = first.worlds, first.shape_color.device, first.index
        labels, shape_body = index.shape_label, index.shape_body
        self.shape_world = torch.as_tensor(index.shape_world, device=self.device).long()
        self.nominal_color = first.shape_color.clone()
        self.nominal_transform = first.shape_transform.clone()
        self.colors = []
        for entry in render.get('colors', []):
            shapes = _matches(index, entry['shapes'], 'render.colors')
            # one draw per (world, body): shapes of one body share it; world-fixed shapes count as their own part
            parts = {}
            for s in shapes:
                parts.setdefault(int(shape_body[s]) if shape_body[s] >= 0 else -1 - s, []).append(s)
            part_of = torch.tensor([k for k, v in enumerate(parts.values()) for _ in v], dtype=torch.long,
                                   device=self.device)
            members = torch.tensor([s for v in parts.values() for s in v], dtype=torch.long, device=self.device)
            palette = torch.tensor(entry['palette'], dtype=torch.float32, device=self.device)
            self.colors.append(dict(shapes=members, part=part_of, parts=len(parts), palette=palette,
                                    jitter=entry['hsv_jitter']))
        self.textures = None
        if 'textures' in render:
            spec = render['textures']
            rng = np.random.default_rng(seed)
            if spec['directory']:
                directory = Path(spec['directory'])
                images = directory_textures(directory if directory.is_absolute() or root is None else Path(root) / directory,
                                            spec['count'], rng, spec['random_fraction'])
            else:
                images = procedural_textures(spec['count'], rng, spec['random_fraction'])
            repeats = rng.uniform(*spec['scale'], spec['count'])
            ids = [camera.add_textures(images, repeats) for camera in self.cameras]
            self.textures = dict(shapes=torch.tensor(_matches(index, spec['shapes'], 'render.textures'), dtype=torch.long,
                                                     device=self.device), ids=ids)
            for camera in self.cameras:  # the texture is the albedo: a white base colour keeps its tones
                camera.shape_color[self.textures['shapes']] = 1.
        drawn = [*self.colors, *([self.textures] if self.textures else [])]
        self.recoloured = frozenset(s for entry in drawn for s in entry['shapes'].tolist())  # shapes in a randomised colour
        self.distractors = None
        if 'distractors' in render:
            spec = render['distractors']
            shapes = _matches(index, spec['shapes'], 'render.distractors')
            moving = [labels[s] for s in shapes if shape_body[s] >= 0]
            if moving:
                raise ValueError(f'render.distractors: shapes must be world-fixed (render-only), not {moving[:3]}')
            shapes_t = torch.tensor(shapes, dtype=torch.long, device=self.device)
            per_world = [shapes_t[self.shape_world[shapes_t] == w] for w in range(self.worlds)]
            if len({len(p) for p in per_world}) > 1:
                raise ValueError('render.distractors: every world must declare the same distractor shapes')
            self.distractors = dict(shapes=torch.stack(per_world) if per_world and len(per_world[0]) else None,
                                    count=spec['count'], box=torch.tensor([spec['region']['min'], spec['region']['max']],
                                                                          device=self.device))
        self.lighting = render.get('lighting')
        self._light_step, self._next_group = 0, 0
        self.lights = None
        if self.lighting:
            groups = self.lighting['groups']
            self.light_slices = [(g * self.worlds // groups, (g + 1) * self.worlds // groups) for g in range(groups)]
            self.lights = [self._draw_light() for _ in range(groups)]

    # ---------------------------------------------------------------- draws
    def _uniform(self, low, high, shape):
        return low + (high - low) * torch.rand(shape, generator=self.generator, device=self.device)

    def _draw_light(self):
        spec = self.lighting
        u = lambda r: float(self._uniform(r[0], r[1], (1,)))
        elevation, azimuth = math.radians(u(spec['elevation_deg'])), math.radians(u(spec['azimuth_deg']))
        towards_light = (math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation))
        tint = kelvin_rgb(self._uniform(*spec['color_temperature_k'], (1,)))[0] ** AWB_RESIDUAL
        tint = tint / float(tint @ tint.new_tensor(LUMA))
        intensity, ambient = u(spec['intensity']), u(spec['ambient'])
        shadows = float(torch.rand(1, generator=self.generator, device=self.device)) < spec['shadow_probability']
        # auto exposure: a white surface facing up (direct light at no less than 30 degrees, plus sky) at full scale
        scale = 1. / (intensity * max(math.sin(elevation), .5) + ambient)
        return dict(direction=[-v for v in towards_light], color=(tint * intensity * scale).tolist(),
                    ambient=([ambient * scale] * 3, [ambient * scale * .5] * 3), shadows=shadows)

    def reset_where(self, mask):
        """New colours, textures and distractor poses for the worlds in ``mask`` (bool, worlds)."""
        for entry in self.colors:  # one draw, written to every camera
            shapes, worlds = entry['shapes'], self.shape_world[entry['shapes']].clamp_min(0)
            pick = torch.randint(len(entry['palette']), (self.worlds * entry['parts'],), generator=self.generator,
                                 device=self.device)
            rgb = _hsv_jitter(entry['palette'][pick], entry['jitter'], self.generator).view(self.worlds, entry['parts'], 3)
            value = rgb[worlds, entry['part']]
            keep = mask[worlds][:, None]
            for camera in self.cameras:
                camera.shape_color[shapes] = torch.where(keep, value, camera.shape_color[shapes])
        if self.textures is not None and len(self.textures['shapes']):
            shapes = self.textures['shapes']
            worlds = self.shape_world[shapes].clamp_min(0)
            pick = torch.randint(len(self.textures['ids'][0]), (self.worlds,), generator=self.generator,
                                 device=self.device)[worlds]
            for camera, ids in zip(self.cameras, self.textures['ids']):
                camera.shape_texture[shapes] = torch.where(mask[worlds], ids[pick], camera.shape_texture[shapes])
        if self.distractors is not None and self.distractors['shapes'] is not None:
            shapes = self.distractors['shapes']  # (worlds, k)
            k = shapes.shape[1]
            lo, hi = self.distractors['count']
            count = torch.randint(lo, min(hi, k) + 1, (self.worlds, 1), generator=self.generator, device=self.device)
            order = torch.rand((self.worlds, k), generator=self.generator, device=self.device).argsort(1)
            shown = order < count
            box = self.distractors['box']
            position = box[0] + (box[1] - box[0]) * torch.rand((self.worlds, k, 3), generator=self.generator,
                                                               device=self.device)
            position = torch.where(shown[..., None], position, position.new_tensor([0., 0., -100.]))
            yaw = self._uniform(0., 2 * math.pi, (self.worlds, k))
            pose = torch.cat((position, torch.zeros_like(position[..., :2]), torch.sin(yaw / 2)[..., None],
                              torch.cos(yaw / 2)[..., None]), -1)
            for camera in self.cameras:
                current = camera.shape_transform[shapes]
                camera.shape_transform[shapes] = torch.where(mask[:, None, None], pose, current)

    def advance(self, steps=1):
        """Count policy steps; every ``redraw_steps`` the next lighting group gets a new light."""
        if not self.lighting:
            return
        self._light_step += steps
        while self._light_step >= self.lighting['redraw_steps']:
            self._light_step -= self.lighting['redraw_steps']
            self.lights[self._next_group] = self._draw_light()
            self._next_group = (self._next_group + 1) % len(self.lights)
