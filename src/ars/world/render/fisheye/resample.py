"""Fisheye pictures from a renderer that only draws pinhole views (Nyx, OVRTX).

``Lenses.render`` replaces each fisheye view by the pinhole views it needs, all from the same point: one along the
optical axis and, for rays more than about 45 degrees off it, up to four tilted towards the rim. The renderer draws them
in one call with one set of options, and every fisheye pixel is then looked up along its own ray
(``base.contracts.render.lens``). Neighbouring views overlap by a narrow band in which the picture is blended; outside
the image circle it is black. Nothing here depends on the renderer: it only has to expose and tone-map every view of a
call alike (no per-image adaptation). Pinhole views pass through untouched.
"""
from functools import lru_cache
import math
import numpy as np
from ars.base.contracts.render.lens import radius, slope
from ars.world.render.fisheye.projection import unproject

BAND = .06        # half width of the blended band, as a share of the distance from a view's axis to its border
DENSITY = 1.1     # view pixels per fisheye pixel where the view is coarsest
SUBPIXELS = 2     # samples per fisheye pixel and axis: views are up to ~2.5x finer than the picture away from their axis
MARGIN_PX = 3     # film beyond the outermost sample (bilinear lookup, denoiser borders)
SIDES = ((1., 0.), (-1., 0.), (0., 1.), (0., -1.))  # image directions of the tilted views: right, left, down, up


def _ramp(value):
    """0 below -BAND, 1 above BAND, smooth between."""
    t = np.clip((value + BAND) / (2 * BAND), 0., 1.)
    return t * t * (3. - 2. * t)


def _shares(rays):
    """Per ray the share (N, 5) of the front view and of the four side views; they sum to one."""
    x, y, z = np.abs(rays[:, 0]), np.abs(rays[:, 1]), rays[:, 2]
    widest = np.maximum(x, y)
    front = np.where(z > 0., _ramp(1. - widest / np.maximum(z, 1e-9)), 0.)
    across = _ramp((x - y) / np.maximum(widest, 1e-9))
    side = 1. - front
    return np.stack([front, side * across * (rays[:, 0] > 0), side * across * (rays[:, 0] <= 0),
                     side * (1. - across) * (rays[:, 1] > 0), side * (1. - across) * (rays[:, 1] <= 0)], axis=-1)


def _axes(side, tilt):
    """Optical axes (columns, in the fisheye's optical frame) of the view tilted by ``tilt`` towards ``side``."""
    if side is None:
        return np.eye(3)
    dx, dy = side
    forward = np.array([dx * math.sin(tilt), dy * math.sin(tilt), math.cos(tilt)])
    inward = np.array([dx * math.cos(tilt), dy * math.cos(tilt), -math.sin(tilt)])  # further from the fisheye axis
    right, down = (inward * dx, np.array([0., 1., 0.])) if dx else (np.array([1., 0., 0.]), inward * dy)
    return np.stack([right, down, forward], axis=-1)


@lru_cache(maxsize=16)
def layout(width, height, fx, fy, cx, cy, k, fov_deg):
    """The pinhole views of a fisheye picture: a list of ``(axes, focal, width, height, samples, columns, rows,
    shares)``; ``samples`` index the picture's subpixels, ``columns``/``rows`` are where they fall on the view (pixel
    centres at integers)."""
    view = dict(intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy), lens=dict(k=k, fov_deg=fov_deg))
    n = SUBPIXELS
    u, v = np.meshgrid((np.arange(width * n) + .5) / n - .5, (np.arange(height * n) + .5) / n - .5)
    rays, inside = unproject(view, np.stack([u.ravel(), v.ravel()], axis=-1))
    kept = np.flatnonzero(inside)
    shares = _shares(rays[kept])
    edge = math.acos(np.clip(rays[kept, 2].min(), -1., 1.)) if len(kept) else 0.
    out = []
    for index, side in enumerate((None, *SIDES)):
        chosen = np.flatnonzero(shares[:, index] > 0.)
        if not len(chosen):
            continue
        axes = _axes(side, (math.pi / 4 + edge) / 2)
        local = rays[kept[chosen]] @ axes
        x, y = local[:, 0] / local[:, 2], local[:, 1] / local[:, 2]
        # A pinhole view has at least ``focal`` / cos pixels per radian, ``local[:, 2]`` being the cosine off its axis.
        focal = DENSITY * max(fx, fy) * float((_pixels_per_radian(k, rays[kept[chosen], 2]) * local[:, 2]).max())
        half_w, half_h = np.abs(x).max() * focal + MARGIN_PX, np.abs(y).max() * focal + MARGIN_PX
        w, h = 2 * math.ceil(half_w), 2 * math.ceil(half_h)
        out.append((axes, focal, w, h, kept[chosen], (x * focal + (w - 1) / 2).astype(np.float32),
                    (y * focal + (h - 1) / 2).astype(np.float32), shares[chosen, index].astype(np.float32)))
    return out


def _pixels_per_radian(k, cosines):
    """Fisheye pixels (for focal length 1) one radian covers at the angles with these cosines: the larger of along the
    radius (r') and around it (r / sin theta)."""
    theta = np.maximum(np.arccos(np.clip(cosines, -1., 1.)), 1e-3)
    return np.maximum(slope(theta, k), radius(theta, k) / np.sin(theta))


def _layout(view):
    k = view['intrinsics']
    return layout(view['width'], view['height'], *(float(k[key]) for key in ('fx', 'fy', 'cx', 'cy')),
                  tuple(view['lens']['k']), float(view['lens']['fov_deg']))


def pinhole_views(view):
    """The pinhole views (contract.PinholeView) the renderer draws for one fisheye view."""
    pose = np.asarray(view['world_from_optical'], dtype=np.float64)
    out = []
    for axes, focal, w, h, *_ in _layout(view):
        matrix = pose.copy()
        matrix[:3, :3] = pose[:3, :3] @ axes
        k = dict(fx=focal, fy=focal, cx=(w - 1) / 2, cy=(h - 1) / 2)
        out.append({**{key: value for key, value in view.items() if key != 'lens'}, 'width': w, 'height': h,
                    'intrinsics': k, **k, 'world_from_optical': matrix})
    return out


class Lenses:
    """The fisheye step of one renderer; keeps the lookups of the pictures it draws. ``device`` returns the renderer's own
    device; it is asked after the first draw, when the renderer has started."""

    def __init__(self, device):
        self.device, self.lookups = device, {}

    def render(self, draw, views, outputs):
        """The frames of ``views``; ``draw(pinhole views)`` returns one frame dictionary per view."""
        if not any(view.get('lens') for view in views):
            return draw(views)
        if outputs != {'color'}:
            raise ValueError('FISHEYE_COLOR_ONLY: a fisheye camera gives a colour picture, no ' +
                             ' or '.join(sorted(outputs - {'color'})) + '; use a pinhole camera for it')
        groups = [pinhole_views(view) if view.get('lens') else [view] for view in views]
        frames = iter(draw([part for group in groups for part in group]))
        return [dict(color=self._resample(view, [next(frames)['color'] for _ in group])) if view.get('lens')
                else next(frames) for view, group in zip(views, groups)]

    def _lookup(self, view):
        import torch
        parts, device = _layout(view), str(self.device())
        if id(parts) not in self.lookups:
            grids = []
            for _, _, w, h, samples, columns, rows, shares in parts:
                grid = np.stack([(columns + .5) * 2 / w - 1, (rows + .5) * 2 / h - 1], axis=-1)
                grids.append((torch.as_tensor(samples, device=device),
                              torch.as_tensor(grid, dtype=torch.float32, device=device)[None, None],
                              torch.as_tensor(shares, device=device)))
            self.lookups[id(parts)] = parts, grids  # holds ``parts``, so its id stays its own
        return self.lookups[id(parts)][1]

    def _resample(self, view, images):
        import torch
        width, height, n, device = view['width'], view['height'], SUBPIXELS, str(self.device())
        picture = torch.zeros((3, height * width * n * n), device=device)
        for image, (samples, grid, shares) in zip(images, self._lookup(view), strict=True):
            film = torch.as_tensor(np.ascontiguousarray(image[..., :3]), device=device).permute(2, 0, 1)[None].float()
            colour = torch.nn.functional.grid_sample(film, grid, mode='bilinear', padding_mode='border',
                                                     align_corners=False)[0, :, 0]
            picture.index_add_(1, samples, colour * shares)
        small = torch.nn.functional.avg_pool2d(picture.reshape(1, 3, height * n, width * n), n)[0]
        return (small + .5).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
