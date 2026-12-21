"""Points to pixels and back through the lens of a camera view (``base.contracts.render.lens``), in numpy."""
import math
import numpy as np
from ars.base.contracts.render.lens import radius, slope


def _calibration(view):
    given = view['intrinsics']
    return tuple(float(given[key]) for key in ('fx', 'fy', 'cx', 'cy'))


def project(view, points):
    """Pixels (N, 2; pixel centres at integers) of points (N, 3) in the optical frame of a pinhole or fisheye view,
    and whether each is imaged at all: before a pinhole, inside a fisheye image circle. The image borders are not
    applied."""
    fx, fy, cx, cy = _calibration(view)
    x, y, z = np.asarray(points, dtype=np.float64).reshape(-1, 3).T
    lens = view.get('lens')
    if lens is None:
        seen = z > 1e-6
        scale = 1. / np.where(seen, z, 1.)
    else:
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        seen = theta <= math.radians(lens['fov_deg']) / 2
        scale = radius(theta, lens['k']) / np.maximum(rho, 1e-12)
    return np.stack([fx * scale * x + cx, fy * scale * y + cy], axis=-1), seen


def unproject(view, pixels):
    """Unit rays (N, 3) in optical axes of the pixels (N, 2) of a fisheye view, and whether each lies inside the image
    circle; pixels outside it get the ray of the nearest point of the circle."""
    fx, fy, cx, cy = _calibration(view)
    u, v = np.asarray(pixels, dtype=np.float64).reshape(-1, 2).T
    x, y = (u - cx) / fx, (v - cy) / fy
    r = np.hypot(x, y)
    k, edge = view['lens']['k'], math.radians(view['lens']['fov_deg']) / 2
    table = np.linspace(0., edge, 4097)
    heights = radius(table, k)
    theta = np.interp(r, heights, table)
    target = np.minimum(r, heights[-1])
    for _ in range(2):  # Newton steps from the table's neighbour
        theta = np.clip(theta + (target - radius(theta, k)) / np.maximum(slope(theta, k), 1e-3), 0., edge)
    side = np.sin(theta) / np.maximum(r, 1e-12)
    return np.stack([x * side, y * side, np.cos(theta)], axis=-1), r <= radius(edge, k)
