"""The fisheye lens model of a camera: OpenCV fisheye (Kannala-Brandt), engine-free.

A ray at angle theta from the optical axis lands at image radius r(theta) = theta (1 + k1 theta^2 + k2 theta^4 +
k3 theta^6 + k4 theta^8), so a point (x, y, z) in optical axes (+X right, +Y down, +Z forward) is drawn at
u = fx r x/rho + cx, v = fy r y/rho + cy with rho = hypot(x, y) and theta = atan2(rho, z). All k zero is the ideal
equidistant lens. ``fov_deg`` is the full angle of the image circle; the picture is black outside it. Views carry the
lens as ``lens: {'k': [k1, k2, k3, k4], 'fov_deg': angle}`` beside their size and intrinsics; a pinhole view has none.
``world.render.fisheye.projection`` maps arrays of points to pixels and back.
"""
import math
from ars.base.contracts.validate import number, object_fields, vector

MAX_FOV_DEG = 280.


def radius(theta, k):
    """r(theta): the image radius over the focal length."""
    t = theta * theta
    return theta * (1. + t * (k[0] + t * (k[1] + t * (k[2] + t * k[3]))))


def slope(theta, k):
    """dr/dtheta."""
    t = theta * theta
    return 1. + t * (3. * k[0] + t * (5. * k[1] + t * (7. * k[2] + t * 9. * k[3])))


def fisheye(value):
    """The checked lens row ``{k, fov_deg}``; r(theta) must grow up to the edge of the image circle."""
    object_fields(value, {'k', 'fov_deg'}, 'camera lens')
    k = vector(value.get('k'), 4, 'camera lens k')
    fov = number(value.get('fov_deg'), 'camera lens fov_deg', positive=True)
    if fov > MAX_FOV_DEG:
        raise ValueError(f'camera lens fov_deg must be at most {MAX_FOV_DEG:g}')
    heights = [radius(math.radians(fov) / 2 * i / 1024, k) for i in range(1025)]
    if any(b <= a for a, b in zip(heights, heights[1:])):
        raise ValueError(f'camera lens: the image radius must grow with the angle up to fov_deg / 2 = {fov / 2:g}; '
                         'lower fov_deg to the angle the calibration covers')
    return dict(k=list(k), fov_deg=fov)


def pixel(view, point):
    """Pixel (pixel centres at integers) of one point in the optical frame of a pinhole or fisheye view; None when it is
    not imaged at all: behind a pinhole, outside a fisheye image circle."""
    x, y, z = (float(value) for value in point)
    k, lens = view['intrinsics'], view.get('lens')
    if lens is None:
        if z <= 1e-6:
            return None
        scale = 1. / z
    else:
        rho = math.hypot(x, y)
        theta = math.atan2(rho, z)
        if theta > math.radians(lens['fov_deg']) / 2:
            return None
        scale = radius(theta, lens['k']) / max(rho, 1e-12)
    return k['fx'] * scale * x + k['cx'], k['fy'] * scale * y + k['cy']
