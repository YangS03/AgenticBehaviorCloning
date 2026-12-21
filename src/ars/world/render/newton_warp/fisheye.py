"""Fisheye rays of the tiled camera: one exact ray per pixel, black outside the image circle."""
import math
import warp as wp


def fisheye_rays(sensor, width, height, calibration, lens, device):
    """Camera-space rays of a fisheye (``base.contracts.render.lens``); zero outside the image circle. Newton counts
    pixels from the image corner, ARS from the first pixel's centre."""
    fx, fy, cx, cy = calibration
    return sensor.compute_camera_rays_fisheye_opencv(width, height, fx, fy, cx + .5, cy + .5, device=device,
        max_fov=math.radians(lens['fov_deg']), **{f'k{i}': k for i, k in enumerate(lens['k'], 1)})


@wp.kernel
def outside_circle(rays: wp.array4d(dtype=wp.vec3f), color: wp.array3d(dtype=wp.uint32),
                   depth: wp.array3d(dtype=wp.float32), shape: wp.array3d(dtype=wp.uint32)):
    y, x = wp.tid()
    if wp.length_sq(rays[y, x, 0, 1]) == 0.0:
        color[0, y, x] = wp.uint32(0xff000000)
        if depth:
            depth[0, y, x] = 0.0
        if shape:
            shape[0, y, x] = wp.uint32(0xffffffff)
