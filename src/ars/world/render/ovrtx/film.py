# SPDX-License-Identifier: Apache-2.0
"""Pinhole intrinsics as a USD camera: film back from ``K`` (the camera prim matrix is ``render.poses.usd_camera_matrix``).

USD cameras take a focal length, film apertures and aperture offsets rather than ``K``. RTX
renders square pixels: it takes the focal length and *horizontal* aperture and derives the
vertical aperture from the product's aspect ratio (measured on OVRTX 0.6: ``verticalAperture``
has no effect). So the horizontal aperture is held fixed and the focal length solved from
``fx``; ``fx``, ``cx`` and ``cy`` carry over exactly (pixel centres at integer coordinates, as
in ``render_stream`` views: a centred principal point is ``(W - 1) / 2``), while ``fy`` is
rendered as ``fx`` (:func:`square_pixels` tells whether a ``K`` is exactly representable).
"""
import numpy as np

H_APERTURE_MM = 20.955  # held fixed (USD's default horizontal aperture); any constant works
SQUARE_PIXEL_RTOL = 1e-6


def square_pixels(intrinsics):
    """Compare both focal lengths relative to the larger magnitude."""
    focal = tuple(float(intrinsics[axis]) for axis in ('fx', 'fy'))
    allowed = max(map(abs, focal)) * SQUARE_PIXEL_RTOL
    return abs(focal[0] - focal[1]) <= allowed


def film_back(width, height, intrinsics):
    """Project an integer-centred pixel camera onto the fixed horizontal film aperture."""
    focal, column, row = map(float, (intrinsics['fx'], intrinsics['cx'], intrinsics['cy']))
    pitch = H_APERTURE_MM / width
    horizontal_shift = width / 2 - .5 - column
    vertical_shift = row + .5 - height / 2
    return {
        'focalLength': focal * pitch,
        'horizontalAperture': H_APERTURE_MM,
        'verticalAperture': height * pitch,
        'horizontalApertureOffset': horizontal_shift * pitch,
        'verticalApertureOffset': vertical_shift * pitch,
    }
