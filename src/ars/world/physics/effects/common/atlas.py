"""Shared 2D UV texel atlas geometry used by wiping stains and multi-channel surface canvases."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class TexelAtlas:
    n: int
    xyz: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    face: np.ndarray
    corners: np.ndarray
    uv: np.ndarray
    chart: np.ndarray
    chart_pairs: np.ndarray

    @cached_property
    def mesh(self):
        import warp as wp
        return wp.Mesh(wp.array(self.corners, dtype=wp.vec3, device='cpu'),
                       wp.array(np.arange(len(self.corners)), dtype=int, device='cpu'))


def uv_grid_atlas(uv_bounds, resolution: int) -> TexelAtlas:
    """Build a uniform rectangular ``TexelAtlas`` over rest-plane UV meters ``((u0, v0), (u1, v1))``."""
    (u0, v0), (u1, v1) = uv_bounds
    du = max(float(u1) - float(u0), 1e-6)
    dv = max(float(v1) - float(v0), 1e-6)
    n = int(resolution)
    y, x = np.indices((n, n))
    u = float(u0) + (x + 0.5) * (du / n)
    v = float(v0) + (y + 0.5) * (dv / n)
    xyz = np.stack([u, v, np.zeros_like(u)], axis=-1)
    normal = np.zeros_like(xyz)
    normal[..., 2] = 1.0
    area = np.full((n, n), (du / n) * (dv / n), dtype=np.float64)
    face = np.zeros((n, n), dtype=int)
    corners = np.array([[u0, v0, 0.0], [u1, v0, 0.0], [u1, v1, 0.0], [u0, v1, 0.0]], dtype=np.float64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    return TexelAtlas(n, xyz, normal, area, face, corners, uv, np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))
