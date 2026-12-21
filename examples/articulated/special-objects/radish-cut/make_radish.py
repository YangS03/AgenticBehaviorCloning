"""Generate the closed daikon surface in metres, along the local X axis."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


def build():
    s, theta = np.meshgrid(np.linspace(0.0, 1.0, 33), np.arange(24) * np.pi / 12, indexing="ij")
    r = 0.024 * (0.45 + 0.55 * np.sqrt(np.minimum(s / 0.1, 1.0))) * (1.0 - 0.55 * s * s)
    points = np.stack((0.16 * s, r * np.cos(theta), r * np.sin(theta)), axis=-1).reshape(-1, 3)
    # Rest the trimmed side on the board.
    points[:, 2] = np.maximum(points[:, 2], -0.014)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward, ::-1]
    used, indices = np.unique(faces, return_inverse=True)
    return points[used], indices.reshape(-1, 3)


if __name__ == "__main__":
    vertices, faces = build()
    np.savez(Path(sys.argv[1]), vertices=vertices, faces=faces)
