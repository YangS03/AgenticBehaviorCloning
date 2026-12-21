# SPDX-License-Identifier: Apache-2.0
"""Tet volumes of filled soft shapes (base.contracts.scene.deformables.SoftShape): cushions and pillows with a rounded
planform, a domed top and bottom meeting at a pinched seam, and bolsters (a round roll along local x).

The shape maps a regular (cells + 1)^3 lattice monotonically, so every tet keeps a positive volume; the rest shape
fills the box ``size`` with its bottom at z = 0 and its centre at x = y = 0 (the soft's ``position``)."""
import numpy as np

# Five tets per lattice cell, alternating with the cell parity so neighbouring cells share face diagonals.
_EVEN = ((0, 1, 3, 5), (0, 3, 2, 6), (0, 4, 5, 6), (7, 3, 5, 6), (0, 3, 5, 6))
_ODD = ((1, 3, 2, 7), (0, 1, 2, 4), (1, 5, 4, 7), (2, 6, 4, 7), (1, 2, 4, 7))


def lattice_tets(cells):
    """Tet indices of a (nx+1, ny+1, nz+1) lattice, vertex (i, j, k) at (i*(ny+1) + j)*(nz+1) + k."""
    nx, ny, nz = cells
    index = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                corners = [index(i + (c & 1), j + (c >> 1 & 1), k + (c >> 2 & 1)) for c in range(8)]
                tets.extend([corners[a] for a in tet] for tet in (_EVEN if (i + j + k) % 2 == 0 else _ODD))
    return np.asarray(tets, dtype=np.int64)


def _pillow(u, v, w, size, shape):
    sx, sy, sz = size
    x = .5 * sx * u * (1. - shape.corner_round * v * v)
    y = .5 * sy * v * (1. - shape.corner_round * u * u)
    dome = np.maximum(0., (1. - u * u) * (1. - v * v)) ** shape.puff
    half = .5 * sz * (shape.edge_ratio + (1. - shape.edge_ratio) * dome)
    flank = 1. + .0125 * (1. - w * w) * (u * u + v * v)  # a slight barrel of the side walls
    # The seam sits a little below mid-height: a fuller top, a flatter underside.
    z = np.where(w >= 0, 1.12 * half * w, .88 * half * w)
    return x * flank, y * flank, z


def _bolster(u, v, w, size, shape):
    sx, sy, sz = size
    # Square cross-section (v, w) blended towards its disk image; the blend keeps the corner cells non-degenerate.
    disk_v, disk_w = v * np.sqrt(1. - w * w / 2.), w * np.sqrt(1. - v * v / 2.)
    blend = .85
    cv, cw = (1. - blend) * v + blend * disk_v, (1. - blend) * w + blend * disk_w
    # Ends rounded off: the cross-section narrows over the last corner_round of the length.
    end = np.clip((np.abs(u) - (1. - 2. * shape.corner_round)) / (2. * shape.corner_round), 0., 1.)
    taper = np.sqrt(np.maximum(1. - (1. - shape.edge_ratio) * end * end, 1e-6))
    return .5 * sx * u, .5 * sy * cv * taper, .5 * sz * cw * taper


def cushion_volume(size, cells, shape):
    """(vertices float64 [n, 3] m, tets int64 [m, 4]) of the shape in its local frame; raises when the lattice is
    too coarse for the shape (a tet would invert)."""
    nx, ny, nz = cells
    u, v, w = np.meshgrid(np.linspace(-1., 1., nx + 1), np.linspace(-1., 1., ny + 1), np.linspace(-1., 1., nz + 1),
                          indexing='ij')
    x, y, z = (_bolster if shape.kind == 'bolster' else _pillow)(u.ravel(), v.ravel(), w.ravel(), size, shape)
    vertices = np.stack([x, y, z], axis=1)
    vertices[:, 2] -= vertices[:, 2].min()
    tets = lattice_tets(cells)
    q = vertices[tets]
    six = np.linalg.det(np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]), axis=2))
    tets[six < 0] = tets[six < 0][:, [0, 2, 1, 3]]
    if np.abs(six).min() <= 1e-12 * np.prod(size):
        raise ValueError(f'soft shape {shape.kind}: a degenerate tet at cells {tuple(cells)}; use more cells or a larger edge_ratio')
    return vertices, tets
