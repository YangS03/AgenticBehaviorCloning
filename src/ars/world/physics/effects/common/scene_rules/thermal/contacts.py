"""Distances between oriented scene boxes and spherical particle samples."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree


def contacts(a, b, gap):
    """Each group is (thermal indices, world centres, radii or box half extents, optional rotation)."""
    ia, pa, ra, qa = a
    ib, pb, rb, qb = b
    if qa is None and qb is not None:
        j, i = contacts(b, a, gap)
        return i, j
    if qa is not None and qb is not None:
        # Minimise Euclidean distance over local coordinates in both boxes.
        axes = np.column_stack((qa, -qb))
        half = np.r_[ra, rb]
        closest = lsq_linear(axes, pb[0] - pa[0], bounds=(-half, half), method='bvls')
        touch = np.linalg.norm(closest.fun) <= gap + 1.e-8
        return (ia, ib) if touch else (ia[:0], ib[:0])
    if qa is not None:
        local = (pb - pa) @ qa
        dist = np.linalg.norm(np.maximum(np.abs(local) - ra, 0.), axis=1)
        j = ib[dist <= rb + gap + 1.e-8]
        return np.full_like(j, ia[0]), j
    if not len(ia) or not len(ib):
        return ia[:0], ib[:0]
    near = cKDTree(pa).sparse_distance_matrix(cKDTree(pb), ra.max() + rb.max() + gap, output_type='coo_matrix')
    i, j = near.row, near.col
    use = near.data <= ra[i] + rb[j] + gap
    if a is b:
        use &= i < j
    return ia[i[use]], ib[j[use]]
