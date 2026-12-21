"""Pair connected planar faces into measured oriented slabs."""
import numpy as np
import trimesh
from scipy.spatial import ConvexHull


def slab_regions(mesh, budget):
    areas = mesh.area_faces
    normals = mesh.face_normals
    adjacent = mesh.face_adjacency
    parallel = np.einsum('ij,ij->i', normals[adjacent[:, 0]], normals[adjacent[:, 1]]) > .9998
    regions = trimesh.graph.connected_components(adjacent[parallel], nodes=np.arange(len(areas)))
    patches = []
    for faces in regions:
        area = areas[faces].sum()
        if area < mesh.area * .0005:
            continue
        n = normals[faces[np.argmax(areas[faces])]]
        vertices = mesh.vertices[np.unique(mesh.faces[faces])]
        if np.ptp(vertices @ n) > .001:
            continue
        patches.append((area, n, vertices))
    patches.sort(key=lambda p: -p[0])
    used = np.zeros(len(areas), dtype=bool)
    boxes = []
    claimed = set()
    for i, (area, n, pts) in enumerate(patches):
        if i in claimed:
            continue
        basis = trimesh.geometry.plane_transform(pts[0], n)[:2, :3].T
        uv = pts @ basis
        contour = uv[ConvexHull(uv).vertices]
        directions = np.diff(contour, axis=0, append=contour[:1])
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        perp = np.column_stack((-directions[:, 1], directions[:, 0]))
        spans = np.ptp(contour @ directions.T, axis=0) * np.ptp(contour @ perp.T, axis=0)
        k = spans.argmin()
        if area < .93 * spans[k]:
            continue
        frame = np.column_stack((basis @ directions[k], basis @ perp[k], n))
        xyz = pts @ frame
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        width = min((hi-lo)[:2])
        best = None
        for j, (other_area, normal, vertices) in enumerate(patches):
            if j == i or j in claimed or n @ normal > -.999 or other_area < .80*area:
                continue
            opposite = vertices @ frame
            bottom = opposite[:, 2].mean()
            thickness = xyz[:, 2].mean() - bottom
            if not .00005 <= thickness <= .35*width:
                continue
            # Both broad faces must describe the same footprint.
            mismatch = max(abs(opposite[:, :2].min(axis=0)-lo[:2]).max(),
                           abs(opposite[:, :2].max(axis=0)-hi[:2]).max())
            if mismatch > min(1.15*thickness+.002, .15*width) or np.ptp(opposite[:, 2]) > .001:
                continue
            if best is None or thickness < best[0]:
                best = thickness, j, bottom, opposite
        if best is None:
            continue
        _, j, bottom, opposite = best
        lo[2] = bottom
        lo[:2] = np.minimum(lo[:2], opposite[:, :2].min(axis=0))
        hi[:2] = np.maximum(hi[:2], opposite[:, :2].max(axis=0))
        hi[2] = xyz[:, 2].mean()
        extents = hi-lo
        # Claim triangles on the measured shell, including its narrow edges.
        tri = mesh.triangles @ frame
        inside = ((tri >= lo-.001) & (tri <= hi+.001)).all(axis=(1, 2))
        skin = np.minimum(abs(tri-lo).max(axis=1), abs(tri-hi).max(axis=1)).min(axis=1) <= .001
        covered = inside & skin
        if not (covered & ~used).any():
            continue
        transform = np.eye(4)
        transform[:3, :3] = frame
        transform[:3, 3] = frame @ ((lo+hi)/2)
        boxes.append(trimesh.creation.box(extents=extents, transform=transform))
        claimed.update((i,j))
        used |= covered
        if len(boxes) == budget:
            break
    return boxes, used


def fit_slabs(mesh, budget):
    boxes, used = slab_regions(mesh, budget)
    fraction = float(mesh.area_faces[used].sum()/mesh.area)
    if fraction < .50:
        return [], None, fraction
    tail = None if used.all() else mesh.submesh([np.flatnonzero(~used)], append=True, repair=False)
    return boxes, tail, fraction
