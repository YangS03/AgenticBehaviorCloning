"""Object-local cut plane, swept edge coverage and closed rigid fragments."""

from functools import cached_property

import numpy as np
import manifold3d as m3d
import trimesh


def solid(mesh):
    shape = m3d.Manifold(
        m3d.Mesh64(
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.uint64),
        )
    )
    if shape.status() != m3d.Error.NoError or shape.is_empty():
        raise ValueError("cuttable surface must enclose an oriented manifold")
    return shape


def surface(shape):
    data = shape.to_mesh64()
    return trimesh.Trimesh(np.asarray(data.vert_properties)[:, :3], data.tri_verts, process=False)


def piece_shape(shape, caps):
    """Local centre of mass, extents and face angles of a piece: its oriented bounding box extents (longest first, object units) and the
    interior angle (rad) between every two cut faces (caps: (normal, offset) planes) that share an edge, ascending; a
    cube's are pi/2, a wedge's edge angle is its smallest."""
    mesh = surface(shape)
    _, extents = trimesh.bounds.oriented_bounds(mesh)
    centre = mesh.center_mass
    keys = np.round(mesh.vertices, 9)
    faces = []
    for normal, offset in caps:
        n = np.asarray(normal, dtype=np.float64)
        on = np.max(np.abs(mesh.triangles @ n - offset), axis=1) < 1e-7
        if on.any():
            corners = {tuple(v) for v in keys[mesh.faces[on]].reshape(-1, 3)}
            faces.append((n if n @ centre < offset else -n, corners))
    angles = [float(np.pi - np.arccos(np.clip(a @ b, -1.0, 1.0)))
              for i, (a, ka) in enumerate(faces) for b, kb in faces[i + 1:] if len(ka & kb) >= 2]
    return dict(centre=centre.tolist(), extents=sorted((float(e) for e in extents), reverse=True), face_angles=sorted(angles))


class Kerf:
    """The uncut area of one cross section in the original object's material frame."""

    def __init__(self, mesh, edge, feed):
        self.origin = np.mean(edge, axis=0)
        along = edge[1] - edge[0]
        along /= np.linalg.norm(along)
        normal = np.cross(along, feed)
        normal /= np.linalg.norm(normal)
        self.axes = np.array([along, np.cross(normal, along), normal])
        local = mesh.transform(np.column_stack((self.axes, -self.axes @ self.origin)))
        self.section = local.slice(0.0)
        self.remaining = self.section
        self.stroke = []

    def project(self, edge):
        return (edge - self.origin) @ self.axes.T

    def inside_plane(self, edge, thickness):
        left, right = self.project(edge)[:, 2]
        if max(left, right) < -thickness or min(left, right) > thickness:
            return None
        if max(abs(left), abs(right)) <= thickness:
            return edge
        limits = np.sort((np.array([-thickness, thickness]) - left) / (right - left))
        return edge[0] + np.clip(limits, 0.0, 1.0)[:, None] * (edge[1] - edge[0])

    def advance(self, old_edge, new_edge):
        old, new = self.project(old_edge)[:, :2], self.project(new_edge)[:, :2]
        distance = (new - old).mean(axis=0)[1]
        if distance <= 0:
            self.stroke.clear()
            return 0.0
        if not self.stroke or not np.array_equal(self.stroke[-1], old):
            self.stroke = [old]
            self.before_stroke = self.remaining
        self.stroke.append(new)
        # One outline avoids polygon-rounding seams between consecutive edge sweeps.
        rails = np.asarray(self.stroke)
        outline = np.vstack((rails[:, 0], rails[::-1, 1]))
        swept = m3d.CrossSection([outline], m3d.FillRule.EvenOdd)
        previous_area = self.remaining.area()
        self.remaining = self.before_stroke - swept
        return min(
            max(0.0, previous_area - self.remaining.area()) / distance,
            np.linalg.norm(new_edge[1] - new_edge[0]),
        )

    @property
    def complete(self):
        return not self.section.is_empty() and self.remaining.is_empty()

    @cached_property
    def islands(self):
        return self.section.decompose()

    def severed_island(self, previous):
        return len(self.islands) > 1 and any(
            (island ^ self.remaining).is_empty() and not (island ^ previous).is_empty()
            for island in self.islands
        )

    def on_fragment(self, shape, section=None):
        copy = Kerf.__new__(Kerf)
        copy.origin, copy.axes = self.origin, self.axes
        if section is None:
            local = shape.transform(np.column_stack((self.axes, -self.axes @ self.origin)))
            section = local.slice(0.0)
        copy.section = section
        copy.remaining = copy.section ^ self.remaining
        copy.stroke = list(self.stroke)
        if copy.stroke:
            copy.before_stroke = section ^ self.before_stroke
        return copy

    def state(self):
        return dict(
            origin=self.origin.tolist(),
            axes=self.axes.tolist(),
            uncut=[p.tolist() for p in self.remaining.to_polygons()],
        )
