"""The cloth meshes of the libuipc backend (plain NumPy): the rest-plane UV of a cloth, its shell bending, and
`Fabric`, the mesh state of one cloth (rest and current vertices, faces, design coordinates and the holes an extension
opened). Indices of existing vertices never change, so the base mesh (the first `base_count` vertices and
`base_faces`) stays a valid render surface; puncture topology lives in effects/uipc/slits.py.
"""
import numpy as np

from ars.world.assets.shapes.shell import open_edge_vertices


def cloth_rest_uv(cloth, vertices, faces):
    """2D rest-plane coordinates [n, 2] in metres for UVs, scored creases and crease-line probes."""
    from ars.world.assets.shapes.shell import flat_layout, grid_surface
    if getattr(cloth, 'surface', None) is not None or getattr(cloth, 'size', None) is None:
        return np.asarray(flat_layout(vertices, faces), dtype=np.float64)
    local, _ = grid_surface(cloth.size, cloth.cells, triangulation=getattr(cloth, 'triangulation', 'default'))
    return np.asarray(local[:, :2], dtype=np.float64)


def apply_bending(cloth, mesh, bending):
    """Apply elastic or plastic DiscreteShellBending to a libuipc cloth trimesh."""
    from uipc.constitution import StrainPlasticDiscreteShellBending, StressPlasticDiscreteShellBending
    pb = getattr(cloth, 'plastic_bending', None)
    if pb is None:
        bending.apply_to(mesh, cloth.bending)
    elif pb.mode == 'strain':
        StrainPlasticDiscreteShellBending().apply_to(mesh, cloth.bending, pb.yield_angle, pb.hardening)
    else:
        StressPlasticDiscreteShellBending().apply_to(mesh, cloth.bending, pb.yield_stress, pb.hardening)


class Fabric:
    """One cloth: rest and current vertices, faces, its unstrained design coordinates (local XY relative to the cloth
    position) and the holes opened so far."""

    def __init__(self, origin, axes, centre, scale, design, current, faces, clamped):
        self.origin = np.asarray(origin, dtype=np.float64)       # world point of design (0, 0)
        self.axes = np.asarray(axes, dtype=np.float64)           # [3, 2] world directions of design X, Y
        self.centre, self.scale = np.asarray(centre, dtype=np.float64), float(scale)   # rest = centre + scale·(d - centre)
        self.design = np.asarray(design, dtype=np.float64)
        self.x = np.asarray(current, dtype=np.float64)
        self.v = np.zeros_like(self.x)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.rest = self.to_rest(self.design)
        self.clamped = np.asarray(clamped, dtype=bool)
        self.boundary = open_edge_vertices(self.faces, len(self.x))
        self.base_count, self.base_faces = len(self.x), self.faces.copy()
        self.holes = []

    def to_rest(self, design):
        local = self.centre + self.scale * (np.asarray(design) - self.centre)
        return self.origin + local @ self.axes.T

    def arrays(self):
        return dict(design=self.design, x=self.x, v=self.v, faces=self.faces, rest=self.rest, clamped=self.clamped,
                    boundary=self.boundary)

    def load(self, arrays, holes):
        for key, value in arrays.items():
            setattr(self, key, np.array(value))
        self.holes = [dict(h) for h in holes]
