"""Physics-side continuous surface reconstruction for liquid and plastic/paste particle sets (Newton ParticleSurface).

Converts particle spans whose render contract style (``ars.base.contracts.render.scene.PARTICLE_RENDER_STYLES``) is
``'refractive_surface'`` (any liquid: water, oil, shampoo, ketchup, ...) or ``'opaque_surface'`` (any plastic
or paste: dough, clay, ...) into smooth, anisotropic triangle meshes on the physics device (CUDA or CPU) so renderers
only consume exported vertex/normal/index buffers without importing Newton. Granular sets (``'points'``) and legacy
5-tuple splats remain discrete spheres/octahedra; setting ``ARS_PARTICLE_SPLATS=1`` forces raw splats for all.
"""
import os

import warp as wp

from ars.base.contracts.render.scene import SURFACE_RENDER_STYLES

SPLATS_ENV = 'ARS_PARTICLE_SPLATS'


def is_surface_splat(splat):
    """True when a ``RenderScene.particle_splats`` row should reconstruct a continuous surface."""
    return len(splat) >= 6 and splat[5] in SURFACE_RENDER_STYLES and os.environ.get(SPLATS_ENV, '') != '1'


@wp.kernel
def _copy_offset_tris(src: wp.array(dtype=wp.int32), n_tris: int, max_verts: int, v_offset: int,
                      dst: wp.array(dtype=wp.int32), i_offset: int):
    t = wp.tid()
    if t >= n_tris:
        return
    a = src[3 * t]
    b = src[3 * t + 1]
    c = src[3 * t + 2]
    if a >= 0 and b >= 0 and c >= 0 and a < max_verts and b < max_verts and c < max_verts:
        dst[i_offset + 3 * t] = a + v_offset
        dst[i_offset + 3 * t + 1] = b + v_offset
        dst[i_offset + 3 * t + 2] = c + v_offset
    else:
        dst[i_offset + 3 * t] = v_offset
        dst[i_offset + 3 * t + 1] = v_offset
        dst[i_offset + 3 * t + 2] = v_offset


class ParticleSurfaceMesh:
    """Fixed-capacity dynamic isosurface extractor backed by ``newton.geometry.ParticleSurface``."""

    def __init__(self, splat, device):
        from newton.geometry import ParticleSurface
        self.name, self.start, self.end, self.radius, self.color, self.style = splat[:6]
        self.clear_water = len(splat) > 6 and splat[6]
        self.count = self.end - self.start
        self.spacing = float(self.radius) / 0.8
        self.max_verts = max(8192, 24 * self.count)
        self.max_tris = 2 * self.max_verts
        self.device = wp.get_device(device)
        if self.style == 'refractive_surface':
            params = dict(voxel_size=0.5 * self.spacing, kernel_radius=3.2 * self.spacing, kernel_scale=0.65,
                          threshold=0.15, smooth_lambda=0.75, anisotropic=True, anisotropy_ratio=4.5,
                          anisotropy_scale=1.25, anisotropy_min_neighbors=2, field_smooth_iterations=3,
                          field_smooth_radius=1, mesh_smooth_iterations=5, mesh_smooth_lambda=0.6,
                          max_grid_cells=None)
        elif self.style == 'opaque_liquid':
            params = dict(voxel_size=0.5 * self.spacing, kernel_radius=2.2 * self.spacing, kernel_scale=0.65,
                          threshold=0.28, smooth_lambda=0.70, anisotropic=True, anisotropy_ratio=4.0,
                          anisotropy_scale=1.0, anisotropy_min_neighbors=2, field_smooth_iterations=2,
                          field_smooth_radius=1, mesh_smooth_iterations=4, mesh_smooth_lambda=0.55,
                          max_grid_cells=None)
        else:
            params = dict(voxel_size=0.5 * self.spacing, kernel_radius=2.2 * self.spacing, threshold=0.22,
                          anisotropic=True, anisotropy_min_neighbors=6, field_smooth_iterations=2,
                          mesh_smooth_iterations=3, max_grid_cells=None)
        if self.clear_water:
            params.update(kernel_radius=2.65*self.spacing, anisotropy_ratio=3., threshold=.18,
                          anisotropy_min_neighbors=14, field_smooth_iterations=2, mesh_smooth_iterations=4)
        self.field = ParticleSurface(**params, device=self.device)
        self.radii = wp.full(self.count, 0.5 * self.spacing, dtype=float, device=self.device)

    def write(self, model, state, vertices, indices, normals=None, *,
              vertex_offset=0, index_offset=0):
        """Extract surface from ``state.particle_q[start:end]`` into fixed-capacity GPU/CPU buffers.

        Unused triangles collapse to degenerate ``(vertex_offset, vertex_offset, vertex_offset)``
        so the renderer keeps a fixed mesh allocation across frames with zero stage rebuilds.
        """
        out = self.field.extract(
            state.particle_q[self.start:self.end],
            self.radii,
            particle_flags=model.particle_flags[self.start:self.end],
            compute_normals=normals is not None,
        )
        pts, tris, nrms = out.to_arrays()
        i_len = 3 * self.max_tris
        if index_offset == 0 and len(indices) == i_len:
            indices.zero_()
        else:
            indices[index_offset:index_offset + i_len].zero_()
        nv = min(len(pts), self.max_verts) if pts is not None else 0
        nt = min(len(tris) // 3, self.max_tris) if tris is not None else 0
        if nv > 0:
            wp.copy(vertices, pts, dest_offset=vertex_offset, src_offset=0, count=nv)
            if normals is not None and nrms is not None:
                wp.copy(normals, nrms, dest_offset=vertex_offset, src_offset=0, count=nv)
        if nt > 0 and nv > 0:
            wp.launch(_copy_offset_tris, dim=nt,
                      inputs=[tris, nt, nv, vertex_offset, indices, index_offset],
                      device=self.device)
        return nv, nt
