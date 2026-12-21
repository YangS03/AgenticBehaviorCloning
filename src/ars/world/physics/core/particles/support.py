"""Current support of material outside the measured containers."""
import numpy as np
import warp as wp
from newton._src.geometry.kernels import triangle_closest_point
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from .geometry import Shapes, distance_within, pbf_collision_radius


@wp.func
def bears_weight(normal: wp.vec3, up: wp.vec3, loaded: bool):
    # A side contact can support material by friction when the substep transmits upward momentum.
    return wp.dot(normal, up) > 0. or (loaded and wp.length_sq(wp.cross(normal, up)) > 0.)


@wp.kernel
def surface_contacts(points: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int), spacing: wp.array(dtype=float),
                     pbf: wp.array(dtype=bool), stop: float, shapes: Shapes, colliders: wp.array(dtype=int),
                     poses: wp.array(dtype=wp.transform), up: wp.vec3, loaded: wp.array(dtype=bool), supported: wp.array(dtype=bool)):
    k = wp.tid()
    i = ids[k]
    p = points[k]
    radius = wp.max(.5 * spacing[i], stop)
    if pbf[i]:
        radius = pbf_collision_radius(i, spacing[i])
    for j in range(colliders.shape[0]):
        s = colliders[j]
        pose = shapes.local[s]
        if shapes.body[s] >= 0:
            pose = poses[shapes.body[s]] * pose
        local = wp.transform_point(wp.transform_inverse(pose), p)
        # Float32 round-off in transforming and projecting a world point.
        reach = radius + 4. * 1.1920929e-7 * (wp.length(p) + wp.length(local) + radius)
        d, n = distance_within(shapes.kind[s], shapes.scale[s], shapes.mesh[s], local, reach)
        if wp.abs(d) <= reach and bears_weight(wp.transform_vector(pose, n), up, loaded[k]):
            supported[k] = True
            break


@wp.kernel
def cloth_contacts(points: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int), spacing: wp.array(dtype=float),
                   vertices: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
                   bounds: wp.array(dtype=wp.vec3), up: wp.vec3, loaded: wp.array(dtype=bool), supported: wp.array(dtype=bool)):
    k = wp.tid()
    p = points[k]
    reach = .5 * spacing[ids[k]] + 1.e-7  # tolerance of the membrane sweep
    if supported[k] or wp.max(bounds[0]-p) > reach or wp.max(p-bounds[1]) > reach:
        return
    for j in range(faces.shape[0]):
        f = faces[j]
        q, weights, feature = triangle_closest_point(vertices[f[0]], vertices[f[1]], vertices[f[2]], p)
        if wp.length(p-q) <= reach and bears_weight(p-q, up, loaded[k]):
            supported[k] = True
            break


class SpillSupport:
    def __init__(self, model, shapes, indices, cavities, spans, specs, poses):
        from newton._src.solvers.implicit_mpm.rasterized_collisions import speculative_stop_distance
        self.model, self.shapes, self.poses = model, shapes, poses
        bodies = model.shape_body.numpy()[indices]
        indices = indices[~np.isin(bodies, [c.body for c in cavities])]
        self.colliders = wp.array(indices, dtype=int, device=model.device)
        spacing = np.zeros(model.particle_count, dtype=np.float32)
        pbf = np.zeros(model.particle_count, dtype=bool)
        self.reach = np.zeros_like(spacing)
        voxels = []
        for (_, a, b), (kind, pitch, _) in zip(spans, specs, strict=True):
            spacing[a:b] = pitch
            if kind.solver == 'pbf':
                pbf[a:b] = True
                self.reach[a:b] = kind.params['h_ratio'] * pitch
            else:
                voxels.append(kind.params['voxel_ratio'] * pitch)
        self.stop = speculative_stop_distance(min(voxels)) if voxels else 0.
        if voxels:
            self.reach[~pbf] = min(voxels)
        self.spacing = wp.array(spacing, device=model.device)
        self.pbf = wp.array(pbf, device=model.device)
        self.pbf_host = pbf
        self.pitch = spacing
        self.cloth = None

    def classify(self, ids, points, loaded):
        device = self.model.device
        mask = np.zeros(self.model.particle_count, dtype=bool)
        finite = np.isfinite(points).all(axis=1)
        ids, points, loaded = ids[finite], points[finite], loaded[finite]
        if not len(ids):
            return mask
        up = -self.model.gravity.numpy()[0]
        x = wp.array(points, dtype=wp.vec3, device=device)
        indices = wp.array(ids, dtype=int, device=device)
        bearing = wp.array(loaded == 1, device=device)
        direct = wp.zeros(len(ids), dtype=bool, device=device)
        wp.launch(surface_contacts, len(ids), [x, indices, self.spacing, self.pbf, self.stop, self.shapes,
                  self.colliders, self.poses, wp.vec3(*up), bearing, direct], device=device)
        if self.cloth is not None:
            c = self.cloth
            wp.launch(cloth_contacts, len(ids), [x, indices, self.spacing, c.path[-1], c.faces,
                      c.global_aabb, wp.vec3(*up), bearing, direct], device=device)
        contact = direct.numpy()
        roots = np.flatnonzero(contact)
        mask[ids[roots]] = True
        if not len(roots) or len(roots) == len(ids):
            return mask

        # Material can transmit support from a lower neighbour within its solver's interaction range.
        candidates = (loaded != 0) | contact
        ids, points = ids[candidates], points[candidates]
        roots = np.flatnonzero(mask[ids])
        reach = self.reach[ids]
        pairs = cKDTree(points).query_pairs(reach.max(), p=np.inf, output_type='ndarray')
        a, b = pairs.T
        delta = points[b] - points[a]
        pbf = self.pbf_host[ids]
        # PBF kernels are radial. MPM transfers through a tensor-product grid stencil.
        # Across stages the boundary solver uses swept spheres of half the particle pitch.
        distance_sq = np.einsum('ij,ij->i', delta, delta)
        pair_reach = .5 * (reach[a] + reach[b])
        touching = distance_sq < pair_reach**2
        grid = ~pbf[a] & ~pbf[b]
        touching[grid] = np.max(np.abs(delta[grid]), axis=1) < pair_reach[grid]
        mixed = pbf[a] != pbf[b]
        pitch = self.pitch[ids]
        touching[mixed] = distance_sq[mixed] <= (.5 * (pitch[a[mixed]] + pitch[b[mixed]]))**2
        rise = delta @ up
        forward, backward = touching & (rise > 0), touching & (rise < 0)
        source = len(ids)
        rows = np.r_[a[forward], b[backward], np.full(len(roots), source)]
        cols = np.r_[b[forward], a[backward], roots]
        graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(source+1, source+1))
        reached = breadth_first_order(graph, source, return_predecessors=False)
        mask[ids[reached[1:]]] = True
        return mask
