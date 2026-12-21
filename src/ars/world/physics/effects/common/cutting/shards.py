"""Finite shell walls and impact-centered Voronoi cells in body coordinates."""
import manifold3d as m3d
import numpy as np
import trimesh

from ars.world.physics.effects.common.cutting.geometry import solid


def shell_geometry(mesh, thickness):
    outer, faces = mesh.vertices, mesh.faces
    inner = outer - thickness * mesh.vertex_normals
    vertices = np.vstack((outer, inner))
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, index, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    a, b = edges[index[counts == 1]].T
    n = len(outer)
    wall = np.vstack((faces, faces[:, ::-1]+n, np.c_[b, a, a+n], np.c_[b, a+n, b+n]))
    side = np.repeat([0., 1.], n)
    shape = m3d.Manifold(m3d.Mesh64(np.c_[vertices, side], wall.astype(np.uint64)))
    # Small contiguous convex contact patches leave the cavity open.
    neighbors = [[] for _ in faces]
    for i, j in mesh.face_adjacency:
        neighbors[i].append(j)
        neighbors[j].append(i)
    free = set(range(len(faces)))
    hulls = []
    while free:
        i = min(free)
        patch = [i]
        free.remove(i)
        for j in patch:
            for k in neighbors[j]:
                if k in free and len(patch) < 12 and mesh.face_normals[i] @ mesh.face_normals[k] > .90:
                    patch.append(k)
                    free.remove(k)
        ids = np.unique(faces[patch])
        hulls.append(solid(trimesh.convex.convex_hull(vertices[np.r_[ids, ids+n]])))
    return shape, hulls


def impact_sites(part, point, count):
    # Farthest-point sampling at higher density near the impact.
    mesh = part.mesh
    vertices, faces = mesh.vertices, mesh.triangles_center
    if part.spec.fracture.thickness_m:
        wall = part.shape.to_mesh64()
        outer = wall.vert_properties[:, 3] == 0.
        vertices = vertices[outer]
        faces = faces[outer[wall.tri_verts].all(axis=1)]
    candidates = np.vstack((vertices, faces))
    first = int(np.linalg.norm(candidates - point, axis=1).argmin())
    distance = np.linalg.norm(candidates - candidates[first], axis=1)
    radius = distance.max()
    # Fixed disorder on the mesh breaks the symmetry of tessellated primitives.
    disorder = np.random.default_rng(0).uniform(.75, 1.25, len(distance))
    weight = disorder / (.3 + distance/radius)**2
    selected = [first, int(distance.argmax())]
    spacing = distance.copy()
    for _ in range(2, min(count, len(distance))):
        spacing = np.minimum(spacing, np.linalg.norm(candidates - candidates[selected[-1]], axis=1))
        selected.append(int(np.argmax(spacing * weight)))
    return candidates[selected].tolist()


def cells(part, sites):
    sites = np.asarray(sites)
    for i, site in enumerate(sites):
        shape, hulls, caps = part.shape, part.hulls, []
        for j, other in enumerate(sites):
            if i == j:
                continue
            normal = site - other
            normal /= np.linalg.norm(normal)
            offset = float(normal @ ((site + other) / 2))
            shape = shape.trim_by_plane(normal, offset)
            hulls = [h for block in hulls if not (h := block.trim_by_plane(normal, offset)).is_empty()]
            caps.append((normal, offset))
        chunks = [chunk for chunk in shape.decompose() if chunk.volume() > 0]
        for chunk in chunks:
            blocks = hulls if len(chunks) == 1 else [
                island.hull() for hull in hulls for island in (hull ^ chunk).decompose() if island.volume() > 0
            ]
            yield chunk, blocks, tuple(caps)
