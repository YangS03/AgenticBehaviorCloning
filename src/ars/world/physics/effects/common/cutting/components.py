"""Material components and convex contact blocks on the two sides of a cut."""
import numpy as np


def cut_components(shape, normal, offset):
    # Stable ordering keeps ids reproducible on checkpoint replay.
    return [sorted(side.decompose(), key=lambda c: c.bounding_box())
            for side in shape.split_by_plane(normal, offset)]


def partition_hulls(hulls, sides, normal, offset):
    assigned = [[[] for _ in side] for side in sides]
    bounds = [np.asarray([shape.bounding_box() for shape in side]).reshape(-1, 2, 3)
              for side in sides]
    for hull in hulls:
        for side, boxes, block, owned in zip(sides, bounds, hull.split_by_plane(normal, offset), assigned):
            if block.is_empty():
                continue
            if len(side) == 1:
                owned[0].append(block)
                continue
            low, high = np.reshape(block.bounding_box(), (2, 3))
            hits = np.flatnonzero(((high > boxes[:, 0]) & (low < boxes[:, 1])).all(axis=1))
            for i in hits:
                shape, blocks = side[i], owned[i]
                # Clip an approximate parent hull to the actual branch before
                # convexifying. A hull spanning air cannot bridge two children.
                for chunk in (block ^ shape).decompose():
                    if chunk.volume() > 0:
                        blocks.append(chunk.hull())
    return [(shape, blocks) for side, owned in zip(sides, assigned)
            for shape, blocks in zip(side, owned)]


def cap_sections(sides, kerf):
    """Footprints on the kerf plane, in component index order."""
    import manifold3d as m3d

    footprints = []
    for side in sides:
        for shape in side:
            data = shape.to_mesh64()
            triangles = kerf.project(np.asarray(data.vert_properties)[:, :3])[data.tri_verts]
            caps = triangles[np.max(abs(triangles[:, :, 2]), axis=1) < 1e-9, :, :2]
            footprints.append(m3d.CrossSection(caps, m3d.FillRule.NonZero))
    return footprints


def island_owners(sides, kerf):
    """Each open section island has one material component against each face."""
    caps = cap_sections(sides, kerf)
    boundary = len(sides[0])
    owners = []
    for island in kerf.islands:
        overlap = [(island ^ cap).area() for cap in caps]
        owners.append((int(np.argmax(overlap[:boundary])),
                       boundary + int(np.argmax(overlap[boundary:]))))
    return owners


def connected_groups(count, owners, kerf):
    groups = [{i} for i in range(count)]
    for (i, j), island in zip(owners, kerf.islands, strict=True):
        if not (island ^ kerf.remaining).is_empty():
            a = next(g for g in groups if i in g)
            b = next(g for g in groups if j in g)
            if a is not b:
                a.update(b)
                groups.remove(b)
    return [sorted(g) for g in groups]


def join_groups(assigned, groups):
    import manifold3d as m3d

    result = []
    for group in groups:
        if len(group) == 1:
            result.append(assigned[group[0]])
            continue
        joined = m3d.Manifold.batch_boolean([assigned[i][0] for i in group], m3d.OpType.Add)
        # A connected group encloses one piece. Coincident cap triangles
        # can leave additional zero-volume shells in the Boolean union.
        shape = max(joined.decompose(), key=lambda shell: shell.volume())
        result.append((shape, [block for i in group for block in assigned[i][1]]))
    return result


def shared_section(group, owners, kerf):
    import manifold3d as m3d

    islands = [island for (a, b), island in zip(owners, kerf.islands, strict=True)
               if a in group and b in group]
    return m3d.CrossSection.batch_boolean(islands, m3d.OpType.Add)
