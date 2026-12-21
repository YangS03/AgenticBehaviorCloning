"""Small geometry helpers of the ARS tools: pose math and shape / world bounding boxes."""
import math

from ars.base.contracts.world_frame import compose_pose, qaxis, qmul


def qrot(q, v):
    x, y, z, w = q
    tx, ty, tz = 2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])
    return [v[0]+w*tx+y*tz-z*ty, v[1]+w*ty+z*tx-x*tz, v[2]+w*tz+x*ty-y*tx]


def compose(a, b):
    """World pose of b given in frame a; poses are [px,py,pz,qx,qy,qz,qw]."""
    return compose_pose(a, b)


def shape_box(shape, read_vertices):
    """Shape-local AABB (lo, hi) of one published shape, or None (planes; unreadable meshes). Scale conventions follow
    the editor viewport: BOX half extents, SPHERE radius, CAPSULE/CYLINDER radius + half height along local Z."""
    kind, s = shape.get('type'), shape.get('scale') or [1, 1, 1]
    if kind == 'BOX':
        half = [abs(s[0]), abs(s[1]), abs(s[2])]
    elif kind == 'SPHERE':
        half = [abs(s[0])] * 3
    elif kind == 'CAPSULE':
        half = [abs(s[0]), abs(s[0]), abs(s[1]) + abs(s[0])]
    elif kind == 'CYLINDER':
        half = [abs(s[0]), abs(s[0]), abs(s[1])]
    elif kind == 'MESH':
        vertices = read_vertices(shape.get('asset_id'))
        if not vertices:
            return None
        axes = [[v * s[i] for v in vertices[i::3]] for i in range(3)]
        return [min(a) for a in axes], [max(a) for a in axes]
    else:
        return None
    return [-h for h in half], half


def world_box(pose, lo, hi):
    """World AABB of a local box placed at `pose` (its 8 corners)."""
    corners = [compose_pose(pose, [x, y, z, 0, 0, 0, 1])[:3] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return [min(c[i] for c in corners) for i in range(3)], [max(c[i] for c in corners) for i in range(3)]
