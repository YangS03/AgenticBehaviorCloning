"""Collision-geometry checks on a prepared model IR (no simulation libraries).

Thin primitive colliders stacked flush on, or overlapping, another collider of the same body trap whatever is pressed
into them: once something penetrates past half of the thin geom's thickness, MuJoCo's contact normal for that geom
points the other way and, with the neighbouring collider pushing back, holds the object inside (observed with a
book modelled as a pages box with 3.3 mm cover boxes on top and bottom). One convex collider per solid part avoids it.
"""

THIN_HALF_M = 0.005        # a primitive whose smallest half-extent is below this is "thin"
CONTACT_M = 1e-4           # a gap at most this large still counts as stacked (touching faces)
# MuJoCo geom types with analytic half-extents: sphere, capsule, ellipsoid, cylinder, box.
_EXTENTS = {2: lambda s: (s[0], s[0], s[0]), 3: lambda s: (s[0], s[0], s[0] + s[1]), 4: lambda s: tuple(s[:3]),
            5: lambda s: (s[0], s[0], s[1]), 6: lambda s: tuple(s[:3])}


def _matrix(wxyz):
    w, x, y, z = wxyz
    return ((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)), (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
            (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)))


def _box(geom):
    # Axis-aligned bounds in the body frame of an oriented primitive (conservative for rotated geoms).
    extents = _EXTENTS[geom['type']](geom['size'])
    rotation = _matrix(geom['quat'])
    half = [sum(abs(rotation[i][k]) * extents[k] for k in range(3)) for i in range(3)]
    return [geom['pos'][i] - half[i] for i in range(3)], [geom['pos'][i] + half[i] for i in range(3)], min(extents)


def _broad_face_overlap(a, b, contact):
    # Project the neighbour into the thin geom frame. Its footprint must span the
    # face centre on both in-plane axes, excluding rim and corner contacts.
    ea, eb = (_EXTENTS[g['type']](g['size']) for g in (a, b))
    axis = ea.index(min(ea))
    if sum(e == ea[axis] for e in ea) != 1:
        return False
    ra, rb = (_matrix(g['quat']) for g in (a, b))
    other_axis = eb.index(min(eb))
    if eb.count(min(eb)) == 1 and abs(sum(ra[i][axis] * rb[i][other_axis] for i in range(3))) < 0.99:
        return False
    for k in range(3):
        offset = abs(sum((b['pos'][i] - a['pos'][i]) * ra[i][k] for i in range(3)))
        radius = sum(eb[j] * abs(sum(ra[i][k] * rb[i][j] for i in range(3))) for j in range(3))
        # A small fitting on a much larger panel does not laminate that panel.
        if k != axis and min(ea[k], radius) - max(0, offset - abs(ea[k] - radius)) / 2 < max(ea[k], radius) / 2:
            return False
        if k == axis and (offset > ea[k] + radius + contact):
            return False
    return True


def thin_overlaps(ir, *, thin=THIN_HALF_M, contact=CONTACT_M):
    """Pairs of colliding primitives in the same body that touch or interpenetrate while one of them is thin.

    Returns ``[{'body', 'geoms': (a, b), 'thin_half_m', 'overlap_m'}]`` (names from the IR; empty when clean). Meshes
    are skipped: convex decomposition pieces legitimately share faces.
    """
    names = {b['id']: b['name'] for b in ir.bodies}
    colliders = [g for g in ir.geometries if g['type'] in _EXTENTS and (g['contype'] or g['conaffinity'])]
    by_body = {}
    for g in colliders:
        by_body.setdefault(g['bodyid'], []).append((g, *_box(g)))
    found = []
    for body, items in by_body.items():
        for i, (a, alo, ahi, athin) in enumerate(items):
            for b, blo, bhi, bthin in items[i + 1:]:
                depth = min(min(ahi[k], bhi[k]) - max(alo[k], blo[k]) for k in range(3))
                if depth >= -contact and (athin < thin and _broad_face_overlap(a, b, contact)
                                          or bthin < thin and _broad_face_overlap(b, a, contact)):
                    found.append({'body': names.get(body, str(body)), 'geoms': (a['name'], b['name']),
                                  'thin_half_m': round(min(athin, bthin), 6), 'overlap_m': round(depth, 6)})
    return found


def describe(findings):
    return '; '.join(f"{f['body']}: {f['geoms'][0]} / {f['geoms'][1]} (thin half {f['thin_half_m']*1000:.1f} mm, "
                     f"overlap {f['overlap_m']*1000:.1f} mm)" for f in findings)
