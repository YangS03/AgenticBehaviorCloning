"""Apply scene surface materials (base.contracts.scene.surface_materials) to the model builder before finalize.

Every matched shape gets its material's sliding friction (``sliding_friction``: the declared μ, or the class μ scaled by
roughness and relief). Solver-specific contact terms come after, from the solver's own builder (MuJoCo:
solvers.mujoco.surface_contact, fed the declared collision shapes this returns). A row with ``regions`` replaces the
shape's collision geometry by one sub-shape per slab along the region axis on the same body: boxes stay boxes, a
cylinder cut along its axis stays a cylinder, anything else becomes the convex hull of its points clipped to the slab.
The original shape keeps the body's mass and inertia and its visual (the pieces are drawn instead when it is a visible
primitive); the pieces carry its contact attributes, collision filters and entity.
"""
import copy

import numpy as np

from ars.base.contracts.scene.surface_materials import AXES, CLASSES, resolve_surface_materials, shape_matches

SLAB_MIN = 1.e-4  # m: thinner uncovered slabs are dropped
RELIEF_GAIN = .75  # sliding friction grows by this fraction per unit relief (knurl, tread, weave interlock)


def roughness_gain(roughness):
    """Relative sliding friction at surface roughness r (0.6 + 0.8 r; polish uses it for a dulled or polished finish)."""
    return .6 + .8 * roughness


def sliding_friction(material):
    """Sliding friction μ of a resolved material: the declared value, else the class μ scaled by (0.6 + 0.8 r) and by
    (1 + RELIEF_GAIN relief), both relative to the class's own roughness and relief."""
    if material['friction'] is not None:
        return material['friction']
    row = CLASSES[material['class']]
    return (row['friction'] * roughness_gain(material['roughness']) / roughness_gain(row['roughness'])
            * (1 + RELIEF_GAIN * material['relief']) / (1 + RELIEF_GAIN * row['relief']))


def _flags():
    import newton
    return newton.ShapeFlags


def _shape_lists(builder):
    n = builder.shape_count
    return [k for k, v in vars(builder).items() if k.startswith('shape_') and isinstance(v, list) and len(v) == n]


def _shape_attributes(builder):
    import newton
    shape = newton.Model.AttributeFrequency.SHAPE
    return [a for a in builder.custom_attributes.values() if a.frequency == shape]


def shape_attribute(attribute, index):
    """Value of a per-shape custom attribute at ``index`` (None when unset)."""
    values = attribute.values
    if isinstance(values, dict):
        return values.get(index)
    if values is not None and index < len(values):
        return values[index]
    return None


def set_shape_attribute(attribute, index, value):
    if attribute.values is None:
        attribute.values = {}
    if isinstance(attribute.values, dict):
        attribute.values[index] = value
    else:
        while len(attribute.values) < index:
            attribute.values.append(attribute.default)
        if len(attribute.values) == index:
            attribute.values.append(value)
        else:
            attribute.values[index] = value


def _set_friction(builder, index, material):
    builder.shape_material_mu[index] = float(sliding_friction(material))


def _clone(builder, index, *, label, type, scale, src, xform, visible):
    """A copy of shape ``index`` on its body with new geometry; no mass (the original keeps the body's)."""
    from newton._src.sim.builder import compute_shape_radius
    flags = _flags()
    new = builder.shape_count
    for name in _shape_lists(builder):
        values = getattr(builder, name)
        values.append(copy.copy(values[index]))
    for attribute in _shape_attributes(builder):
        value = shape_attribute(attribute, index)
        if value is not None:
            set_shape_attribute(attribute, new, value)
    builder.body_shapes[builder.shape_body[index]].append(new)
    for a, b in list(builder.shape_collision_filter_pairs):
        if index in (a, b):
            builder.add_shape_collision_filter_pair(new, b if a == index else a)
    builder.shape_label[new], builder.shape_type[new], builder.shape_source[new] = label, type, src
    builder.shape_scale[new] = tuple(float(v) for v in scale)
    builder.shape_transform[new] = xform
    builder.shape_collision_radius[new] = compute_shape_radius(type, builder.shape_scale[new], src)
    builder.shape_flags[new] = (builder.shape_flags[index] | int(flags.VISIBLE)) if visible else (
        builder.shape_flags[index] & ~int(flags.VISIBLE))
    return new


def _points(builder, index):
    """Surface points of shape ``index`` in its own frame (scaled)."""
    import newton
    from ars.world.assets.geometry.tessellate import tessellate
    kind = newton.GeoType(int(builder.shape_type[index]))
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        return np.asarray(builder.shape_source[index].vertices, dtype=np.float64) * np.asarray(builder.shape_scale[index])
    vertices, _ = tessellate(kind.name, builder.shape_scale[index])
    return np.asarray(vertices, dtype=np.float64)


def _slab_hull(points, axis, lo, hi):
    """(vertices, triangles) of the convex hull of ``points`` clipped to lo <= p[axis] <= hi, or None when empty."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    hull = ConvexHull(points)
    cut = np.zeros((2, 4))
    cut[0, axis], cut[0, 3] = 1., -hi
    cut[1, axis], cut[1, 3] = -1., lo
    halfspaces = np.vstack([hull.equations, cut])
    # Chebyshev centre: the interior point farthest from every face.
    norms = np.linalg.norm(halfspaces[:, :3], axis=1)
    result = linprog(np.r_[0., 0., 0., -1.], A_ub=np.c_[halfspaces[:, :3], norms], b_ub=-halfspaces[:, 3],
                     bounds=[(None, None)] * 3 + [(0, None)])
    if not result.success or result.x[3] < 1.e-6:
        return None
    vertices = HalfspaceIntersection(halfspaces, result.x[:3]).intersections
    piece = ConvexHull(vertices)
    faces = piece.simplices.copy()
    centre = vertices[piece.vertices].mean(0)
    for f in faces:  # outward winding
        a, b, c = vertices[f]
        if np.dot(np.cross(b - a, c - a), a - centre) < 0:
            f[1], f[2] = f[2], f[1]
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3).astype(np.int32)


def _slabs(row, extent):
    """[(name, lo, hi, material)] covering ``extent`` along the row's region axis: the regions clipped to it and the
    uncovered rest (``rest<k>``) with the row's own material."""
    lo, hi = extent
    slabs, cursor, rest = [], lo, 0
    for region in sorted(row['regions'], key=lambda r: r['range']):
        a, b = max(region['range'][0], lo), min(region['range'][1], hi)
        if b - a < SLAB_MIN:
            continue
        if a - cursor >= SLAB_MIN:
            slabs.append((f'rest{rest}', cursor, a, row))
            rest += 1
        slabs.append((region['name'], a, b, region))
        cursor = b
    if hi - cursor >= SLAB_MIN:
        slabs.append((f'rest{rest}', cursor, hi, row))
    return slabs


def _split(builder, index, row):
    """Replace the collision geometry of shape ``index`` by the slabs of ``row``; returns {piece index: material}."""
    import newton
    import warp as wp
    flags = _flags()
    axis = AXES[row['regions'][0]['axis']]
    kind = newton.GeoType(int(builder.shape_type[index]))
    scale = np.asarray(builder.shape_scale[index], dtype=np.float64)
    points = _points(builder, index)
    slabs = _slabs(row, (float(points[:, axis].min()), float(points[:, axis].max())))
    if not any(material is not row for *_, material in slabs):
        raise ValueError(f'surface_materials {row["shapes"]!r}: no region overlaps shape {builder.shape_label[index]!r}')
    primitive = kind in (newton.GeoType.BOX, newton.GeoType.CYLINDER, newton.GeoType.CAPSULE, newton.GeoType.SPHERE,
                         newton.GeoType.ELLIPSOID)
    visible = bool(builder.shape_flags[index] & int(flags.VISIBLE)) and primitive
    base = wp.transform(*builder.shape_transform[index])
    pieces = {}
    for name, lo, hi, material in slabs:
        label = f'{builder.shape_label[index]}@{name}'
        offset = np.zeros(3)
        if kind == newton.GeoType.BOX or (kind == newton.GeoType.CYLINDER and axis == 2):
            offset[axis] = (lo + hi) / 2
            size = scale.copy()
            size[axis if kind == newton.GeoType.BOX else 1] = (hi - lo) / 2
            if kind == newton.GeoType.CYLINDER:
                size[2] = 0.
            geometry = dict(type=kind, scale=size, src=None)
        else:
            clipped = _slab_hull(points, axis, lo, hi)
            if clipped is None:
                continue
            geometry = dict(type=newton.GeoType.CONVEX_MESH, scale=(1., 1., 1.), src=newton.Mesh(*clipped))
        xform = base * wp.transform(wp.vec3(*offset), wp.quat_identity())
        piece = _clone(builder, index, label=label, xform=xform, visible=visible, **geometry)
        _set_friction(builder, piece, material)
        pieces[piece] = material
    collide = int(flags.COLLIDE_SHAPES) | int(flags.COLLIDE_PARTICLES)
    builder.shape_flags[index] &= ~collide
    if visible:
        builder.shape_flags[index] &= ~int(flags.VISIBLE)
    return pieces


def apply_surface_materials(builder, config, shape_entities):
    """Sliding friction of every shape a surface material row matches, region pieces split off; returns {shape index:
    resolved material} of the collision shapes that took one (the solver builder's input). Raises for a row that
    matches no shape."""
    rows = resolve_surface_materials(config.surface_materials)
    if not rows:
        return {}
    flags = _flags()
    collide = int(flags.COLLIDE_SHAPES) | int(flags.COLLIDE_PARTICLES)
    owner = {shape: entity for entity, shapes in shape_entities.items() for shape in shapes}
    declared, used = {}, set()
    for index in range(builder.shape_count):
        label = str(builder.shape_label[index])
        row = next((r for r in rows if shape_matches(label, r['shapes'])), None)
        if row is None:
            continue
        used.add(id(row))
        if row.get('regions') and builder.shape_flags[index] & collide:
            pieces = _split(builder, index, row)
            for piece in pieces:
                if index in owner:
                    shape_entities[owner[index]] = (*shape_entities[owner[index]], piece)
            declared.update(pieces)
        else:
            _set_friction(builder, index, row)
            if builder.shape_flags[index] & collide:
                declared[index] = row
    missing = [r['shapes'] for r in rows if id(r) not in used]
    if missing:
        raise ValueError(f'surface_materials {missing} match no shape; shape labels: '
                         f'{[str(v) for v in builder.shape_label][:40]}')
    return declared
