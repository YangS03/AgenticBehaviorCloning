"""Visual vs collision geometry per body (``ars.geometry-consistency.v1``): what the final view shows should be what
collides -- nothing invisible that collides, nothing visible that passes through.

``roles`` sorts every non-plane shape, per body and in the body frame (so for every pose): a collider is ``collider``
when at least half of its box lies inside the box of the body's shown shapes (the final view's), else ``invisible``;
a shown non-colliding shape is ``ghost`` when at least half of its box lies inside the box of the body's colliders,
else ``passes``. ``check`` reports per body, at one recorded pose: those counts, ``box_iou`` (world box of the shown
shapes, collider fallbacks left out, vs that of the colliders), ``volume_ratio`` (collider box volume / shown box
volume), ``surface_deviation_m`` (the COL-02 measure, ``ars.world.assets.collision.fidelity.deviation``: two-way maximum distance
between the shown surface and the exposed collider surface, which sees the millimetre offsets a box IoU cannot; only
for bodies with shown-only shapes) and,
from each camera view given, ``silhouette_iou`` (``silhouettes``: pixels where the body's shown shapes are the nearest
surface vs where its colliders are, two ``newton_warp`` segment renders; ``None`` when other bodies hide most of
it in either render, so an occluded body reads n/a instead of 0). Findings are warnings, never failures. World-fixed
shapes count as the body ``world``; planes are left out.
"""
SCHEMA = 'ars.geometry-consistency.v1'
LIMITS = dict(inside_min=.5, box_iou_min=.5, silhouette_iou_min=.5, silhouette_min_pixels=64, silhouette_occluded_max=.5,
              surface_deviation_max_m=.005)
SURFACE_SAMPLES = 20000  # per side and body: large bodies are sampled coarser than COL-02's 2 mm
WORST = 10
PAD_M = 1e-3  # boxes grow by this so flat shapes keep a volume


def _shape_points(scene, shape):
    import numpy as np
    from ars.world.assets.geometry.tessellate import tessellate
    if shape.type in ('MESH', 'CONVEX_MESH'):
        return np.asarray(scene.meshes[shape.index].vertices, dtype=np.float64) * np.asarray(shape.scale, dtype=np.float64)
    vertices, _ = tessellate(shape.type, shape.scale, segments=12, source=scene.meshes.get(shape.index))
    return np.asarray(vertices, dtype=np.float64)


def _shape_surface(scene, shape, convex):
    """trimesh surface of a shape in its body frame (colliders as the convex hulls the engine collides)."""
    import numpy as np
    import trimesh
    from ars.world.assets.geometry.tessellate import tessellate
    if shape.type in ('MESH', 'CONVEX_MESH'):
        source = scene.meshes[shape.index]
        vertices = np.asarray(source.vertices, dtype=np.float64) * np.asarray(shape.scale, dtype=np.float64)
        faces = np.asarray(source.indices, dtype=np.int64).reshape(-1, 3)
    else:
        vertices, faces = tessellate(shape.type, shape.scale, segments=24, source=scene.meshes.get(shape.index))
    mesh = trimesh.Trimesh(_transform(shape.local_pose, np.asarray(vertices, dtype=np.float64)), np.asarray(faces), process=False)
    return mesh.convex_hull if convex else mesh


def surface_deviation(scene, shown, colliders):
    """COL-02 between a body's shown shapes and its colliders (body frame), metres; None when it cannot be sampled."""
    import trimesh
    from ars.world.assets.collision import fidelity
    try:
        visual = trimesh.util.concatenate([_shape_surface(scene, s, False) for s in shown])
        hulls = [_shape_surface(scene, s, True) for s in colliders]
        value = fidelity.deviation(visual, hulls, max_samples=SURFACE_SAMPLES)['max_m']
    except Exception:  # a shape trimesh cannot hull or sample: the box IoU still reports this body
        return None
    return value if value != float('inf') else None


def _transform(pose, points):
    import numpy as np
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(pose[3:7]).apply(points) + np.asarray(pose[:3])


def _compose(a, b):
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_quat(a[3:7])
    return [*(rotation.apply(b[:3]) + a[:3]), *(rotation * Rotation.from_quat(b[3:7])).as_quat()]


def _box(scene, shapes, body_q=None):
    """Axis-aligned box of ``shapes`` in the world at ``body_q`` (rows per body), or in their body frame (None)."""
    import numpy as np
    def pose(s):
        if body_q is None or s.body < 0:
            return s.local_pose
        return _compose(np.asarray(body_q[s.body], dtype=np.float64), s.local_pose)
    points = np.concatenate([_transform(pose(s), _shape_points(scene, s)) for s in shapes])
    return points.min(0) - PAD_M, points.max(0) + PAD_M


def _volume(box):
    import numpy as np
    return float(np.prod(np.clip(box[1] - box[0], 0., None)))


def _overlap(a, b):
    import numpy as np
    return _volume((np.maximum(a[0], b[0]), np.minimum(a[1], b[1])))


def body_shapes(scene):
    """{body: (shown shapes, colliders)}: every body with a non-plane shape; -1 holds the world-fixed ones."""
    bodies = {}
    for s in scene.shapes:
        if s.type == 'PLANE' or not (s.visual or s.collision):
            continue
        shown, colliders = bodies.setdefault(s.body, ([], []))
        if s.visual:
            shown.append(s)
        if s.collision:
            colliders.append(s)
    return bodies


def roles(scene):
    """{shape index: 'collider' | 'invisible' | 'ghost' | 'passes'} (see the module doc)."""
    result = {}
    for shown, colliders in body_shapes(scene).values():
        shown_box = _box(scene, shown) if shown else None
        collider_box = _box(scene, colliders) if colliders else None
        for s in colliders:
            box = _box(scene, [s])
            inside = _overlap(box, shown_box) / _volume(box) if shown_box is not None else 0.
            result[s.index] = 'collider' if inside >= LIMITS['inside_min'] else 'invisible'
        for s in shown:
            if s.collision:
                continue
            box = _box(scene, [s])
            inside = _overlap(box, collider_box) / _volume(box) if collider_box is not None else 0.
            result[s.index] = 'ghost' if inside >= LIMITS['inside_min'] else 'passes'
    return result


def collision_display(scene):
    """``scene`` showing exactly its colliders."""
    from dataclasses import replace
    from ars.world.render.scene import shapes_only
    return replace(shapes_only(scene), shapes=tuple(replace(s, visual=s.collision) for s in scene.shapes))


def silhouettes(execution, scene, state, views):
    """{body: {view index: iou}} from ``newton_warp`` segment renders of the final view's shapes and of the colliders."""
    import numpy as np
    from ars.world.render.registry import segment_renderer
    from ars.world.render.scene import shapes_only
    body_of = np.full(max((s.index for s in scene.shapes), default=-1) + 2, -1, dtype=np.int64)
    for s in scene.shapes:
        body_of[s.index] = s.body
    masks = []
    for which in (shapes_only(scene), collision_display(scene)):
        renderer = segment_renderer(execution, which)
        try:
            rows = []
            for view in views:
                segment = renderer.render(state, [view], frozenset({'segment'}))[0]['segment']
                rows.append(np.where(segment >= 0, body_of[np.clip(segment, 0, len(body_of) - 1)], -1))
            masks.append(rows)
        finally:
            renderer.close()
    result = {}
    for v, (visual, collision) in enumerate(zip(*masks)):
        for body in set(np.unique(visual).tolist()) | set(np.unique(collision).tolist()):
            if body >= 0:
                iou = silhouette_iou(visual, collision, body)
                if iou != 'empty':
                    result.setdefault(body, {})[v] = iou
    return result


def silhouette_iou(visual, collision, body):
    """IoU of `body` in two body-id masks over the pixels no other body covers in either; None (n/a) when other bodies
    hide more than silhouette_occluded_max of its union (a held mug behind gripper pads is occluded, not a mismatch) or
    too few pixels stay visible; 'empty' when the body has too few pixels at all."""
    import numpy as np
    a, b = visual == body, collision == body
    union = a | b
    if np.count_nonzero(union) < LIMITS['silhouette_min_pixels']:
        return 'empty'
    hidden = union & (((visual >= 0) & ~a) | ((collision >= 0) & ~b))
    seen = union & ~hidden
    if (np.count_nonzero(hidden) > LIMITS['silhouette_occluded_max'] * np.count_nonzero(union)
            or np.count_nonzero(seen) < LIMITS['silhouette_min_pixels']):
        return None
    return int(np.count_nonzero(a & b & seen)) / int(np.count_nonzero(seen))


def check(scene, body_q, silhouette=None, view_names=()):
    """The report for one pose: ``body_q`` rows (px, py, pz, qx, qy, qz, qw) per body; ``silhouette`` from
    ``silhouettes`` (or None); ``view_names`` name its view indices."""
    role = roles(scene)
    rows = []
    for body, (shown, colliders) in sorted(body_shapes(scene).items()):
        own = [s for s in shown if not s.display_fallback]
        invisible = sum(role.get(s.index) == 'invisible' for s in colliders)
        passes = sum(role.get(s.index) == 'passes' for s in shown)
        box_iou = volume_ratio = deviation = None
        if own and colliders:
            a, b = _box(scene, own, body_q), _box(scene, colliders, body_q)
            inter = _overlap(a, b)
            box_iou = round(inter / (_volume(a) + _volume(b) - inter), 3)
            volume_ratio = round(_volume(b) / _volume(a), 3)
            if any(not s.collision for s in own):  # shapes that both show and collide match themselves
                deviation = surface_deviation(scene, own, colliders)
                deviation = None if deviation is None else round(deviation, 4)
        views = {view_names[v] if v < len(view_names) else str(v): None if iou is None else round(iou, 3)
                 for v, iou in ((silhouette or {}).get(body) or {}).items()}
        low = [f'{invisible} collider(s) without a shown counterpart (invisible but collide)'] if invisible else []
        low += [f'{passes} shown shape(s) without a collider (visible but pass through)'] if passes else []
        low += [f'box IoU {box_iou:.2f}'] if box_iou is not None and box_iou < LIMITS['box_iou_min'] else []
        low += [f'surface deviation {deviation * 1000:.1f} mm'] if deviation is not None and \
            deviation > LIMITS['surface_deviation_max_m'] else []
        low += [f'{name} silhouette IoU {iou:.2f}' for name, iou in views.items()
                if iou is not None and iou < LIMITS['silhouette_iou_min']]
        rows.append(dict(body=body, label='world' if body < 0 else scene.body_labels[body], invisible_colliders=invisible,
                         pass_through_shapes=passes, box_iou=box_iou, volume_ratio=volume_ratio,
                         surface_deviation_m=deviation, silhouette_iou=views, low=low))
    rows.sort(key=lambda r: (not r['low'], r['invisible_colliders'] == 0 and r['pass_through_shapes'] == 0,
                             min([1. if r['box_iou'] is None else r['box_iou'],
                                  *(iou for iou in r['silhouette_iou'].values() if iou is not None)])))
    warnings = [f"{r['label']}: {'; '.join(r['low'])}" for r in rows if r['low']]
    return dict(schema=SCHEMA, limits=LIMITS, bodies=len(rows), flagged=len(warnings), worst=rows[:WORST],
                warnings=warnings[:WORST])
