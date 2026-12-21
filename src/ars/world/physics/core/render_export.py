"""Newton Model -> ``ars.render-scene.v1`` (base.contracts.render.scene): the one place render consumers' static facts are
read from a Newton model.

``export_render_scene`` copies the six static shape arrays to the host once (inside ``read_state``); the caller
caches the result on its key (``world.render.scene.render_scene``), so steady frames read nothing back. Mesh sources
are the model's own ``shape_source`` objects, not copies.
"""
from types import MappingProxyType

from ars.base.contracts.physics.threads import is_thread_part
from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.scene import RenderScene, RenderShape, particle_render_style, ribbon_layout


SHOWN_GEOM_GROUPS = (0, 1, 2)  # MuJoCo's default mjvOption.geomgroup; groups 3-5 hold collision/helper previews


def _hidden_shapes(model):
    """``(hidden, grouped)``: shape indices MuJoCo's default viewer does not draw (MJCF ``group`` 3-5 from
    ``mujoco:geom_group``, or alpha 0), and whether the model carries MJCF geom groups at all."""
    groups = getattr(getattr(model, 'mujoco', None), 'geom_group', None)
    hidden = set()
    if groups is not None:
        hidden.update(i for i, g in enumerate(groups.numpy().tolist()) if g not in SHOWN_GEOM_GROUPS)
    opacity = getattr(model, 'shape_opacity', None)
    if opacity is not None:
        hidden.update(i for i, a in enumerate(opacity.numpy().tolist()) if a <= 0.)
    return hidden, groups is not None


def export_render_scene(execution, key=()):
    """Every non-site shape that is shown or collides, in shape order, plus mesh sources and body labels.

    Shapes MuJoCo's default viewer hides are never shown, not even as a display fallback: a body left without a shown
    non-site shape displays its colliders except those in MJCF groups 3-5 or with alpha 0 (e.g. a gripper pad body that
    only holds group-3 contact boxes stays invisible, as in MuJoCo, so camera images never show collision proxies).
    A collider MuJoCo's default viewer draws (MJCF group 0-2, alpha > 0) is shown unless a visible mesh already supplies its exact surface:
    Newton's MJCF import hides every collider once the model has visual geoms, which lost e.g. a printed fixture whose
    plate geoms collide and whose only visual geom is a thread detail.
    """
    import newton
    model = execution.model
    labels = list(model.shape_label)
    unseen = {index for b in execution.model_bindings for index in b.sites.values()}
    unseen |= {index for index, label in enumerate(labels) if is_thread_part(label)}
    body_labels = tuple(model.body_label)
    body_worlds = tuple(model.body_world.numpy().tolist())
    with execution.read_state():
        types = model.shape_type.numpy().tolist()
        bodies = model.shape_body.numpy().tolist()
        worlds = model.shape_world.numpy().tolist()
        transforms = model.shape_transform.numpy().tolist()
        scales = model.shape_scale.numpy().tolist()
        flags = model.shape_flags.numpy().tolist()
        colors = model.shape_color.numpy().tolist()
        hidden, grouped = _hidden_shapes(model)
    visible_flag, collide_flag = int(newton.ShapeFlags.VISIBLE), int(newton.ShapeFlags.COLLIDE_SHAPES)
    # Shapes MuJoCo's default viewer hides (MJCF geom groups 3-5, alpha 0) are never displayed; MJCF rgba is sRGB-encoded
    # (robots and passive objects alike).
    srgb = frozenset(execution.render_srgb).union(*(b.render_srgb for b in execution.model_bindings))
    visible_bodies = {body for index, body in enumerate(bodies)
                      if index not in unseen and index not in hidden and flags[index] & visible_flag}
    materials = {i: m for b in execution.model_bindings for i, m in b.render_materials.items()} | execution.render_materials
    from ars.base.contracts.physics.effects import effect
    cutting = effect(execution, 'cutting')
    sources = model.shape_source
    # Newton creates separate Mesh objects for visual and collision copies. Match geometry
    # in body-local coordinates, independently of either mesh's material or UVs.
    import numpy as np
    def mesh_slot(i):
        return worlds[i], bodies[i], tuple(transforms[i]), tuple(scales[i])

    mesh_kind = int(newton.GeoType.MESH)
    visible_meshes = {}
    for i, kind in enumerate(types):
        if (kind == mesh_kind and i not in unseen and i not in hidden
                and flags[i] & visible_flag and not flags[i] & collide_flag):
            visible_meshes.setdefault(mesh_slot(i), []).append(sources[i])

    def has_visual_copy(i):
        return any(np.array_equal(mesh.vertices, sources[i].vertices)
                   and np.array_equal(mesh.indices, sources[i].indices)
                   for mesh in visible_meshes.get(mesh_slot(i), ()))

    shapes = []
    for index, (kind, body, pose, scale) in enumerate(zip(types, bodies, transforms, scales, strict=True)):
        if index in unseen:
            continue
        # The prefix is fixed across splits except for live static pose edits.
        if cutting and index < cutting.pieces.first_shape:
            saved = cutting.pieces.render_shapes.get(index)
            if saved is not None and saved.local_pose == pose:
                shapes.append(saved)
                continue
        source_visual = bool(flags[index] & visible_flag)
        collision = bool(flags[index] & collide_flag)
        drawn_by_mujoco = grouped and index not in hidden  # MJCF group 0-2, alpha > 0
        display_fallback = (not source_visual and collision and index not in hidden
                            and (body not in visible_bodies or drawn_by_mujoco)
                            and (kind != mesh_kind or not has_visual_copy(index)))
        visual = (source_visual and index not in hidden) or display_fallback
        if not visual and not collision:
            continue
        name, material, color, shape_srgb = newton.GeoType(kind).name, materials.get(index), colors[index], index in srgb
        if material is not None and 'path' in material:  # an MJCF colour texture
            uvs = getattr(sources[index], 'uvs', None)
            why = mjcf_texture.unsupported(material, name, uvs is not None and len(uvs) == len(sources[index].vertices))
            if why is not None:
                import sys
                print(f"ARS render: TEXTURE_UNSUPPORTED: {why} ({labels[index]}); its mean colour is shown", file=sys.stderr)
                material = mjcf_texture.fallback(material)
                color, shape_srgb = list(material['fields']['base_color']), False
        shapes.append(RenderShape(index, name, body, pose, scale, color, visual, source_visual, display_fallback,
                                  collision, labels[index], material, srgb=shape_srgb, world=worlds[index]))
        if cutting and index < cutting.pieces.first_shape:
            cutting.pieces.render_shapes[index] = shapes[-1]
    meshes = MappingProxyType({s.index: sources[s.index] for s in shapes if s.type in ('MESH', 'CONVEX_MESH', 'HFIELD')})
    from ars.base.contracts.physics.effects import render_channel, surface_effects
    providers = [e.render() for e in surface_effects(execution)]
    def collect(key):
        return tuple(row for provider in providers for row in provider.get(key, ()))
    surfaces = splats = tubes = ()
    particles = getattr(getattr(execution, 'config', None), 'particles', ())
    uipc_cfg = getattr(getattr(execution, 'config', None), 'cloth_uipc', None)
    liquid_shell = getattr(uipc_cfg, 'liquid_shell', None) if uipc_cfg is not None else None
    if particles:
        from ars.world.physics.core.particles.seeding import recipe
        fill_names = collect('shell_fills')
        rows = []
        for entity, (name, start, end) in zip(particles, execution.particle_spans, strict=True):
            if entity.material == 'filled_shell':
                continue
            kind, spacing, _ = recipe(entity)
            fill = name in fill_names
            style = 'points' if fill else particle_render_style(kind.phase, opaque=kind.name == 'milk')
            axes = (kind.grain_axes_m,) if kind.grain_axes_m and not fill else ()
            rows.append((name, start, end, (.4 if fill else .8) * spacing, entity.color or kind.color,
                         style, kind.name == 'water', *axes))
        splats = tuple(rows)
    elif model.particle_count:
        # Cables (pieces '<cable>/<n>' once cut) are polylines: drawn as tubes of their radius.
        cables = {c.name: c for c in getattr(getattr(execution, 'config', None), 'cables', ())}
        tubes = tuple((name, start, end, cables[name.split('/')[0]].radius, None)
                      for name, start, end in execution.particle_spans if name.split('/')[0] in cables)
        faces = model.tri_indices.numpy() if model.tri_count else None
        surfaces = tuple((name, start, end, faces[(faces[:, 0] >= start) & (faces[:, 0] < end)] - start
                          if faces is not None else (), None) for name, start, end in execution.particle_spans
                         if name.split('/')[0] not in cables)
    strands = list(collect('strands'))
    config = getattr(execution, 'config', None)
    rods = {r.name: r for r in (*getattr(config, 'rods', ()), *getattr(config, 'cables', ()))}
    cable_names = {c.name for c in getattr(config, 'cables', ())}
    if rods:
        capsules = {s.body: s for s in shapes if s.type == 'CAPSULE'}
        for name, start, end in execution.rod_spans:
            chain = [capsules[i] for i in range(start, end)]
            lengths = tuple(2*s.scale[1] for s in chain)
            strands.append((name, 'body', start, end, rods[name].radius, chain[0].color, lengths))
        # Cables are drawn as particle tubes above; only particle rods become strands here.
        for name, start, end in execution.particle_spans:
            if name in rods and name not in cable_names:
                strands.append((name, 'particle', start, end, rods[name].radius, None, ()))
        surfaces = tuple(s for s in surfaces if s[0] not in rods)
    sfluid_sys = render_channel(execution, 'fluid_meshes')
    return RenderScene(tuple(shapes), meshes, body_labels, int(model.world_count), str(model.device), tuple(key),
                       skins=getattr(execution, 'render_skins', ()),
                       particle_surfaces=surfaces, particle_splats=splats, particle_tubes=tubes, particle_shells=_cloth_shells(execution),
                       particle_covers=_soft_covers(execution),
                       effect_surfaces=collect('surfaces'), effect_shells=collect('shells'),
                       surface_fluid_meshes=sfluid_sys.render_meshes() if sfluid_sys is not None else (), body_worlds=body_worlds,
                       surface_materials=collect('materials'), strands=tuple(strands),
                       ribbons=ribbon_layout(providers),
                       effect_layout=tuple((len(p.get('surfaces', ())), len(p.get('strands', ())))
                                           for p in providers),
                       contact_shells=(liquid_shell,) if liquid_shell else ())


def _cloth_shells(execution):
    """(name, flattened rest surface [m], half thickness) of every membrane cloth (Newton/FBA and libuipc)."""
    config = getattr(execution, 'config', None)
    if config is None:
        return ()
    cloths = getattr(config, 'cloths', ()) or ()
    uipc = getattr(config, 'cloth_uipc', None)
    uipc_cloths = getattr(uipc, 'cloths', ()) if uipc is not None else ()
    if not cloths and not uipc_cloths:
        return ()
    import numpy as np
    from ars.world.assets.shapes.shell import cloth_surface, flat_layout
    shells = []
    if cloths:
        spans = {name: start for name, start, _ in execution.particle_spans}
        radius = execution.model.particle_radius.numpy()
        for c in cloths:
            if c.slab is None and c.name in spans:
                shells.append((c.name, flat_layout(*cloth_surface(c)), float(radius[spans[c.name]])))
    for c in uipc_cloths:
        if getattr(c, 'back_color', None) is not None or getattr(c, 'plastic_bending', None) is not None:
            continue
        vertices, faces = cloth_surface(c)
        corners = vertices[faces]
        edge = float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).mean())
        half = float(c.thickness) if c.thickness is not None else min(1e-3, .15 * edge)
        shells.append((c.name, flat_layout(vertices, faces), half))
    return tuple(shells)


def _soft_covers(execution):
    """(name, rest texture coordinates [m], subdivisions, smoothing) of every soft volume: its rest particles in the
    soft's frame, projected on the two longest axes of their extent (a cushion's top and bottom take the same map)."""
    config = getattr(execution, 'config', None)
    if config is None or not getattr(config, 'softs', ()) or not execution.model.particle_count:
        return ()
    import numpy as np
    from ars.base.contracts.world_frame import rotation_matrix
    spans = {name: (start, end) for name, start, end in execution.particle_spans}
    rest = execution.model.particle_q.numpy()
    rows = []
    for soft in config.softs:
        if soft.name not in spans:
            continue
        start, end = spans[soft.name]
        local = (rest[start:end] - np.asarray(soft.position)) @ np.asarray(rotation_matrix(soft.quaternion))
        axes = np.sort(np.argsort(np.ptp(local, axis=0))[1:])
        uv = local[:, axes] - local[:, axes].min(axis=0)
        cover = soft.cover
        rows.append((soft.name, uv, cover.subdivisions if cover else 0, cover.smoothing if cover else 0.))
    return tuple(rows)
def body_poses(state):
    """Device transforms for rigid skins, shared by live and recorded states."""
    return state.body_q


class RecordedPoses:
    """A render-only state of ``execution``'s model whose rigid body poses come from a recording, not from its steps:
    renderers draw ``state`` after ``set(body_q)`` (rows (px, py, pz, qx, qy, qz, qw), one per model body)."""

    def __init__(self, execution):
        self._model = execution.model
        self.state = execution.model.state()
        from ars.base.contracts.physics.effects import effect
        self._uipc = effect(execution, 'cloth_uipc')

    def set(self, body_q, particle_q=None, effect_q=None, particle_flags=None):
        import numpy as np
        if self.state.body_q is not None:
            self.state.body_q.assign(np.asarray(body_q, dtype=np.float32).reshape(-1, 7))
        if particle_q is not None:
            pts = np.asarray(particle_q, dtype=np.float32)
            if self.state.particle_q is not None and len(self.state.particle_q):
                self.state.particle_q.assign(pts)
            elif self._uipc is not None and effect_q is None:
                self._uipc.vertices.assign(pts)
        if particle_flags is not None and self._model.particle_flags is not None:
            self._model.particle_flags.assign(np.asarray(particle_flags, dtype=np.int32))
        if effect_q is not None and self._uipc is not None:
            self._uipc.vertices.assign(np.asarray(effect_q, dtype=np.float32))



def is_surface_splat(splat):
    """True when ``splat`` reconstructs a continuous mesh (liquid/plastic/paste unless ``ARS_PARTICLE_SPLATS=1``)."""
    from ars.world.physics.core.particles.surface import is_surface_splat as _check
    return _check(splat)


def export_particle_surface(splat, device):
    """Build the physics-side ``ParticleSurfaceMesh`` extractor for a continuous-surface ``particle_splats`` row."""
    from ars.world.physics.core.particles.surface import ParticleSurfaceMesh
    return ParticleSurfaceMesh(splat, device)
