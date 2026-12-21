"""Ground, static obstacles and free box bodies as Newton rigid shapes.

Each builder appends to the caller's builder in declaration order and returns
``{name: shape indices}``; the scene compiler calls them first (ground, statics,
bodies), so shape and body indices are part of the compiled model identity.
"""


def free_contact(builder, material):
    """Set the angular material and return the MuJoCo shape attributes for a free collider."""
    from ars.base.contracts.scene.solver import FREE_CONTACT_DIM, FREE_ANGULAR_FRICTION
    material.mu_torsional, material.mu_rolling = FREE_ANGULAR_FRICTION
    return {"mujoco:condim": FREE_CONTACT_DIM} if "mujoco:condim" in builder.custom_attributes else {}


def build_ground(builder, config):
    import newton
    if not config.implicit_ground:
        return {}
    ground = newton.ModelBuilder.ShapeConfig(mu=config.ground_friction, gap=config.contact_gap)
    builder.add_ground_plane(height=config.ground_height, cfg=ground, label="ground")
    return {'ground':(0,)}


def build_statics(builder, statics, gap):
    """Box, sphere or cylinder shapes on body -1; contact_ke/kd override the defaults when declared."""
    import newton
    import warp as wp
    entities = {}
    for shape in statics:
        shape_start = builder.shape_count
        material = newton.ModelBuilder.ShapeConfig(mu=shape.friction, gap=gap)
        material.is_visible = shape.role != "collision"
        if shape.contact_ke is not None:material.ke=shape.contact_ke
        if shape.contact_kd is not None:material.kd=shape.contact_kd
        args = dict(body=-1, xform=wp.transform(shape.position,shape.quaternion), cfg=material,
                    opacity=None if material.is_visible else 0., label=shape.name)
        if shape.kind == "sphere":builder.add_shape_sphere(radius=shape.radius, **args)
        elif shape.kind == "cylinder":builder.add_shape_cylinder(radius=shape.radius,half_height=shape.half_height,**args)
        else:builder.add_shape_box(hx=shape.half_extents[0],hy=shape.half_extents[1],hz=shape.half_extents[2],**args)
        entities[shape.name] = tuple(range(shape_start,builder.shape_count))
    return entities


def build_bodies(builder, bodies, gap, thermal=None):
    """One free body with one box shape per declaration."""
    import newton
    import warp as wp
    entities = {}
    heat_sources = {n.name for n in thermal.nodes if n.setpoint_k is not None or n.power_w} if thermal else set()
    for body in bodies:
        shape_start = builder.shape_count
        index = builder.add_body(xform=wp.transform(body.position, body.quaternion), label=body.name,
                                 is_kinematic=body.kinematic, lock_inertia=body.kinematic)
        material = newton.ModelBuilder.ShapeConfig(density=body.density, mu=body.friction, gap=gap)
        heat_proxy = body.kinematic and body.name in heat_sources
        material.is_visible = body.role == "visual+collision" if body.role else not heat_proxy
        # Zero opacity also excludes an explicitly hidden collider from display fallback.
        contact = free_contact(builder, material)
        builder.add_shape_box(index, hx=body.half_extents[0], hy=body.half_extents[1], hz=body.half_extents[2],
                              cfg=material, opacity=None if material.is_visible else 0., custom_attributes=contact, label=body.name)
        entities[body.name] = tuple(range(shape_start,builder.shape_count))
    return entities


def _world(builder, body, local):
    import numpy as np
    from scipy.spatial.transform import Rotation
    translation = np.asarray(local.p, dtype=float)
    rotation = Rotation.from_quat(local.q)
    if body < 0:
        return translation, rotation
    parent = builder.body_q[body]
    orientation = Rotation.from_quat(parent.q)
    return np.asarray(parent.p, dtype=float) + orientation.apply(translation), orientation * rotation


def _chain(builder, body):
    joints = []
    while body >= 0:
        parents = builder.joint_parents.get(body, ())
        if len(parents) != 1:
            return None
        body, joint = parents[0]
        if joint in joints:
            return None
        joints.append(joint)
    return joints


def _support(builder, shape, normal):
    """Extent toward the plane, measured in the shape frame."""
    import newton
    import numpy as np
    kind, scale = builder.shape_type[shape], np.asarray(builder.shape_scale[shape], dtype=float)
    geo = newton.GeoType
    if kind == geo.BOX:
        return np.abs(normal) @ scale
    if kind == geo.SPHERE:
        return scale[0]
    if kind == geo.ELLIPSOID:
        return np.linalg.norm(normal * scale)
    if kind == geo.CAPSULE:
        return abs(normal[2]) * scale[1] + scale[0]
    if kind == geo.CONE:
        return max(-normal[2] * scale[1], normal[2] * scale[1] + np.linalg.norm(normal[:2]) * scale[0])
    if kind == geo.CYLINDER and scale[2] == 0:
        return abs(normal[2]) * scale[1] + np.linalg.norm(normal[:2]) * scale[0]
    if kind in (geo.MESH, geo.CONVEX_MESH):
        return -np.min(builder.shape_source[shape].vertices @ (scale * normal))
    return None


def filter_tangent_planes(builder):
    """Exclude unloaded plane contacts whose separation no joint can change."""
    import newton
    import numpy as np
    planes = [s for s, kind in enumerate(builder.shape_type) if kind == newton.GeoType.PLANE]
    if not planes:
        return
    chains = [_chain(builder, b) for b in range(builder.body_count)]
    values = newton.solvers.SolverMuJoCo._dense_custom_attribute_values
    declared = {tuple(sorted(pair)) for pair in zip(values(builder, 'mujoco:pair_geom1'),
                                                    values(builder, 'mujoco:pair_geom2'))}
    adhesive = {int(target[0]) for kind, target in zip(values(builder, 'mujoco:actuator_trntype'),
                                                       values(builder, 'mujoco:actuator_trnid')) if kind == 4}
    joint_type = newton.JointType
    axes = {}
    for j, kind in enumerate(builder.joint_type):
        if kind in (joint_type.REVOLUTE, joint_type.PRISMATIC):
            _, frame = _world(builder, builder.joint_parent[j], builder.joint_X_p[j])
            axes[j] = frame.apply(builder.joint_axis[builder.joint_qd_start[j]])
    for plane in planes:
        body = builder.shape_body[plane]
        if body >= 0 and (chains[body] is None or any(builder.joint_type[j] != joint_type.FIXED for j in chains[body])):
            continue
        if builder.shape_margin[plane] != 0 or body in adhesive:
            continue
        origin, orientation = _world(builder, body, builder.shape_transform[plane])
        normal = orientation.apply((0., 0., 1.))
        planar = {j for j, axis in axes.items() if
                  (np.all(np.cross(axis, normal) == 0) if builder.joint_type[j] == joint_type.REVOLUTE
                   else np.dot(axis, normal) == 0)}
        planar_bodies = {b for b, chain in enumerate(chains) if chain and any(j in planar for j in chain)
                         and all(j in planar or builder.joint_type[j] == joint_type.FIXED for j in chain)}
        for b in planar_bodies - adhesive:
            for s in builder.body_shapes[b]:
                if builder.shape_margin[s] != 0 or not builder.shape_flags[s] & newton.ShapeFlags.COLLIDE_SHAPES:
                    continue
                if tuple(sorted((plane, s))) in declared:
                    continue
                position, rotation = _world(builder, b, builder.shape_transform[s])
                local = rotation.inv().apply(normal)
                extent = _support(builder, s, local)
                if extent is None:
                    continue
                center = np.dot(position - origin, normal)
                # Resolve tangency in double precision so one float32 ULP of preload stays active.
                if abs(center - extent) <= 4 * np.spacing(abs(extent)):
                    builder.add_shape_collision_filter_pair(plane, s)
