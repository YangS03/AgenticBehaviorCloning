# SPDX-License-Identifier: Apache-2.0
"""Newton capsule chains from explicit world-space straight centerlines."""
import numpy as np


def transported_frames(nodes):
    """One unit normal per segment of the polyline ``nodes`` (n, 3) -> (n-1, 3), carried along without twist.

    The first normal is perpendicular to the first segment (its cross product with +Z, or with +X when the segment
    runs within about 25 degrees of Z). Every later normal is the one before it turned by the smallest rotation that
    takes the previous segment direction onto the next, then made exactly perpendicular to the next segment and
    unit length, so the frames neither twist about the rod nor drift off it (a discrete rotation-minimising frame)."""
    tangents = np.diff(np.asarray(nodes, dtype=np.float64), axis=0)
    tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    reference = np.array([1., 0., 0.]) if abs(tangents[0, 2]) >= .9 else np.array([0., 0., 1.])
    normal = np.cross(tangents[0], reference)
    frames = np.empty_like(tangents)
    frames[0] = normal = normal / np.linalg.norm(normal)
    for i in range(1, len(tangents)):
        before, after = tangents[i - 1], tangents[i]
        bend = np.cross(before, after)  # sin(turn) times the turn axis
        if np.linalg.norm(bend) > 1e-12:
            cosine = float(before @ after)
            # 1 + cos(turn), written through sin^2 / (1 - cos) on the far side where 1 + cos cancels.
            one_plus_cos = 1. + cosine if cosine >= 0. else float(bend @ bend) / (1. - cosine)
            swept = np.cross(bend, normal)
            normal = normal + swept + np.cross(bend, swept) / one_plus_cos
        normal = normal - (normal @ after) * after
        frames[i] = normal = normal / np.linalg.norm(normal)
    return frames


def build_rods(builder, rods):
    import newton
    import warp as wp
    spans=[]
    if rods:newton.solvers.SolverVBD.register_custom_attributes(builder)
    for rod in rods:
        start=builder.body_count
        if rod.nodes is not None:
            geometry=newton.Rod(rod.nodes,radius=rod.radius)
        else:
            geometry=newton.Rod.create_straight(rod.start,rod.direction,rod.length,
                segment_count=rod.segments,radius=rod.radius)
        material=newton.ModelBuilder.ShapeConfig(density=rod.density,ke=rod.contact_ke,kd=rod.contact_kd,
            mu=rod.friction,margin=0.,gap=rod.contact_gap)
        _,joints=builder.add_rod(rod=geometry,
            cfg=material,stretch_stiffness=rod.stretch_ke,stretch_damping=rod.stretch_kd,
            bend_stiffness=rod.bend_ke,bend_damping=rod.bend_kd,shear_stiffness=rod.shear_ke,shear_damping=rod.shear_kd,
            twist_stiffness=rod.twist_ke,twist_damping=rod.twist_kd,label=rod.name,wrap_in_articulation=False)
        end=builder.body_count
        def anchor(body,side):
            pose=builder.body_q[body]
            return builder.add_joint_fixed(parent=-1,child=body,
                parent_xform=wp.transform(wp.vec3(*pose[:3]),wp.quat(*pose[3:7])),
                child_xform=wp.transform_identity(),label=f'{rod.name}_anchor_{side}')
        # The start anchor is the articulation root (a free root otherwise); an end anchor closes a loop to the world
        # outside the articulation. A world joint added next to add_rod's own free root would be a parallel joint.
        root=anchor(start,'start') if 'start' in rod.anchors else builder.add_joint_free(child=start,label=f'{rod.name}_free_joint')
        builder.add_articulation([*joints,root],label=f'{rod.name}_articulation')
        if 'end' in rod.anchors:anchor(end-1,'end')
        spans.append((rod.name,start,end))
    return tuple(spans)


def build_host_rods(builder,rods):
    import math
    import newton
    import warp as wp
    import inspect
    flags=int(inspect.signature(newton.ModelBuilder.add_particle).parameters["flags"].default)&~int(newton.ParticleFlags.ACTIVE)
    spans=[]
    for rod in rods:
        points=rod.nodes
        if points is None:
            points=newton.Rod.create_straight(rod.start,rod.direction,rod.length,segment_count=rod.segments).points
        start=builder.particle_count;mass=rod.density*math.pi*rod.radius**2*rod.length/len(points)
        for point in points:builder.add_particle(pos=wp.vec3(*point),vel=wp.vec3(0.,0.,0.),mass=mass,radius=rod.radius,flags=flags)
        spans.append((rod.name,start,builder.particle_count))
    return tuple(spans)
