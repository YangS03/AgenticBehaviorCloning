"""Compose the supported particle builders without scene dependencies."""


def build_particles(builder,config,cable_cuts=None):
    spans = ()
    if config.cloths:
        from ars.world.physics.core.builders.cloth import build_cloths
        spans = build_cloths(builder,config.cloths)
    if config.softs:
        from ars.world.physics.core.builders.soft import build_softs
        spans += build_softs(builder,config.softs)
    if config.particles:
        from ars.world.physics.core.particles.coupling import append_particles
        spans += tuple(append_particles(builder,config))
        if builder.joint_count == 0:
            # Newton's MuJoCo converter requires a joint even for a world-only region fill.
            anchor = builder.add_link()
            builder.add_articulation([builder.add_joint_fixed(-1, anchor)])
    if config.cables:
        from ars.world.physics.core.builders.cable import build_cables
        spans += build_cables(builder,config.cables,cable_cuts)
    return spans


def apply_particle_materials(model,config,spans):
    if config.cloths:
        from ars.world.physics.core.builders.cloth import apply_rest_angles
        apply_rest_angles(model,config.cloths,spans[:len(config.cloths)])


def resolve_particle_sets(model, cloths, spans):
    """Bind each recipe once against entity-local rest positions, never a later drape."""
    import numpy as np
    import warp as wp
    points=model.particle_q.numpy()
    result=[]
    for cloth,(_,start,end) in zip(cloths,spans,strict=True):
        inverse=wp.transform_inverse(wp.transform(cloth.position,cloth.quaternion))
        rest=np.asarray([list(wp.transform_point(inverse,wp.vec3(*p))) for p in points[start:end]],dtype=np.float64)
        fixed=set()
        for selector in cloth.sets:
            if selector.indices is not None:
                local=np.asarray(selector.indices,dtype=np.int32)
                if np.any(local>=end-start):raise ValueError("particle index outside entity")
            else:
                local=np.flatnonzero((rest[:,selector.axis]>=selector.lower)&(rest[:,selector.axis]<=selector.upper)).astype(np.int32)
            if not len(local):raise ValueError("particle set selects no nodes")
            permanent=selector.name in cloth.fixed_sets
            if permanent:
                if fixed.intersection(local.tolist()):raise ValueError("fixed particle sets overlap")
                fixed.update(local.tolist())
            result.append(dict(entity=cloth.name,name=selector.name,indices=(local+start).tolist(),fixed=permanent))
    return result


def deformable_topology(model, config, spans, particle_sets, *, backend=None):
    """Static cloth then soft topology for publication, with each entity's named sets in local indices.

    spans are the build_particles spans (cloths first); backend, when given, replaces the
    builders' ``newton-vbd`` label (the scene passes ``ars-fba``).
    """
    topology = []
    if config.cloths:
        from ars.world.physics.core.builders.cloth import cloth_topology
        topology = cloth_topology(model, config.cloths, spans[:len(config.cloths)])
    if config.softs:
        from ars.world.physics.core.builders.soft import soft_topology
        topology.extend(soft_topology(model,config.softs,spans[len(config.cloths):]))
    for entity in topology:
        if backend is not None:entity['backend'] = backend
        sets=[dict(name=b['name'],indices=[i-entity['start'] for i in b['indices']],fixed=b['fixed'])
              for b in particle_sets if b['entity']==entity['name']]
        if sets:entity['sets']=sets
    return topology
