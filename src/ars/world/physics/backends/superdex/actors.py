# SPDX-License-Identifier: Apache-2.0
"""One real shell, tetrahedral solid or skinned Cosserat actor from model arrays."""
import math
import numpy as np

from ars.world.physics.core.builders.rope import transported_frames


def anchor_dofs(nodes, positions, stride, twists=()):
    """Boundary-condition dofs that pin rod ``nodes`` at their ``positions`` rows and hold segment ``twists`` at 0.

    Rod node i owns ``stride`` dofs from i * stride: x, y, z, then (for a node that starts a segment) the twist of that
    segment. Returns the dof indices (int32, ascending) and their world values (float64) in the same order."""
    pinned = [(int(node) * stride + axis, float(positions[int(node)][axis]))
              for node in np.ravel(nodes) for axis in range(3)]
    held = [(int(segment) * stride + 3, 0.) for segment in np.ravel(twists)]
    rows = sorted(pinned + held, key=lambda row: row[0])
    return (np.array([dof for dof, _ in rows], dtype=np.int32),
            np.array([value for _, value in rows], dtype=np.float64))


def build_actor(p,scene,model,config,sets):
    h=config.host;rest=model.particle_q.numpy().astype(np.float64)
    dtype=np.float64 if p.uses_double_precision() else np.float32
    kind='shell' if config.cloths else 'tet' if config.softs else 'rod'
    c=(config.cloths or config.softs or config.rods)[0]
    tris=model.tri_indices.numpy().astype(np.int32) if model.tri_count else np.empty((0,3),np.int32)
    tets=model.tet_indices.numpy().astype(np.int32) if model.tet_count else np.empty((0,4),np.int32)
    contact=p.ContactParams(penalty_coefficient=h.contact_penalty,coulomb_friction_coefficient=h.friction,penalty_threshold_extra_padding=h.contact_padding)
    if h.friction_falloff is not None:
        if kind=='shell':raise ValueError("shell friction_falloff not supported by this actor adapter")
        contact.friction_falloff_vel=h.friction_falloff
    stride=None
    if kind=='shell':
        material=p.experimental.shell_material_params_from3d_isotropic(h.young or 1e5,h.poisson,c.areal_density/max(h.thickness,1e-5),h.thickness)
        shape=p.create_tri_mesh_shape(coordinates=rest.ravel(),connectivity=tris.ravel())
        params=p.experimental.ShellActorParams(name=c.name,shape=shape,material=material,world_from_local=p.TransformRT())
        params.point_cloud_collider.radius=c.particle_radius;params.point_cloud_collider.self_contact=False
        actor=p.experimental.create_shell_actor(scene,params)
    elif kind=='tet':
        shape=p.create_tet_mesh_shape(coordinates=rest.ravel(),connectivity=tets.ravel())
        params=p.SoftActorParams();params.name=c.name;params.layer='soft';params.world_from_local=p.TransformRT();params.shape=shape
        mu,lam=(float(v) for v in model.tet_materials.numpy()[0,:2]);young=mu*(3*lam+2*mu)/(lam+mu);poisson=lam/(2*(lam+mu))
        params.material=p.SoftMaterialParams(type=p.SoftMaterialType.NEO_HOOKEAN,neo_hookean=p.NeoHookeanMaterialParams(youngs_modulus=young,poisson_ratio=poisson),density=c.density,mass_damping_coefficient=0.,stiffness_damping_coefficient=c.stiffness_damping)
        params.contact=contact;params.has_gravity=True;params.has_inertia=True;params.has_stress=True
        experimental=p.experimental.ExperimentalSoftActorParams();experimental.use_recentering=False;experimental.collider_type=p.ColliderType.NONE
        actor=p.experimental.create_soft_actor(scene,params,experimental)
    else:
        free=rest
        if h.stress_free=='straight':
            legs=np.linalg.norm(np.diff(rest,axis=0),axis=1);axis=(rest[1]-rest[0])/legs[0]
            free=rest[0]+np.concatenate([[0.],np.cumsum(legs)])[:,None]*axis[None,:]
        elif h.stress_free is not None:free=np.asarray(h.stress_free,dtype=np.float64)
        data=p.experimental.generate_tubular_rod_model_data(nodes=free.astype(dtype),element_frame_axes=transported_frames(free).astype(dtype),radius=c.radius,num_cross_section_segments=8,is_closed_loop=False)
        shape=p.create_model_shape(data);young=h.young or 1e6;area=math.pi*c.radius**2;second=math.pi*c.radius**4/4
        material=p.experimental.RodMaterialParams();material.axial_stiffness=young*area;material.flexural_stiffness=[young*second]*2
        material.torsional_stiffness=young/(2*(1+h.poisson))*2*second
        material.linear_density=c.density*area;material.linear_rotational_inertia=c.density*2*second
        material.mass_damping_coefficient=0.;material.stiffness_damping_coefficient=h.stiffness_damping
        params=p.experimental.RodActorParams();params.name=c.name;params.shape=shape;params.material=material
        params.world_from_local=p.TransformRT();params.has_gravity=True;params.layer='soft'
        params.collider_type=p.ColliderType.POINT_CLOUD;params.point_cloud_collider.radius=c.radius
        params.point_cloud_collider.self_contact=False;params.use_visual_mesh_contact=True;params.contact=contact
        actor=p.experimental.create_rod_actor(scene,params)
        reference=np.asarray(actor.get_mesh().coordinates,dtype=np.float64).reshape(-1,3)
        stride=len(np.asarray(actor.get_displacements()))//len(reference)
        if free is not rest:
            dofs,values=anchor_dofs(np.arange(len(rest)),rest,stride);own=actor.get_handle();gravity=list(scene.get_gravity())
            try:
                scene.enable_actor_contact_symmetric(own,own,False,p.IncludeNestedActors.NO);scene.set_gravity([0.,0.,0.])
                for _ in range(2):
                    actor.clear_boundary_conditions();actor.add_boundary_condition_dofs_world(dof_indices=dofs,dof_values_world=values);scene.step(1e-6)
            finally:
                scene.set_gravity(gravity);scene.enable_actor_contact_symmetric(own,own,True,p.IncludeNestedActors.NO);actor.clear_boundary_conditions()
            actor.set_node_velocities_local(np.zeros(len(np.asarray(actor.get_displacements()))))
        anchors=sorted({i for end in c.anchors for i in ((0,1) if end=='start' else (len(rest)-2,len(rest)-1))})
        twists=sorted({0 if end=='start' else len(rest)-2 for end in c.anchors})
        if anchors:
            dofs,values=anchor_dofs(anchors,rest,stride,twists);actor.add_boundary_condition_dofs_world_permanent(dof_indices=dofs,dof_values_world=values)
        read=lambda:reference+np.asarray(actor.get_displacements()).reshape(-1,stride)[:,:3]
    if kind!='rod':
        try:actor.set_recentering_params(p.RecenteringParams(use_recentering=False))
        except (p.Error,RuntimeError):pass
        fixed=sorted({i for s in sets if s['fixed'] for i in s['indices']})
        if fixed:actor.add_boundary_condition_nodes_world_permanent(node_indices=np.asarray(fixed,np.int32),node_positions_world=rest[fixed].ravel())
        actor.register_query(p.QueryType.NODE_POSITIONS);read=actor.get_node_positions_local
    supports_contacts=actor.is_query_supported(p.QueryType.CONTACT_POINTS)
    if supports_contacts:actor.register_query(p.QueryType.CONTACT_POINTS)
    return dict(name=c.name,kind=kind,actor=actor,read=read,rest=rest,prev=rest.astype(dtype).copy(),stride=stride,
        triangles=tris.tolist(),tets=tets.tolist(),contacts=supports_contacts)
