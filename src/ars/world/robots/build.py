"""Build serial joint chains using an explicitly supplied Newton builder."""
from ars.base.contracts.scene.robots import EffectorBinding


def add_robot(builder, instance):
    import newton
    import warp as wp
    parent=-1
    joints=[];coordinates=[];dofs=[]
    install=wp.transform(instance.position,instance.quaternion)
    for index,link in enumerate(instance.definition.joints):
        label=f"{instance.name}/{link.name}"
        body=builder.add_link(label=label)
        builder.add_shape_box(body,hx=link.half_extents[0],hy=link.half_extents[1],hz=link.half_extents[2],
                              xform=wp.transform(link.shape_position,wp.quat_identity()),
                              cfg=newton.ModelBuilder.ShapeConfig(density=link.density),label=label)
        parent_frame=wp.transform(link.parent_position,wp.quat_identity())
        if parent==-1:parent_frame=wp.transform_multiply(install,parent_frame)
        add=builder.add_joint_prismatic if link.kind=="prismatic" else builder.add_joint_revolute
        joint=add(parent,body,axis=link.axis,parent_xform=parent_frame,
                  child_xform=wp.transform(link.child_position,wp.quat_identity()),
                  limit_lower=link.lower,limit_upper=link.upper,target_pos=link.home,
                  target_ke=instance.control.kp[index],target_kd=instance.control.kd[index],label=label)
        coordinate=builder.joint_q_start[joint];dof=builder.joint_qd_start[joint]
        builder.joint_q[coordinate]=link.home
        coordinates.append(coordinate);dofs.append(dof);joints.append(joint);parent=body
    builder.add_articulation(joints,label=instance.name)
    return (EffectorBinding(instance.effector_id,tuple(coordinates),tuple(dofs),
                           tuple(j.lower for j in instance.definition.joints),tuple(j.upper for j in instance.definition.joints)), tuple(joints))
