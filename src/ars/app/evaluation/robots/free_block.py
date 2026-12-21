"""Check native and compiled trajectories for a free block between coupled fingers.

The native reference carries the ARS scene contracts the compiled scene applies on purpose: free-body condim and
angular friction (FREE_CONTACT_DIM, FREE_ANGULAR_FRICTION), the default contact impedance
(world.physics.solvers.contact_defaults), the scene solver settings and the control stack (world.physics.control): the
native actuator inputs go through the same interpolation with the compiled robot's own limits, so the comparison
measures the pack compilation. The robot runs at its full datasheet speed (speed_fraction 1), as pack acceptance does."""
from dataclasses import replace
import mujoco
import numpy as np
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.solver import FREE_ANGULAR_FRICTION, FREE_CONTACT_DIM
from ars.world.physics.core.assembly import mujoco_contact_defaults
from ars.world.robots.manager import RobotManager
from ars.world.scene.compiler import compile_scene
from ars.base.contracts.robots.acceptance import CLAMP_JOINT, CLAMP_OBJECT_M, CLAMP_CONTACT_STEPS, CLAMP_FORCE, CLAMP_COUPLING_M, missed

# Control steps of the check: the 255 -> 0 command ramp takes RAMP_STEPS, then the block is squeezed; a gripper whose
# datasheet speed needs longer to cross its input range gets that much longer.
STEPS,RAMP_STEPS=100,50
SCENE_OPTIONS=("timestep","impratio","cone","integrator","solver","iterations","noslip_iterations","noslip_tolerance","tolerance","ls_tolerance","ls_iterations")


def native_inputs(e,instance,native,data,gripper):
    """(step, sweep_s): step(command, substeps) commands ``gripper`` of the native reference as the compiled robot is
    commanded, then steps it ``substeps`` times. When the control stack drives the robot, the native inputs go through a
    mirror of its interpolation (the same kernels and limits) and sweep_s is the time the gripper needs to cross its
    input range at that speed; else the input is written directly and sweep_s is 0."""
    import warp as wp
    from ars.world.physics.control.setpoints import JointSetpoints
    from ars.world.physics.control.stack import channel_limits, control_stack_of
    stack=control_stack_of(e)
    group=None if stack is None else stack.groups.get(instance)
    if group is None:
        def direct(command,substeps):
            data.ctrl[native.actuator(gripper).id]=command
            for _ in range(substeps):mujoco.mj_step(native,data)
        return direct,0.
    binding=next(b for b in e.model_bindings if b.instance==instance and b.world_id==0)
    speed,accel=channel_limits(e,binding,list(group.names),stack.fractions[instance])
    ids=[native.actuator(name).id for name in group.names]
    ctrl=wp.array(data.ctrl.astype(np.float32),dtype=float,device="cpu")
    mirror=JointSetpoints(ctrl,[ids],speed,accel,group.lower_limits,group.upper_limits,group.dt,names=group.names)
    k=group.names.index(gripper)
    def ramped(command,substeps):
        row=mirror.target_numpy(0).copy();row[k]=command
        mirror.set(row[None])
        for _ in range(substeps):
            mirror.before_substep();data.ctrl[ids]=ctrl.numpy()[ids];mujoco.mj_step(native,data)
    return ramped,float((group.upper_limits[k]-group.lower_limits[k])/speed[k])


def free_block(config, cache, context, device, capacity=None, *, options=None):
    config=replace(config,gravity=0.,model_robots=(replace(config.model_robots[0],speed_fraction=1.),*config.model_robots[1:]))
    if capacity is not None:config=replace(config,mujoco_njmax=capacity)
    instance=config.model_robots[0]
    prepared=RobotManager(instance.source_root,cache).prepare(instance.pack)
    home=prepared.ir.keyframes[0]
    spec=mujoco.MjSpec.from_file(str(prepared.xml))
    model=spec.compile();data=mujoco.MjData(model);data.qpos[:]=home["qpos"]
    mujoco.mj_forward(model,data)
    sid=model.site(prepared.ir.semantics["tcp"].get("site","ars_tcp")).id
    position=data.site_xpos[sid].copy()
    quaternion=np.empty(4);mujoco.mju_mat2Quat(quaternion,data.site_xmat[sid])
    block=spec.worldbody.add_body(name="test_block",pos=position,quat=quaternion)
    block.add_freejoint(name="test_block_free")
    block.add_geom(name="test_block_geom",type=mujoco.mjtGeom.mjGEOM_BOX,size=[.015,.015,.025],density=500.,friction=[.5,*FREE_ANGULAR_FRICTION],
                   condim=FREE_CONTACT_DIM)
    native=spec.compile()
    native.opt.gravity[:]=0
    data=mujoco.MjData(native)
    for j in prepared.ir.joints:
        i=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_JOINT,j["name"])
        data.qpos[native.jnt_qposadr[i]]=home["qpos"][j["qposadr"]]
    data.ctrl[:]=home["ctrl"];mujoco.mj_forward(native,data)
    config=replace(config,bodies=(Box("test_block",tuple(float(x) for x in position),(.015,.015,.025),tuple(float(x) for x in quaternion[[1,2,3,0]]),500.,.5),))
    e=compile_scene(config,device=device,use_cuda_graph=device.startswith("cuda"),cache=cache)
    try:
        for field in options or SCENE_OPTIONS:
            setattr(native.opt,field,getattr(e.solver.mj_model.opt,field))
        mujoco_contact_defaults(native,config)
        # Newton 1.9: one gravity row per local world plus the global world -1 row.
        np.testing.assert_allclose(e.model.gravity.numpy(),np.zeros((e.model.world_count+1,3)),rtol=0,atol=0)
        np.testing.assert_allclose(e.solver.mj_model.opt.gravity,[0.,0.,0.],rtol=0,atol=0)
        binding=e.model_bindings[0]
        bi=list(e.model.body_label).index("test_block")
        reference_body=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_BODY,"test_block")
        qindices=[binding.coordinates[j["name"]] for j in prepared.ir.joints]
        nindices=[int(native.jnt_qposadr[mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_JOINT,j["name"])]) for j in prepared.ir.joints]
        qerror=perror=force_violation=coupling=0.;native_contacts=ars_contacts=0;trace=[]
        assert not device.startswith("cuda") or e.captured
        gripper=prepared.ir.semantics["channels"]["gripper"]["actuators"][0]
        native_step,sweep_s=native_inputs(e,instance.name,native,data,gripper)

        for step in range(STEPS+max(0,int(np.ceil(sweep_s*config.control_hz))-RAMP_STEPS)):
            command=max(0.,255.*(1-step/RAMP_STEPS))
            e.robots.set_actuator_controls("arm",{gripper:command})
            native_step(command,config.substeps)
            e.step()
            state=e.snapshot();q=np.array(state["joint_q"])[qindices];pos=np.array(state["body_q"][bi][:3])
            qerror=max(qerror,float(np.max(np.abs(q-data.qpos[nindices]))))
            perror=max(perror,float(np.max(np.abs(pos-data.xpos[reference_body]))))
            ars_ncon=int(e.solver.mjw_data.nacon.numpy()[0]) if device.startswith("cuda") else int(e.solver.mj_data.ncon)
            actual_force=e.solver.mjw_data.actuator_force.numpy()[0] if device.startswith("cuda") else e.solver.mj_data.actuator_force
            for actuator in prepared.ir.actuators:
                if actuator["forcelimited"]:
                    lo,hi=actuator["forcerange"];index=actuator["id"]
                    force_violation=max(force_violation,float(lo-actual_force[index]),float(actual_force[index]-hi),
                                        float(lo-data.actuator_force[index]),float(data.actuator_force[index]-hi))
            coupling=max(coupling,float(abs(q[-1]-q[-2])))
            native_contacts+=int(data.ncon>0);ars_contacts+=int(ars_ncon>0)
            trace.append({"step":step,"native_q":data.qpos[nindices].tolist(),"ars_q":q.tolist(),
                          "native_position":data.xpos[reference_body].tolist(),"ars_position":pos.tolist(),
                          "native_contacts":data.ncon,"ars_contacts":ars_ncon})
        result={"thresholds":{"joint":CLAMP_JOINT,"object_position_m":CLAMP_OBJECT_M,"minimum_contact_steps":CLAMP_CONTACT_STEPS,
                              "force_limit_violation":CLAMP_FORCE,"coupling_residual_m":CLAMP_COUPLING_M},
                "force_limit_violation":force_violation,"coupling_residual_max_m":coupling,"device":device,"diagnostics":e.diagnostics(),
                "joint_max":qerror,"object_position_max_m":perror,"native_contact_steps":native_contacts,"ars_contact_steps":ars_contacts,
                "failed":missed((qerror<=CLAMP_JOINT,f"joint error {qerror:.3g} > {CLAMP_JOINT:g}"),
                                (perror<=CLAMP_OBJECT_M,f"block position error {perror:.3g} m > {CLAMP_OBJECT_M:g} m"),
                                (min(native_contacts,ars_contacts)>=CLAMP_CONTACT_STEPS,
                                 f"contact steps native {native_contacts} / ARS {ars_contacts} < {CLAMP_CONTACT_STEPS}"),
                                (force_violation<=CLAMP_FORCE,f"actuator force limit exceeded by {force_violation:.3g}"),
                                (coupling<=CLAMP_COUPLING_M,f"finger coupling residual {coupling:.3g} m > {CLAMP_COUPLING_M:g} m"))}
        result["status"]="FAIL" if result["failed"] else "PASS"
        if context is not None:
            context.write("trajectory.json",{"identity":context.identity(),"frames":trace})
        if device.startswith("cuda"):
            result["capacity"]={"njmax":e.solver.mjw_data.njmax,"overflow":e.solver.mjw_data.overflow.numpy().tolist()}
            assert not any(x&0x1ff for x in result["capacity"]["overflow"])
        return result
    finally:e.close()
