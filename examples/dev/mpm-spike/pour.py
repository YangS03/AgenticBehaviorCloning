"""Contact-held Panda cup and experimental MuJoCo-Warp/MPM proxy pour."""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import mujoco
import newton
import warp as wp
from newton.solvers import SolverImplicitMPM, SolverMuJoCo
from newton.solvers.experimental.coupled import SolverCoupledProxy
from metrics import exits


def cup(builder, body, centre, half, height, wall, color):
    x, y, z = centre
    cfg = newton.ModelBuilder.ShapeConfig(density=100., mu=1.)
    parts = [((x, y, z-wall/2), (half+wall, half+wall, wall/2)),
        ((x-half-wall/2, y, z+height/2), (wall/2, half+wall, height/2)),
        ((x+half+wall/2, y, z+height/2), (wall/2, half+wall, height/2)),
        ((x, y-half-wall/2, z+height/2), (half, wall/2, height/2)),
        ((x, y+half+wall/2, z+height/2), (half, wall/2, height/2))]
    for pos, size in parts:
        builder.add_shape_box(body=body, xform=wp.transform(pos, wp.quat_identity()),
            hx=size[0], hy=size[1], hz=size[2], cfg=cfg, color=color)


def make(args):
    root = Path(__file__).resolve().parents[3]
    pack = json.loads((root/'content/robots/arms/franka-panda/manifest.json').read_text())
    entry = Path(args.assets)/pack['entry']
    xml = ET.parse(entry)
    xml.find('compiler').set('meshdir', str(entry.parent/'assets'))
    for override in pack['overrides']:
        name = override['name']
        if override['kind'] == 'actuator':
            element = xml.find(f"actuator/*[@name='{name}']")
        elif name.startswith('ars_geom_'):  # ARS names the index-th anonymous geom of a body ars_geom_<body>_<index>
            body, index = name[len('ars_geom_'):].rsplit('_', 1)
            element = xml.find(f".//body[@name='{body}']").findall('geom')[int(index)]
        else:
            element = xml.find(f".//{override['kind']}[@name='{name}']")
        value = override['value']
        element.set(override['field'], ' '.join(map(str, value)) if isinstance(value, list) else str(value))
    # Proxy ModelView omits the pack's tendon actuator. With equal finger travel,
    # two half-gain joint servos reproduce its 0.5/0.5 tendon forces.
    actuators = xml.find('actuator')
    actuators.remove(actuators.find("*[@name='actuator8']"))
    for finger in (1, 2):
        ET.SubElement(actuators, 'general', name=f'finger_servo{finger}',
            joint=f'finger_joint{finger}', gainprm='2800', biasprm='0 -2800 -200',
            biastype='affine', ctrlrange='0 .04', forcerange='-70 70')
    for geom in xml.findall(".//default/default[@class='panda']/default[@class='collision']/default/geom"):
        geom.set('condim','4')
    source = ET.tostring(xml.getroot(), encoding='unicode')
    rigid = mujoco.MjModel.from_xml_string(source)
    rigid_data = mujoco.MjData(rigid)
    home = np.array([0., -.5, 0., -2., 0., 1.5, .785398, .04, .04])
    rigid_data.qpos[:] = home
    mujoco.mj_forward(rigid, rigid_data)
    hand = mujoco.mj_name2id(rigid, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    rotation = rigid_data.xmat[hand].reshape(3, 3).copy()
    grip = rigid_data.xpos[hand] + rotation@np.array([0., 0., .103])
    commands=[]
    guess=home[:7].copy()
    ik_error=[]
    for frame in range(round(args.seconds*60)):
        time_s=frame/60
        lift=np.clip((time_s-.5),0.,1.)
        tilt=np.clip((time_s-2.5)/2.,0.,1.)
        target_rotation=Rotation.from_rotvec([0.,1.95*tilt,0.]).as_matrix()@rotation
        target_grip=grip+np.array([0.,0.,.06*lift])
        target_hand=target_grip-target_rotation@np.array([0.,0.,.103])
        reference=guess.copy()
        def residual(joints):
            rigid_data.qpos[:7]=joints
            mujoco.mj_forward(rigid,rigid_data)
            actual=rigid_data.xmat[hand].reshape(3,3)
            return np.r_[10*(rigid_data.xpos[hand]-target_hand),
                Rotation.from_matrix(target_rotation@actual.T).as_rotvec(),.002*(joints-reference)]
        guess=least_squares(residual,guess,bounds=(rigid.jnt_range[:7,0],rigid.jnt_range[:7,1]),
            max_nfev=30,ftol=1e-8,xtol=1e-8,gtol=1e-8).x
        error=residual(guess)
        ik_error.append([np.linalg.norm(error[:3])/10,np.linalg.norm(error[3:6])])
        commands.append(np.r_[guess,0.,0.])
    cup_origin = grip + np.array([0., 0., -.12])
    # The cup starts between open fingers; only finger contact supports it after release.
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_mjcf(source, ctrl_direct=True, parse_mujoco_options=True,
        convert_mjc_equality_constraints=False, collapse_fixed_joints=False)
    builder.joint_q[:9] = home.tolist()
    cup_body = builder.add_body(xform=wp.transform(cup_origin, wp.quat_identity()), label='pour_cup')
    cup(builder, cup_body, (0., 0., 0.), .025, .085, args.wall, (.85, .35, .12))
    builder.add_shape_box(body=cup_body,
        xform=wp.transform((0.,0.,.12), wp.quat_identity()), hx=.02, hy=.012, hz=.015,
        cfg=newton.ModelBuilder.ShapeConfig(density=100.,mu=1.,mu_torsional=.008),
        custom_attributes={'mujoco:condim':4}, color=(.85,.35,.12))
    for x in (-.035,.035):
        builder.add_shape_box(body=cup_body,
            xform=wp.transform((x,0.,.095),wp.quat_identity()),hx=.005,hy=.008,hz=.025,
            cfg=newton.ModelBuilder.ShapeConfig(density=100.,mu=1.), color=(.85,.35,.12))
    builder.add_shape_box(body=cup_body,
        xform=wp.transform((0.,0.,.115),wp.quat_identity()),hx=.035,hy=.008,hz=.005,
        cfg=newton.ModelBuilder.ShapeConfig(density=100.,mu=1.), color=(.85,.35,.12))
    # A narrow pedestal supports the cup while the fingers close.
    builder.add_shape_box(body=-1, xform=wp.transform((cup_origin[0], cup_origin[1], cup_origin[2]-.045-args.wall), wp.quat_identity()),
        hx=.02, hy=.02, hz=.045, color=(.4, .4, .4))
    bowl_origin = np.array([grip[0]+.08, cup_origin[1], .32])
    cup(builder, -1, bowl_origin, .13, .08, .012, (.12, .4, .55))
    builder.add_ground_plane()
    rng = np.random.default_rng(1117)
    n = args.particles
    volume = .05*.05*.06
    spacing = (volume/n)**(1/3)
    # Stratified deterministic lattice with the exact requested particle count.
    resolution = np.array({10000:(20,25,20),40000:(40,25,40),100000:(50,40,50)}[n])
    grid = np.indices(tuple(resolution)).reshape(3, -1).T
    q = (grid+.5+rng.uniform(-.1, .1, grid.shape))/resolution
    q = q*np.array([.048, .048, .06])+cup_origin+np.array([-.024, -.024, .002])
    builder.add_particles(q.tolist(), np.zeros_like(q).tolist(), [volume*700/n*args.mass_scale]*n,
        radius=[spacing/2]*n, custom_attributes={'mpm:friction':[.5]*n})  # Drucker-Prager: failure slope ~ atan(0.88*mu) = 24 deg
    model = builder.finalize(device=args.device)
    config = SolverImplicitMPM.Config()
    config.voxel_size = args.voxel
    config.max_iterations = 50
    config.collider_basis = args.collider
    if args.graph:
        config.max_active_cell_count = 65536
        config.max_lower_node_count = 1024
        config.max_upper_node_count = 128
    bodies = list(range(model.body_count))
    def rigid_solver(view):
        rigid=SolverMuJoCo(view,use_mujoco_contacts=True,use_mujoco_cpu=args.device=='cpu',
            njmax=4096,nconmax=4096)
        if args.device!='cpu':
            import mujoco_warp
            rigid.mjw_model.opt.disableflags |= int(mujoco_warp.DisableBit.NATIVECCD)
        rigid.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        return rigid
    solver = SolverCoupledProxy(model=model, entries=[
        SolverCoupledProxy.Entry(name='rigid', solver=rigid_solver,
            bodies=bodies, joints=list(range(model.joint_count)), substeps=args.rigid_substeps),
        SolverCoupledProxy.Entry(name='mpm', solver=lambda v: SolverImplicitMPM(v, config),
            particles=list(range(n)), in_place=True)],
        coupling=SolverCoupledProxy.Config(proxies=[SolverCoupledProxy.Proxy(
            source='rigid', destination='mpm', bodies=bodies, mode='lagged',
            collision_pipeline=lambda model: None)], iterations=1))
    state = model.state()
    state.mpm.particle_Jp.fill_(1.)
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, solver, state, control, home, cup_body, bowl_origin, cup_origin, np.array(commands), np.array(ik_error)


def run(args):
    out = Path(args.out)
    wp.config.kernel_cache_dir = str(out.parent/'warp-cache')
    wp.set_device(args.device)
    model, solver, state, control, home, cup_body, bowl, start_cup, commands, ik_error = make(args)
    dt = 1/(60*args.substeps)
    step = lambda: solver.step(state, state, control, None, dt)
    ctrl = home.astype(np.float32).copy()
    control.mujoco.ctrl.assign(ctrl)
    graph = None
    if args.graph:
        with wp.ScopedCapture() as capture:
            step()
        graph = capture.graph
    initial = state.particle_q.numpy()
    rigid = solver.solver('rigid')
    body_map = rigid.mjc_body_to_newton.numpy().reshape(-1)
    hand_body = [i for i, l in enumerate(model.body_label) if l.split('/')[-1] == 'hand'][0]
    cup_mj = int(np.flatnonzero(body_map == cup_body)[0])
    cup_weight = float(model.body_mass.numpy()[cup_body])*9.81
    if args.device != 'cpu':
        import mujoco_warp
        contact_ids = wp.array(np.arange(rigid.mjw_data.naconmax), dtype=wp.int32)
        contact_forces = wp.empty(rigid.mjw_data.naconmax, dtype=wp.spatial_vector)
    snapshots = []
    metrics = []
    times = []
    leaked = np.zeros(args.particles, dtype=bool)
    active = np.ones(args.particles, dtype=bool)
    previous = initial-start_cup
    loop_begin=time.perf_counter()
    for frame in range(round(args.seconds*60)):
        control.mujoco.ctrl.assign(commands[frame].astype(np.float32))
        wp.synchronize()
        begin = time.perf_counter()
        for _ in range(args.substeps):
            if graph is None:
                step()
            else:
                wp.capture_launch(graph)
        wp.synchronize()
        times.append((time.perf_counter()-begin)*1000)
        solver.solver('mpm').check_sparse_grid_rebuild_status()
        q = state.particle_q.numpy()
        if args.device == 'cpu':
            count = rigid.mj_data.ncon
            pairs = np.array([c.geom for c in rigid.mj_data.contact[:count]])
            forces = np.zeros((count, 6))
            for i in range(count):
                mujoco.mj_contactForce(rigid.mj_model, rigid.mj_data, i, forces[i])
                forces[i,:3] = forces[i,:3]@rigid.mj_data.contact[i].frame.reshape(3,3)
        else:
            mujoco_warp.contact_force(rigid.mjw_model, rigid.mjw_data, contact_ids, True, contact_forces)
            count = int(rigid.mjw_data.nacon.numpy()[0])
            pairs = rigid.mjw_data.contact.geom.numpy()[:count]
            forces = contact_forces.numpy()[:count]
        support_z = 0.
        for pair, force in zip(pairs, forces):
            b0, b1 = rigid.mj_model.geom_bodyid[pair]
            if b1 == cup_mj and 0 <= body_map[b0] < cup_body:
                support_z += float(force[2])
            if b0 == cup_mj and 0 <= body_map[b1] < cup_body:
                support_z -= float(force[2])
        poses = state.body_q.numpy()
        pose = poses[cup_body]
        hand_pose = poses[hand_body]
        cup_in_hand = Rotation.from_quat(hand_pose[3:]).inv().apply(pose[:3]-hand_pose[:3])
        local = Rotation.from_quat(pose[3:]).inv().apply(q-pose[:3])
        tolerance=.5*args.voxel
        inside = (np.abs(local[:, 0])<.025+tolerance)&(np.abs(local[:, 1])<.025+tolerance)&(local[:, 2]>-tolerance)&(local[:, 2]<.085)
        escaped, poured = exits(previous,local,active,args.wall)
        leaked |= escaped
        active &= ~(escaped|poured)
        previous=local
        in_bowl = (np.abs(q[:, 0]-bowl[0])<.13+tolerance)&(np.abs(q[:, 1]-bowl[1])<.13+tolerance)&(q[:, 2]>bowl[2]-tolerance)&(q[:, 2]<bowl[2]+.08)
        in_bowl &= ~inside
        metrics.append(dict(step=(frame+1)*args.substeps, time_s=(frame+1)/60,
            bowl_fraction=float(in_bowl.mean()), left_fraction=float(inside.mean()),
            spill_fraction=float((~in_bowl & ~inside).mean()), leakage_count=int(leaked.sum()),
            arm_support_z_N=support_z, material_load_on_arm_N=support_z-cup_weight,
            cup_position=pose[:3].tolist(), cup_in_hand=cup_in_hand.tolist(), cup_tilt_deg=float(np.degrees(np.arccos(np.clip(Rotation.from_quat(pose[3:]).as_matrix()[2, 2], -1, 1))))))
        if frame % args.save_every == 0 or frame == round(args.seconds*60)-1:
            snapshots.append(dict(step=(frame+1)*args.substeps, q=q.copy(), body=state.body_q.numpy()))
    loop_seconds=time.perf_counter()-loop_begin
    np.savez_compressed(out.with_suffix('.npz'), initial=initial, final=q,
        steps=np.array([s['step'] for s in snapshots]),
        particles=np.array([s['q'] for s in snapshots]), bodies=np.array([s['body'] for s in snapshots]))
    result = dict(config=vars(args), particle_count=args.particles, material_weight_N=.05*.05*.06*700*9.81,
        cup_weight_N=cup_weight,
        ik_max_position_m=float(ik_error[:,0].max()),ik_max_rotation_rad=float(ik_error[:,1].max()),
        measured_loop_seconds=loop_seconds,telemetry_realtime_factor=args.seconds/loop_seconds,
        initial_cup_position=start_cup.tolist(), bowl_position=bowl.tolist(),
        frame_ms=float(np.mean(times[10:])), substep_ms=float(np.mean(times[10:])/args.substeps),
        realtime_factor=float((1000/60)/np.mean(times[10:])), trajectory=metrics)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='trajectory'}), flush=True)
    print(json.dumps(metrics[-1]), flush=True)
    return q.copy()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--assets', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--particles', type=int, default=10000)
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--substeps', type=int, default=2)
    p.add_argument('--rigid-substeps', type=int, default=4)
    p.add_argument('--voxel', type=float, default=.005)
    p.add_argument('--collider', default='S2')
    p.add_argument('--wall', type=float, default=.005)
    p.add_argument('--save-every', type=int, default=2)
    p.add_argument('--graph', action='store_true')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--mass-scale', type=float, default=1.)
    args=p.parse_args()
    original=Path(args.out)
    previous=None
    comparisons=[]
    for repeat in range(args.repeat):
        args.out=str(original if repeat==0 else original.with_stem(original.stem+f'-repeat{repeat}'))
        final=run(args)
        if previous is not None:
            delta=np.linalg.norm(final-previous,axis=1)
            comparisons.append(dict(repeat=repeat,bitwise_equal=bool(np.array_equal(final,previous)),
                rms_position_m=float(np.sqrt(np.mean(delta**2))), max_position_m=float(delta.max())))
        previous=final
    if comparisons:
        original.with_suffix('.repeat.json').write_text(json.dumps(comparisons,indent=2))
