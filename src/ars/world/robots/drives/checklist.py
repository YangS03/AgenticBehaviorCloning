"""Flat-ground chassis measurements shared by composition and pack acceptance."""
import mujoco
import numpy as np

from ars.world.robots.drives.limiter import BaseLimiter
from ars.world.robots.drives.mecanum import EquivalentRollers


def segments(mj_model, part, frame=None, frame_period=.05, *, drive=None, control_hz=100.):
    if drive is None:
        from types import SimpleNamespace
        from ars.world.robots.drives.live import Drive
        coords = {mj_model.joint(i).name: mj_model.jnt_qposadr[i] for i in range(mj_model.njnt)}
        dofs = {mj_model.joint(i).name: mj_model.jnt_dofadr[i] for i in range(mj_model.njnt)}
        binding = SimpleNamespace(semantics=dict(base=part['base'], home=mj_model.key(0).name),
                                  support={**part, 'timestep_s': mj_model.opt.timestep}, coordinates=coords, dofs=dofs)
        drive = Drive(binding, model=mj_model)
    for row in skid_motion(mj_model, drive, frame, frame_period, control_hz=control_hz):
        yield row['segment'], row['command'], row['achieved']


def skid_motion(mj_model, drive, frame=None, frame_period=.05, *, control_hz=100.):
    data = mujoco.MjData(mj_model)
    mujoco.mj_resetDataKeyframe(mj_model, data, mj_model.key(drive.binding.semantics['home']).id)
    dt = mj_model.opt.timestep
    planar = drive.mode == 'dynamic_planar'
    rollers = None if planar or not drive.rollers else EquivalentRollers(mj_model, drive.spin, drive.rollers)
    period = 1 if planar else round(1. / (control_hz * dt))
    mujoco.mj_step(mj_model, data, nstep=round(.5 / dt))
    root = next(i for i in range(1, mj_model.nbody) if not mj_model.body(i).name.startswith('ars_base_'))
    wheel_geoms = {}
    if not planar:
        bodies = {int(mj_model.jnt_bodyid[mj_model.joint(joint).id]): i for i, joint in enumerate(drive.spin)}
        for geom, body in enumerate(mj_model.geom_bodyid):
            while body and body not in bodies:
                body = mj_model.body_parentid[body]
            if body in bodies:
                wheel_geoms[geom] = bodies[body]
    floor = next(i for i in range(mj_model.ngeom) if mj_model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE) if not planar else None
    wrench = np.empty(6)
    velocity = np.zeros(6)
    radius = drive.motion_limits.min_turning_radius_m
    turn = [.2, 0., min(.1, .2 / radius)] if radius > 0 else [0., 0., .4]
    targets = [('straight', [.2, 0., 0.]), ('turn', turn)]
    if drive.kinematics == 'holonomic':
        targets.append(('strafe', [0., .2, 0.]))
    targets.append(('stop', [0., 0., 0.]))
    limiter = BaseLimiter(drive.motion_limits, holonomic=drive.kinematics == 'holonomic')
    for name, target in targets:
        samples, encoders = [], []
        min_load = np.full(len(drive.motor), np.inf)
        for step in range(round(2. / dt)):
            if step % period == 0:
                mujoco.mj_objectVelocity(mj_model, data, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 1)
                applied = limiter.step(target, period * dt)
                for actuator, command in drive.apply(applied, data.qpos, data.qvel, velocity[2], period * dt).items():
                    data.ctrl[mj_model.actuator(actuator).id] = command
                if step >= round(1. / dt):
                    samples.append(velocity[[3, 4, 2]].copy())
                    if not planar:
                        encoders.append(drive.odometry(data.qpos, data.qvel, velocity[2]))
            if rollers:
                rollers.update(mj_model, data)
            mujoco.mj_step(mj_model, data)
            if frame and step % round(frame_period / dt) == 0:
                frame(data)
            if not planar:
                loads = np.zeros(len(drive.motor))
                for i, contact in enumerate(data.contact):
                    if floor in contact.geom:
                        g = contact.geom2 if contact.geom1 == floor else contact.geom1
                        if g in wheel_geoms:
                            mujoco.mj_contactForce(mj_model, data, i, wrench)
                            loads[wheel_geoms[g]] += wrench[0]
                min_load = np.minimum(min_load, loads)
        achieved = np.mean(samples, axis=0)

        yield dict(segment=name, command=target, achieved=achieved, min_load_N=min_load,
                   odometry=np.mean(encoders, axis=0) if not planar else None)
