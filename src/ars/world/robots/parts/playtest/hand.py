"""Contact-only grasp playtest for an arm with a dexterous hand."""
from dataclasses import replace

import numpy as np

from ars.base.contracts.robots.acceptance import LIFT_M, SLIP_M, health_failures
from ars.base.contracts.world_frame import tcp_pose_in_base
from ars.world.robots.grasp.approach import plan_approach
from ars.world.robots.ik import create_backend
from ars.world.robots.ik.problem import ORIENTATION_SUCCESS_RAD, POSITION_SUCCESS_M
from ars.world.robots.parts.playtest.config import object_half_extents
from ars.world.robots.parts.playtest.reports import write_json


def grasp_with_hand(rig):
    rig.settle(.5)
    start = rig.data().xpos[rig.body].copy()
    result = rig.call('grasp_synthesize', dict(robot='arm', object=rig.names[rig.body], num_candidates=20,
                                               sim_verify=True, use_cache=False))
    write_json(rig.out / 'synthesis.json', result)
    # Waypoints may be far from home. Check motion between solutions in the full scene.
    problem = replace(rig.problem, options={**rig.problem.options, 'max_joint_jump': None})
    backend = create_backend(rig.kin.local.backend_name, problem)
    qpos = rig.live_qpos()

    def solve(poses):
        seed = qpos[list(problem.qpos_indices)]
        waypoints = []
        for pose in poses:
            goal = np.asarray(tcp_pose_in_base(rig.kin.binding.mount_pose, pose))
            solution = backend.solve(seed, (goal[:3], goal[[6, 3, 4, 5]]), qpos=qpos)
            if solution.position_error_m > POSITION_SUCCESS_M or solution.orientation_error_rad > ORIENTATION_SUCCESS_RAD:
                return None
            seed = solution.q
            waypoints.append(seed)
        return waypoints

    actuators = rig.kin.binding.actuators
    arm = [actuators[n] for n in problem.actuators]
    half = object_half_extents(rig.object)
    stages, approach = plan_approach(rig.m, rig.data(), rig.body, rig.robot_bodies, result['candidates'],
                                     arm, actuators, solve,
                                     clearance=2 * (half[2] + max(half[:2])))
    write_json(rig.out / 'approach.json', approach)
    if not stages:
        return dict(object=rig.object, passed=False, failed=['no synthesized grasp passed full-scene approach and lift'])
    forces = []
    previous = rig.data().ctrl.copy()
    motion = 0.
    transit_force = 0.

    def track_approach(data, force):
        nonlocal motion, transit_force
        motion = max(motion, float(np.linalg.norm(data.xpos[rig.body] - start)))
        if rig.phase == 'clearance':
            transit_force = max(transit_force, force)

    rig.sample_callback = track_approach
    hz = rig.e.config.control_hz
    for stage in stages:
        rig.phase = stage.phase
        if stage.phase == 'close':
            rig.sample_callback = None
        if stage.phase == 'hold':
            held = rig.data().xpos[rig.body].copy()
            rig.sample_callback = lambda data, force: forces.append(force)
        if np.array_equal(previous, stage.target):
            rig.settle(stage.seconds)
        else:
            for ctrl in stage.samples(previous, hz):
                rig.call('actuators', dict(instance='arm', values={n: float(ctrl[i]) for n, i in actuators.items()}))
                rig.settle(1 / hz)
        previous = stage.target
    end = rig.data().xpos[rig.body].copy()
    slip = float(np.linalg.norm(end - held))
    rise = float(end[2] - start[2])
    metrics = dict(object=rig.object, strategy=approach['strategy'], rank=approach['rank'], lift_m=rise,
                   hold_slip_m=slip, approach_displacement_m=motion, transit_force_N=transit_force,
                   min_hold_force_N=min(forces), **rig.health())
    failed = health_failures(metrics)
    if transit_force > 0 or motion > SLIP_M or rise < LIFT_M - SLIP_M or slip > SLIP_M or min(forces) <= 0:
        failed.append(f'transit contact {transit_force:.3f} N, approach displacement {motion:.4f} m, held lift {rise:.4f} m, slip {slip:.4f} m, '
                      f'minimum hand contact {min(forces):.3f} N')
    return dict(metrics, failed=failed, passed=not failed)
