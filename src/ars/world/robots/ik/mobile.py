"""Bounded joint and planar-base IK on a private kinematic model."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base
from ars.base.sim.readback import body_poses
from ars.world.robots.ik.problem import ORIENTATION_SUCCESS_RAD, POSITION_SUCCESS_M, nearest_equivalent


def solve(local, payload, *, target_world=None):
    drive = local.execution.base_drives.get((0, local.binding.instance))
    if drive is None:
        raise ValueError('base-inclusive IK requires a movable chassis')
    kin, problem = local.backend.kin, local.problem
    with local.execution.read_state() as state:
        chassis = body_poses(state)[local.binding.base_body].tolist()
    target = target_world if target_world is not None else compose_pose(chassis, payload['target_pose_in_base'])
    orientation = Rotation.from_quat(target[3:])
    live_rotation = Rotation.from_quat(chassis[3:])
    base0 = np.r_[chassis[:2], np.arctan2(live_rotation.as_matrix()[1,0], live_rotation.as_matrix()[0,0])]
    kin.set_base(local._live_qpos(local.backend))
    measured = kin.base[list(problem.qpos_indices)]
    kin.pose(measured)
    # Get TCP relative to the model's chassis, independently of free-joint representation.
    m, d = kin.model, kin.data
    body = drive.chassis_body(m)
    chassis_local = [*d.xpos[body], *d.xquat[body,1:], d.xquat[body,0]]
    lower, upper = np.array(problem.lower), np.array(problem.upper)
    max_delta = payload.get('max_joint_delta')
    if max_delta:
        if set(max_delta) != set(problem.joints): raise ValueError('max_joint_delta must name every TCP joint')
        caps = np.array([max_delta[n] for n in problem.joints])
        lower, upper = np.maximum(lower, measured-caps), np.minimum(upper, measured+caps)
    bounds = payload.get('base_bounds', {})
    limits = np.array([bounds.get(k,[-np.inf,np.inf]) for k in ('x','y','yaw_deg')],dtype=float)
    limits[2] = np.deg2rad(limits[2])
    lo, hi = np.r_[limits[:,0],lower], np.r_[limits[:,1],upper]
    seed = np.r_[base0, measured if payload.get('seed') is None else payload['seed']]
    q0 = np.clip(seed,lo,hi)
    free = hi > lo
    def variables(x):
        all_values = q0.copy()
        all_values[free] = x
        return all_values
    def residuals(x):
        values = variables(x)
        p, quat = kin.pose(values[3:])
        local_tcp = tcp_pose_in_base(chassis_local, [*p,*quat[1:],quat[0]])
        yaw_rotation = Rotation.from_rotvec([0,0,values[2]-base0[2]])*live_rotation
        actual = compose_pose([*values[:2],chassis[2],*yaw_rotation.as_quat()], local_tcp)
        return np.r_[np.array(actual[:3])-target[:3],(orientation.inv()*Rotation.from_quat(actual[3:])).as_rotvec()]
    weight = payload.get('base_weight',1.)
    scale = np.r_[np.full(3, 1. / (1. + weight)), np.ones_like(measured)]
    fitted = least_squares(residuals, q0[free], bounds=(lo[free], hi[free]),
                           x_scale=scale[free], max_nfev=200).x if free.any() else []
    solution = variables(fitted)
    solution[3:] = nearest_equivalent(solution[3:], measured, problem.periodic or False)
    residual = residuals(fitted)
    pos, angle = float(np.linalg.norm(residual[:3])), float(np.linalg.norm(residual[3:]))
    base = dict(x=float(solution[0]),y=float(solution[1]),yaw_deg=float(np.rad2deg(solution[2])))
    contacts = []
    if local.scene is not None:
        from ars.world.robots.ik.overlap import BaseSweep
        sweep = BaseSweep(local.execution,local.binding,base0)
        sweep.data.qpos[local.scene.address] = solution[3:]
        contacts = sweep.at(solution[:3])
    collision_free = kin.contacts(solution[3:]) == 0 and not contacts
    return dict(robot=local.binding.instance,tcp=problem.tcp,frame='world',base=base,
                q=solution[3:].tolist(),joints=dict(zip(problem.joints,solution[3:].tolist())),
                residual=dict(position_error_m=pos,orientation_error_rad=angle), delta_satisfied=True,
                within_tolerance=bool(pos <= POSITION_SUCCESS_M and angle <= ORIENTATION_SUCCESS_RAD and collision_free),
                scene_collisions=contacts)
