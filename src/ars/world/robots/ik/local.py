"""Per-instance bounded kinematics; never advances or replaces physical state.

The facade maps world targets into the robot base frame, picks the seed (previous accepted solution when the
caller has one, else the live joints), runs the configured backend (`ars.world.robots.ik`) and reports quality:
residuals, restarts, self-collision, continuity and objective fallbacks as structured warnings. The backends see the
robot alone; the solution is then checked against the live scene on the physics model (ars.world.robots.ik.overlap): at
the solution and along the joint-space line from the measured joints. Warnings never reject a goal (bounded
approximate IK stays the contract).
"""
from collections import OrderedDict
import json

import mujoco
import numpy as np

from ars.base.sim.readback import body_poses
from ars.world.robots.ik import DEFAULT_BACKEND, create_backend
from ars.world.robots.ik.problem import IkProblem, POSITION_SUCCESS_M, ORIENTATION_SUCCESS_RAD

MESSAGES = {
    'residual': 'target not reached within 1 mm / 0.01 rad; the bounded approximate solution was applied',
    'configuration_switch_avoided': 'reaching the target needs a configuration switch; the continuous solution was kept',
    'self_collision': 'the solution is in self-collision',
    'scene_collision': 'the solution penetrates scene bodies (pairs: robot link, scene body, depth)',
    'path_scene_collision': 'the joint-space line from the measured joints to the solution penetrates scene bodies',
    'objective_fallback': 'the agent IK objective failed; the default objective was used for this solve',
    'budget_exhausted': 'the IK time budget ended before all restarts were tried',
}


class LocalKinematics:
    def __init__(self, execution, binding, descriptor, *, ik=None, allow_objectives=False, log=None):
        self.execution, self.binding, self.descriptor = execution, binding, descriptor
        ik = ik or {}
        self.backend_name = ik.get('backend', DEFAULT_BACKEND)
        self.problem = IkProblem.from_binding(binding, descriptor, ik.get('options'))
        self.log = log
        self.objective, self.scene_params = None, {}
        spec = ik.get('objective')
        if spec:
            if not allow_objectives:
                raise ValueError('IK objectives are disabled; start the worker with --allow-ik-objectives '
                                 '(Start-Editor.ps1 -AllowIkObjectives)')
            from ars.world.robots.ik.objective import Objective
            self.objective = Objective(spec['path'], spec['sha256'], spec.get('params', {}), log=self._log)
            self.scene_params = dict(spec.get('params', {}))
        self._backends = OrderedDict()
        self.backend = self._backend({})
        self.mount_position = np.array(binding.mount_pose[:3])
        self.mount_quat = np.array([binding.mount_pose[6], *binding.mount_pose[3:6]])
        rotation = np.empty(9); mujoco.mju_quat2Mat(rotation, self.mount_quat)
        self.mount_rotation = rotation.reshape(3, 3)
        self._warned = ()
        from ars.world.robots.ik.overlap import SceneOverlap
        self.scene = SceneOverlap(execution, binding, self.problem.joints) if SceneOverlap.supported(execution) else None

    def _log(self, event):
        if self.log is not None:
            self.log({'instance': self.problem.instance, 'tcp': self.problem.tcp, **event})

    def _backend(self, goal_params):
        if goal_params and self.objective is None:
            raise ValueError('tcp_target ik params require a robot IK objective')
        params = {**self.scene_params, **goal_params}
        key = json.dumps(params, sort_keys=True)
        if key not in self._backends:
            while len(self._backends) >= 8: self._backends.popitem(last=False)
            self._backends[key] = create_backend(self.backend_name, self.problem, self.objective,
                                                 params if self.objective is not None else None)
        self._backends.move_to_end(key)
        return self._backends[key]

    def _local(self, target):
        position = self.mount_rotation.T @ (target[:3] - self.mount_position)
        mount_inverse = self.mount_quat.copy(); mount_inverse[1:] *= -1
        quaternion = np.empty(4)
        mujoco.mju_mulQuat(quaternion, mount_inverse, np.array([target[6], *target[3:6]]))
        return position, quaternion

    def _live_qpos(self, backend):
        qpos = backend.kin.model.qpos0.copy()
        with self.execution.read_state() as state:
            initial = state.joint_q.numpy()
            for local, global_index in self.problem.coordinates: qpos[local] = initial[global_index]
            if self.binding.semantics.get('base', {}).get('kind') == 'physics':
                from ars.base.contracts.world_frame import tcp_pose_in_base
                root = np.flatnonzero(backend.kin.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
                addr = backend.kin.model.jnt_qposadr[root]
                chassis = tcp_pose_in_base(self.binding.mount_pose, body_poses(state)[self.binding.base_body])
                qpos[addr:addr+7] = [*chassis[:3],chassis[6],*chassis[3:6]]
        return qpos

    def measured_joints(self, names=None):
        qpos = self._live_qpos(self.backend)
        if names is None:
            return {j:float(qpos[i]) for j,i in zip(self.problem.joints,self.problem.qpos_indices)}
        return {name:float(qpos[self.backend.kin.model.joint(name).qposadr[0]]) for name in names}

    def ik_base(self):
        """World pose robot_ik reads target_pose_in_base in: the mount, or the live chassis body of a moving base."""
        if self.binding.semantics.get('base', {}).get('kind') in ('dynamic_planar','physics','planar3'):
            with self.execution.read_state() as state:
                return body_poses(state)[self.binding.base_body].tolist()
        return self.binding.mount_pose

    def read_kinematics(self, name, payload):
        """Base-frame FK/IK on the private kinematic model; no control or physics writes."""
        from ars.base.contracts.world_frame import compose_pose
        q = payload['q'] if name == 'robot_fk' else payload['seed']
        if q is not None and len(q) != len(self.problem.joints):
            raise ValueError(f'expected {len(self.problem.joints)} joints in order {list(self.problem.joints)}')
        if name == 'robot_ik' and payload.get('include_base'):
            from ars.world.robots.ik.mobile import solve
            return solve(self, payload)
        head = dict(robot=self.problem.instance, tcp=self.problem.tcp, frame='base')
        if name == 'robot_fk':
            kin = self.backend.kin
            kin.set_base(self._live_qpos(self.backend))
            position, quaternion = kin.pose(np.asarray(q, dtype=float))
            pose = [*position.tolist(), *quaternion[1:].tolist(), float(quaternion[0])]
            if 'base' in payload:
                from ars.base.contracts.world_frame import tcp_pose_in_base, planar_base_state
                world_tcp = compose_pose(self.binding.mount_pose, pose)
                with self.execution.read_state() as state:
                    chassis = (self.binding.mount_pose if self.binding.base_body is None else
                               body_poses(state)[self.binding.base_body].tolist())
                live = planar_base_state(chassis, (0.,)*6, (0.,)*3)['base_pose']
                base = payload['base']
                angle = np.deg2rad(base['yaw_deg'] - live['yaw_deg']) / 2
                hypothetical = compose_pose([base['x'], base['y'], chassis[2], 0., 0., np.sin(angle), np.cos(angle)],
                                            [0., 0., 0., *chassis[3:]])
                pose = compose_pose(hypothetical, tcp_pose_in_base(chassis, world_tcp))
                head['frame'] = 'world'
            return dict(head, pose=list(map(float,pose)), joint_order=list(self.problem.joints))
        solved = self.solve(compose_pose(self.ik_base(), payload['target_pose_in_base']), previous=q, max_joint_delta=payload.get('max_joint_delta'), scene_avoidance=payload.get('scene_avoidance', False))
        joints = {joint: solved['inputs'][actuator] for joint, actuator in zip(self.problem.joints, self.problem.actuators)}
        return dict(head, q=list(joints.values()), joints=joints, diagnostics=solved['diagnostics'],
                    delta_satisfied=solved['delta_satisfied'],
                    residual={key: solved[key] for key in ('position_error_m', 'orientation_error_rad')},
                    within_tolerance=solved['position_error_m'] <= POSITION_SUCCESS_M and
                                     solved['orientation_error_rad'] <= ORIENTATION_SUCCESS_RAD,
                    scene_collisions=solved['scene_collisions'], path_scene_collision=solved['path_scene_collision'])

    def solve(self, target, *, previous=None, previous_target=None, budget_s=None, params=None, max_joint_delta=None, scene_avoidance=False):
        """`previous`: accepted inputs (actuator->value) used as warm start; `previous_target`: their world goal."""
        target = np.asarray(target, dtype=float)
        if target.shape != (7,) or not np.isfinite(target).all(): raise ValueError('invalid IK target')
        backend = self._backend(params or {})
        wanted_position, wanted_quaternion = self._local(target)
        qpos = self._live_qpos(backend)
        measured = qpos[list(self.problem.qpos_indices)].copy()
        if max_joint_delta is not None and set(max_joint_delta)!=set(self.problem.joints):
            raise ValueError('max_joint_delta must name every TCP joint')
        live = np.clip(measured, self.problem.lower, self.problem.upper)
        warm = None
        if previous is not None:
            values = [previous.get(name) for name in self.problem.actuators] if isinstance(previous, dict) else list(previous)
            if len(values) == len(live) and all(v is not None for v in values) and np.isfinite(np.asarray(values, dtype=float)).all():
                warm = np.asarray(values, dtype=float)
        seed = live if warm is None else warm
        previous_goal = None
        if warm is not None and previous_target is not None:
            previous_target = np.asarray(previous_target, dtype=float)
            if previous_target.shape == (7,) and np.isfinite(previous_target).all(): previous_goal = self._local(previous_target)
        if scene_avoidance:
            if self.scene is None:
                raise ValueError('scene avoidance needs a single-world MuJoCo scene; this scene is not one')
            if self.backend_name != 'mink':
                raise ValueError(f'scene avoidance needs the mink IK backend; robot {self.problem.instance} uses '
                                 f'{self.backend_name}. Set the robot\'s "ik": {{"backend": "mink"}} (ars_scene_set_robots) '
                                 'or solve without scene avoidance')
            from ars.world.robots.ik.mink_backend import SceneLimit
            if backend.scene_limit is None:
                backend.scene_limit = SceneLimit(self.scene, backend.kin, backend.mink)
            backend.scene_limit.sync()
        elif self.backend_name == 'mink':
            backend.scene_limit = None
        result = backend.solve(seed, (wanted_position, wanted_quaternion), qpos=qpos, previous=warm, previous_goal=previous_goal, budget_s=budget_s)
        position, quaternion = backend.kin.pose(result.q)
        world_quaternion = np.empty(4); mujoco.mju_mulQuat(world_quaternion, self.mount_quat, quaternion)
        actual = [*(self.mount_rotation @ position + self.mount_position), *world_quaternion[1:], world_quaternion[0]]
        values = {name: float(result.q[i]) for i, name in enumerate(self.problem.actuators)}
        if not all(np.isfinite(value) for value in values.values()): raise ValueError('nonfinite IK controls')
        from ars.world.robots.tcp import residual
        position_error, angle_error = residual(actual, target)
        warnings = []
        if position_error > POSITION_SUCCESS_M or angle_error > ORIENTATION_SUCCESS_RAD:
            warnings.append(dict(code='residual', position_error_m=position_error, orientation_error_rad=angle_error))
        if result.switch_jump_rad is not None:
            warnings.append(dict(code='configuration_switch_avoided', joint_jump_rad=result.switch_jump_rad,
                                 threshold_rad=backend.options['max_joint_jump']))
        if not result.collision_free:
            warnings.append(dict(code='self_collision', contacts=result.contacts))
        if result.fallback:
            warnings.append(dict(code='objective_fallback', **result.fallback))
        if result.budget_exhausted:
            warnings.append(dict(code='budget_exhausted', restarts=result.restarts))
        scene, path = self.scene.check(result.q, measured) if self.scene is not None else (None, None)
        if scene:
            warnings.append(dict(code='scene_collision', max_depth_m=scene[0]['depth_m'], pairs=scene))
        elif path and path['first_at'] is not None:
            warnings.append(dict(code='path_scene_collision', first_at=path['first_at'],
                                 max_depth_m=path['pairs'][0]['depth_m'], pairs=path['pairs']))
        for warning in warnings: warning['message'] = MESSAGES[warning['code']]
        codes = tuple(w['code'] for w in warnings)
        if codes != self._warned:
            # Background warning: logged on change only (a drag re-solves at 30 Hz), never blocking.
            self._log(dict(event='ik_warning' if codes else 'ik_warning_cleared', codes=list(codes),
                           position_error_m=position_error, orientation_error_rad=angle_error,
                           warnings=[{k: v for k, v in w.items() if k != 'message'} for w in warnings]))
            self._warned = codes
        delta = {j:float(result.q[i]-measured[i]) for i,j in enumerate(self.problem.joints)}
        units = {j:('m' if int(backend.kin.model.joint(j).type[0])==2 else 'rad') for j in self.problem.joints}
        satisfied = max_joint_delta is None or all(abs(delta[j])<=limit for j,limit in max_joint_delta.items())
        diagnostics = dict(measured_q=dict(zip(self.problem.joints,map(float,measured))), joint_delta=delta,
                           units=units, seed_source='explicit' if warm is not None else 'measured',
                           joint_jump_rad=result.joint_jump_rad, trust_radius_rad=result.trust_radius_rad,
                           collision_free=result.collision_free)
        return dict(diagnostics=diagnostics, delta_satisfied=satisfied, inputs=values, ik_pose=[float(v) for v in actual], position_error_m=position_error,
                    orientation_error_rad=angle_error, iterations=result.iterations, solver=backend.label,
                    backend=self.backend_name, restarts=result.restarts, collision_free=result.collision_free,
                    joint_jump_rad=result.joint_jump_rad, trust_radius_rad=result.trust_radius_rad,
                    seed='previous' if warm is not None else 'live', scene_collisions=scene, path_scene_collision=path,
                    objective_sha256=result.objective_sha256, fallback=result.fallback,
                    status='warning' if warnings else 'ok', warnings=warnings, time_ms=result.time_ms)
