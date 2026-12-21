"""Robot commands of an Execution (Execution.robots): actuator inputs and effort caps, joint targets and positions,
scene carry writes, base parking and wheel odometry. RobotControls keeps no state of its own: the control buffers,
caps, parking flags and odometry stay on the Execution, which saves them in its checkpoints; every command runs under
the Execution's owner/device access and checkpoint rules."""
import newton
import warp as wp

from ars.world.physics.core.execution.execution import activation_slots, stored_rounding


@wp.kernel
def _initialize_filters(ctrl: wp.array(dtype=float), source: wp.array(dtype=wp.int32), index: wp.array(dtype=wp.int32),
                        setpoint: wp.array(dtype=wp.int32), zero: wp.array(dtype=wp.int32), act: wp.array2d(dtype=float),
                        mask: wp.array(dtype=bool), selected: bool, direct: wp.int32, per_world: int):
    world, actuator = wp.tid()
    if (not selected or mask[world]) and source[actuator] == direct:
        if setpoint[actuator] >= 0:
            act[world, setpoint[actuator]] = ctrl[world * per_world + index[actuator]]
        if zero[actuator] >= 0:
            act[world, zero[actuator]] = 0.0


class RobotControls:
    def __init__(self, execution):
        self.execution = execution

    def base_velocity(self, instance):
        from ars.base.contracts.world_frame import base_velocity
        binding = next(b for b in self.execution.model_bindings if b.world_id == 0 and b.instance == instance)
        body = binding.base_body
        if body is None or binding.semantics.get('base', {}).get('kind', 'fixed') == 'fixed':
            velocity = (0.,)*6
        else:
            with self.execution.read_state() as state:
                velocity = base_velocity(state.body_q.numpy()[body], state.body_qd.numpy()[body], binding.base_com)
        return dict(zip(('vx','vy','vz','wx','wy','wz'), velocity))

    def restore_model_controls(self):
        for binding in self.execution.model_bindings:
            for name, index in binding.actuators.items():
                self.execution.control.mujoco.ctrl[index:index+1].assign([binding.initial_controls[name]])
        from ars.world.physics.control.stack import control_stack_of
        if (stack := control_stack_of(self.execution)) is not None:stack.hold()  # the restored inputs, no ramp from before

    def restore_actuator_filters(self, mask=None):
        """Set each filter actuator's activation to its ctrl (a PID's slew state to its ctrl, its integral to zero:
        activation_slots). MuJoCo actuator a is not ctrl entry a: behaviour drives
        and detents add joint-target actuators (Newton puts them first), so a CTRL_DIRECT actuator finds its ctrl entry
        through mjc_actuator_to_newton_idx. Joint-target actuators have no activation."""
        solver = getattr(self.execution.solver, 'rigid', self.execution.solver)  # one-way and FBA solvers own the MuJoCo solver as .rigid
        if self.execution.config.solver != 'mujoco' or not solver.mj_model.na:
            return
        direct = int(newton.solvers.SolverMuJoCo.CtrlSource.CTRL_DIRECT)
        ctrl = self.execution.control.mujoco.ctrl
        setpoint, zero = activation_slots(solver.mj_model)
        if solver.use_mujoco_cpu:
            import numpy as np
            # (worlds, na) rows: the one MjData, or every world of multi-world MuJoCo C (cpu_worlds).
            act = solver.field('act') if hasattr(solver, 'batch') else solver.mj_data.act[None]
            values = ctrl.numpy().reshape(len(act), -1)
            source, index = solver.mjc_actuator_ctrl_source.numpy(), solver.mjc_actuator_to_newton_idx.numpy()
            for world in range(len(act)) if mask is None else np.flatnonzero(mask.numpy()[:len(act)]):
                for a in range(solver.mj_model.nu):
                    if source[a] != direct: continue
                    if setpoint[a] >= 0: act[world, setpoint[a]] = values[world, index[a]]
                    if zero[a] >= 0: act[world, zero[a]] = 0.
        else:
            worlds = solver.mjw_data.act.shape[0]
            device = self.execution.model.device
            wp.launch(_initialize_filters, dim=(worlds, solver.mj_model.nu),
                      inputs=[ctrl, solver.mjc_actuator_ctrl_source, solver.mjc_actuator_to_newton_idx,
                              wp.array(setpoint, device=device), wp.array(zero, device=device), solver.mjw_data.act,
                              mask, mask is not None, direct, ctrl.shape[0] // worlds], device=device)

    def position_servos(self, instance, world_id=0):
        """Actuator names of one robot instance that are native position servos: no filter on the input, gain
        kp > 0 and affine bias -kp * q, with or without an integral part (what joint and finger targets drive)."""
        binding = next((b for b in self.execution.model_bindings if b.instance == instance and b.world_id == world_id), None)
        if binding is None:
            raise ValueError('unknown robot instance: ' + str(instance))
        native = self.execution.model.mujoco
        from ars.base.contracts.robots.actuation import position_law
        dyntype, *arrays = (getattr(native, 'actuator_' + f).numpy() for f in ('dyntype', 'gaintype', 'biastype', 'gainprm', 'biasprm', 'ctrlspec'))
        laws = {name: position_law(*(a[i] for a in arrays)) for name, i in binding.actuators.items()}
        return {name for name, i in binding.actuators.items()
                if int(dyntype[i]) in (0, 6) and laws[name] is not None and laws[name][0] > 0}  # mjDYN_NONE, mjDYN_PID

    def actuator_effort_cap(self, instance, name):
        return self.execution._gripper_caps.get((instance, name))

    def set_actuator_effort_cap(self, instance, name, cap, limits):
        cap.set(limits)
        self.execution._gripper_caps[instance, name] = cap

    def clear_actuator_effort_cap(self, instance, name):
        """Release one actuator's effort cap (its force range back to the model's)."""
        cap = self.execution._gripper_caps.pop((instance, name), None)
        if cap is not None:
            cap.restore()

    def actuator_effort_limits(self, instance):
        return {name: cap.limits.tolist() for (owner, name), cap in self.execution._gripper_caps.items() if owner == instance}

    def actuator_input_rounding(self):
        return stored_rounding(self.execution.control.mujoco.ctrl)

    def set_actuator_controls(self, instance, values, *, generation=None, world_id=0, keep_effort=False):
        from ars.base.contracts.validate import number
        with self.execution._access():
            self.execution._require_checkpoint_action()
            if generation is not None and generation != self.execution.generation:
                raise ValueError("stale generation")
            binding = next((b for b in self.execution.model_bindings if b.instance == instance and b.world_id == world_id), None)
            if binding is None or not isinstance(values, dict) or not values:
                raise ValueError("unknown robot instance or empty actuator command")
            checked = []
            stored = self.actuator_input_rounding()
            for name, value in values.items():
                if name not in binding.actuators:
                    raise ValueError("unknown actuator")
                value = number(value, "actuator input")
                limits = binding.ranges[name]
                if limits is not None and not stored(limits[0]) <= stored(value) <= stored(limits[1]):
                    raise ValueError(f"actuator input outside declared range: {name}={stored.text(value)} "
                                     f"not in [{stored.text(limits[0])}, {stored.text(limits[1])}]")
                checked.append((binding.actuators[name], value))
            key = world_id, instance
            if key in self.execution._parked and values.keys() & set(self.execution.base_drives[key].motor):
                self.execution._parked[key][0] = 0
            if self.execution._gripper_caps and not keep_effort:
                for name in values:
                    cap = self.execution._gripper_caps.pop((instance,name),None)
                    if cap is not None:cap.restore()
            from ars.world.physics.control.stack import control_stack_of
            stack = control_stack_of(self.execution)
            owned = stack.owned(instance) if stack is not None else set()
            staged = {name: float(values[name]) for name in values if name in owned}
            if staged:  # stack-driven joints: a joint_target waypoint through the interpolation (one method for all)
                stack.set_joint_target(instance, staged, world_id=world_id)
            for (index, value), name in zip(checked, values):
                if name not in owned:
                    self.execution.control.mujoco.ctrl[index:index+1].assign([value])

    def park_base(self, key):
        drive = self.execution.base_drives[key]
        if drive.mode == 'legged':
            drive.drive(None)
            return
        drive.correction = 0.
        if key in self.execution._parked:
            self.execution._parked[key][0] = 1
        else:
            controls = drive.controls(None, None, None, 0., 1./self.execution.config.control_hz)
            self.set_actuator_controls(key[1], controls, world_id=key[0])

    def set_joint_positions(self, instance, values, *, generation=None):
        """Physical state write: put named slide/hinge joints of one model instance at the given positions with
        zero velocity (both state buffers, forward kinematics refreshed). TCP goals are not touched; a robot under the
        control stack restarts its interpolation holding the new pose (ControlStack.reset_to_state), others keep
        their actuator inputs. Callers record it as a history boundary, or inside a checkpoint transaction when checkpoints
        are on. Positions must lie within the joint limits."""
        import newton
        from ars.base.contracts.validate import number
        self.execution._require_checkpoint_action()
        with self.execution._access():
            if generation is not None and generation != self.execution.generation:
                raise ValueError("stale generation")
            binding = next((b for b in self.execution.model_bindings if b.instance == instance and b.world_id == 0), None)
            if binding is None or not isinstance(values, dict) or not values:
                raise ValueError("unknown robot instance or empty joint command")
            m = self.execution.model
            qstart, dstart, jtype = m.joint_q_start.numpy(), m.joint_qd_start.numpy(), m.joint_type.numpy()
            lower, upper = m.joint_limit_lower.numpy(), m.joint_limit_upper.numpy()
            by_q = {int(qstart[j]): j for j in range(m.joint_count)}
            scalar = {int(newton.JointType.PRISMATIC), int(newton.JointType.REVOLUTE)}
            writes = []
            for name, value in values.items():
                joint = by_q.get(binding.coordinates.get(name, -1))
                if joint is None:
                    raise ValueError("unknown joint")
                if int(jtype[joint]) not in scalar:
                    raise ValueError("joint positions accept only slide/hinge joints")
                dof, value = int(dstart[joint]), number(value, "joint position")
                low, high = float(lower[dof]), float(upper[dof])
                if not low - 1e-6 <= value <= high + 1e-6:  # limits are float32; accept their rounding only
                    raise ValueError("joint position outside limits")
                writes.append((int(qstart[joint]), dof, min(max(value, low), high)))
            for state in (self.execution.state_0, self.execution.state_1):
                q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
                for qi, di, value in writes:
                    q[qi] = value; qd[di] = 0.
                state.joint_q.assign(q); state.joint_qd.assign(qd)
                newton.eval_fk(m, state.joint_q, state.joint_qd, state)
            self.execution._state_written()
            from ars.world.physics.control.stack import control_stack_of
            if (stack := control_stack_of(self.execution)) is not None:stack.reset_to_state(instance)  # its actuators now hold the new pose, not pull back
            wp.synchronize_device(m.device)
            return {name: value for name, (_, _, value) in zip(values, writes)}

    def apply_carry(self, coordinates, *, targets=(), controls=(), zero=None, velocities=(), rebuild=False):
        """Physical state write for a scene reload carry-over (app/runtime/session/scene_carry.py plans it).

        ``coordinates`` and ``targets`` are ``(start, values)`` slices of joint_q and
        control.joint_target_q, ``controls`` are ``(index, value)`` actuator inputs. Every joint velocity
        is zeroed (only the ``(start, count)`` joint_qd slices of ``zero`` when given: an exploration teleport),
        then the ``(start, values)`` joint_qd slices of ``velocities`` are written (a moving state, e.g. an RL reset
        row); both state buffers get the coordinates and velocities and forward kinematics is refreshed, as in
        set_joint_positions. Callers record it as a history boundary. Not available with operation checkpoints, except
        ``rebuild``: the carry into a topology that is not live yet (rigid cutting), which continues the same history."""
        import newton
        if self.execution.checkpoint_protocol == 'operations' and not rebuild:
            raise ValueError("scene carry is not available with scene checkpoints")
        with self.execution._access():
            m = self.execution.model
            for state in (self.execution.state_0, self.execution.state_1):
                if m.joint_coord_count:
                    q = state.joint_q.numpy()
                    for start, values in coordinates:
                        q[start:start+len(values)] = values
                    state.joint_q.assign(q)
                if m.joint_dof_count and zero is None:
                    state.joint_qd.zero_()
                elif m.joint_dof_count and zero:
                    qd = state.joint_qd.numpy()
                    for start, count in zero:
                        qd[start:start+count] = 0.
                    state.joint_qd.assign(qd)
                if m.joint_dof_count and velocities:
                    qd = state.joint_qd.numpy()
                    for start, values in velocities:
                        qd[start:start+len(values)] = values
                    state.joint_qd.assign(qd)
                if m.joint_count:
                    newton.eval_fk(m, state.joint_q, state.joint_qd, state)
            if targets:
                target = self.execution.control.joint_target_q.numpy()
                for start, values in targets:
                    target[start:start+len(values)] = values
                self.execution.control.joint_target_q.assign(target)
            if controls:
                ctrl = self.execution.control.mujoco.ctrl.numpy()
                for index, value in controls:
                    ctrl[index] = value
                self.execution.control.mujoco.ctrl.assign(ctrl)
            self.execution._state_written()
            from ars.world.physics.control.stack import control_stack_of
            if (stack := control_stack_of(self.execution)) is not None:stack.hold()  # the carried inputs, no ramp from before
            wp.synchronize_device(m.device)

    def set_joint_targets(self, effector_id, values, *, generation=None):
        self.execution._require_checkpoint_action()
        with self.execution._access():
            if generation is not None and generation!=self.execution.generation:raise ValueError("stale generation")
            binding=next((b for b in self.execution.bindings if b.effector_id==effector_id),None)
            if binding is None:raise ValueError(f"unknown effector_id: {effector_id!r}")
            values=binding.validate(values,stored_rounding(self.execution.control.joint_target_q))
            # Position targets have their own Newton layout, distinct from velocity DOFs.
            for dof,value in zip(binding.target_indices,values,strict=True):
                self.execution.control.joint_target_q[dof:dof+1].assign([value])

    def update_odometry(self):
        import math
        q = self.execution.state_0.joint_q.numpy()
        qd = self.execution.state_0.joint_qd.numpy()
        body_vel = self.execution.state_0.body_qd.numpy()
        dt = self.execution._odom_steps[0] / self.execution.config.control_hz
        self.execution._odom_steps[0] = 0
        for key, drive in self.execution._wheel_drives.items():
            twist = drive.odometry(q, qd, body_vel[drive.binding.base_body, 5])
            self.execution._body_twists[key][:] = twist
            x, y, yaw = self.execution._odometry[key]
            angle = yaw + .5 * dt * twist[2]
            c, s = math.cos(angle), math.sin(angle)
            dx, dy = dt*(c*twist[0]-s*twist[1]), dt*(s*twist[0]+c*twist[1])
            self.execution._odometry[key][:] = x + dx, y + dy, yaw + dt * twist[2]

    def shift_odometry(self, key, move):
        """Carry a wheel base's odometry pose through a physics-free chassis move (x, y, yaw in the chassis frame
        before it; app/runtime/control/set_state.py), then re-read the encoder twist. No encoder steps may be pending."""
        import math
        x, y, yaw = self.execution._odometry[key]
        c, s = math.cos(yaw), math.sin(yaw)
        self.execution._odometry[key][:] = x + c*move[0] - s*move[1], y + s*move[0] + c*move[1], yaw + move[2]
        self.update_odometry()

    def wheel_state(self, key):
        import math
        if key not in self.execution._odometry:
            return {}
        if self.execution._odom_steps[0]:self.update_odometry()
        x, y, yaw = self.execution._odometry[key]
        vx, vy, wz = self.execution._body_twists[key]
        return dict(base_odometry=dict(x=x, y=y, yaw_deg=math.degrees(yaw)),
                    odometry_twist=dict(vx_m_s=vx, vy_m_s=vy, wz_deg_s=math.degrees(wz)))
