"""Object behaviour runtime: compile-time equalities/drives from the sidecar and the per-control-step script call.

The script is an ordinary Python file (`API_VERSION = 1`, `def step(ctx)`) that SceneRules calls once after every
control step; its writes take effect from the next step. Persistent values belong in declared state variables
(checkpointed, published as `object_states`), never in module globals. Video replay reads recorded state only.
"""
import hashlib
import math
import types
from pathlib import Path
import numpy as np
from ars.base.contracts.scene.rules import resolve

API_VERSION = 1
EQ_TYPES = {'connect': 0, 'weld': 1, 'joint': 2, 'screw': 2, 'gear': 2}
COUPLED = ('joint', 'screw', 'gear')


def build_behavior(builder, behavior):
    """Add the sidecar's named equalities (label = constraint id), hold friction (screws, gears, locks,
    friction_hold), position drives (drives and detents) and the finite ranges ratchets move to the builder."""
    import warp as wp
    import newton
    from ars.base.contracts.scene.behavior import HOLD_SOLIMP
    from ars.base.contracts.physics.mechanisms import RATCHET_FREE_RANGE, detent_gains
    body = lambda name: -1 if name == 'world' else resolve(builder.body_label, name)
    joint = lambda name: resolve(builder.joint_label, name) if name else -1
    world = lambda b: wp.transform_identity() if b < 0 else wp.transform(*builder.body_q[b])
    moving = (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)
    for c in behavior.constraints:
        coupled = c.type in COUPLED
        b1, b2 = (body(c.body1), body(c.body2)) if not coupled else (-1, -1)
        j1, j2, polycoef = c.coupling() if coupled else ('', '', c.polycoef)
        # Without relpose a weld keeps body2's pose in body1 at the initial state. Computed here: the MuJoCo CPU path
        # keeps a zero relpose quaternion as given instead of filling it in (Newton 1.7, probe in PR).
        relpose = (wp.transform(c.relpose[:3], wp.quat(*c.relpose[3:])) if c.relpose else
                   wp.transform_multiply(wp.transform_inverse(world(b1)), world(b2)))
        values = dict(type=EQ_TYPES[c.type], objtype=3 if coupled else 1, body1=b1, body2=b2,
                      joint1=joint(j1), joint2=joint(j2), anchor=wp.vec3(*c.anchor), relpose=relpose,
                      polycoef=polycoef, torquescale=c.torquescale, label=c.id, enabled=c.active, world=builder.current_world)
        extra = {'mujoco:eq_solref': wp.vec2(*c.solref)} if c.solref else {}
        builder.add_custom_values(**{'mujoco:equality_constraint_' + k: v for k, v in values.items()}, **extra)
        if c.type == 'screw' and (builder.joint_type[joint(c.driver)] != newton.JointType.REVOLUTE or
                                  builder.joint_type[joint(c.driven)] != newton.JointType.PRISMATIC):
            raise ValueError(f'screw {c.id}: the driver must be a hinge and the driven joint a slide')
        if c.type == 'gear' and not all(builder.joint_type[joint(n)] in moving for n in (c.driver, c.driven)):
            raise ValueError(f'gear {c.id}: driver and driven must be hinges or slides')
    for m in behavior.mechanisms:
        j = joint(m.joint)
        if builder.joint_type[j] not in moving:raise ValueError(f'mechanism {m.id}: {m.joint} must be a hinge or slide')
        dof = builder.joint_qd_start[j]
        if m.type == 'detent':
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            builder.joint_target_ke[dof], builder.joint_target_kd[dof] = detent_gains(m)
            builder.joint_target_q[dof] = builder.joint_q[builder.joint_q_start[j]]
        elif m.type == 'ratchet':
            builder.joint_limit_lower[dof] = max(builder.joint_limit_lower[dof], -RATCHET_FREE_RANGE)
            builder.joint_limit_upper[dof] = min(builder.joint_limit_upper[dof], RATCHET_FREE_RANGE)
            limit = builder.custom_attributes['mujoco:solimplimit']
            if limit.values is None:limit.values = {}
            limit.values[dof] = limit.dtype(*HOLD_SOLIMP)
    friction = behavior.joint_friction()
    if friction:
        solimp = builder.custom_attributes['mujoco:solimpfriction']
        if solimp.values is None:solimp.values = {}
        for name, force in friction.items():
            dof = builder.joint_qd_start[joint(name)]
            builder.joint_friction[dof] = max(builder.joint_friction[dof], force)
            solimp.values[dof] = solimp.dtype(*HOLD_SOLIMP)
    for d in behavior.drives:
        j = joint(d.joint)
        if builder.joint_type[j] not in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
            raise ValueError('behaviour drive requires a hinge or slide: ' + d.joint)
        dof = builder.joint_qd_start[j]
        if d.mode == 'velocity':
            from ars.base.contracts.physics.mechanisms import drive_target
            q = {d.when['joint']: builder.joint_q[builder.joint_q_start[joint(d.when['joint'])]]} if d.when and 'joint' in d.when else {}
            states = {s.name: s.initial for s in behavior.state}
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.VELOCITY)
            builder.joint_target_kd[dof] = d.kv
            builder.joint_target_qd[dof] = drive_target(d, d.speed, q, states)
            builder.joint_effort_limit[dof] = d.force_limit
            continue
        builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
        builder.joint_target_ke[dof], builder.joint_target_kd[dof] = d.ke, d.kd
        builder.joint_target_q[dof] = builder.joint_q[builder.joint_q_start[j]]
    if behavior.layer_clutches:
        from ars.world.physics.effects.common.scene_rules.layer_clutch import add_facelets
        for clutch in behavior.layer_clutches:add_facelets(builder, clutch)
    if behavior.threads:
        from ars.world.physics.effects.common.scene_rules.threads import build_threads
        build_threads(builder, behavior)


def load_script(script):
    data = Path(script.path).read_bytes()
    if hashlib.sha256(data).hexdigest() != script.sha256:
        raise ValueError('behaviour script changed since the scene was loaded (SHA256 mismatch); reload the scene')
    module = types.ModuleType('ars_behavior_' + script.sha256[:16])
    module.__file__ = script.path
    exec(compile(data, script.path, 'exec'), module.__dict__)  # the hashed bytes, never a cached .pyc
    if getattr(module, 'API_VERSION', None) != API_VERSION:raise ValueError(f'behaviour script API_VERSION must be {API_VERSION}')
    if not callable(getattr(module, 'step', None)):raise ValueError('behaviour script must define step(ctx)')
    return module


class State:
    """Declared state variables by name; writes clamp to [lower, upper]."""

    def __init__(self, behavior, values):
        self._index = {v.name: i for i, v in enumerate(behavior.state)}
        self._bounds = [(v.lower, v.upper) for v in behavior.state]
        self._values = values

    def __getitem__(self, name):
        return float(self._values[self._index[name]])

    def __setitem__(self, name, value):
        i = self._index[name]
        lower, upper = self._bounds[i]
        value = float(value)
        if not math.isfinite(value):raise ValueError(f'state {name}: non-finite value')
        self._values[i] = min(max(value, -math.inf if lower is None else lower), math.inf if upper is None else upper)

    def __contains__(self, name):
        return name in self._index

    def as_dict(self):
        return {name: float(self._values[i]) for name, i in self._index.items()}


class Context:
    """What one script call reads and writes (world/physics/INTERFACES.md, behaviour scripts)."""

    def __init__(self, runtime, state, control, step):
        self._rt, self._state, self._control = runtime, state, control
        self.step, self.dt = step, runtime.dt
        self.time = step * runtime.dt
        self.params = runtime.params
        self.state = runtime.view
        self._host = {}

    def _read(self, name):
        if name not in self._host:self._host[name] = getattr(self._state, name).numpy()
        return self._host[name]

    def q(self, joint):
        return float(self._read('joint_q')[self._rt.joint(joint)[0]])

    def qd(self, joint):
        return float(self._read('joint_qd')[self._rt.joint(joint)[1]])

    def pose(self, body):
        """World [x, y, z, qx, qy, qz, qw] of a body ('<instance>/<link>' or a scene body name)."""
        return self._read('body_q')[self._rt.body(body)].tolist()

    def distance(self, a, b):
        poses = self._read('body_q')
        return float(np.linalg.norm(poses[self._rt.body(a), :3] - poses[self._rt.body(b), :3]))

    def contact(self, a, b=None):
        """True when body a touches body b (or anything, when b is None) in the last solve."""
        if 'contacts' not in self._host:
            self._host['contacts'] = self._rt.contact_bodies()
        pairs = self._host['contacts']
        ia, ib = self._rt.body(a), None if b is None else self._rt.body(b)
        return any((x == ia and (ib is None or y == ib)) or (y == ia and (ib is None or x == ib)) for x, y in pairs)

    def open_release(self, name):
        self._rt.releases[name].open()

    def set_active(self, constraint, active):
        self._rt.active[constraint] = bool(active)

    def apply_force(self, body, force, point=None, torque=(0., 0., 0.)):
        """World-frame force (N) on `body` at its centre of mass or at world `point`, plus `torque` (N m), held for
        every substep of the next control step; calls add up. Force laws (magnets, suction, wind) belong here."""
        f, tau = np.asarray(force, dtype=np.float64), np.asarray(torque, dtype=np.float64)
        if f.shape != (3,) or tau.shape != (3,) or not (np.isfinite(f).all() and np.isfinite(tau).all()):
            raise ValueError(f'apply_force {body}: force and torque must be finite 3-vectors')
        if body.split('/', 1)[0] in self._rt.robots:
            raise ValueError(f'apply_force {body}: robot links take no behaviour forces; a grasp is contact and friction only')
        index = self._rt.body(body)
        if point is not None:
            pose = self._read('body_q')[index]
            u, w = pose[3:6], pose[6]
            c = self._rt.com[index]
            centre = pose[:3] + 2 * np.dot(u, c) * u + (w * w - np.dot(u, u)) * c + 2 * w * np.cross(u, c)
            tau = tau + np.cross(np.asarray(point, dtype=np.float64) - centre, f)
        self._rt.forces[index] = self._rt.forces.get(index, 0.) + np.concatenate([f, tau])

    def set_speed(self, joint, v):
        from ars.base.contracts.validate import number
        if joint not in self._rt.speed_index:
            raise ValueError(f'set_speed {joint}: no velocity drive declared')
        self._rt.speeds[self._rt.speed_index[joint]] = number(v, 'drive speed')

    def set_target(self, joint, q):
        if joint not in self._rt.targets:
            raise ValueError(f'set_target {joint}: only joints with a declared drive (never robot joints); drives: {sorted(self._rt.targets)}')
        index = self._rt.targets[joint]
        value = float(q)
        if not math.isfinite(value):raise ValueError(f'target {joint}: non-finite value')
        self._rt.target_writes[index] = value


class Behavior:
    def __init__(self, model, solver, config, eq_labels, eq_mapping, releases):
        self.releases = releases
        self.model, self.solver, self.spec = model, solver, config.behavior
        self.dt = 1. / config.control_hz
        self.params = self.spec.script.params if self.spec.script else {}
        self.initial = np.array([v.initial for v in self.spec.state], dtype=np.float64)
        self.values = self.initial.copy()
        self.view = State(self.spec, self.values)
        self.eq = {c.id: np.flatnonzero(eq_mapping == eq_labels.index(c.id)) for c in self.spec.constraints}
        target_start = model.joint_q_start.numpy()
        self.targets = {d.joint: int(target_start[resolve(model.joint_label, d.joint)]) for d in self.spec.drives if d.mode == 'position'}
        self.mechanisms = self._mechanisms(model, target_start)
        self.fits = None
        if self.spec.fits:
            from ars.world.physics.effects.common.scene_rules.fits import FitRules
            self.fits = FitRules(model, solver, self.spec, self.eq)
        self.threads = None
        if self.spec.threads:
            from ars.world.physics.effects.common.scene_rules.threads import ThreadRuntime
            self.threads = ThreadRuntime(model, solver, self.spec.threads, eq_labels, eq_mapping)
        self.robots = {r.name for r in config.model_robots}
        self._joints, self._bodies = {}, {}
        self.motors = motors = self.spec.velocity_drives
        self.speed_index = {d.joint: i for i, d in enumerate(motors)}
        self.speeds = np.array([d.speed for d in motors])
        self.motor_dofs = [self.joint(d.joint)[1] for d in motors]
        self.gate_coords = {d.when['joint']: self.joint(d.when['joint'])[0] for d in motors if d.when and 'joint' in d.when}
        self.initial_targets = model.joint_target_qd.numpy()[self.motor_dofs].astype(np.float64) if motors else None
        self.applied_speeds = self.initial_targets.copy() if motors else None
        self.module = None
        self.active, self.target_writes, self.forces = {}, {}, {}
        self.com = model.body_com.numpy().astype(np.float64)
        # Read by a launch inside every substep (and so inside the CUDA graph); written on the host only when it changes.
        import warp as wp
        self.wrench = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device) if self.spec.script else None
        self._rows = wp.zeros_like(self.wrench, device='cpu', pinned=wp.get_device(model.device).is_cuda) if self.spec.script else None
        self.wrench_active = np.zeros(1, dtype=bool)

    def joint(self, name):
        if name not in self._joints:
            j = resolve(self.model.joint_label, name)
            self._joints[name] = (int(self.model.joint_q_start.numpy()[j]), int(self.model.joint_qd_start.numpy()[j]))
        return self._joints[name]

    def body(self, name):
        if name not in self._bodies:self._bodies[name] = resolve(self.model.body_label, name)
        return self._bodies[name]

    def contact_bodies(self):
        s = self.solver
        if s.use_mujoco_cpu:
            n, geoms = s.mj_data.ncon, s.mj_data.contact.geom[:s.mj_data.ncon]
        else:
            n = int(s.mjw_data.nacon.numpy()[0])
            geoms = s.mjw_data.contact.geom.numpy()[:n]
        if not n:return []
        shapes = s.mjc_geom_to_newton_shape.numpy()[0][np.asarray(geoms)]
        bodies = np.where(shapes >= 0, self.model.shape_body.numpy()[np.maximum(shapes, 0)], -1)
        if self.threads:bodies = bodies[~np.isin(bodies, self.threads.carriers).any(axis=1)]
        return [tuple(map(int, row)) for row in bodies]

    def _mechanisms(self, model, target_start):
        """MechanismRules over the compiled joints, or None when no mechanism needs a run time."""
        from ars.base.contracts.physics.mechanisms import RUNTIME_TYPES, MechanismRules
        rows = [m for m in self.spec.mechanisms if m.type in RUNTIME_TYPES]
        if not rows:return None
        q, q_start, qd_start = model.joint_q.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        lower, upper, friction = (a.numpy() for a in (model.joint_limit_lower, model.joint_limit_upper, model.joint_friction))
        joints, self._mech_index = {}, {}
        for name in {m.joint for m in rows} | {m.when['joint'] for m in rows if m.when and 'joint' in m.when}:
            j = resolve(model.joint_label, name)
            dof = int(qd_start[j])
            self._mech_index[name] = (int(q_start[j]), dof)
            joints[name] = (float(q[q_start[j]]), float(lower[dof]), float(upper[dof]), float(friction[dof]))
        self._detents = {m.joint: int(target_start[resolve(model.joint_label, m.joint)]) for m in rows if m.type == 'detent'}
        return MechanismRules(rows, joints, array=lambda v: np.array(v, dtype=np.float64))

    def _apply_mechanisms(self, out, control):
        """Write MechanismRules.update output: detent targets into control, limits and friction into the model."""
        import newton
        if out['targets'] and control is not None:
            targets = control.joint_target_q.numpy()
            for name, value in out['targets'].items():targets[self._detents[name]] = value
            control.joint_target_q.assign(targets)
        if not (out['limits'] or out['friction']):return
        model = self.model
        for key, rows in (('limit', out['limits']), ('friction', out['friction'])):
            if not rows:continue
            arrays = (model.joint_limit_lower, model.joint_limit_upper) if key == 'limit' else (model.joint_friction,)
            values = [a.numpy() for a in arrays]
            for name, value in rows.items():
                dof = self._mech_index[name][1]
                for column, v in zip(values, value if key == 'limit' else (value,)):column[dof] = v
            for a, v in zip(arrays, values):a.assign(v)
        # Only when a ratchet passes a tooth or a lock switches: MuJoCo-Warp refreshes jnt_range and dof_frictionloss.
        self.solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    def reset(self, control):
        self.values[:] = self.initial
        if self.speed_index:
            self.speeds[:] = [d.speed for d in self.motors]
            self._write_speeds(control, self.initial_targets)
        self.forces.clear()
        if self.wrench_active[0]:self.wrench.zero_(); self.wrench_active[0] = False
        if self.threads is not None:
            self.threads.reset(control)
        if self.mechanisms is not None and self.mechanisms.applied:
            rules = self.mechanisms
            initial = dict(targets={}, limits={}, friction={})
            for m in rules.rows:
                _, lower, upper, friction = rules.joints[m.joint]
                if m.type == 'ratchet':initial['limits'][m.joint] = (lower, upper)
                elif m.type == 'lock':initial['friction'][m.joint] = friction
            rules.reset()
            self._apply_mechanisms(initial, None)
        if self.fits is not None:self.fits.reset()

    def add_wrench(self, state):
        import warp as wp
        from ars.world.physics.coupling.wrench_feed import add_body_wrench
        wp.launch(add_body_wrench, dim=self.wrench.shape[0], inputs=[self.wrench, state.body_f], device=self.wrench.device)

    def step(self, state, control, step, active):
        """Run the script, then fits, threads and the mechanisms; returns the eq_active row they changed (or None)."""
        row = self._script(state, control, step, active)
        if self.fits is not None:
            changes = self.fits.update(state, step, self.view)
            if changes:
                if row is None:row = active()
                for eq, on in changes:row[0, eq] = on
        if self.threads is not None:
            trow = self.threads.step(state, control, lambda: row if row is not None else active())
            if trow is not None:
                row = trow
        joint_q = state.joint_q.numpy() if self.mechanisms is not None or self.gate_coords else None
        if self.mechanisms is not None or self.speed_index:
            cur_states = self.states()
            if self.mechanisms is not None:
                q = {name: float(joint_q[self._mech_index[name][0]]) for name in self.mechanisms.reads()}
                self._apply_mechanisms(self.mechanisms.update(q, cur_states), control)
            if self.speed_index:
                from ars.base.contracts.physics.mechanisms import drive_target
                q = {name: joint_q[i] for name, i in self.gate_coords.items()}
                targets = [drive_target(d, s, q, cur_states) for d, s in zip(self.motors, self.speeds)]
                if not np.array_equal(targets, self.applied_speeds):
                    self._write_speeds(control, targets)
        return row

    def _write_speeds(self, control, targets):
        values = control.joint_target_qd.numpy()
        values[self.motor_dofs] = targets
        control.joint_target_qd.assign(values)
        self.applied_speeds[:] = targets

    def _script(self, state, control, step, active):
        if self.spec.script is None:return None
        if self.module is None:self.module = load_script(self.spec.script)
        self.active.clear(); self.target_writes.clear(); self.forces.clear()
        self.module.step(Context(self, state, control, step))
        if self.forces or self.wrench_active[0]:
            import warp as wp
            wp.synchronize_device(self.wrench.device)  # the previous copy has left the pinned buffer
            rows = self._rows.numpy()  # pinned host view: the copy is queued on the stream, no temporary device array
            rows[:] = 0.
            for index, value in self.forces.items():rows[index] = value
            wp.copy(self.wrench, self._rows)
            self.wrench_active[0] = bool(self.forces)
        if self.target_writes:
            targets = control.joint_target_q.numpy()
            for index, value in self.target_writes.items():targets[index] = value
            control.joint_target_q.assign(targets)
        if not self.active:return None
        row = active()
        for name, on in self.active.items():row[0, self.eq[name]] = on
        return row

    def states(self):
        states = self.view.as_dict()
        if self.fits is not None:states.update(self.fits.states())
        if self.threads is not None:
            states.update(self.threads.states())
        return states
