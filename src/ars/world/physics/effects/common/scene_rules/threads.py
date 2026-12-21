"""Newton/MuJoCo runtime for loose-body threaded engagement (base.contracts.scene.threads.ThreadedEngagement).

At compile time (`build_threads`), adds an invisible helical carrier (slide + spin + phase joints, coupled by 2.2.5's
screw joint equality with HOLD_SOLIMP), a pre-declared latent weld to `part`, and the first thread: a contact pair
between carrier and part, with the carrier locked at the mouth while the part is not engaged.
At run time (`ThreadRuntime`), runs `ThreadEngageRules` once per control step inside `Behavior.step`:
toggles `eq_active`, updates carrier `joint_q`/`joint_qd` only on engage/disengage transitions, updates `T/phase`
target in `control.joint_target_q`, and reads implicit end-stop tightening torque from `T/phase` deflection.
Zero `mj_model`/`mjw_model` writes, zero CUDA graph recapture, 100% checkpoint-deterministic."""
import math
import numpy as np

from ars.base.contracts.physics.threads import (
    PHASE_ARMATURE,
    PHASE_KD,
    PHASE_KE,
    SLIDE_ARMATURE,
    SPIN_ARMATURE,
    STOP_SOLIMP,
    THREAD_SOLREF,
    ThreadEngageRules,
    first_thread_stop,
    initial_carrier_state,
    is_thread_part,
    quat_inv,
    quat_rot,
    thread_frame_quat,
    thread_joint_names,
    world_thread_frame,
)
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.scene.threads import HOLD_SOLIMP


def _is_static_body(builder, body_idx):
    """True when `body_idx` is world (-1) or attached by a FIXED joint (or a zero-mass static body)."""
    import newton
    if body_idx < 0:
        return True
    for j, child in enumerate(builder.joint_child):
        if child == body_idx:
            return builder.joint_type[j] == newton.JointType.FIXED
    return float(builder.body_mass[body_idx]) <= 0.0


def _body_joint_type(builder, body_idx):
    for j, child in enumerate(builder.joint_child):
        if child == body_idx:
            return builder.joint_type[j]
    return None


def _pose_tuple(xform):
    return (float(xform[0]), float(xform[1]), float(xform[2]),
            float(xform[3]), float(xform[4]), float(xform[5]), float(xform[6]))


def build_threads(builder, behavior):
    """Compile `behavior.threads` onto Newton `builder`: invisible carrier chain + 2.2.5 screw + latent weld."""
    if not behavior.threads:
        return
    import newton
    import warp as wp
    from newton._src.solvers.mujoco.contacts import add_contact_pair

    body_of = lambda name: -1 if name == 'world' else resolve(builder.body_label, name)
    world_xf = lambda b: wp.transform_identity() if b < 0 else wp.transform(*builder.body_q[b])
    solimp_eq = builder.custom_attributes['mujoco:eq_solimp'].dtype(*HOLD_SOLIMP)
    solimp_fric_attr = builder.custom_attributes['mujoco:solimpfriction']
    solimp_lim_attr = builder.custom_attributes['mujoco:solimplimit']
    solref_fric_attr = builder.custom_attributes['mujoco:solreffriction']
    if solimp_fric_attr.values is None:
        solimp_fric_attr.values = {}
    if solimp_lim_attr.values is None:
        solimp_lim_attr.values = {}
    if solref_fric_attr.values is None:
        solref_fric_attr.values = {}

    for spec in behavior.threads:
        part_b = body_of(spec.part.body)
        cp_b = body_of(spec.counterpart.body)
        if part_b == cp_b:
            raise ValueError(f'thread {spec.id}: part and counterpart resolved to the same body')
        jtype = _body_joint_type(builder, part_b)
        if jtype != newton.JointType.FREE or float(builder.body_mass[part_b]) <= 0.0:
            raise ValueError(f'thread {spec.id}: part {spec.part.body!r} must be a dynamic free rigid body')

        names = thread_joint_names(spec.id)
        qc = thread_frame_quat(spec.counterpart.axis)
        qp = thread_frame_quat(spec.part.axis)
        t_cp_mouth = wp.transform(wp.vec3(*spec.counterpart.anchor), wp.quat(*qc))
        t_world_cp = world_xf(cp_b)
        t_world_mouth = wp.transform_multiply(t_world_cp, t_cp_mouth)

        part_pose = _pose_tuple(builder.body_q[part_b])
        cp_pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) if cp_b < 0 else _pose_tuple(builder.body_q[cp_b])
        init_slide, init_spin, init_phase = initial_carrier_state(part_pose, cp_pose, spec)

        part_mass = float(builder.body_mass[part_b])
        c_mass = min(1e-3, max(1e-4, 0.05 * part_mass))
        c_iner = min(1e-5, max(1e-6, 1e-4 * c_mass))
        tiny_I = wp.mat33(c_iner, 0.0, 0.0, 0.0, c_iner, 0.0, 0.0, 0.0, c_iner)

        dis_s = spec.disengage_turns * spec.lead + 0.001
        dis_rad = spec.disengage_turns * 2.0 * math.pi + 0.05
        max_rad = spec.turns * 2.0 * math.pi
        spin_lo, spin_hi = (-dis_rad, max_rad) if spec.sign > 0 else (-max_rad, dis_rad)

        static_cp = _is_static_body(builder, cp_b)
        art_joints = []
        if static_cp:
            slide_parent = -1
            slide_parent_xf = t_world_mouth
        else:
            cp_mass = max(float(builder.body_mass[cp_b]), part_mass)
            b_mass = min(2e-2, max(1e-3, 0.05 * cp_mass))
            b_iner = min(1e-4, max(1e-6, 1e-3 * b_mass))
            base_I = wp.mat33(b_iner, 0.0, 0.0, 0.0, b_iner, 0.0, 0.0, 0.0, b_iner)
            c_base = builder.add_link(xform=t_world_mouth, mass=b_mass, inertia=base_I, label=names['base'])
            j_base = builder.add_joint_free(child=c_base, label=names['base'] + '_free')
            art_joints.append(j_base)
            slide_parent = c_base
            slide_parent_xf = wp.transform_identity()

        c_slide = builder.add_link(xform=t_world_mouth, mass=c_mass, inertia=tiny_I, label=names['slide'])
        c_spin = builder.add_link(xform=t_world_mouth, mass=c_mass, inertia=tiny_I, label=names['spin'])
        c_mount = builder.add_link(xform=t_world_mouth, mass=c_mass, inertia=tiny_I, label=names['mount'])

        j_slide = builder.add_joint_prismatic(
            parent=slide_parent,
            child=c_slide,
            parent_xform=slide_parent_xf,
            child_xform=wp.transform_identity(),
            axis=wp.vec3(0.0, 0.0, 1.0),
            limit_lower=-dis_s,
            limit_upper=spec.length,
            friction=spec.hold_force or 0.0,
            armature=SLIDE_ARMATURE,
            label=names['slide'],
        )
        j_spin = builder.add_joint_revolute(
            parent=c_slide,
            child=c_spin,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=wp.vec3(0.0, 0.0, 1.0),
            limit_lower=spin_lo,
            limit_upper=spin_hi,
            friction=spec.spin_friction,
            damping=1e-3,
            armature=SPIN_ARMATURE,
            label=names['spin'],
        )
        j_phase = builder.add_joint_revolute(
            parent=c_spin,
            child=c_mount,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=wp.vec3(0.0, 0.0, 1.0),
            target_ke=PHASE_KE,
            target_kd=PHASE_KD,
            armature=PHASE_ARMATURE,
            label=names['phase'],
        )
        art_joints.extend([j_slide, j_spin, j_phase])
        builder.add_articulation(art_joints, label=f'__thread/{spec.id}')

        q_sl, q_sp, q_ph = builder.joint_q_start[j_slide], builder.joint_q_start[j_spin], builder.joint_q_start[j_phase]
        dof_sl, dof_sp, dof_ph = builder.joint_qd_start[j_slide], builder.joint_qd_start[j_spin], builder.joint_qd_start[j_phase]
        builder.joint_q[q_sl] = init_slide
        builder.joint_q[q_sp] = init_spin
        builder.joint_q[q_ph] = init_phase
        builder.joint_target_mode[dof_ph] = int(newton.JointTargetMode.POSITION)
        builder.joint_target_q[q_ph] = init_phase

        solref_val = wp.vec2(*(spec.solref or THREAD_SOLREF))
        for dof in (dof_sl, dof_sp):
            solimp_fric_attr.values[dof] = solimp_fric_attr.dtype(*HOLD_SOLIMP)
            solimp_lim_attr.values[dof] = solimp_lim_attr.dtype(*HOLD_SOLIMP)
            solref_fric_attr.values[dof] = solref_val

        if not static_cp:
            builder.add_custom_values(**{
                'mujoco:equality_constraint_type': 1,
                'mujoco:equality_constraint_objtype': 1,
                'mujoco:equality_constraint_body1': cp_b,
                'mujoco:equality_constraint_body2': c_base,
                'mujoco:equality_constraint_joint1': -1,
                'mujoco:equality_constraint_joint2': -1,
                'mujoco:equality_constraint_anchor': wp.vec3(0.0, 0.0, 0.0),
                'mujoco:equality_constraint_relpose': t_cp_mouth,
                'mujoco:equality_constraint_polycoef': (0.0, 1.0, 0.0, 0.0, 0.0),
                'mujoco:equality_constraint_torquescale': 1.0,
                'mujoco:equality_constraint_label': names['anchor'],
                'mujoco:equality_constraint_enabled': True,
                'mujoco:equality_constraint_world': builder.current_world,
                'mujoco:eq_solref': wp.vec2(*THREAD_SOLREF),
                'mujoco:eq_solimp': solimp_eq,
            })

        builder.add_custom_values(**{
            'mujoco:equality_constraint_type': 2,
            'mujoco:equality_constraint_objtype': 3,
            'mujoco:equality_constraint_body1': -1,
            'mujoco:equality_constraint_body2': -1,
            'mujoco:equality_constraint_joint1': j_spin,
            'mujoco:equality_constraint_joint2': j_slide,
            'mujoco:equality_constraint_anchor': wp.vec3(0.0, 0.0, 0.0),
            'mujoco:equality_constraint_relpose': wp.transform_identity(),
            'mujoco:equality_constraint_polycoef': spec.screw_polycoef(),
            'mujoco:equality_constraint_torquescale': 1.0,
            'mujoco:equality_constraint_label': names['screw'],
            'mujoco:equality_constraint_enabled': True,
            'mujoco:equality_constraint_world': builder.current_world,
            'mujoco:eq_solref': wp.vec2(*THREAD_SOLREF),
            'mujoco:eq_solimp': solimp_eq,
        })

        builder.add_custom_values(**{
            'mujoco:equality_constraint_type': 2,
            'mujoco:equality_constraint_objtype': 3,
            'mujoco:equality_constraint_body1': -1,
            'mujoco:equality_constraint_body2': -1,
            'mujoco:equality_constraint_joint1': j_slide,
            'mujoco:equality_constraint_joint2': -1,
            'mujoco:equality_constraint_anchor': wp.vec3(0.0, 0.0, 0.0),
            'mujoco:equality_constraint_relpose': wp.transform_identity(),
            'mujoco:equality_constraint_polycoef': (0.0, 0.0, 0.0, 0.0, 0.0),
            'mujoco:equality_constraint_torquescale': 1.0,
            'mujoco:equality_constraint_label': names['lock'],
            'mujoco:equality_constraint_enabled': spec.initial_turns <= 0.0,
            'mujoco:equality_constraint_world': builder.current_world,
            'mujoco:eq_solref': wp.vec2(*THREAD_SOLREF),
            'mujoco:eq_solimp': solimp_eq,
        })

        # Collision group and masks 0: the pairs below are the only contacts these shapes take part in.
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, collision_group=0, has_particle_collision=False,
                                              is_visible=False)
        masks = {'mujoco:contype': 0, 'mujoco:conaffinity': 0}
        radius, half, centre, ball, balls = first_thread_stop(spec)
        stop = builder.add_shape_cylinder(c_slide, xform=wp.transform(wp.vec3(0.0, 0.0, centre), wp.quat_identity()),
                                          radius=radius, half_height=half, cfg=cfg, custom_attributes=masks,
                                          label=names['stop'])
        t_part = wp.transform(wp.vec3(*spec.part.anchor), wp.quat(*qp))
        for k, point in enumerate(balls):
            xform = wp.transform(wp.transform_point(t_part, wp.vec3(*point)), wp.quat_identity())
            front = builder.add_shape_sphere(part_b, xform=xform, radius=ball, cfg=cfg, custom_attributes=masks,
                                             label=f"{names['front']}_{k}")
            add_contact_pair(builder, stop, front, condim=1, solref=THREAD_SOLREF, solimp=STOP_SOLIMP)

        qi = quat_inv(qp)
        ri = quat_rot(qi, (-spec.part.anchor[0], -spec.part.anchor[1], -spec.part.anchor[2]))
        relpose = wp.transform(wp.vec3(*ri), wp.quat(*qi))
        builder.add_custom_values(**{
            'mujoco:equality_constraint_type': 1,
            'mujoco:equality_constraint_objtype': 1,
            'mujoco:equality_constraint_body1': c_mount,
            'mujoco:equality_constraint_body2': part_b,
            'mujoco:equality_constraint_joint1': -1,
            'mujoco:equality_constraint_joint2': -1,
            'mujoco:equality_constraint_anchor': wp.vec3(0.0, 0.0, 0.0),
            'mujoco:equality_constraint_relpose': relpose,
            'mujoco:equality_constraint_polycoef': (0.0, 1.0, 0.0, 0.0, 0.0),
            'mujoco:equality_constraint_torquescale': 1.0,
            'mujoco:equality_constraint_label': names['engage'],
            'mujoco:equality_constraint_enabled': spec.initial_turns > 0.0,
            'mujoco:equality_constraint_world': builder.current_world,
            'mujoco:eq_solref': wp.vec2(*(spec.solref or THREAD_SOLREF)),
            'mujoco:eq_solimp': solimp_eq,
        })


class ThreadRuntime:
    """Per-control-step runtime owning `ThreadEngageRules` and MuJoCo/Newton carrier handles."""

    def __init__(self, model, solver, threads, labels, mapping):
        self.model, self.solver = model, solver
        self.carriers = [i for i, label in enumerate(model.body_label) if is_thread_part(label)]
        q_start = model.joint_q_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        init_q = model.joint_q.numpy()
        self.bindings = []
        init_phases = []
        for spec in threads:
            names = thread_joint_names(spec.id)
            part_b = resolve(model.body_label, spec.part.body)
            cp_b = -1 if spec.counterpart.body == 'world' else resolve(model.body_label, spec.counterpart.body)
            j_sl = resolve(model.joint_label, names['slide'])
            j_sp = resolve(model.joint_label, names['spin'])
            j_ph = resolve(model.joint_label, names['phase'])
            eq_rows = [np.flatnonzero(mapping == labels.index(names[key])) for key in ('engage', 'lock')]
            init_phases.append(float(init_q[int(q_start[j_ph])]))
            self.bindings.append((
                part_b, cp_b, eq_rows,
                int(q_start[j_sl]), int(qd_start[j_sl]),
                int(q_start[j_sp]), int(qd_start[j_sp]),
                int(q_start[j_ph]), int(qd_start[j_ph]),
            ))
        self.rules = ThreadEngageRules(threads, initial_phases=init_phases,
                                       array=lambda shape: np.zeros(shape, dtype=np.float64))

    def reset(self, control):
        self.rules.reset()
        if control is None:
            return
        targets = control.joint_target_q.numpy()
        changed = False
        for i, b in enumerate(self.bindings):
            ph_q = b[7]
            if targets[ph_q] != self.rules.initial_phases[i]:
                targets[ph_q] = self.rules.initial_phases[i]
                changed = True
        if changed:
            control.joint_target_q.assign(targets)

    def step(self, state, control, active_fn):
        body_q = state.body_q.numpy()
        joint_q = state.joint_q.numpy()
        identity = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        part_poses = [body_q[b[0]].tolist() for b in self.bindings]
        cp_poses = [identity if b[1] < 0 else body_q[b[1]].tolist() for b in self.bindings]
        spin_qs = [float(joint_q[b[5]]) for b in self.bindings]
        phase_qs = [float(joint_q[b[7]]) for b in self.bindings]

        def spin_rate(i):
            body_qd, (part, cp) = state.body_qd.numpy(), self.bindings[i][:2]
            omega = body_qd[part, 3:] - (body_qd[cp, 3:] if cp >= 0 else 0.0)
            _, frame = world_thread_frame(cp_poses[i], self.rules.rows[i].counterpart)
            return float(np.dot(omega, quat_rot(frame, (0.0, 0.0, 1.0))))

        out = self.rules.update(part_poses, cp_poses, spin_qs, phase_qs, spin_rate)

        if out['carrier_q']:
            joint_qd = state.joint_qd.numpy()
            for i, (sl_q, sp_q, ph_q) in out['carrier_q'].items():
                b = self.bindings[i]
                joint_q[b[3]], joint_q[b[5]], joint_q[b[7]] = sl_q, sp_q, ph_q
                joint_qd[b[4]], joint_qd[b[6]], joint_qd[b[8]] = 0.0, 0.0, 0.0
            state.joint_q.assign(joint_q)
            state.joint_qd.assign(joint_qd)

        if out['phase_targets'] and control is not None:
            targets = control.joint_target_q.numpy()
            for i, ph in out['phase_targets'].items():
                targets[self.bindings[i][7]] = ph
            control.joint_target_q.assign(targets)

        if not out['eq_active']:
            return None
        row = active_fn()
        for i, on in out['eq_active'].items():
            engage, lock = self.bindings[i][2]
            row[0, engage], row[0, lock] = on, not on
        return row

    def states(self):
        return self.rules.states()
