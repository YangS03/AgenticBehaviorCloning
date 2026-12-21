"""COM-pair and scalar-joint force laws evaluated after each substep clears body_f."""
import newton
import warp as wp

from ars.base.contracts.physics.effects import Effect, PASSIVE_FORCE
from ars.base.contracts.scene.passive import Detent
from ars.base.contracts.scene.rules import resolve


@wp.kernel
def _pair(pose: wp.array(dtype=wp.transform), com: wp.array(dtype=wp.vec3),
          a: int, b: int, strength: float, length: float, exponent: float,
          wrench: wp.array(dtype=wp.spatial_vector)):
    delta = wp.transform_point(pose[b], com[b]) - wp.transform_point(pose[a], com[a])
    r = wp.length(delta)
    magnitude = strength * (r - length)
    if exponent > 0.0:
        magnitude = strength * wp.pow(length / wp.max(r, length), exponent)
    load = wp.spatial_vector(wp.normalize(delta) * magnitude, wp.vec3())
    wrench[a] += load
    wrench[b] -= load


@wp.kernel
def _joint(pose: wp.array(dtype=wp.transform), q: wp.array(dtype=float), com: wp.array(dtype=wp.vec3),
           parent: int, child: int, coordinate: int, child_frame: wp.transform, axis: wp.vec3,
           slide: bool, strength: float, rest: float, pitch: float, wrench: wp.array(dtype=wp.spatial_vector)):
    frame = pose[child] * child_frame
    displacement = q[coordinate] - rest
    effort = -strength * displacement
    if pitch > 0.0:
        effort = -strength * wp.sin(2.0 * wp.pi * displacement / pitch)
    axial = wp.transform_vector(frame, axis) * effort
    force = wp.vec3()
    torque = axial
    if slide:
        force = axial
        torque = wp.vec3()
    point = wp.transform_get_translation(frame)
    arm = point - wp.transform_point(pose[child], com[child])
    wrench[child] += wp.spatial_vector(force, torque + wp.cross(arm, force))
    if parent >= 0:
        arm = point - wp.transform_point(pose[parent], com[parent])
        wrench[parent] -= wp.spatial_vector(force, torque + wp.cross(arm, force))


class PassiveFasteners(Effect):
    info = PASSIVE_FORCE

    def __init__(self, execution):
        self.model = execution.model
        m = self.model
        spec = execution.config.passive_forces
        self.pairs = []
        self.joints = []
        for row in spec.magnets:
            self.pair(row, row.force_at_clamp, row.clamp_distance, row.exponent)
        for row in spec.linear_springs:
            self.pair(row, row.stiffness, row.rest_length, 0.)
        for row in (*spec.torsional_springs, *spec.detents):
            j = resolve(m.joint_label, row.joint)
            kind = m.joint_type.numpy()[j]
            slide = kind == newton.JointType.PRISMATIC
            detent = isinstance(row, Detent)
            if kind != newton.JointType.REVOLUTE and not (slide and detent):
                raise ValueError(f'passive element requires a compatible scalar joint: {row.joint}')
            dof = m.joint_qd_start.numpy()[j]
            law = ((row.peak, row.offset, row.pitch) if detent else (row.stiffness, row.rest_angle, 0.))
            frame = m.joint_X_c.numpy()[j]
            self.joints.append((int(m.joint_parent.numpy()[j]), int(m.joint_child.numpy()[j]),
                                int(m.joint_q_start.numpy()[j]), wp.transform(frame[:3], frame[3:]),
                                wp.vec3(*m.joint_axis.numpy()[dof]), bool(slide), *law))

    def pair(self, row, strength, length, exponent):
        a, b = (resolve(self.model.body_label, name) for name in (row.body_a, row.body_b))
        if a == b:
            raise ValueError('passive pair requires distinct bodies')
        self.pairs.append((a, b, strength, length, exponent))

    def before_forces(self, state, dt):
        for args in self.pairs:
            wp.launch(_pair, 1, inputs=[state.body_q, self.model.body_com, *args, state.body_f], device=self.model.device)
        for args in self.joints:
            wp.launch(_joint, 1, inputs=[state.body_q, state.joint_q, self.model.body_com, *args, state.body_f],
                      device=self.model.device)
