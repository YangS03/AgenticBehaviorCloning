# SPDX-License-Identifier: Apache-2.0
"""ObjectDragger: a clamped PD spring that pulls a rigid body towards a target pose (the editor's ``rigid_drag``)."""
from __future__ import annotations
from collections.abc import Sequence

import newton
import numpy as np
import warp as wp


@wp.func
def _limit_length(value: wp.vec3, ceiling: float):
    length = wp.length(value)
    if length > 0.0 and length > ceiling:
        return value * (ceiling / length)
    return value


@wp.func
def _rotation_error(current: wp.quat, target: wp.quat):
    difference = target * wp.quat_inverse(current)
    if difference[3] < 0.0:
        difference = -difference
    imaginary = wp.vec3(difference[0], difference[1], difference[2])
    radius = wp.length(imaginary)
    if radius > 1.0e-8:
        angle = 2.0 * wp.atan2(radius, difference[3])
        return (imaginary / radius) * angle
    return wp.vec3(0.0)


@wp.kernel
def _drag_wrench_kernel(
    body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3], body_mass: wp.array[wp.float32], body_inertia: wp.array[wp.mat33],
    drag_body: wp.array[wp.int32], drag_target: wp.array[wp.transform], drag_mass: wp.array[wp.float32],
    lin_stiffness: float, ang_stiffness: float, damping_ratio: float, max_accel: float,
    body_f: wp.array[wp.spatial_vector],
):
    selected = drag_body[0]
    if selected >= 0:
        measured = body_q[selected]
        desired = drag_target[0]
        local = body_com[selected]
        translation = wp.transform_point(desired, local) - wp.transform_point(measured, local)
        rotation = _rotation_error(wp.transform_get_rotation(measured), wp.transform_get_rotation(desired))
        speed = body_qd[selected]
        load = wp.max(body_mass[selected], drag_mass[0])
        linear_gain = (2.0 * damping_ratio) * wp.sqrt(wp.max(lin_stiffness * load, 1.e-9))
        angular_gain = (0.2 * damping_ratio) * wp.sqrt(wp.max(ang_stiffness * load, 1.e-9))
        linear = translation * lin_stiffness - wp.spatial_top(speed) * linear_gain
        angular = rotation * ang_stiffness - wp.spatial_bottom(speed) * angular_gain

        if load > 0.0:
            linear = _limit_length(linear, load * max_accel)
        tensor = body_inertia[selected]
        limit = wp.min(tensor[0, 0], wp.min(tensor[1, 1], tensor[2, 2])) * max_accel
        if limit > 0.0:
            angular = _limit_length(angular, limit)
        wp.atomic_add(body_f, selected, wp.spatial_vector(linear, angular))


class ObjectDragger:
    """A pose handle whose device buffers stay valid across graph captures."""

    def __init__(self, model: newton.Model, *, lin_stiffness: float = 400.0, ang_stiffness: float = 8.0,
                 damping_ratio: float = 1.0, max_accel: float = 20.0) -> None:
        self.model = model
        self.lin_stiffness, self.ang_stiffness = map(float, (lin_stiffness, ang_stiffness))
        self.damping_ratio = float(damping_ratio)
        self.max_accel = 9.81 * float(max_accel)

        self._body_host = np.full(1, -1, dtype=np.int32)
        self._mass_host = np.zeros(1, dtype=np.float32)
        self._target_host = np.zeros((1, 7), dtype=np.float32)
        self._target_host[0, -1] = 1.
        self._body = wp.array(self._body_host, dtype=wp.int32, device=model.device)
        self._mass = wp.array(self._mass_host, dtype=wp.float32, device=model.device)
        self._target = wp.array(self._target_host, dtype=wp.transform, device=model.device)

    @property
    def body_index(self) -> int:
        return self._body_host.item()

    @property
    def active(self) -> bool:
        return self.body_index >= 0

    def _select(self, index, mass):
        self._body_host[0] = int(index)
        self._body.assign(self._body_host)
        self._mass_host[0] = 0. if mass is None else float(mass)
        self._mass.assign(self._mass_host)

    def attach(self, body_index: int, position: Sequence[float], quat_xyzw: Sequence[float], *,
               effective_mass: float | None = None) -> None:
        self._select(body_index, effective_mass)
        self.set_target(position, quat_xyzw)

    def detach(self) -> None:
        self._select(-1, 0.)

    def set_target(self, position: Sequence[float], quat_xyzw: Sequence[float]) -> None:
        pose = self._target_host[0]
        pose[:3], pose[3:] = position, quat_xyzw
        self._target.assign(self._target_host)

    def apply(self, state: newton.State, dt: float | None = None) -> None:
        """Accumulate the handle's world-frame force and torque at the body's centre of mass."""
        model = self.model
        body = [state.body_q, state.body_qd, model.body_com, model.body_mass, model.body_inertia]
        handle = [self._body, self._target, self._mass]
        gains = [self.lin_stiffness, self.ang_stiffness, self.damping_ratio, self.max_accel]
        wp.launch(_drag_wrench_kernel, dim=1, device=model.device,
                  inputs=body + handle + gains, outputs=[state.body_f])
