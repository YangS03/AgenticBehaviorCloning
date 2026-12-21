# SPDX-License-Identifier: Apache-2.0
"""Pose and wrench arithmetic of the single-owner host stage (the shaped wrench goes to the neutral WrenchFeed,
world.physics.coupling.wrench_feed).

Poses are (x, y, z, qx, qy, qz, qw) rows in metres with scalar-last quaternions (``base.contracts.world_frame``);
the single-pose maths is that module's ``compose_pose``, and the helpers here are its numpy row forms.
"""
from __future__ import annotations
from typing import Any
import numpy as np

from ars.base.contracts.world_frame import compose_pose

_IDENTITY = (0., 0., 0., 1.)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v`` turned by the unit quaternion ``q``: the offset ``v`` seen through a frame rotated by ``q``."""
    return np.asarray(compose_pose((0., 0., 0., *q), (*v, *_IDENTITY))[:3], dtype=np.float64)


def compose(body: np.ndarray, local: np.ndarray) -> np.ndarray:
    """World pose of a pose given in the frame of ``body`` (world_from_body * body_from_local)."""
    return np.asarray(compose_pose(body, local), dtype=np.float64)


def compose_many(bodies: np.ndarray, locals_: np.ndarray) -> np.ndarray:
    """Row-wise ``compose`` of (n, 7) local poses in (n, 7) body frames."""
    frame = np.asarray(bodies, dtype=np.float64).reshape(-1, 7)
    local = np.asarray(locals_, dtype=np.float64).reshape(-1, 7)
    axis, scalar = frame[:, 3:6], frame[:, 6:]
    offset, local_axis, local_scalar = local[:, :3], local[:, 3:6], local[:, 6:]
    # Rotating p by (u, w): p + w t + u x t with t = 2 u x p; the product (u, w)(u', w') = (w u' + w' u + u x u', w w' - u.u').
    twice = 2. * np.cross(axis, offset)
    world = np.empty_like(frame)
    world[:, :3] = frame[:, :3] + offset + scalar * twice + np.cross(axis, twice)
    world[:, 3:6] = scalar * local_axis + local_scalar * axis + np.cross(axis, local_axis)
    world[:, 6] = scalar[:, 0] * local_scalar[:, 0] - np.sum(axis * local_axis, axis=1)
    return world


def lerp_poses(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Row-wise pose ``t`` of the way from ``a`` to ``b``.

    Positions move on the straight line; quaternions are blended linearly on the short arc (``b`` negated when it lies
    in the other hemisphere from ``a``) and renormalised. A blend of zero length takes ``b``'s quaternion as given.
    """
    start = np.asarray(a, dtype=np.float64).reshape(-1, 7)
    end = np.asarray(b, dtype=np.float64).reshape(-1, 7)
    pose = (1. - t) * start + t * end
    hemisphere = np.where(np.sum(start[:, 3:] * end[:, 3:], axis=1) < 0., -1., 1.)[:, None]
    blend = (1. - t) * start[:, 3:] + t * (hemisphere * end[:, 3:])
    length = np.linalg.norm(blend, axis=1, keepdims=True)
    pose[:, 3:] = np.divide(blend, length, out=end[:, 3:].copy(), where=length > 0.)
    return pose


def lerp_pose(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """``lerp_poses`` of one pose pair."""
    return lerp_poses(a, b, t)[0]


class WrenchAccumulator:
    """Per-body contact wrenches of one host exchange, shaped into the wrench the native solver gets.

    A row is (fx, fy, fz, tx, ty, tz) in world axes (N, N m), the torque taken about the body's centre of mass.
    ``begin`` clears the sums, ``add``/``add_at_shape`` accumulate forces, and ``shape`` turns the sums into the
    float32 output: a rise in force is followed through a first-order filter of gain ``alpha`` while a fall passes at
    once; a row whose force could change its body's velocity by more than ``dv_max`` in ``dt`` is scaled down whole
    (force and torque together), and ``torque_max`` caps the torque the same way. ``zero`` forgets all history.
    The instance fields are part of the host checkpoint ledger (``host/checkpoint.py``) and keep their names.
    """

    def __init__(self, model: Any, *, alpha: float = 0.35, dv_max: float = 0.5) -> None:
        bodies = int(getattr(model, 'body_count', 0))
        self.alpha = float(alpha)
        self.dv_max = float(dv_max)
        self._com = np.array(model.body_com.numpy()) if bodies else np.zeros((0, 3))  # body-frame centres of mass
        self._mass = np.array(model.body_mass.numpy()) if bodies else np.zeros(0)
        self._raw = np.zeros((bodies, 6))  # sums since begin()
        self._ema = np.zeros((bodies, 6))  # filter state
        self._out = np.zeros((bodies, 6), dtype=np.float32)  # last shaped wrench

    @property
    def raw(self) -> np.ndarray:
        return self._raw.copy()

    @property
    def output(self) -> np.ndarray:
        return self._out.copy()

    @property
    def centres(self) -> np.ndarray:
        """Body-frame centres of mass."""
        return self._com.copy()

    @property
    def ema(self) -> np.ndarray:
        """The filter state itself (not a copy)."""
        return self._ema

    def begin(self) -> None:
        self._raw[:] = 0.

    def add(self, body: int, force: np.ndarray, point: np.ndarray, body_pose: np.ndarray,
            torque: np.ndarray | None = None) -> None:
        """Add a world ``force`` applied at world ``point`` on ``body`` (posed at ``body_pose``), plus a pure ``torque``."""
        force = np.asarray(force, dtype=np.float64)
        centre = np.asarray(body_pose[:3], dtype=np.float64) + quat_rotate(body_pose[3:7], self._com[body])
        moment = np.cross(np.asarray(point, dtype=np.float64)[:3] - centre, force)
        if torque is not None:
            moment = moment + np.asarray(torque, dtype=np.float64)
        self._raw[body] += np.concatenate((force, moment))

    def add_at_shape(self, body: int, force: np.ndarray, body_pose: np.ndarray, local: np.ndarray, **kw) -> None:
        """``add`` with the point given as the origin of a pose ``local`` in the body frame."""
        self.add(body, force, compose(body_pose, local)[:3], body_pose, **kw)

    def shape(self, dt: float, *, torque_max: float | None = None) -> np.ndarray:
        """Filter and cap the sums; returns the output buffer itself."""
        rising = np.linalg.norm(self._raw[:, :3], axis=1) >= np.linalg.norm(self._ema[:, :3], axis=1)
        followed = self._ema + self.alpha * (self._raw - self._ema)
        self._ema[:] = np.where(rising[:, None], followed, self._raw)
        wrench = self._ema.copy()
        if dt > 0.:
            ceiling = self._mass * (self.dv_max / float(dt))  # force that changes the body velocity by dv_max in dt
            force = np.linalg.norm(wrench[:, :3], axis=1)
            over = force > np.maximum(ceiling, 1e-12)
            wrench[over] *= (ceiling[over] / force[over])[:, None]
        if torque_max is not None:
            torque = np.linalg.norm(wrench[:, 3:], axis=1)
            over = torque > torque_max
            wrench[over] *= (torque_max / torque[over])[:, None]
        self._out[:] = wrench
        return self._out

    def zero(self) -> np.ndarray:
        for buffer in (self._raw, self._ema, self._out):
            buffer[:] = 0.
        return self._out
