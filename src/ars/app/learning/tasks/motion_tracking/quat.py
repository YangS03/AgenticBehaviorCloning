"""Batched wxyz quaternion helpers on torch tensors (motion files and the tracking math are wxyz; ARS state tensors
are xyzw: ``wxyz`` converts)."""
import torch


def wxyz(q_xyzw):
    return q_xyzw[..., [3, 0, 1, 2]]


def xyzw(q_wxyz):
    return q_wxyz[..., [1, 2, 3, 0]]


def conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def apply(q, v):
    """``v`` rotated by the unit quaternion ``q``."""
    t = 2 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def apply_inverse(q, v):
    return apply(conj(q), v)


def from_euler(roll, pitch, yaw_):
    """Rotation about world x by roll, then y by pitch, then z by yaw."""
    cr, sr, cp, sp, cy, sy = (roll / 2).cos(), (roll / 2).sin(), (pitch / 2).cos(), (pitch / 2).sin(), \
        (yaw_ / 2).cos(), (yaw_ / 2).sin()
    return torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)


def yaw(q):
    """The heading part of ``q``: a rotation about world z."""
    w, x, y, z = q.unbind(-1)
    half = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) / 2
    zero = torch.zeros_like(half)
    return torch.stack([half.cos(), zero, zero, half.sin()], -1)


def angle_between(a, b):
    """Rotation angle of ``a * conj(b)`` in [0, pi]."""
    d = mul(a, conj(b))
    return 2 * torch.atan2(d[..., 1:].norm(dim=-1), d[..., 0].abs())


def matrix(q):
    w, x, y, z = q.unbind(-1)
    s = 2 / (q * q).sum(-1)
    return torch.stack([1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w),
                        s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w),
                        s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def rot6d(q):
    """The first two columns of the rotation matrix, row-major: (m00, m01, m10, m11, m20, m21)."""
    return matrix(q)[..., :2].flatten(-2, -1)


def relative(pos_a, quat_a, pos_b, quat_b):
    """Pose of frame b in frame a."""
    inv = conj(quat_a)
    return apply(inv, pos_b - pos_a), mul(inv, quat_b)
