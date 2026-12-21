"""Rebind a scene instance using its free root motion."""
import mujoco
import numpy as np


def _quat_wxyz_to_mat(q):
    m = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def _mat_to_quat_xyzw(mat, ref_xyzw=None):
    wxyz = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(wxyz, np.asarray(mat, dtype=float).reshape(9))
    xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=float)
    n = float(np.linalg.norm(xyzw))
    if n > 0:
        xyzw /= n
    if ref_xyzw is not None and float(np.dot(xyzw, ref_xyzw)) < 0.0:
        xyzw = -xyzw
    return [round(float(v), 9) for v in xyzw]  # contracts accept a squared-norm error of 1e-6; six decimals can exceed it


def settled_pose(p0, q0, p1, q1, pos_s0, quat_s0):
    R0, R1 = _quat_wxyz_to_mat(q0), _quat_wxyz_to_mat(q1)
    R_delta = R1 @ R0.T
    R_s0 = _quat_wxyz_to_mat(np.roll(quat_s0, 1))
    R_s1 = R_delta @ R_s0
    p_s1 = p1 + R_delta @ (pos_s0 - p0)
    return dict(
        position=[round(float(v), 6) for v in p_s1],
        quaternion=_mat_to_quat_xyzw(R_s1, ref_xyzw=quat_s0),
    )
