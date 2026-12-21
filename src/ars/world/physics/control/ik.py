"""L2 of the control stack: the one streaming IK, damped least squares (DLS) on the TCP Jacobian at the COMMANDED
configuration, seeded with the previous joint_target. Batched torch over worlds (RL ee_delta on the GPU); the same code
serves one world (the runtime tcp_target), and MujocoDifferentialIK runs it on a bare MuJoCo model. This is the DLS
step RL's ee_delta always used (formerly app.learning.tasks.goal.ee_delta), moved here and evaluated at the commanded
instead of the measured joints.
Planners (mink, local LM in world.robots.ik) are not streaming IKs: they emit joint_target waypoints.
"""
from types import SimpleNamespace

import newton
import numpy as np
import torch
import warp as wp

from ars.world.physics.probes.kinematics import TCPJacobian

DAMPING = .01


def dls_step(jacobian, error, damping=DAMPING):
    """Joint change dq = J^T (J J^T + damping^2 I)^-1 e, batched: jacobian (W, 6, J), error (W, 6)."""
    transpose = jacobian.transpose(1, 2)
    eye = torch.eye(jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype)
    solution, _ = torch.linalg.solve_ex(jacobian @ transpose + eye * damping ** 2, error[..., None], check_errors=False)
    return (transpose @ solution).squeeze(-1)


def _rotate(quat, vector):
    xyz = quat[..., :3]
    cross = 2 * torch.linalg.cross(xyz, vector)
    return vector + quat[..., 3:] * cross + torch.linalg.cross(xyz, cross)


def _quat_error(target, current):
    """Rotation vector of target * current^-1 (xyzw), batched."""
    cx, cy, cz, cw = (-current[..., 0], -current[..., 1], -current[..., 2], current[..., 3])
    tx, ty, tz, tw = target.unbind(-1)
    q = torch.stack((tw * cx + tx * cw + ty * cz - tz * cy, tw * cy - tx * cz + ty * cw + tz * cx,
                     tw * cz + tx * cy - ty * cx + tz * cw, tw * cw - tx * cx - ty * cy - tz * cz), -1)
    q = torch.where(q[..., 3:] < 0, -q, q)
    norm = q[..., :3].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(norm, q[..., 3:])
    return torch.where(norm > 1e-12, q[..., :3] / norm.clamp_min(1e-12) * angle, 2 * q[..., :3])


class DifferentialIK:
    """The DLS IK of one robot's TCP in every world of ``execution`` (WorldExecution or a single-world Execution)."""

    def __init__(self, execution, binding, frame, device=None, damping=DAMPING):
        self.execution = execution
        model = execution.model
        self.device = torch.device(device or str(model.device))
        self.body = int(frame['body_index'])
        self.jacobian = TCPJacobian(execution, self.body, [binding.dofs[j] for j in frame['joints']],
                                    frame['local_pose'][:3])
        self.coords = torch.tensor([binding.coordinates[j] for j in frame['joints']], device=self.device)
        self.local = torch.tensor(frame['local_pose'], dtype=torch.float32, device=self.device)
        self.mount = torch.tensor(binding.mount_pose[3:7], dtype=torch.float32, device=self.device)
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        dofs = [binding.dofs[j] for j in frame['joints']]
        self.lower = torch.tensor(lower[dofs], dtype=torch.float32, device=self.device)
        self.upper = torch.tensor(upper[dofs], dtype=torch.float32, device=self.device)
        self.damping = damping
        self._scratch = model.state()
        layout = getattr(execution, 'layout', None)
        self.worlds = layout.count if layout is not None else 1
        self.bodies = layout.bodies if layout is not None else model.body_count

    def _view(self, joint_q, arm):
        """FK of ``joint_q`` (W, coords) with the arm coordinates replaced by ``arm`` (W, J): a view for TCPJacobian."""
        q = joint_q.clone()
        q[:, self.coords] = arm
        flat = q.reshape(-1).contiguous()
        model = self.execution.model
        stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))
                  if self.device.type == 'cuda' else wp.ScopedDevice('cpu'))
        with stream:
            newton.eval_fk(model, wp.from_torch(flat), model.joint_qd, self._scratch)
        body_q = wp.to_torch(self._scratch.body_q).view(self.worlds, self.bodies, 7)
        return {'joint_q': q, 'body_q': body_q}

    def tcp_pose(self, view):
        """(W, 7) world TCP pose (xyz + xyzw) of a view."""
        body = view['body_q'][:, self.body]
        quat = body[:, 3:7]
        position = body[:, :3] + _rotate(quat, self.local[:3].expand_as(body[:, :3]))
        local = self.local[3:7].expand_as(quat)
        x1, y1, z1, w1 = quat.unbind(-1)
        x2, y2, z2, w2 = local.unbind(-1)
        rotation = torch.stack((w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2), -1)
        return torch.cat((position, rotation), -1)

    def base_delta(self, delta):
        """A (W, 6) displacement in the robot base frame (mount) rotated into the world frame."""
        delta = delta.reshape(-1, 2, 3)
        return _rotate(self.mount.expand(*delta.shape[:-1], 4), delta).reshape(-1, 6)

    def step(self, joint_q, seed, delta):
        """One DLS update: seed (W, J) commanded joints + world-frame TCP displacement delta (W, 6) -> joints, within
        the joint limits. joint_q: the current (W, coords) joints, for the non-arm coordinates of the FK."""
        view = self._view(joint_q, seed)
        return (seed + dls_step(self.jacobian(view), delta, self.damping)).clamp(self.lower, self.upper)

    def solve(self, joint_q, seed, target, *, iterations=100, position_tol=1e-4, orientation_tol=1e-3):
        """Iterated DLS to a world TCP pose target (W, 7) from seed (W, J). Returns (joints, position error m,
        orientation error rad, iterations)."""
        q = seed.clone()
        for count in range(1, iterations + 1):
            view = self._view(joint_q, q)
            pose = self.tcp_pose(view)
            error = torch.cat((target[:, :3] - pose[:, :3], _quat_error(target[:, 3:7], pose[:, 3:7])), -1)
            position, orientation = error[:, :3].norm(dim=-1), error[:, 3:].norm(dim=-1)
            if bool(((position <= position_tol) & (orientation <= orientation_tol)).all()):
                return q, position, orientation, count - 1
            q = (q + dls_step(self.jacobian(view), error, self.damping)).clamp(self.lower, self.upper)
        view = self._view(joint_q, q)
        pose = self.tcp_pose(view)
        position = (target[:, :3] - pose[:, :3]).norm(dim=-1)
        orientation = _quat_error(target[:, 3:7], pose[:, 3:7]).norm(dim=-1)
        return q, position, orientation, iterations


class MujocoDifferentialIK:
    """The same DLS IK on a bare MuJoCo model (raw MuJoCo / MJWarp playgrounds without an ARS Execution), one world:
    the site Jacobian (mj_jacSite) at the commanded joints, evaluated on a scratch MjData. ``joints`` = the arm's
    hinge/slide joint names, ``site`` = the TCP site name. Same step()/solve() as DifferentialIK with W = 1.
    Batched MJWarp worlds have no Jacobian path yet (DESIGN.md, known gaps)."""

    def __init__(self, mj, site, joints, damping=DAMPING):
        import mujoco
        self.mujoco, self.mj, self.data, self.damping = mujoco, mj, mujoco.MjData(mj), damping
        self.site = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_SITE, site)
        ids = [mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        if self.site < 0 or min(ids) < 0:
            raise ValueError(f'control stack IK: model has no site {site!r} or joints {joints}')
        self.qpos, self.dofs = [int(mj.jnt_qposadr[j]) for j in ids], [int(mj.jnt_dofadr[j]) for j in ids]
        limited = [bool(mj.jnt_limited[j]) for j in ids]
        self.lower, self.upper = (torch.tensor([float(mj.jnt_range[j, k]) if f else sign * torch.inf
                                                for j, f in zip(ids, limited)]) for k, sign in ((0, -1), (1, 1)))

    def _evaluate(self, qpos, arm):
        """(pose (1, 7) xyz + xyzw, jacobian (1, 6, J)) of the site with the arm joints set to ``arm`` (1, J)."""
        m, d = self.mujoco, self.data
        d.qpos[:] = qpos
        d.qpos[self.qpos] = arm[0].double().numpy()
        m.mj_kinematics(self.mj, d)
        m.mj_comPos(self.mj, d)
        jacp, jacr = np.zeros((3, self.mj.nv)), np.zeros((3, self.mj.nv))
        m.mj_jacSite(self.mj, d, jacp, jacr, self.site)
        quat = np.zeros(4)
        m.mju_mat2Quat(quat, d.site_xmat[self.site])
        pose = torch.tensor([*d.site_xpos[self.site], *quat[1:], quat[0]], dtype=torch.float32)[None]
        return pose, torch.tensor(np.vstack((jacp, jacr))[:, self.dofs], dtype=torch.float32)[None]

    def step(self, qpos, seed, delta):
        """One DLS update: seed (1, J) commanded joints + world TCP displacement delta (1, 6) -> joints in limits.
        qpos: the model's current qpos (the other joints of the FK)."""
        _, jacobian = self._evaluate(qpos, seed)
        return (seed + dls_step(jacobian, delta, self.damping)).clamp(self.lower, self.upper)

    def solve(self, qpos, seed, target, *, iterations=100, position_tol=1e-4, orientation_tol=1e-3):
        """Iterated DLS to a world site pose target (1, 7) xyz + xyzw. Returns (joints, position error m, orientation
        error rad, iterations), as DifferentialIK.solve."""
        q = seed.clone().float()
        for count in range(iterations + 1):
            pose, jacobian = self._evaluate(qpos, q)
            error = torch.cat((target[:, :3] - pose[:, :3], _quat_error(target[:, 3:7], pose[:, 3:7])), -1)
            position, orientation = error[:, :3].norm(dim=-1), error[:, 3:].norm(dim=-1)
            if count == iterations or bool(((position <= position_tol) & (orientation <= orientation_tol)).all()):
                return q, position, orientation, count
            q = (q + dls_step(jacobian, error, self.damping)).clamp(self.lower, self.upper)


def single_world_joint_q(execution, device):
    """(1, coords) torch copy of a single-world Execution's current joints."""
    with execution.read_state() as state:
        return torch.as_tensor(state.joint_q.numpy(), dtype=torch.float32, device=device)[None]


__all__ = ['DifferentialIK', 'MujocoDifferentialIK', 'dls_step', 'single_world_joint_q', 'SimpleNamespace']
