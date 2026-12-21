# Copyright 2026 The SuperMimic Authors
# Modifications copyright 2026 the ARS authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Ported from hybridrobotics/supermimic@5fb9229 src/supermimic/representations.py (GenCoordRepresentation,
# _root_loss_blocks), utils/gencoord_helpers.py (compute_gencoord_state), utils/helpers.py (quat_integrate,
# rotation_error_magnitude) and utils/tracking_reward.py; see ../NOTICE. Changed: only the generalized-coordinate
# representation with the rep_state actor input; the tracked bodies come from the task's forward kinematics.
"""SuperMimic's generalized-coordinate state representation and the world-model tracking reward.

full_state = [root_pos(3), root_quat wxyz(4), qj(J), root_lin_vel(3), root_ang_vel(3), vj(J)] (world frame, root link)
rep_state  = [z(1), g_b(3), v_b(3), w_b(3), qj(J), vj(J)]: root height, gravity direction and root twist in the root
frame, joints. aux_state = [root_pos(3), root_quat(4)]. The dynamics predicts [dv_b(3), dw_b(3), dvj(J)], velocity
deltas in the current root frame; poses are integrated analytically.
"""
import math

import torch

from ars.app.learning.tasks.motion_tracking import quat


def split_full_state(full_state):
    j = (full_state.shape[-1] - 13) // 2
    return full_state.split((3, 4, j, 3, 3, j), -1)


def rep_state(full_state):
    root_pos, root_quat, qj, lin, ang, vj = split_full_state(full_state)
    down = torch.zeros_like(lin)
    down[..., 2] = -1.
    return torch.cat([root_pos[..., 2:3], quat.apply_inverse(root_quat, down), quat.apply_inverse(root_quat, lin),
                      quat.apply_inverse(root_quat, ang), qj, vj], -1)


def split_rep_state(rep):
    j = (rep.shape[-1] - 10) // 2
    return rep.split((1, 3, 3, 3, j, j), -1)


def quat_integrate(q, ang_vel, dt):
    """Rotate wxyz ``q`` by the world-frame angular velocity over ``dt`` (axis-angle), normalised."""
    omega = ang_vel * dt
    norm = torch.sqrt((omega * omega).sum(-1, keepdim=True) + 1e-8)
    delta = torch.cat([torch.cos(norm / 2), torch.sin(norm / 2) * omega / norm], -1)
    nxt = quat.mul(delta, q)
    return nxt / nxt.norm(dim=-1, keepdim=True)


def rotation_error(m1, m2):
    """Angle between rotation matrices; the clamp keeps the acos gradient finite."""
    cos = ((m1 * m2).sum((-2, -1)) - 1.) / 2.
    return torch.acos(cos.clamp(-1. + 1e-7, 1. - 1e-7))


class GenCoord:
    """The generalized-coordinate representation of a floating-base robot with ``num_joints`` hinges.

    ``fk(root_pos, root_quat, qj, root_lin_vel, root_ang_vel, vj)`` gives the tracked bodies (anchor first) as
    (pos, wxyz quat, lin_vel, ang_vel) in the world frame. ``substep_coeff`` weights the velocity delta in the pose
    update the way ``decimation`` constant-acceleration substeps compose."""

    LOSS_GROUPS = ('root_pos', 'root_ori', 'joint_pos', 'joint_vel')

    def __init__(self, num_joints, dt, decimation, fk, soft_limits, default_joint_pos):
        self.num_joints, self.dt, self.fk = num_joints, dt, fk
        self.full_state_dim, self.rep_state_dim, self.prediction_dim = 13 + 2 * num_joints, 10 + 2 * num_joints, 6 + num_joints
        self.substep_coeff = (decimation + 1) / (2 * decimation)
        self.soft_limits = soft_limits  # (J, 2)
        self.default_joint_pos = default_joint_pos

    represent = staticmethod(rep_state)

    @staticmethod
    def aux_state(full_state):
        return full_state[..., :7]

    @staticmethod
    def joint_state(rep):
        return torch.cat(split_rep_state(rep)[4:], -1)

    def apply_prediction(self, aux, rep, prediction):
        """Semi-implicit integration: velocities advance by the full delta, poses by substep_coeff x delta; z and
        g_b follow from the integrated pose. Returns (next_aux, next_rep)."""
        c, dt, j = self.substep_coeff, self.dt, self.num_joints
        _, _, v_b, w_b, qj, vj = split_rep_state(rep)
        dv, dw, dvj = prediction[..., 0:3], prediction[..., 3:6], prediction[..., 6:6 + j]
        root_pos, root_quat = aux[..., :3], aux[..., 3:7]
        v_global, w_global = quat.apply(root_quat, v_b + dv), quat.apply(root_quat, w_b + dw)
        next_pos = root_pos + quat.apply(root_quat, v_b + c * dv) * dt
        next_quat = quat_integrate(root_quat, quat.apply(root_quat, w_b + c * dw), dt)
        down = torch.zeros_like(v_global)
        down[..., 2] = -1.
        next_rep = torch.cat([next_pos[..., 2:3], quat.apply_inverse(next_quat, down),
                              quat.apply_inverse(next_quat, v_global), quat.apply_inverse(next_quat, w_global),
                              qj + (vj + c * dvj) * dt, vj + dvj], -1)
        return torch.cat([next_pos, next_quat], -1), next_rep

    def loss_blocks(self, rep, aux):
        """Channel groups of the state loss. The rotation is scaled by sqrt(1/2) so its squared difference is
        theta^2 + O(theta^4); z, g_b and the root twist follow from the integrated pose and are not scored."""
        _, _, _, _, qj, vj = split_rep_state(rep)
        return {'root_pos': aux[..., :3], 'root_ori': quat.matrix(aux[..., 3:7]).flatten(-2, -1) * math.sqrt(.5),
                'joint_pos': qj, 'joint_vel': vj}

    def bodies(self, aux, rep):
        _, _, v_b, w_b, qj, vj = split_rep_state(rep)
        root_pos, root_quat = aux[..., :3], aux[..., 3:7]
        return self.fk(root_pos, root_quat, qj, quat.apply(root_quat, v_b), quat.apply(root_quat, w_b), vj)

    def reward(self, aux, rep, action, last_action, target):
        """The tracking reward (x dt) of the predicted state against the reference bodies ``target`` = (pos, quat,
        lin_vel, ang_vel), re-anchored to the predicted root xy and yaw (mjlab's relative body poses)."""
        pos, q, lin, ang = self.bodies(aux, rep)
        rot = quat.matrix(q)
        t_pos, t_quat, t_lin, t_ang = target
        heading = quat.matrix(quat.yaw(quat.mul(aux[..., 3:7], quat.conj(t_quat[..., 0, :]))))[..., None, :, :]

        def rotate(v):
            return (heading * v[..., None, :]).sum(-1)

        anchor = torch.cat([aux[..., :2], t_pos[..., 0, 2:3]], -1)
        r_pos = anchor[..., None, :] + rotate(t_pos - t_pos[..., 0:1, :])
        r_rot = (heading[..., :, :, None] * quat.matrix(t_quat)[..., None, :, :]).sum(-2)
        terms = [(((pos[..., 0, :] - t_pos[..., 0, :]) ** 2).sum(-1), .5, .3),
                 (rotation_error(rot[..., 0, :, :], quat.matrix(t_quat[..., 0, :])) ** 2, .5, .4),
                 (((pos - r_pos) ** 2).sum(-1).mean(-1), 1., .3),
                 ((rotation_error(rot, r_rot) ** 2).mean(-1), 1., .4),
                 (((lin - rotate(t_lin)) ** 2).sum(-1).mean(-1), 1., 1.),
                 (((ang - rotate(t_ang)) ** 2).sum(-1).mean(-1), 1., 3.14)]
        reward = sum(w * torch.exp(-err / std ** 2) for err, w, std in terms)
        qj = split_rep_state(rep)[4]
        lo, hi = self.soft_limits.unbind(-1)
        limit = ((lo - qj).clamp(min=0) + (qj - hi).clamp(min=0)).sum(-1)
        return self.dt * (reward - .1 * ((action - last_action) ** 2).sum(-1) - 2. * limit)
