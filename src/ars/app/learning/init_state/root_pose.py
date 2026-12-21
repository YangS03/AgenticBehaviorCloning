# SPDX-License-Identifier: Apache-2.0
"""Per-episode, per-world pose of fixed bodies (``init_state.fixed_body_pose`` of an ars.rl-task.v3).

Each entry moves a group of root bodies (a task board, the shafts and hinged gears mounted on it, or a fixed robot base)
as one rigid group: a planar offset ``(dx, dy)`` and a yaw about ``pivot_m`` (default: the first body's nominal
origin), drawn uniformly per world at every reset from a seeded generator. The roots' joint frames are written with
``Execution.set_root_frames``; free bodies listed in ``carry`` (parts resting on the group) get the same transform in
their reset rows. Reset rows and goals stay in the scene's nominal frame: write goal leaves with ``frame`` set to a
body of the group so they follow it.

A reset row may carry its own offset, from either source: the reset set's optional ``fixed_body_offset`` array
(``own``: (rows, entries, 3) = dx, dy, yaw in radians, NaN = none), or the provenance ``fixed_body_offset`` of rows
generated at a board pose (reset_sets OmniReset families). Such a row was recorded with the group at that pose (a part
held by the gripper over a moved board): the group goes there and the row is used as it is, without carry. Where both
are given, the array wins. Rows with neither get the draw and ``carry`` as above.
"""
import math

import torch


def quat_mul(a, b):
    """xyzw quaternion product a*b, batched over the first dimension."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


def quat_conj(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_rotate(q, v):
    """Rotate vectors v (..., 3) by xyzw quaternions q (..., 4)."""
    t = 2 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(q[..., :3], t, dim=-1)


def _instance(label):
    return label.split('/')[0]


class FixedBodyPose:
    """Sampler + applier of ``init_state.fixed_body_pose`` for one multi-world execution."""

    def __init__(self, entries, execution, *, seed, device, provenance=()):
        self.execution, self.device = execution, torch.device(device)
        labels = execution.root_frame_labels()
        root_bodies = execution.root_bodies()
        free = {label: (q0, d0, body, identity) for label, (body, kind, q0, d0, identity) in root_bodies.items() if kind == 'free'}
        self.bodies, self.group, self.carry, self.first = [], [], [], []
        for index, entry in enumerate(entries):
            roots = [l for name in entry['bodies'] for l in labels if l == name or _instance(l) == name]
            missing = [n for n in entry['bodies'] if not any(l == n or _instance(l) == n for l in labels)]
            if missing:
                raise ValueError(f'fixed_body_pose[{index}].bodies: no fixed or world-jointed root body for {missing} '
                                 f'(roots: {labels})')
            carried = [(l, v) for name in entry['carry'] for l, v in free.items() if l == name or _instance(l) == name]
            missing = [n for n in entry['carry'] if not any(l == n or _instance(l) == n for l in free)]
            if missing:
                raise ValueError(f'fixed_body_pose[{index}].carry: no free root body for {missing}')
            if not all(v[3] for _, v in carried):
                raise ValueError(f'fixed_body_pose[{index}].carry: free joints with non-identity joint frames')
            self.first.append(len(self.bodies))
            self.bodies += roots
            self.group += [index] * len(roots)
            self.carry += [(index, *v[:3]) for _, v in carried]
        self.first_bodies = torch.tensor([root_bodies[self.bodies[i]][0] for i in self.first], dtype=torch.long, device=device)
        if len(set(self.bodies)) != len(self.bodies):
            raise ValueError('fixed_body_pose: a root body is listed in two entries')
        W = execution.layout.count
        self.nominal = execution.root_frames(self.bodies, nominal=True)[0].to(self.device)   # (n, 7): worlds compile alike
        dev = self.device
        pivots = []
        for index, entry in enumerate(entries):
            pivot = entry.get('pivot_m')
            pivots.append(self.nominal[self.first[index], :2].tolist() if pivot is None else list(pivot))
        self.pivot = torch.tensor(pivots, dtype=torch.float32, device=dev)                       # (E, 2)
        self.low = torch.tensor([[e['x_m'][0], e['y_m'][0], math.radians(e['yaw_deg'][0])] for e in entries], device=dev)
        self.span = torch.tensor([[e['x_m'][1], e['y_m'][1], math.radians(e['yaw_deg'][1])] for e in entries], device=dev) - self.low
        self.index = torch.tensor(self.group, dtype=torch.long, device=dev)
        self.offset = torch.zeros((W, len(entries), 3), dtype=torch.float32, device=dev)   # dx, dy, yaw per world, entry
        self.frames = self.nominal.expand(W, -1, -1).clone()
        if self.carry:   # gather indices for one batched update of every carried body
            entry, q0, d0, body = (torch.tensor(c, dtype=torch.long, device=dev) for c in zip(*self.carry))
            self.carry_entry, self.carry_body = entry, body
            self.carry_q = q0[:, None] + torch.arange(7, device=dev)                            # (C, 7)
            self.carry_qd = d0[:, None, None] + torch.arange(6, device=dev).view(2, 3)          # (C, 2, 3)
        # Recorded per-row offsets (S, E, 3) and which rows have one (S,).
        recorded = [p.get('fixed_body_offset') for p in provenance]
        if any(r is not None and (len(r) != len(entries) or any(len(o) != 3 for o in r)) for r in recorded):
            raise ValueError(f'reset rows: fixed_body_offset must hold {len(entries)} [dx, dy, yaw_rad] entries')
        self.recorded = torch.tensor([r or [[0., 0., 0.]] * len(entries) for r in recorded], dtype=torch.float32,
                                     device=dev).view(len(recorded), len(entries), 3)
        self.has_recorded = torch.tensor([r is not None for r in recorded], dtype=torch.bool, device=dev)
        self.generator = torch.Generator(device=dev)
        self.generator.manual_seed(int(seed) + 0x5eed)

    # -------------------------------------------------------------- transforms
    def _transform(self, offset):
        """(p, q) of the group transform T = Trans(pivot + d) Rz(yaw) Trans(-pivot): p (..., E, 3), q (..., E, 4)."""
        yaw = offset[..., 2]
        q = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)), -1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        px, py = self.pivot[:, 0], self.pivot[:, 1]
        p = torch.stack((px + offset[..., 0] - (c * px - s * py), py + offset[..., 1] - (s * px + c * py), torch.zeros_like(yaw)), -1)
        return p, q

    @staticmethod
    def _apply(p, q, pose):
        """T * pose for poses (..., 7) (p, xyzw)."""
        return torch.cat((p + quat_rotate(q, pose[..., :3]), quat_mul(q, pose[..., 3:7])), -1)

    def _carry(self, initial, offset):
        """Reset rows (one per world) with every carried free body moved by its entry's transform."""
        if not self.carry:
            return initial
        p, q = self._transform(offset)
        pe, qe = p[:, self.carry_entry], q[:, self.carry_entry]          # (W, C, 3), (W, C, 4)
        rows = initial   # fresh gathers of the reset set (RLEnv), edited in place
        # The free joint's parent frame is the world (identity X_p for scene objects), so its coordinates are the
        # body pose: the same transform applies; velocities rotate with the group.
        if 'joint_q' in rows:
            rows['joint_q'][:, self.carry_q] = self._apply(pe, qe, rows['joint_q'][:, self.carry_q])
        if 'joint_qd' in rows:
            rows['joint_qd'][:, self.carry_qd] = quat_rotate(qe[:, :, None], rows['joint_qd'][:, self.carry_qd])
        if 'body_q' in rows:
            rows['body_q'][:, self.carry_body] = self._apply(pe, qe, rows['body_q'][:, self.carry_body])
        if 'body_qd' in rows:
            qd = rows['body_qd'][:, self.carry_body]
            rows['body_qd'][:, self.carry_body] = quat_rotate(qe[:, :, None], qd.unflatten(-1, (2, 3))).flatten(-2)
        return rows

    def _write(self):
        p, q = self._transform(self.offset)
        self.frames.copy_(self._apply(p[:, self.index], q[:, self.index], self.nominal.expand_as(self.frames)))
        self.execution.set_root_frames(self.bodies, self.frames, kinematics=False)   # the reset that follows does it

    # -------------------------------------------------------------- resets
    def _draw(self, count):
        u = torch.rand((count, *self.low.shape), generator=self.generator, device=self.device)
        return self.low + u * self.span

    def _pick(self, draw, states, own):
        """(offset, carry offset) per world and entry: a row's own offset (``own`` where finite, else its provenance
        offset) replaces the draw and carries nothing."""
        offset, given = draw, torch.zeros_like(draw[..., :1], dtype=torch.bool)
        if states is not None and len(self.has_recorded):
            known = self.has_recorded[states][:, None, None]
            offset, given = torch.where(known, self.recorded[states], offset), given | known
        if own is not None:
            if own.shape[1:] != draw.shape[1:]:
                raise ValueError(f'reset set fixed_body_offset has {tuple(own.shape[1:])} per row, fixed_body_pose needs {tuple(draw.shape[1:])}')
            finite = torch.isfinite(own).all(-1, keepdim=True)
            offset, given = torch.where(finite, own, offset), given | finite
        return offset, torch.where(given, torch.zeros_like(draw), draw)

    def reset(self, worlds, initial, states=None, own=None):
        """New poses for ``worlds`` (index tensor) starting from reset rows ``states``; returns their rows with
        carried bodies moved. ``own``: the rows' own offsets (len(worlds), entries, 3), NaN where a row has none."""
        offset, carry = self._pick(self._draw(len(worlds)), states, own)
        self.offset[worlds] = offset
        self._write()
        return self._carry(initial, carry)

    def reset_where(self, mask, initial, states=None, own=None):
        """New poses for the masked worlds, device-side (one draw per world, unselected draws unused)."""
        offset, carry = self._pick(self._draw(len(mask)), states, own)
        self.offset.copy_(torch.where(mask[:, None, None], offset, self.offset))
        self._write()
        return self._carry(initial, carry)   # rows of unselected worlds are not used

    # -------------------------------------------------------------- observation
    def pose_in(self, body_q, base):
        """Pose (p, xyzw) of each entry's first body in the frame of body ``base``: (W, 7 * entries)."""
        frame, poses = body_q[:, base, None], body_q[:, self.first_bodies]
        inverse = quat_conj(frame[..., 3:7]).expand(-1, len(self.first), -1)
        return torch.cat((quat_rotate(inverse, poses[..., :3] - frame[..., :3]), quat_mul(inverse, poses[..., 3:7])), -1).flatten(1)
