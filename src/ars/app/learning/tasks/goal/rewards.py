# SPDX-License-Identifier: Apache-2.0
"""Batched goal success and the generic RL reward, on the device, every world in one pass.

``GoalProgram`` mirrors ``base.tasks.goals.GoalEvaluator`` (the ground truth) for a whole batch of worlds: the same
leaves (body_axis, object_link_axis, relative_pose, joint), the same composites (all, once, hold_for, always) with per-world
latch/timer state, the same ``reward`` (the satisfied fraction of ``all``). It reads the device state views of
``WorldExecution.observe_tensors()`` and computes in float64, so success agrees with the host evaluator exactly
(tests/unit/test_learning_rewards.py, tests/integration/test_learning_train.py). Interval bounds are per world
(``set_bounds``) for per-world goals. Interval leaves are gathered in one indexing op, so the cost does not grow with
the number of leaves.

``Reward`` is the per-step reward of the rl-task contract (base.contracts.learning.rl_task), one term layout
(REWARD_TERMS) for both kinds: 'sgs' = SGS App. A.3.2 Eq. 5 (success, failure, capped action size, action rate and arm
joint speed; fixed weights), 'terms' = the weight table (progress, time, success, distance to the goal, TCP reach,
action size and rate, joint speed, abnormal end). Nothing here names a task, robot or object.
"""
from dataclasses import dataclass

import torch

from ars.base.contracts.learning.rl_task import REWARD_TERMS, SGS_PENALTY_CAP, SGS_REWARD
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import METRES_PER_UNIT, WXYZ_FROM_XYZW
from ars.base.tasks.goals import at_most, held_for, within

INTERVAL_KINDS = ('body_axis', 'object_link_axis', 'joint', 'object_joint', 'object_joint_velocity')


def rotation(q):
    """(..., 4) xyzw quaternions -> (..., 3, 3) rotation matrices (base.contracts.world_frame.rotation_matrix, batched),
    of the normalised quaternion as in the host GoalEvaluator."""
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    w, x, y, z = (q[..., i] for i in WXYZ_FROM_XYZW)
    rows = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def quat_apply(q, v):
    """Rotate (..., 3) vectors by (..., 4) xyzw quaternions."""
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


@dataclass
class GoalResult:
    success: torch.Tensor   # (W,) bool
    reward: torch.Tensor    # (W,) float64, GoalEvaluator's verdict reward
    errors: torch.Tensor    # (W, E) float64: interval leaves value - centre, then pose leaves position/angle error


class _Leaf:
    def __init__(self, goal, label, snapshot):
        self.goal, self.label, self.kind = goal, label, goal.kind
        if self.kind in ('particle_set_axis', 'particle_set_distance'):
            raise ValueError('GoalProgram does not support particle leaves; use the host GoalEvaluator')
        names = snapshot['body_names']
        if self.kind in ('body_axis', 'object_link_axis', 'relative_pose'):
            self.body = resolve(names, goal.subject)
            self.frame = None if goal.frame == 'world' else resolve(names, goal.frame)
        elif self.kind == 'joint':
            effector = next((e for e in snapshot.get('effectors', ()) if e['id'] == goal.subject), None)
            if effector is None:
                raise ValueError(f'goal joint: unknown effector {goal.subject!r}')
            self.coordinate = effector['coordinates'][goal.index]
        elif self.kind in ('object_joint', 'object_joint_velocity'):
            if 'articulations' not in snapshot:
                raise ValueError(f'{self.kind} goals need articulation snapshots')
            joints = [j for e in snapshot['articulations']['entities'] for j in e['joints']]
            joint = joints[resolve([j['label'] for j in joints], goal.subject)]
            if joint['type'] not in {'REVOLUTE', 'PRISMATIC'}:
                raise ValueError(f'{self.kind} requires a hinge or slide')
            self.coordinate = joint['qd_start' if self.kind == 'object_joint_velocity' else 'q_start']
        else:
            raise ValueError(f'unsupported goal leaf: {self.kind!r}')


class GoalProgram:
    """``task.goal`` compiled against one world's snapshot (labels, effectors); evaluates ``worlds`` at once."""

    def __init__(self, goal, snapshot, worlds, device):
        self.goal, self.worlds, self.device = goal, int(worlds), torch.device(device)
        self.leaves, self._latched, self._since = [], {}, {}
        self._compile(goal, 'goal', snapshot)
        index = lambda values: torch.tensor(values, dtype=torch.long, device=self.device)
        self.intervals = [l for l in self.leaves if l.kind in INTERVAL_KINDS]
        self.poses = [l for l in self.leaves if l.kind == 'relative_pose']
        self.column = {l.label: i for i, l in enumerate(self.intervals)}
        # Interval values are gathered as [body_axis..., joint positions..., joint velocities..., object_link_axis...], then permuted back.
        axis = [l for l in self.intervals if l.kind == 'body_axis']
        joint = [l for l in self.intervals if l.kind in ('joint', 'object_joint')]
        self._links = [l for l in self.intervals if l.kind == 'object_link_axis']
        self._axis_body, self._axis_index = index([l.body for l in axis]), index([l.goal.index for l in axis])
        speed = [l for l in self.intervals if l.kind == 'object_joint_velocity']
        self._speed_dof = index([l.coordinate for l in speed])
        self._joint_coord = index([l.coordinate for l in joint])
        gathered = [self.column[l.label] for l in axis + joint + speed + self._links]
        self._order = None if gathered == sorted(gathered) else index(sorted(range(len(gathered)), key=gathered.__getitem__))
        f64 = dict(dtype=torch.float64, device=self.device)
        # Per-world interval bounds (W, intervals), the Goal's own values by default.
        self.lower = torch.tensor([l.goal.lower if l.goal.lower is not None else -torch.inf for l in self.intervals], **f64).repeat(self.worlds, 1)
        self.upper = torch.tensor([l.goal.upper if l.goal.upper is not None else torch.inf for l in self.intervals], **f64).repeat(self.worlds, 1)
        self.centre = self._centre()
        # Direction-cosine leaves (object_link_axis with an axis): their progress error is measured as an angle.
        self._angle = torch.tensor([l.kind == 'object_link_axis' and l.goal.axis is not None for l in self.intervals],
                                   dtype=torch.bool, device=self.device)
        self._targets = [(torch.tensor(l.goal.position, **f64), rotation(torch.tensor(l.goal.quaternion, **f64))) for l in self.poses]

    def _centre(self):
        return torch.where(torch.isfinite(self.upper-self.lower), (self.lower + self.upper) / 2,
                           torch.where(torch.isfinite(self.lower), self.lower, self.upper))

    def _compile(self, g, label, snapshot):
        if g.kind == 'sequence':raise ValueError('sequence is host-only; evaluate ordered milestones with GoalEvaluator')
        for i, child in enumerate(g.of):
            self._compile(child, f'{label}.{i}', snapshot)
        if g.kind in ('once', 'always'):  # always latches a break, once a hit
            self._latched[label] = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
        elif g.kind == 'during':  # opened / closed window latches and the breach latch
            self._since[label] = torch.full((self.worlds,), -1., dtype=torch.float64, device=self.device)
            for key in (label, f'{label}.opened', f'{label}.closed'):
                self._latched[key] = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
        elif g.kind == 'hold_for':
            self._since[label] = torch.full((self.worlds,), -1., dtype=torch.float64, device=self.device)
        elif g.kind not in ('all','any','at_least'):
            self.leaves.append(_Leaf(g, label, snapshot))

    @property
    def subjects(self):
        """Body indices (world-local) the goal measures: leaf subjects of body-pose leaves."""
        return sorted({l.body for l in self.leaves if hasattr(l, 'body')})

    def set_bounds(self, worlds, label, lower, upper):
        """Per-world interval of one interval leaf (``label`` as in GoalEvaluator metrics, e.g. 'goal.0')."""
        column = self.column[label]
        self.lower[worlds, column] = torch.as_tensor(lower, dtype=torch.float64, device=self.device)
        self.upper[worlds, column] = torch.as_tensor(upper, dtype=torch.float64, device=self.device)
        self.centre.copy_(self._centre())  # in place: captured graphs read this tensor

    def reset(self, worlds=None):
        """Clear once/always latches and hold timers of ``worlds`` (index tensor / bool mask; all when None)."""
        if not (isinstance(worlds, torch.Tensor) and worlds.dtype == torch.bool):
            mask = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
            mask[slice(None) if worlds is None else worlds] = True
            worlds = mask
        for value in self._latched.values():
            value.masked_fill_(worlds, False)
        for value in self._since.values():
            value.masked_fill_(worlds, -1.)

    def _relative(self, leaf, body_q):
        pose = body_q[:, leaf.body]
        position, rot = pose[:, :3], rotation(pose[:, 3:7])
        if leaf.frame is None:
            return position, rot
        base = body_q[:, leaf.frame]
        basis = rotation(base[:, 3:7])
        return (torch.einsum('wji,wj->wi', basis, position - base[:, :3]), torch.einsum('wki,wkj->wij', basis, rot))

    def _measure(self, body_q, joint_q, joint_qd):
        """Interval leaf values (W, intervals) and pose leaf (success, distance, angle) tuples."""
        # Bounds compare within the tolerance of the state's own dtype (base.tasks.goals.within), before float64.
        self._eps = float(torch.finfo(body_q.dtype).eps) if body_q.dtype.is_floating_point else 0.
        body_q, joint_q = body_q.double(), joint_q.double()
        parts = []
        if len(self._axis_body):
            parts.append(body_q[:, self._axis_body, self._axis_index])
        if len(self._joint_coord):
            parts.append(joint_q[:, self._joint_coord])
        if len(self._speed_dof):
            parts.append(joint_qd[:, self._speed_dof].double())
        for leaf in self._links:
            position, rot = self._relative(leaf, body_q)
            parts.append((position[:, leaf.goal.index] if leaf.goal.axis is None
                          else rot[:, leaf.goal.index, leaf.goal.axis].clamp(-1., 1.))[:, None])
        values = torch.cat(parts, 1) if len(parts) > 1 else parts[0] if parts else torch.zeros((len(body_q), 0), dtype=torch.float64, device=self.device)
        if self._order is not None:
            values = values[:, self._order]
        poses = []
        for leaf, (target, want) in zip(self.poses, self._targets):
            position, rot = self._relative(leaf, body_q)
            distance = torch.linalg.vector_norm(position - target, dim=-1) * METRES_PER_UNIT
            angle = torch.acos((((rot * want).sum((-1, -2)) - 1) / 2).clamp(-1., 1.))
            poses.append((at_most(distance, leaf.goal.position_tolerance, self._eps) & at_most(angle, leaf.goal.angle_tolerance, self._eps),
                          distance, angle))
        return values, poses

    def _errors(self, values, poses):
        return torch.cat([values - self.centre] + [torch.stack(p[1:], 1) for p in poses], 1) if poses else values - self.centre

    def errors(self, body_q, joint_q, joint_qd):
        """(W, E) leaf errors as in GoalResult.errors, without touching once/hold_for/always state."""
        return self._errors(*self._measure(body_q, joint_q, joint_qd))

    def interval_error(self, body_q, joint_q, joint_qd):
        """Sum of distance outside each leaf's interval, in tolerance units (half-width for interval leaves).

        A direction-cosine leaf is measured as an angle: value acos(c), interval [l, u] in cos -> [acos u, acos l]
        (acos is decreasing), error in angle half-widths. In cos units a flipped part scored ~15x more (cos half-widths
        are tiny near c = 1) and outweighed every position leaf of the potential."""
        values, poses = self._measure(body_q, joint_q, joint_qd)
        acos = lambda x: torch.acos(x.clamp(-1., 1.))
        values = torch.where(self._angle, acos(values), values)
        lower = torch.where(self._angle, acos(self.upper), self.lower)
        upper = torch.where(self._angle, acos(self.lower), self.upper)
        scale = torch.where(torch.isfinite(self.upper-self.lower), (upper-lower)/2, 1.)
        error = ((lower - values).clamp(min=0) + (values - upper).clamp(min=0)) / scale
        total = error.sum(1)
        for leaf, (_, distance, angle) in zip(self.poses, poses):
            total = total + (distance - leaf.goal.position_tolerance).clamp(min=0) / leaf.goal.position_tolerance
            total = total + (angle - leaf.goal.angle_tolerance).clamp(min=0) / leaf.goal.angle_tolerance
        return total

    def __call__(self, body_q, joint_q, time_s, joint_qd):
        """body_q (W, bodies, 7), joint_q (W, coords), time_s (W,) seconds since each world's reset."""
        values, poses = self._measure(body_q, joint_q, joint_qd)
        hits = within(values, self.lower, self.upper, self._eps)
        leaf = {l.label: hits[:, i] for i, l in enumerate(self.intervals)}
        leaf.update((l.label, p[0]) for l, p in zip(self.poses, poses))
        success, reward = self._eval(self.goal, 'goal', leaf, time_s.double())
        return GoalResult(success, reward, self._errors(values, poses))

    def _eval(self, g, label, leaf, time_s):
        if not g.of:
            return leaf[label], leaf[label].double()
        if g.kind == 'during':
            gates = [self._eval(c, f'{label}.{i}', leaf, time_s)[0] for i,c in enumerate(g.of[1:],1)]
            opened, closed, broken = (self._latched[k] for k in (f'{label}.opened', f'{label}.closed', label))
            since = self._since[label]
            since.copy_(torch.where(~opened & gates[0],time_s,since))
            if len(gates)>1:closed |= opened & gates[1] & (time_s>since)
            opened |= gates[0]
            active = opened & ~closed
            inner, reward = self._eval(g.of[0], f'{label}.0', leaf, time_s)
            for state, empty in ((self._latched,False),(self._since,-1.)):
                for key,value in state.items():
                    if key == label+'.0' or key.startswith(label+'.0.'):value.masked_fill_(~active,empty)
            broken |= active & ~inner
            return ~broken, torch.where(active & ~broken, reward, 0.)
        children = [self._eval(c, f'{label}.{i}', leaf, time_s) for i, c in enumerate(g.of)]
        if g.kind in ('all','any','at_least'):
            hits = torch.stack([s for s, _ in children], 1).sum(1, dtype=torch.float64)
            required = g.required_hits()
            return hits >= required, (hits / required).clamp(max=1.)
        (inner, reward), = children
        if g.kind == 'once':
            self._latched[label] |= inner
            return self._latched[label].clone(), reward
        if g.kind == 'always':
            self._latched[label] |= ~inner
            return ~self._latched[label], torch.where(self._latched[label], 0., reward)
        since = self._since[label]
        since.copy_(torch.where(inner, torch.where(since < 0, time_s, since), -1.))
        held = torch.where(since < 0, 0., (time_s - since).clamp(min=0.))
        return inner & held_for(held, g.seconds, self._eps), reward


@dataclass(frozen=True)
class RewardInputs:
    """World-local indices the dense terms read (resolved once by the environment)."""
    tcp_body: int
    tcp_local: tuple              # TCP offset in its body frame (x, y, z)
    reach_bodies: tuple           # free goal subjects the TCP should approach (empty: no reach term)
    dofs: tuple                   # robot DOFs whose speed is penalised and checked
    velocity_limit: tuple         # per DOF in ``dofs``; inf where the model declares none
    reach_local: tuple = ()       # centre-of-mass offsets in the subject body frames


class Reward:
    """Generic per-step reward of base.contracts.learning.rl_task (the validated rl-task 'reward' section).

    kind 'sgs' (SGS arXiv 2610.12465 App. A.3.2 Eq. 5, weights SGS_REWARD):
    r = 100 * success - 1 * abnormal - 1e-5 * C(|a|^2) - 1e-4 * C(|a - a_prev|^2) - 1e-4 * C(|qd|^2), C(x) = min(x, 1e4);
    the caller passes the policy action as output (unclamped) and the previous one; qd = the arm DOFs (``inputs.dofs``).
    No other term is computed (dist_to_goal, reach, progress and time stay 0).

    kind 'terms' (weights ``section['terms']``):
    r = w_success * success - w_dist * |goal error| - w_reach * min |tcp - goal object| - w_act * |a|^2
        - w_rate * |a - a_prev|^2 - w_vel * |qd|^2 - w_abnormal * abnormal + w_progress * progress - w_time
    abnormal = a world fault (capacity overflow, non-finite state), a non-finite state, a robot joint faster than
    ``joint_vel_factor`` times its declared limit (the SGS failure test; inactive for joints whose model declares no
    limit, e.g. the menagerie Panda arm), or a failure the caller passes in. An abnormal step is never a success (SGS:
    success &= ~abnormal): it pays no success term and no zero terminal potential. ``terms`` is (W, len(self.terms)) in
    REWARD_TERMS order, unweighted, for logging."""

    def __init__(self, section, inputs, device):
        self.device = torch.device(device)
        self.terms = REWARD_TERMS
        self.sgs = section['kind'] == 'sgs'
        weights = SGS_REWARD if self.sgs else section['terms']
        self.weights = torch.tensor([weights[k] for k in self.terms], dtype=torch.float32, device=self.device)
        self.inputs = inputs
        self.tcp_local = torch.tensor(inputs.tcp_local, dtype=torch.float32, device=self.device)
        self.reach = torch.tensor(inputs.reach_bodies, dtype=torch.long, device=self.device)
        self.reach_local = torch.tensor(inputs.reach_local or [(0., 0., 0.)] * len(inputs.reach_bodies),
                                        dtype=torch.float32, device=self.device)
        self.dofs = torch.tensor(inputs.dofs, dtype=torch.long, device=self.device)
        limit = torch.tensor(inputs.velocity_limit, dtype=torch.float32, device=self.device)
        self.limit = None if not torch.isfinite(limit).any() else torch.where(
            torch.isfinite(limit), limit * float(section['abnormal']['joint_vel_factor']), float('inf'))

    def tcp(self, body_q):
        pose = body_q[:, self.inputs.tcp_body]
        return pose[:, :3] + quat_apply(pose[:, 3:7], self.tcp_local.expand(len(pose), 3))

    def abnormal(self, body_q, joint_qd, faults, failed=None):
        """(W,) bool abnormal end: a world fault, a non-finite state, a robot joint beyond joint_vel_factor x its
        declared limit, or a further failure of the caller (failed)."""
        abnormal = (faults != 0) | ~torch.isfinite(body_q).flatten(1).all(1) | ~torch.isfinite(joint_qd).all(1)
        if failed is not None:
            abnormal |= failed
        if self.limit is not None:
            abnormal |= (joint_qd[:, self.dofs].abs() > self.limit).any(1)
        return abnormal

    def __call__(self, *, goal, success, body_q, joint_qd, action, prev_action, faults, tcp=None, failed=None,
                 previous_error=None, error=None, gamma=None, active=None, terminate_on_success=True):
        """goal: GoalResult; success: (W,) bool used for the success term (after the audit; an abnormal world's is
        dropped); faults: (W,) int; tcp: (W, 3) TCP positions when the caller has them; failed: (W,) bool further abnormal
        ends the caller found (deep contact; kind 'sgs': a goal object out of the workspace). Returns reward (W,),
        abnormal (W,) bool, terms."""
        qd = joint_qd[:, self.dofs]
        abnormal = self.abnormal(body_q, joint_qd, faults, failed)
        success = success & ~abnormal
        zero = torch.zeros(len(body_q), dtype=torch.float32, device=self.device)
        if len(self.reach) and not self.sgs:
            poses = body_q[:, self.reach]
            centres = poses[:, :, :3] + quat_apply(poses[:, :, 3:7], self.reach_local.expand(len(body_q), -1, 3))
            gap = centres - (self.tcp(body_q) if tcp is None else tcp)[:, None]
            reach = -torch.linalg.vector_norm(gap, dim=-1).min(1).values
        else:
            reach = zero
        dist = -torch.linalg.vector_norm(goal.errors, dim=1).float() if goal.errors.shape[1] and not self.sgs else zero
        penalties = [(action * action).sum(1), ((action - prev_action) ** 2).sum(1), (qd * qd).sum(1)]
        if self.sgs:
            penalties = [p.clamp(max=SGS_PENALTY_CAP) for p in penalties]
        terms = torch.stack((success.float(), dist, reach, *(-p for p in penalties), -abnormal.float()), 1)
        progress = zero
        if previous_error is not None:
            # Potential-based shaping e_prev - gamma * e_next. The terminal potential is zero only for an episode that
            # ends in success; an abnormal end keeps its real error, or it would be paid +e_prev for failing.
            terminated = abnormal | success if terminate_on_success else abnormal
            progress = torch.where(active, previous_error - gamma * torch.where(terminated & success, 0., error), 0.)
        terms = torch.cat((terms, progress.float()[:, None], (zero if self.sgs else -torch.ones_like(zero))[:, None]), 1)
        terms = torch.nan_to_num(terms, nan=0., posinf=0., neginf=0.)
        return terms @ self.weights, abnormal, terms
