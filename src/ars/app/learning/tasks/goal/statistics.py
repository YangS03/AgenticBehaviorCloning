# SPDX-License-Identifier: Apache-2.0
"""Divergence and drop statistics of an RLEnv (rl-task ``task.statistics``; absent = none of this runs).

Statistics only: nothing here ends, masks or penalises an episode. The guard itself is RLEnv's (DIVERGED_* bounds,
non-finite state, extras['diverged'], which ppo.guard masks); this counts its flags and the healthy speed maxima per
trainer iteration (``pop``, the runner's guard.jsonl) and zeroes the reward of a diverged world (the transition is
masked out of PPO; the logged sums stay finite).

Drop (RL-SETTINGS 2: only a timeout and a simulation fault end an episode): the Goal's first subject loses robot contact
while lifted (its lowest hull point, ``task.statistics.object_hull``, more than DROP_LIFT_M above its resting height on
the plate) and its origin is farther than DROP_XY_M from the Goal's axis or more than DROP_Z_M above the seated height
(Goal frame). Counted per step (drop events) and per finished episode (dropped episodes); extras['dropped'] = the
episode had a drop (read where done).
"""
import math

import torch

from ars.app.learning.init_state.samplers import GROUPS
from ars.app.learning.init_state.time_limit import TIME_LIMIT_MARGIN, TIME_LIMIT_SLACK

REFLAG_STEPS = 5
DROP_XY_M, DROP_Z_M, DROP_LIFT_M = .015, .03, .01
# counters (Statistics.count)
DIVERGED, ABNORMAL_SPEED, REFLAGGED, DROP_EVENTS, DROPPED_EPISODES, FINISHED = range(6)


def lowest_point_z(z, uz, hull):
    """Height of the hull's lowest point (a cylinder of radius_m around the body z axis spanning axis_m along it).
    z: height of the body origin; uz: world z component of the body z axis. Works on floats and on torch tensors."""
    lo, hi = hull['axis_m']
    radial = hull['radius_m'] * ((1 - uz * uz).clamp(min=0.) ** .5 if hasattr(uz, 'clamp') else math.sqrt(max(0., 1 - uz * uz)))
    along = (lo * uz).minimum(hi * uz) if hasattr(uz, 'minimum') else min(lo * uz, hi * uz)
    return z - radial + along


def _xyz_columns(program):
    # The part is the subject of the Goal's first leaf; later leaves may measure robot links (release Goal: jaws open,
    # TCP height), which are not the part.
    part = program.intervals[0].goal.subject
    leaves = sorted((l for l in program.intervals if l.kind == 'object_link_axis' and getattr(l.goal, 'axis', None) is None
                     and l.goal.subject == part), key=lambda l: l.goal.index)
    if [l.goal.index for l in leaves] != [0, 1, 2]:
        raise ValueError('drop rule needs the x, y, z position leaves of the object in the Goal')
    return [program.column[l.label] for l in leaves]


class Statistics:
    def __init__(self, env, config):
        from ars.app.learning.tasks.goal import env as goal_env
        self.env, self.hull, self.stages = env, config['object_hull'], config['stages']
        W, dev = env.num_envs, env.device
        self.qd_robot, self.qd_object, self.v_max = goal_env.DIVERGED_ROBOT_QD, goal_env.DIVERGED_OBJECT_QD, goal_env.DIVERGED_BODY_V
        self.div = torch.zeros(W, dtype=torch.bool, device=dev)
        self.drop = torch.zeros(W, dtype=torch.bool, device=dev)
        self.dropped = torch.zeros(W, dtype=torch.bool, device=dev)   # this episode had a drop
        self.since = torch.full((W,), 10 ** 6, dtype=torch.long, device=dev)
        self.count = torch.zeros(6, dtype=torch.long, device=dev)    # DIVERGED ... FINISHED
        # healthy (non-diverged) maxima this iteration: robot DOF speed, object DOF speed, body COM speed, arm speed / limit
        self.max = torch.zeros(4, dtype=torch.float32, device=dev)
        dofs = env.execution.observe_tensors()['joint_qd'].shape[1]
        self.robot = torch.zeros(dofs, dtype=torch.bool, device=dev)
        self.robot[env.dofs] = True
        self.qdmax = torch.where(self.robot, self.qd_robot, self.qd_object).float()
        self.dofmax = torch.zeros(dofs, dtype=torch.float32, device=dev)
        self.flagmin = torch.full((), math.inf, dtype=torch.float32, device=dev)  # smallest overshoot of a flagged world
        self.steps = 0
        # drop rule: Goal-frame columns, Goal axis and seated height, resting height of the object on the plate = lowest
        # hull point over the reset rows where it lies flat away from the Goal
        self.xyz = _xyz_columns(env.program)
        self.body = env.program.intervals[self.xyz[0]].body
        self.centre = env.program.centre[0, self.xyz].float()
        top = env.program.upper[0, self.xyz[2]]
        if torch.isfinite(top):self.centre[2] = top
        cols = env.reset_set.columns
        xyz = self.goal_xyz(cols['body_q'], cols['joint_q'], cols['joint_qd']).float()
        away = torch.linalg.vector_norm(xyz[:, :2] - self.centre[:2], dim=1) > DROP_XY_M
        low = self.lowest_point(cols['body_q'], xyz).float()
        q = cols['body_q'][:, self.body]
        flat = away & ((1 - 2 * (q[:, 3] ** 2 + q[:, 4] ** 2)).abs() > .99)
        self.rest_z = (low[flat] if flat.any() else low[away] if away.any() else low).min()
        self.contact = torch.zeros(W, dtype=torch.bool, device=dev)
        limit = env.reward.limit
        rows = env.row_limit // env.decimation
        print(f'[statistics] guard: robot qd > {self.qd_robot}, object qd > {self.qd_object}, body speed > {self.v_max}, '
              f'non-finite; robot DOFs {int(self.robot.sum())}/{dofs}; arm abnormal speed limits '
              f'{None if limit is None else [round(float(x), 2) for x in limit]} (2x declared); drop statistic (no end): '
              f'xy > {DROP_XY_M} or z > seated + {DROP_Z_M}, lowest point > rest '
              f'{float(self.rest_z):.4f} + {DROP_LIFT_M}, centre {[round(float(x), 4) for x in self.centre]}; '
              f'time limit per row ceil({TIME_LIMIT_MARGIN} x expert steps left) + {TIME_LIMIT_SLACK} policy steps: '
              f'min {int(rows.min())} max {int(rows.max())} (horizon {env.max_episode_length}); '
              f'capacity {env.capacity}; tau groups {GROUPS}', flush=True)

    def goal_xyz(self, body_q, joint_q, joint_qd):
        """(N, 3) object origin in the Goal frame (any batch of states)."""
        values, _ = self.env.program._measure(body_q, joint_q, joint_qd)
        return values[:, self.xyz]

    def lowest_point(self, body_q, xyz):
        """(N,) Goal-frame height of the object's lowest hull point (the Goal frame z is world up)."""
        x, y = body_q[:, self.body, 3], body_q[:, self.body, 4]  # xyzw
        uz = (1 - 2 * (x * x + y * y)).clamp(-1., 1.)  # world z of the body z axis
        return lowest_point_z(xyz[:, 2], uz, self.hull)

    def drop_flags(self, view, contact):
        """(W,) bool: lost robot contact since the last check while lifted and away from the Goal; updates the contact
        memory. Pure tensor ops (no host sync)."""
        xyz = self.goal_xyz(view['body_q'], view['joint_q'], view['joint_qd'])
        c = self.centre
        xy = torch.linalg.vector_norm(xyz[:, :2] - c[:2], dim=1)
        far = (xy > DROP_XY_M) | (xyz[:, 2] - c[2] > DROP_Z_M)
        lifted = self.lowest_point(view['body_q'], xyz) > self.rest_z + DROP_LIFT_M
        drop = self.contact & ~contact & far & lifted
        self.contact.copy_(contact)
        return drop

    def post(self, view):
        """The state after the physics of a step, before RLEnv's post block (eager)."""
        env = self.env
        finite = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for key in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
            finite &= torch.isfinite(view[key]).flatten(1).all(1)
        jqd = view['joint_qd'].abs()
        qd = (jqd / self.qdmax).amax(1)  # fastest DOF relative to its threshold
        speed = torch.linalg.vector_norm(view['body_qd'][..., :3], dim=-1).amax(1)
        div = (qd > 1.) | (speed > self.v_max) | ~finite
        drop = self.drop_flags(view, env._signals[:, 1] > 0) & ~div
        self.div.copy_(div)   # the same test as the guard (RLEnv._post), for the statistics below
        self.drop.copy_(drop)
        healthy = lambda x: torch.where(div, 0., torch.nan_to_num(x, nan=0.)).amax()
        ratio = torch.zeros_like(qd)
        if env.reward.limit is not None:
            ratio = (view['joint_qd'][:, env.reward.dofs].abs() / (env.reward.limit / 2)).amax(1)
            self.count[ABNORMAL_SPEED] += ((ratio > 2) & ~div).sum()
        robot_qd = torch.where(self.robot, jqd, 0.).amax(1)
        object_qd = torch.where(self.robot, 0., jqd).amax(1)
        torch.maximum(self.max[:4], torch.stack((healthy(robot_qd), healthy(object_qd), healthy(speed), healthy(ratio))),
                      out=self.max[:4])
        torch.maximum(self.dofmax, torch.where(div[:, None], 0., torch.nan_to_num(jqd, nan=0.)).amax(0), out=self.dofmax)
        over = torch.where(finite, torch.maximum(qd, speed / self.v_max), math.inf)
        torch.minimum(self.flagmin, torch.where(div, over, math.inf).amin(), out=self.flagmin)
        self.count[DIVERGED] += div.sum()
        self.count[REFLAGGED] += (div & (self.since < REFLAG_STEPS)).sum()
        self.count[DROP_EVENTS] += drop.sum()
        self.since.copy_(torch.where(div, 0, self.since + 1))

    def step(self, reward, done, extras):
        """The step's reward with diverged worlds zeroed; sets extras['dropped'] and counts finished episodes."""
        reward = torch.where(extras['diverged'], 0., reward)
        self.dropped |= self.drop
        extras['dropped'] = self.dropped.clone()   # the episode had a drop (meaningful where done)
        self.count[DROPPED_EPISODES] += (done & self.dropped).sum()
        self.count[FINISHED] += done.sum()
        self.dropped.masked_fill_(done, False)
        self.contact.masked_fill_(done, False)
        self.steps += 1
        return reward

    def pop(self):
        """Host counts and maxima since the last call, then zeroed."""
        counts, peaks = self.count.tolist(), self.max.tolist()
        top = torch.topk(self.dofmax, 3)
        flagmin = float(self.flagmin)
        self.count.zero_()
        self.max.zero_()
        self.dofmax.zero_()
        self.flagmin.fill_(math.inf)
        return dict(diverged_worlds=counts[DIVERGED], abnormal_speed=counts[ABNORMAL_SPEED], reflagged=counts[REFLAGGED],
                    drop_events=counts[DROP_EVENTS], dropped_episodes=counts[DROPPED_EPISODES],
                    finished_episodes=counts[FINISHED], dropped_rate=counts[DROPPED_EPISODES] / max(counts[FINISHED], 1),
                    max_robot_qd=peaks[0], max_object_qd=peaks[1], max_body_speed=peaks[2], max_arm_speed_over_limit=peaks[3],
                    top_dofs=[[int(i), round(float(v), 2)] for v, i in zip(*top)],
                    flagged_min_overshoot=None if math.isinf(flagmin) else flagmin)
