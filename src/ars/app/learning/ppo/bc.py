# SPDX-License-Identifier: Apache-2.0
"""Behaviour-cloning warm start for PPO (DAPG-style: Rajeswaran et al. 2018, arXiv 1709.10087).

Nothing here names a task, robot or object. Three parts:

- ``collect``: expert (observation, action) pairs in the policy's own spaces. Each expert trajectory (state rows at the
  control rate) is replayed closed-loop through ``RLEnv``: a world starts from the trajectory's first row (as a dynamic
  reset row) and at every policy step gets the action whose arm command equals the expert's command ``lead`` control
  steps ahead (``arm_action`` inverts the env's map onto joint_target: ee_delta damped IK, delta or absolute). The
  gripper action encodes the expert's gripper command ``gripper_lead`` policy steps ahead (delta mode: as a clamped delta
  on the current gripper waypoint; otherwise absolute over the range).
  ``waypoint_actions`` gives exact labels from a recorded joint_target stream (the preferred expert format). Observations are the env's. Replicas of a trajectory may
  execute the action plus Gaussian noise (DART, Laskey et al. 2017); the label stays the corrective clean action.
- ``pretrain``: the actor mean regressed on the pairs (MSE in action units); the observation normaliser is set from the
  data first. Only the mean rows of the actor's output get a gradient, so a heteroscedastic std head (zero weights,
  bias log(init_noise_std)) keeps the spec's initial std exactly.
- ``BCTerm``: the BC loss on an rsl_rl PPO. For the first ``critic_warmup`` iterations the actor gets only the BC
  gradient (its PPO gradient is dropped): the critic regresses the BC policy's own returns. Then weight(t) = lam0 * (1 -
  (t - critic_warmup) / anneal) times the BC gradient is added to every PPO minibatch gradient (actor gradient
  re-clipped to max_grad_norm), 0 from ``anneal`` PPO iterations on.
  A minibatch whose gradients the trainer dropped (every parameter's grad None: a skipped update) gets no BC step either.
  The actor's observation normaliser always learns from rollouts (no BC freeze).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.clip_grad import clip_grad_norm_  # the module function: drivers may patch torch.nn.utils

from ars.base.contracts.learning.reset_set import COLUMNS, state_row

DEFAULTS = dict(epochs=50, batch=4096, lr=1e-3, seed=0, lam0=1., critic_warmup=10, anneal=200, aux_batch=4096,
                keep='success,expert_end,timeout')
KINDS = ('success', 'expert_end', 'timeout', 'abnormal')


# ------------------------------------------------------------------ actions
def _rotate(q, v):
    """Rotate (..., 3) vectors by one xyzw quaternion q (4,)."""
    xyz, w = q[:3].expand_as(v), q[3]
    t = 2 * torch.linalg.cross(xyz, v)
    return v + w * t + torch.linalg.cross(xyz, t)


def _project(env, previous, target):
    """The waypoint the control stack keeps of ``target`` (W, arm): clipped to the joint range, then to one policy
    period at the speed limit from the previous commanded waypoint (setpoints._waypoint)."""
    target = target.clamp(env.arm_range[:, 0], env.arm_range[:, 1])
    return torch.minimum(torch.maximum(target, previous - env.joint_step), previous + env.joint_step)


def gripper_action(env, values, previous=None):
    """The one gripper action (W,) whose map gives gripper inputs ``values`` (W, gripper actuators): delta mode, the
    clamped delta from the ``previous`` gripper waypoints (W, gripper actuators); otherwise the absolute encoding."""
    if env.joint_mode == 'delta':
        return ((values - previous) / env.grip_step).mean(-1).clamp(-1., 1.)
    return ((values - env.grip_ref) / env.grip_half).mean(-1).clamp(-1., 1.)


def waypoint_actions(env, previous, targets):
    """Exact behaviour-cloning labels: the actions (W, num_actions) that reproduce recorded joint_target waypoints
    ``targets`` (W, channels) from the previous ones (W, channels), for the joint modes (actions.from_joint_target)."""
    from ars.world.physics.control.actions import from_joint_target
    if env.joint_mode == 'ee_delta':
        raise ValueError('exact waypoint labels need a joint action mode (absolute or delta)')
    arm = targets[:, env.arm_ch]
    if env.joint_mode == 'absolute':
        action = from_joint_target('absolute', arm, reference=env.q_ref, scale=env.scale)
    else:
        action = from_joint_target('delta', arm, previous=previous[:, env.arm_ch], scale=env.joint_step)
    if len(env.grip):
        grip = targets[:, env.grip_ch]
        if env.joint_mode == 'delta':   # exact (unclamped) labels, as the arm's
            label = from_joint_target('delta', grip, previous=previous[:, env.grip_ch], scale=env.grip_step).mean(-1)
        else:
            label = gripper_action(env, grip)
        action = torch.cat((action, label[:, None]), 1)
    return action


def arm_action(env, desired, view):
    """(action, achieved) of the arm: the raw arm action (W, env.arm_actions) whose next arm joint_target is
    ``desired`` (W, arm) from the previous commanded waypoint, and the waypoint that action really gives. The map
    projects (joint range, speed x policy period); where it does, the label is the action of the projected (feasible)
    waypoint and ``achieved`` differs from ``desired``."""
    old = env.setpoints.target[:, env.arm_ch]
    target = _project(env, old, desired)
    if env.joint_mode == 'ee_delta':
        ik = env.ee_delta
        change = target - old
        jacobian = ik.jacobian(ik._view(view['joint_q'], old))
        y = torch.linalg.pinv(jacobian.transpose(1, 2)) @ change.unsqueeze(-1)        # J^T y = change
        eye = torch.eye(6, device=jacobian.device) * ik.damping ** 2
        world = ((jacobian @ jacobian.transpose(1, 2) + eye) @ y).reshape(-1, 2, 3)
        inverse = torch.cat((-ik.mount[:3], ik.mount[3:]))
        action = _rotate(inverse, world).reshape(-1, 6) / env.ee_scale
        if env.ee_clip:
            action = action.clamp(-1., 1.)
        moved = ik.step(view['joint_q'], old, ik.base_delta(action * env.ee_scale)) - old
        forward = old + moved.clamp(-env.joint_step, env.joint_step)
    elif env.joint_mode == 'delta':
        action = ((target - old) / env.joint_step).clamp(-1., 1.)
        forward = old + action * env.joint_step
    else:  # absolute: q_ref + scale * clamp(a)
        action = ((target - env.q_ref) / env.scale).clamp(-1., 1.)
        forward = env.q_ref + env.scale * action
    return action, _project(env, old, forward)


# ------------------------------------------------------------------ data
def trajectory_rows(path, layout, labels=None):
    """(rows (frames, row width) float32 at the recording rate, trajectory sha256) of an ars.trajectory file."""
    from ars.app.learning.init_state import trajectories
    samples, digest = trajectories.load(path, labels)
    return np.asarray([state_row(s['state'], layout) for s in samples], np.float32), digest


def split_columns(rows, layout, device):
    """{column: tensor} of flat state rows, shaped like ResetSet.columns."""
    out, start = {}, 0
    for column, field, size in COLUMNS:
        width = getattr(layout, field) * size
        if width:
            block = torch.as_tensor(rows[:, start:start + width], device=device)
            out[column] = block.reshape(len(rows), getattr(layout, field), size) if size > 1 else block
        start += width
    return out


def collect(env, trajectories, *, offsets=None, lead=None, gripper_lead=0, segments=1, replicas=1, noise=0., seed=0,
            tol=5e-3, grace_steps=20):
    """Replay ``trajectories`` (list of (frames, row width) arrays at the control rate) through ``env``, progress-gated.

    Worlds: trajectory x segment x replica (num_envs = len(trajectories) * segments * replicas). Segment s of a
    trajectory starts from its row at frame s * frames // segments (a dynamic reset row, as the reset set's own rows), so
    a trajectory longer than the env horizon at the reachable speed is still covered. Replica 0 runs clean, the others
    add N(0, noise) to the executed arm action (DART); the label is always the clean action at the visited state.

    Progress gating: each world keeps a pointer into its expert frames. Every policy step the desired arm command is the
    expert's command at pointer + ``lead`` control steps; the label is the action giving it (``arm_action``, clamped to
    what one step can reach); the pointer then moves to the furthest frame in that window whose command is within
    ``tol`` (rad, max over joints) of the command achieved. So the expert path is followed at the speed the action space
    allows (the expert may move faster than one step's change limit), never skipping a frame the command has not
    reached. The pointer does not pass a gripper change before the new gripper label was given ``gripper_lead`` + 1
    times (a latched gripper needs that many steps). ``offsets``: per trajectory (entries, 3) fixed-body offsets (dx, dy,
    yaw rad) for an env with init_state.fixed_body_pose. Returns (arrays, report)."""
    dev, D = env.device, env.decimation
    lead = D if lead is None else lead
    T, S, R = len(trajectories), segments, replicas
    W = T * S * R
    if env.num_envs != W:
        raise ValueError(f'env has {env.num_envs} worlds, need {T} trajectories x {S} segments x {R} replicas')
    rs, layout = env.reset_set, env.reset_set.layout
    if len(rs) < W:
        raise ValueError('the env reset set has fewer rows than worlds')
    world = torch.arange(W, device=dev)
    source, segment, replica = world // (S * R), (world // R) % S, world % R
    lengths = torch.tensor([len(t) for t in trajectories], device=dev)[source]
    frames = int(lengths.max())
    padded = np.stack([np.concatenate([t, np.repeat(t[-1:], frames - len(t), 0)]) for t in trajectories])
    ctrl = split_columns(padded.reshape(-1, padded.shape[-1]), layout, dev)['ctrl'].reshape(T, frames, -1)[source]
    pointer = segment * lengths // S
    first = [len(t) * s // S for t in trajectories for s in range(S)]
    starts = split_columns(np.stack([trajectories[k // S][f] for k, f in enumerate(first)]), layout, dev)
    row = world // R
    # The first W reset rows become the start rows (a private copy: this env only collects).
    rs.columns = {c: v.clone() for c, v in rs.columns.items()}
    for c, v in starts.items():
        rs.columns[c][:W] = v[row]
    rs.dynamic = rs.dynamic.clone()
    rs.dynamic[:W] = True
    if env.fixed_pose is not None:
        entries = env.fixed_pose.low.shape[0]
        own = torch.full((len(rs), entries, 3), math.nan, device=dev)
        given = torch.zeros((T, entries, 3), device=dev) if offsets is None else torch.as_tensor(
            np.asarray(offsets, np.float32).reshape(T, entries, 3), device=dev)
        own[:W] = given[source]
        rs.fixed_body_offset = own
    elif offsets is not None and np.any(np.asarray(offsets, float)):
        raise ValueError('fixed-body offsets need an rl-task with init_state.fixed_body_pose')
    env.sampler.sample = lambda n: world[:n]
    env.sampler.sample_where = lambda mask: world
    env.sampler.record_where = lambda *args, **kwargs: None
    env.reset()
    view = env.backend.view()
    reset_error = float((view['body_q'][:, :, :3] - starts['body_q'][row][:, :, :3]).abs().max())
    generator = torch.Generator(device=dev)
    generator.manual_seed(seed)
    n = env.arm_actions
    offsets_ = torch.arange(lead + 1, device=dev)
    active = torch.ones(W, dtype=torch.bool, device=dev)
    outcome = torch.full((W,), -1, dtype=torch.long, device=dev)   # -1 running, 0 success, 1 abnormal/timeout, 2 expert end
    ended_at = torch.full((W,), env.max_episode_length, dtype=torch.long, device=dev)
    held = torch.zeros(W, dtype=torch.long, device=dev)            # steps the pending gripper label was given
    at_end = torch.zeros(W, dtype=torch.long, device=dev)
    rows = {k: [] for k in ('obs', 'critic_obs', 'actions', 'world', 'step', 'residual', 'frame')}
    last = lengths - 1
    started = time.time()
    for i in range(env.max_episode_length + 1):
        window = torch.minimum(pointer[:, None] + offsets_, last[:, None])            # (W, lead + 1)
        commands = ctrl[world[:, None], window]                                       # (W, lead + 1, actuators)
        if len(env.grip):   # stop the window at the first gripper change
            change = (commands[:, :, env.grip] != commands[:, :1, env.grip]).any(-1)
            change[:, 0] = False
            stop = torch.where(change.any(1), change.float().argmax(1), lead)
        else:
            stop = torch.full((W,), lead, device=dev)
        desired = commands[world, stop][:, env.arm]
        view = env.backend.view()
        arm, achieved = arm_action(env, desired, view)
        label = arm
        if len(env.grip):
            grip = gripper_action(env, commands[world, stop][:, env.grip], env.setpoints.target[:, env.grip_ch])
            label = torch.cat((arm, grip.reshape(W, -1)), 1)
        obs, critic = env.get_observations()[0], env.get_observations()[1]['observations']['critic']
        keep = active.nonzero().squeeze(1)
        for key, value in (('obs', obs), ('critic_obs', critic), ('actions', label), ('world', world),
                           ('step', torch.full((W,), i, device=dev)), ('residual', (achieved - desired).abs().amax(1)),
                           ('frame', pointer)):
            rows[key].append(value[keep].detach().clone())
        executed = label.clone()
        executed[:, :n] += noise * (replica != 0)[:, None].float() * torch.randn((W, n), generator=generator, device=dev)
        _, _, done, extras = env.step(executed)
        # advance: the furthest window frame (up to the gripper stop) whose arm command the achieved command reached
        reached = (commands[:, :, env.arm] - achieved[:, None]).abs().amax(-1) <= tol
        reached &= offsets_[None] <= stop[:, None]
        pending = commands[world, stop][:, env.grip].ne(commands[:, 0][:, env.grip]).any(-1) if len(env.grip) else \
            torch.zeros(W, dtype=torch.bool, device=dev)
        held = (held + 1) * pending
        blocked = pending & (held <= gripper_lead)
        reached[world, stop] &= ~blocked
        furthest = torch.where(reached.any(1), (reached * (offsets_ + 1)).amax(1) - 1, 0)
        pointer = window[world, furthest]
        at_end = torch.where(pointer >= last, at_end + 1, 0)
        success = extras['success'].bool()
        finished = active & done
        outcome = torch.where(finished, torch.where(success, 0, 1), outcome)
        expired = active & ~done & (at_end > grace_steps)
        outcome = torch.where(expired, 2, outcome)
        ended_at = torch.where(finished | expired, i + 1, ended_at)
        active &= ~(finished | expired)
        if not bool(active.any()):
            break
    arrays = {k: torch.cat(v).cpu().numpy() for k, v in rows.items()}
    arrays['trajectory'] = source.cpu().numpy()[arrays['world']]
    arrays['segment'] = segment.cpu().numpy()[arrays['world']]
    arrays['replica'] = replica.cpu().numpy()[arrays['world']]
    arrays['outcome'] = outcome.cpu().numpy()
    arrays['ended_at'] = ended_at.cpu().numpy()
    names = ('success', 'failed', 'expert_end', 'running')
    clean = outcome.reshape(T, S, R)[:, :, 0].tolist()
    expert_steps = (lengths.float() / D).reshape(T, S, R)[:, 0, 0]
    report = dict(pairs=len(arrays['actions']), worlds=W, trajectories=T, segments=S, replicas=R, noise=noise,
                  lead_control_steps=lead, gripper_lead_policy_steps=gripper_lead, tol_rad=tol,
                  reset_position_error_m=reset_error,
                  outcomes={names[k]: int((outcome == k).sum()) for k in (0, 1, 2)} | {'running': int((outcome == -1).sum())},
                  clean_outcomes=[[names[k] for k in t] for t in clean], wall_s=time.time() - started,
                  expert_policy_steps_mean=float(expert_steps.mean()),
                  clean_policy_steps_per_segment=ended_at.reshape(T, S, R)[:, :, 0].float().mean(0).tolist(),
                  residual_rad=dict(mean=float(arrays['residual'].mean()), p99=float(np.quantile(arrays['residual'], .99)),
                                    max=float(arrays['residual'].max()), over_1e3=float((arrays['residual'] > 1e-3).mean())),
                  action_abs_p99=np.quantile(np.abs(arrays['actions']), .99, axis=0).round(4).tolist())
    return arrays, report


# ------------------------------------------------------------------ pretraining
def set_normalizer(normalizer, x):
    """Set an rsl_rl EmpiricalNormalization from data (mean, population variance, count); Identity: no-op."""
    if not hasattr(normalizer, '_mean'):
        return
    with torch.no_grad():
        normalizer._mean.copy_(x.mean(0, keepdim=True))
        normalizer._var.copy_(x.var(0, unbiased=False, keepdim=True))
        normalizer._std.copy_(normalizer._var.sqrt())
        normalizer.count.fill_(len(x))


def normalize(normalizer, x):
    """The normaliser's transform without updating it."""
    if not hasattr(normalizer, '_mean'):
        return normalizer(x)
    return (x - normalizer._mean) / (normalizer._std + normalizer.eps)


def mean_of(policy, x, actions):
    """The actor's action mean (its first ``actions`` outputs)."""
    return policy.actor(x)[..., :actions]


def pretrain(policy, normalizer, obs, actions, *, epochs, batch, lr, seed, **_):
    """Fit the actor mean on (obs, actions) tensors; returns the report (losses, R^2 per action, std check)."""
    set_normalizer(normalizer, obs)
    params = list(policy.actor.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    generator = torch.Generator(device=obs.device)
    generator.manual_seed(seed)
    A, losses, started = actions.shape[1], [], time.time()
    x = normalize(normalizer, obs)
    for _ in range(epochs):
        order, total = torch.randperm(len(obs), generator=generator, device=obs.device), 0.
        for k in range(0, len(obs), batch):
            idx = order[k:k + batch]
            loss = (mean_of(policy, x[idx], A) - actions[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(idx)
        losses.append(total / len(obs))
    with torch.no_grad():
        out = policy.actor(x)
        error = (out[:, :A] - actions).square().mean(0)
        r2 = 1 - error / actions.var(0, unbiased=False).clamp(min=1e-12)
        policy.update_distribution(x[:4096])
        std = policy.action_std.mean(0)
    return dict(pairs=len(obs), epochs=epochs, batch=batch, lr=lr, loss_first=losses[0], loss_last=losses[-1],
                mse_per_action=error.tolist(), r2_per_action=r2.tolist(), std_after=std.tolist(), wall_s=time.time() - started)


# ------------------------------------------------------------------ PPO auxiliary term
class BCTerm:
    """BC loss on an rsl_rl PPO (see the module docstring); ``weight()`` is this iteration's weight."""

    def __init__(self, runner, obs, actions, *, lam0, critic_warmup, anneal, aux_batch, seed, **_):
        alg = self.alg = runner.alg
        self.runner, self.obs, self.actions = runner, obs, actions
        self.lam0, self.critic_warmup, self.anneal, self.batch = lam0, critic_warmup, anneal, aux_batch
        self.iteration, self.log = 0, []
        self.actor_params = [p for name, p in alg.policy.named_parameters() if not name.startswith('critic')]
        self.generator = torch.Generator(device=obs.device)
        self.generator.manual_seed(seed + 1)
        self.learning_rate = alg.learning_rate
        update, step = alg.update, alg.optimizer.step

        def wrapped_update(*args, **kwargs):
            self.losses = []
            out = update(*args, **kwargs)
            self.log.append(dict(iteration=self.iteration, weight=self.weight(), warmup=self.iteration < self.critic_warmup,
                                 bc_loss=float(np.mean(self.losses)) if self.losses else None))
            self.iteration += 1
            if self.iteration == self.critic_warmup:   # PPO starts at the configured rate (warm-up KL is ~0)
                alg.learning_rate = self.learning_rate
                for group in alg.optimizer.param_groups:
                    group['lr'] = alg.learning_rate
            return out

        def wrapped_step(*args, **kwargs):
            if all(p.grad is None for p in alg.policy.parameters()):
                return step(*args, **kwargs)        # the trainer skipped this minibatch: no BC step either
            weight = self.weight()
            if self.iteration < self.critic_warmup:
                for p in self.actor_params:
                    p.grad = None
            if weight > 0:
                idx = torch.randint(len(self.obs), (self.batch,), generator=self.generator, device=self.obs.device)
                x = normalize(self.runner.obs_normalizer, self.obs[idx])
                loss = (mean_of(alg.policy, x, self.actions.shape[1]) - self.actions[idx]).square().mean()
                self.losses.append(float(loss))
                grads = torch.autograd.grad(weight * loss, self.actor_params, allow_unused=True)
                for p, g in zip(self.actor_params, grads):
                    if g is not None:
                        p.grad = g if p.grad is None else p.grad + g
                clip_grad_norm_([p for p in self.actor_params if p.grad is not None], alg.max_grad_norm)
            return step(*args, **kwargs)

        alg.update, alg.optimizer.step = wrapped_update, wrapped_step

    def state_dict(self):
        """Schedule position and minibatch generator, for a trainer checkpoint (ars.app.learning.ppo.runner)."""
        return dict(iteration=self.iteration, generator=self.generator.get_state(), learning_rate=self.learning_rate)

    def load_state_dict(self, state):
        self.iteration, self.learning_rate = int(state['iteration']), state['learning_rate']
        self.generator.set_state(state['generator'].cpu())

    def weight(self):
        if self.iteration < self.critic_warmup:
            return self.lam0
        t = self.iteration - self.critic_warmup
        return self.lam0 * max(0., 1. - t / self.anneal) if self.anneal > 0 else 0.


def world_kinds(arrays, horizon):
    """Per world: 'success', 'expert_end' (the expert ran out, goal not met), 'timeout' (still replaying at the env
    horizon) or 'abnormal' (ended early without success: guard, drop, fault)."""
    outcome, ended = arrays['outcome'], arrays['ended_at']
    return np.where(outcome == 0, 'success', np.where(outcome == 2, 'expert_end',
                    np.where(ended >= horizon, 'timeout', 'abnormal')))


def keep_mask(arrays, keep, horizon):
    """Pairs to train on: those of worlds whose kind (world_kinds) is in ``keep``; of a 'timeout' world only the pairs
    up to its pointer's last advance (after it the world no longer followed the expert path)."""
    keep = set(keep.split(',') if isinstance(keep, str) else keep)
    if keep - set(KINDS):
        raise ValueError(f'bc keep: unknown kinds {sorted(keep - set(KINDS))}')
    kind = world_kinds(arrays, horizon)
    world, step, frame = arrays['world'], arrays['step'], arrays['frame']
    mask = np.isin(kind[world], sorted(keep))
    order = np.lexsort((step, world))
    w, f = world[order], frame[order]
    advanced = np.zeros(len(order), bool)
    advanced[:-1] = (w[1:] == w[:-1]) & (f[1:] > f[:-1])      # this pair's action moved the pointer
    last = np.full(len(kind), -1)
    np.maximum.at(last, w[advanced], step[order][advanced])
    return mask & ((kind[world] != 'timeout') | (step <= last[world]))


def load_dataset(path, device, keep=DEFAULTS['keep']):
    """(obs, actions, meta, critic_obs) of a dataset written by save_dataset, filtered by keep_mask; meta gets
    'pairs_total' and 'pairs_kept'."""
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(str(arrays.pop('meta')))
    horizon = meta.get('max_episode_length', int(arrays['ended_at'].max()))
    mask = keep_mask(arrays, keep, horizon)
    meta.update(pairs_total=int(len(mask)), pairs_kept=int(mask.sum()))
    obs, actions, critic = (torch.as_tensor(arrays[k][mask], dtype=torch.float32, device=device)
                            for k in ('obs', 'actions', 'critic_obs'))
    return obs, actions, meta, critic


def save_dataset(path, arrays, meta):
    np.savez_compressed(path, meta=np.asarray(json.dumps(meta)), **arrays)


def install(runner, dataset, config=None, out=None, pretrain_actor=True):
    """BC warm start of a freshly built rsl_rl runner: pretrain the actor mean on ``dataset`` (checked against the
    runner's env), save ``bc_init.pt`` and ``bc.json`` under ``out``, attach the BC term. Returns the BCTerm.
    ``pretrain_actor=False`` (a runner about to load a checkpoint, ars.app.learning.ppo.runner.restoring()) only
    attaches the term; its state comes from the checkpoint."""
    cfg = {**DEFAULTS, **(config or {})}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'bc config: unknown keys {sorted(unknown)}')
    env = runner.env
    obs, actions, meta, critic = load_dataset(dataset, runner.device, cfg['keep'])
    if obs.shape[1] != env.num_obs or actions.shape[1] != env.num_actions:
        raise ValueError(f'BC dataset is ({obs.shape[1]} obs, {actions.shape[1]} actions); the env has ({env.num_obs}, {env.num_actions})')
    if meta.get('actor_fields') not in (None, list(env.actor_fields)):
        raise ValueError(f'BC dataset actor fields {meta["actor_fields"]} differ from the env {env.actor_fields}')
    if not pretrain_actor:
        return BCTerm(runner, obs, actions, **cfg)
    torch.manual_seed(cfg['seed'])
    report = dict(dataset=str(dataset), config=cfg, meta=meta,
                  pretrain=pretrain(runner.alg.policy, runner.obs_normalizer, obs, actions, **cfg))
    if hasattr(runner.privileged_obs_normalizer, '_mean') and meta.get('critic_obs_width') == env.num_privileged_obs:
        set_normalizer(runner.privileged_obs_normalizer, critic)
    term = BCTerm(runner, obs, actions, **cfg)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if not hasattr(runner, 'logger_type'):   # rsl_rl sets it in learn(); save() reads it
            runner.logger_type = str(runner.cfg.get('logger', 'tensorboard')).lower()
        runner.save(str(out / 'bc_init.pt'))
        (out / 'bc.json').write_text(json.dumps(report, indent=1))
    print('[bc]', json.dumps({k: v for k, v in report['pretrain'].items() if k != 'mse_per_action'}), flush=True)
    return term
