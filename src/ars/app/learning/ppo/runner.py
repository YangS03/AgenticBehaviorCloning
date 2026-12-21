# SPDX-License-Identifier: Apache-2.0
"""PPO (rsl_rl 2.x ``OnPolicyRunner``) on ``RLEnv`` (CLI ``ars train``).

Inputs: a task (``task.json``, ars.task.v1/v2), a learning spec (``spec.json``: an ars.rl-task.v3 document without
``task.definition`` and ``init_state.reset_set``; ``method.config`` holds the rsl_rl overrides) and a reset set (ars.reset-set.v4).
Outputs under the run directory: ``rl_task.json`` (the validated rl-task), ``curves.jsonl`` (one line per iteration),
``rsl_rl/`` (tensorboard events, network snapshots ``model_<it>.pt``, per-iteration ``grad_norms.jsonl``, ``bc.jsonl``
with a BC term, ``guard.jsonl`` with ``task.statistics``), ``summary.json``. Network snapshots are not physics
checkpoints: training never captures or restores simulation state.

Budgets come from ``method.budget``: iterations and worlds are upper limits for the CLI values, and the run stops
after the iteration that crosses ``gpu_hours`` (status BUDGET). Null iterations with no CLI value train until SIGTERM or
SIGINT (status STOPPED); null gpu_hours never stops on wall time. rsl_rl 2.3.3 is in the main env lock; only ``train`` imports it.
"""
import copy
import gc
import json
import random
import signal
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ars.base.contracts.validate import number
from ars.base.contracts.learning.rl_task import rl_task_sha256, validate_rl_task
from ars.app.learning import tb_keys
from ars.app.learning.tasks.goal.env import ResetSet, RLEnv

# rsl_rl 2.3 train config. Network sizes and PPO constants follow the rsl_rl/Isaac Lab manipulation defaults; one table
# for every task (override per spec under method.config only with evidence).
# Exploration follows OmniReset (UWLab omnireset/config/ur5e_robotiq_2f85/agents/rsl_rl_cfg.py: entropy_coef 0.006 L51,
# HeteroscedasticGaussianDistribution std_range [0.001, 2.0] L37): entropy_coef .006 for every task.
# max_action_std 1.0: one action unit is ~2-4x OmniReset's per-second EE motion, so
# std 1 here is about their physical noise at std 2. min_action_std 1e-3 is the shared floor; init_noise_std
# stays per task. bounds_loss_coef: rl_games' bound loss on the action mean (ppo.policy.bounds_loss), coefficient 1e-4 as
# in IsaacGymEnvs (isaacgymenvs/cfg/train/FrankaCubeStackPPO.yaml bounds_loss_coef: 0.0001): with the env clipping
# actions at 1, the mean otherwise drifts out of bounds (0.56-0.81 of expert-state dims at |mu| >= 1, 12-11 runs).
# The std is state-dependent for every task (ppo.policy.HeteroscedasticActorCritic: log-std rows of the actor's last
# layer, zero weights and bias log(init_noise_std), clamped to [min_action_std, max_action_std]); no global std parameter.
# return_clip: None (rsl_rl: PPO return targets are not clamped) or a positive bound for ppo.guard.
DEFAULT_PPO = {
    'min_action_std': 1e-3, 'max_action_std': 1.0, 'bounds_loss_coef': 1e-4, 'return_clip': None, 'num_steps_per_env': 32, 'save_interval': 100, 'empirical_normalization': True, 'logger': 'tensorboard',
    'policy': {'class_name': 'HeteroscedasticActorCritic', 'init_noise_std': 1.0, 'noise_std_type': 'heteroscedastic', 'actor_hidden_dims': [512, 256, 128, 64],
               'critic_hidden_dims': [512, 256, 128, 64], 'activation': 'elu'},
    'algorithm': {'class_name': 'PPO', 'value_loss_coef': 1.0, 'use_clipped_value_loss': True, 'clip_param': 0.2,
                  'entropy_coef': .006, 'num_learning_epochs': 5, 'num_mini_batches': 4, 'learning_rate': 1e-4,
                  'schedule': 'adaptive', 'gamma': 0.99, 'lam': 0.95, 'desired_kl': 0.01, 'max_grad_norm': 1.0},
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key not in out:
            raise ValueError(f'ppo: unknown key {key!r}')
        out[key] = _merge(out[key], value) if isinstance(out[key], dict) else value
    if 'policy' in out:
        if out['policy']['noise_std_type'] != 'heteroscedastic' or out['policy']['class_name'] != 'HeteroscedasticActorCritic':
            raise ValueError('ppo.policy: only the state-dependent std (HeteroscedasticActorCritic, noise_std_type heteroscedastic)')
        if number(out['min_action_std'], 'ppo.min_action_std', positive=True) > out['max_action_std']:
            raise ValueError('ppo.min_action_std exceeds max_action_std')
        if out['bounds_loss_coef'] != 0:
            number(out['bounds_loss_coef'], 'ppo.bounds_loss_coef', positive=True)
        if out['return_clip'] is not None:
            number(out['return_clip'], 'ppo.return_clip', positive=True)
    return out


def rl_task(task_document, spec, reset_set_sha256):
    """The validated ars.rl-task.v3 of a task document, a learning spec and a reset set."""
    init_state = spec.get('init_state', {})
    if init_state.get('reset_set', reset_set_sha256) != reset_set_sha256:
        raise ValueError('spec init_state.reset_set names another reset set')
    if spec.get('method', {}).get('kind') != 'ppo':
        raise ValueError('spec method.kind is not ppo')
    return validate_rl_task({**spec, 'task': {**spec.get('task', {}), 'definition': task_document},
                             'init_state': {**init_state, 'reset_set': reset_set_sha256}})


def _std_metrics(sigma, actions, mean):
    """The rollout's state-dependent action std (mean, p10, p90 over every world, step and action dim), the fraction of
    sampled action dims the env clips (|a| > 1) and the fraction of action-mean dims beyond the bound (|mu| > 1)."""
    flat = sigma.reshape(-1).float()
    if flat.numel() > 1 << 24:   # torch.quantile input limit
        flat = flat[torch.randperm(flat.numel(), device=flat.device)[:1 << 24]]
    p10, p90 = torch.quantile(flat, torch.tensor([.1, .9], device=flat.device)).tolist()
    return dict(action_std_mean=sigma.mean().item(), action_std_p10=p10, action_std_p90=p90,
                action_clip_fraction=(actions.abs() > 1.).float().mean().item(),
                mean_saturation_fraction=(mean.abs() > 1.).float().mean().item())


def _action_metrics(mean, dones, mode):
    """Actor-mean metrics within a rollout; omit triples crossing an episode boundary."""
    action = mean.tanh() if mode == 'absolute' else mean.clamp(-1., 1.)
    saturated = action.abs() >= .99 if mode == 'absolute' else mean.abs() >= 1.
    delta = action[1:] - action[:-1]
    eligible = ~(dones[:-2].bool() | dones[1:-1].bool())
    flips = (delta[1:] * delta[:-1] < 0) & eligible
    return dict(action_saturation_fraction=saturated.float().mean().item(),
                delta_action_sign_flip_rate=(flips.sum() / (eligible.sum() * mean.shape[-1]).clamp(min=1)).item())


# learn() length when no iteration count is set: the loop runs until a signal or the GPU-hour budget ends it.
UNLIMITED = sys.maxsize


def _limits(budget, worlds=None, iterations=None):
    """The run's worlds and iterations (None = until stopped): CLI values, at most the rl-task budget."""
    worlds, iterations = worlds or budget['worlds'], iterations or budget['iterations']
    if worlds > budget['worlds'] or (None not in (iterations, budget['iterations']) and iterations > budget['iterations']):
        raise ValueError(f'worlds {worlds} / iterations {iterations} exceed the rl-task budget {budget}')
    return worlds, iterations


class _Budget(Exception):
    pass


class _Stop(Exception):
    pass


def free_device_memory():
    """Return the memory of objects dropped just before (a closed env and its runner) to the allocators: collect them,
    wait for the device so the Warp pool gets their asynchronous frees back, and empty torch's cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()   # device-wide: also completes the Warp pool's stream-ordered frees
        torch.cuda.empty_cache()


class _Capacity(Exception):
    """Raised at the first action of the iteration after a capacity growth was decided (Runner.ars_grow)."""


@contextmanager
def _stop_signals():
    def stop(signum, frame):
        raise _Stop()

    previous = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, stop)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _runner_class():
    from rsl_rl.runners import OnPolicyRunner

    class Runner(OnPolicyRunner):
        """OnPolicyRunner whose per-iteration log also writes the curve line and enforces the GPU-hour budget."""

        ars_bin_stages = None

        def __init__(self, env, train_cfg, **kwargs):
            from rsl_rl.runners import on_policy_runner
            from ars.app.learning.ppo.policy import HeteroscedasticActorCritic
            on_policy_runner.HeteroscedasticActorCritic = HeteroscedasticActorCritic   # rsl_rl resolves class_name by eval
            bounds, self.ars_return_clip = train_cfg.pop('bounds_loss_coef'), train_cfg.pop('return_clip')
            if getattr(env, 'joint_mode', None) == 'ee_delta' and not getattr(env, 'ee_clip', True):
                bounds = 0.   # unclipped ee_delta actions have no bound at 1
            train_cfg['policy'].update(min_action_std=train_cfg.pop('min_action_std'), max_action_std=train_cfg.pop('max_action_std'),
                                       bounds_loss_coef=bounds)
            super().__init__(env, train_cfg, **kwargs)
            self._ars_init()

        def _ars_init(self):
            # Extra checkpoint state (name -> object with state_dict / load_state_dict), e.g. a BC term; the capacity
            # trigger (set by train()); a pending growth decision raises _Capacity at the next action; the rollout guard
            # (ars.app.learning.ppo.guard: timeout bootstrap from the final state, divergence mask, optional return clip);
            # the update side (ars.app.learning.ppo.stability: LR bounds, split gradient clip, non-finite minibatch skip,
            # normaliser row reject); the BC term (train()).
            self.ars_state, self.ars_trigger, self.ars_grow, self.ars_bc = {}, None, None, None
            from ars.app.learning.ppo import guard, stability
            self.ars_stability = stability.install(self)
            self.ars_guard = guard.install(self, return_clip=self.ars_return_clip)
            act = self.alg.act

            def gated_act(*args, **kwargs):
                if self.ars_grow:
                    raise _Capacity(self.ars_grow)
                return act(*args, **kwargs)

            self.alg.act = gated_act

        def save(self, path, infos=None):
            """rsl_rl's checkpoint plus the reset-sampler state, the RNG states and the extra state (ars_state)."""
            sampler = getattr(self.env, 'sampler', None)
            extra = dict(ars_sampler=sampler.state_dict() if hasattr(sampler, 'state_dict') else None, ars_rng=_rng_state(self.env),
                         ars_state={k: v.state_dict() for k, v in getattr(self, 'ars_state', {}).items()})
            super().save(path, infos=dict(infos or {}, **extra))

        def log(self, locs, width=80, pad=35):
            # rsl_rl converts iteration ETA to a civil timestamp; sys.maxsize iterations overflow time_t.
            # For wall-time budgets, print the remaining budget. Open-ended runs have no iteration ETA.
            if locs.get('num_learning_iterations') == UNLIMITED:
                seconds = max(locs['collection_time'] + locs['learn_time'], 1e-6)
                remaining = (max(0., self.ars_gpu_hours * 3600 - (time.time() - self.ars_started))
                             if self.ars_gpu_hours is not None else 0.)
                locs = dict(locs, num_learning_iterations=locs['it'] - locs['start_iter'] + int(remaining / seconds))
            super().log(locs, width, pad)
            stats = self.env.pop_stats()
            capacity = self.env.pop_capacity() if getattr(self.env, 'capacity', None) else None   # MuJoCo-Warp envs
            if capacity is not None:
                stats['capacity'] = capacity
                if capacity['njmax'] is not None:
                    self.writer.add_scalar(tb_keys.diag('row_capacity'), capacity['njmax'], locs['it'])
                if self.ars_trigger is not None:
                    self.ars_grow = self.ars_trigger.update(capacity)
            stats.update(_action_metrics(self.alg.storage.mu, self.alg.storage.dones, self.env.joint_mode))
            it = locs['it']
            if self.ars_guard is not None:
                stats['guard'] = self.ars_guard.pop()
                for key in ('masked', 'clamped_returns'):
                    self.writer.add_scalar(tb_keys.diag(key.replace('masked', 'masked_transitions')), stats['guard'][key], it)
            stats['update'] = update = self.ars_stability.pop()
            update.update(_std_metrics(self.alg.storage.sigma, self.alg.storage.actions, self.alg.storage.mu))
            losses, self.alg.policy.bounds_losses = self.alg.policy.bounds_losses, []
            update['bounds_loss'] = sum(losses) / len(losses) if losses else None
            for key, name in (('skipped_update', 'skipped_update'), ('kl', 'kl'), ('grad_norm_actor', 'grad_norm_actor'),
                              ('grad_norm_critic', 'grad_norm_critic'), ('grad_norm_actor_scale', 'grad_clip_scale')):
                if update[key] is not None:
                    self.writer.add_scalar(tb_keys.diag(name), update[key], it)
            if self.ars_bc is not None and self.ars_bc.log:
                stats['bc'] = row = self.ars_bc.log[-1]
                self.writer.add_scalar('bc/weight', row['weight'], it)
                if row['bc_loss'] is not None:
                    self.writer.add_scalar('bc/loss', row['bc_loss'], it)
            reward = statistics.mean(locs['rewbuffer']) if len(locs['rewbuffer']) else None
            length = statistics.mean(locs['lenbuffer']) if len(locs['lenbuffer']) else None
            elapsed = time.time() - self.ars_started
            line = dict(iteration=it, mean_reward=reward, mean_episode_length=length, **stats,
                        collection_s=locs['collection_time'], learn_s=locs['learn_time'],
                        env_steps_per_s=self.num_steps_per_env * self.env.num_envs / max(locs['collection_time'], 1e-9),
                        elapsed_s=elapsed, sampler=self.env.sampler.stats() if it % self.ars_sampler_every == 0 else None)
            for outcome in ('success', 'abnormal', 'timeout'):
                self.writer.add_scalar(tb_keys.outcome_rate(outcome), stats[outcome + '_rate'], it)
            self.writer.add_scalar(tb_keys.EXPLOIT_STEPS, stats['exploit_steps'], it)
            if stats['earliest_bin_success'] is not None:
                self.writer.add_scalar(tb_keys.TRAIN_EARLIEST, stats['earliest_bin_success'], it)
            for key, value in tb_keys.curve_strata_scalars(line, self.ars_bin_stages).items():
                self.writer.add_scalar(key, value, it)
            for key, value in tb_keys.sampler_scalars(line['sampler']).items():
                self.writer.add_scalar(key, value, it)
            self.ars_curves.write(json.dumps(line) + '\n')
            self.ars_curves.flush()
            self.ars_last = line
            self._ars_jsonl(it, line)
            if self.ars_gpu_hours is not None and elapsed / 3600 > self.ars_gpu_hours:
                raise _Budget()

        def _ars_jsonl(self, it, line):
            """guard.jsonl (env task.statistics plus the guard, update and capacity counters of the iteration),
            grad_norms.jsonl and bc.jsonl in the rsl_rl directory."""
            update = line.get('update') or {}
            statistics = getattr(self.env, 'statistics', None)
            if statistics is not None:
                s, guard, cap = statistics.pop(), line.get('guard') or {}, line.get('capacity') or {}
                row = dict(iteration=it, **{k: s[k] for k in ('diverged_worlds', 'abnormal_speed', 'reflagged', 'drop_events',
                                                              'dropped_episodes', 'finished_episodes', 'dropped_rate')},
                           skipped_update=update.get('skipped_update', 0), masked_transitions=guard.get('masked', 0),
                           clamped_returns=guard.get('clamped_returns', 0), obs_rows_rejected=update.get('obs_rows_rejected', 0),
                           timeouts_bootstrapped=guard.get('timeouts_bootstrapped', 0),
                           final_value_fallback=guard.get('final_value_fallback', 0),
                           **{k: s[k] for k in ('max_robot_qd', 'max_object_qd', 'max_body_speed', 'max_arm_speed_over_limit')},
                           max_world_contacts=cap.get('max_world_contacts'), max_mean_contacts=cap.get('max_mean_contacts'),
                           max_world_rows=cap.get('max_world_rows'), row_capacity=cap.get('njmax'), contact_capacity=cap.get('nconmax'),
                           overflow_world_steps=cap.get('row_overflow_steps', 0) + cap.get('contact_overflow_steps', 0)
                           + cap.get('other_overflow_steps', 0), top_dofs=s['top_dofs'], flagged_min_overshoot=s['flagged_min_overshoot'])
                for key in ('diverged_worlds', 'max_robot_qd', 'max_object_qd'):
                    self.writer.add_scalar(tb_keys.diag(key), row[key], it)
                # a drop is a statistic, never an episode end (RL-SETTINGS 2): dropped episodes / finished episodes
                self.writer.add_scalar(tb_keys.outcome_rate('dropped'), row['dropped_rate'], it)
                with open(Path(self.log_dir) / 'guard.jsonl', 'a') as f:
                    f.write(json.dumps(row) + '\n')
                if any(row[k] for k in ('diverged_worlds', 'skipped_update', 'masked_transitions', 'clamped_returns', 'reflagged',
                                        'overflow_world_steps')):
                    print('[guard]', json.dumps(row), flush=True)
            if update.get('grad_norm_total') is not None:   # per-iteration means (ppo.stability)
                with open(Path(self.log_dir) / 'grad_norms.jsonl', 'a') as f:
                    f.write(json.dumps({'iteration': it, **{k[len('grad_norm_'):]: v for k, v in update.items() if k.startswith('grad_norm_')},
                                        'clip_scale': update['grad_norm_actor_scale'], 'lr': update['lr']}) + '\n')
            if self.ars_bc is not None and self.ars_bc.log:
                with open(Path(self.log_dir) / 'bc.jsonl', 'a') as f:
                    f.write(json.dumps(self.ars_bc.log[-1]) + '\n')

    return Runner


# Set while a runner is built to load a checkpoint (capacity rebuild, resume): constructors may skip one-off work whose
# result the checkpoint replaces (e.g. BC pretraining). restoring() returns the checkpoint path or None.
_RESTORING = []


def restoring():
    return _RESTORING[-1] if _RESTORING else None


def _rng_state(env):
    """Torch (CPU, CUDA) and env generator states (randomization, fixed-body poses) for a checkpoint."""
    out = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    for name in ('randomization', 'fixed_pose'):
        generator = getattr(getattr(env, name, None), 'generator', None)
        if generator is not None:
            out[name] = generator.get_state()
    return out


def _set_rng_state(env, state):
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['cuda'].cpu())
    for name in ('randomization', 'fixed_pose'):
        generator = getattr(getattr(env, name, None), 'generator', None)
        if generator is not None and name in state:
            generator.set_state(state[name].cpu())


def state_digest(obj):
    """sha256 over the tensors and numbers of a (nested) state, in key order."""
    import hashlib
    h = hashlib.sha256()

    def walk(x):
        if isinstance(x, torch.Tensor):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        else:
            h.update(repr(x).encode())

    walk(obj)
    return h.hexdigest()


def restore(runner, path, *, rng=True):
    """Load a checkpoint written by Runner.save into a freshly built runner: policy (incl. std head), optimizer moments
    and its learning rate, observation normalisers, reset-sampler state, extra state (runner.ars_state, e.g. the BC
    term), RNG states (``rng``); the next iteration is the checkpoint's + 1. Returns the restore record with the sha256
    of every restored part in the file and in the runner; a mismatch raises."""
    ck = torch.load(path, weights_only=False, map_location=runner.device)
    runner.load(str(path))
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']   # rsl_rl keeps the adaptive rate only there
    runner.current_learning_iteration = int(ck['iter']) + 1
    infos = ck.get('infos') or {}
    sampler = getattr(runner.env, 'sampler', None)
    if infos.get('ars_sampler') is not None and sampler is not None:
        sampler.load_state_dict(infos['ars_sampler'])
    for name, state in (infos.get('ars_state') or {}).items():
        if name in runner.ars_state:
            runner.ars_state[name].load_state_dict(state)
    if rng and infos.get('ars_rng') is not None:
        _set_rng_state(runner.env, infos['ars_rng'])
    pairs = {'policy': (ck['model_state_dict'], runner.alg.policy.state_dict()),
             'optimizer': (ck['optimizer_state_dict'], runner.alg.optimizer.state_dict())}
    if runner.empirical_normalization:
        pairs['obs_normalizer'] = (ck['obs_norm_state_dict'], runner.obs_normalizer.state_dict())
        pairs['privileged_obs_normalizer'] = (ck['privileged_obs_norm_state_dict'], runner.privileged_obs_normalizer.state_dict())
    if infos.get('ars_sampler') is not None and sampler is not None:
        pairs['sampler'] = ({k: v for k, v in infos['ars_sampler'].items() if k != 'generator'},
                            {k: v for k, v in sampler.state_dict().items() if k != 'generator' and k in infos['ars_sampler']})
    for name in (infos.get('ars_state') or {}):
        if name in runner.ars_state:
            pairs[name] = (infos['ars_state'][name], runner.ars_state[name].state_dict())
    check = {k: dict(checkpoint=state_digest(a), loaded=state_digest(b)) for k, (a, b) in pairs.items()}
    for v in check.values():
        v['match'] = v['checkpoint'] == v['loaded']
    record = dict(checkpoint=str(path), checkpoint_iteration=int(ck['iter']), first_iteration=runner.current_learning_iteration,
                  learning_rate=runner.alg.learning_rate, sampler_restored=infos.get('ars_sampler') is not None,
                  extra_state=sorted(n for n in (infos.get('ars_state') or {}) if n in runner.ars_state),
                  state_sha256=check, all_match=all(v['match'] for v in check.values()))
    if not record['all_match']:
        raise RuntimeError(f'restore: restored state differs from the checkpoint: {check}')
    return record


def train(task, task_document, spec, reset_set_path, context, *, device, worlds=None, iterations=None, seed=0,
          use_cuda_graph=True, sampler_every=10, capacity=None, resume=None, bc=None, backend_factory=None):
    """Train one policy; returns the summary (also written to ``summary.json``).

    ``capacity`` (ars.app.learning.ppo.capacity.Options or its dict; default mode 'auto') sizes the MuJoCo-Warp buffers:
    a launch probe chooses njmax, and when the trigger fires the run saves a checkpoint, rebuilds the env with the
    grown capacity in this process, restores every trainer state (restore) and continues in the same run directory
    and TensorBoard tree. ``<run>/capacity.json`` and the summary's ``capacity`` record every decision.
    ``resume`` (a checkpoint written by Runner.save) restores the first runner from it (``<run>/resume.json``).
    ``bc`` ({'dataset': <npz>, 'config': <dict or None>}, ars.app.learning.ppo.bc): BC warm start of the first runner
    (actor pretraining, ``<run>/bc_init.pt``, ``bc.json``) and the annealed BC term on every runner; a runner that
    loads a checkpoint (capacity rebuild, resume) skips the pretraining and takes the term's schedule from it.
    """
    from ars.app.learning.ppo import capacity as auto
    from ars.world.physics.core import assembly
    if not str(device).startswith('cuda'):
        raise ValueError('training runs on a CUDA device (multi-world MuJoCo-Warp)')
    options = auto.Options.parse(capacity)
    reset_set = ResetSet(reset_set_path, device)
    rl = rl_task(task_document, spec, reset_set.sha256)
    budget = rl['method']['budget']
    worlds, iterations = _limits(budget, worlds, iterations)
    cfg = _merge(DEFAULT_PPO, rl['method']['config'])
    cfg['seed'] = seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out = Path(context.path)
    context.write('rl_task.json', rl)
    started = time.time()
    if backend_factory is not None and options.mode != 'fixed':
        raise ValueError('custom backend factories require fixed capacities')

    def build(n):
        backend = backend_factory(worlds=n, device=device, use_cuda_graph=use_cuda_graph) if backend_factory else None
        return RLEnv(task, rl, reset_set, worlds=n, device=device, cache=context.cache, backend=backend,
                     gamma=cfg['algorithm']['gamma'], seed=seed, use_cuda_graph=use_cuda_graph)
    record = auto.Record(out / 'capacity.json', options)
    njmax, nconmax, probe = auto.launch_capacity(build, options, worlds)
    record.doc['probe'] = probe
    if probe is not None:
        print('[capacity] launch probe:', json.dumps({k: v for k, v in probe.items() if k != 'phases'}), flush=True)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)   # the probe does not shift the run's draws
    with assembly.capacity_override(njmax=njmax, nconmax=nconmax):
        env = build(worlds)
    summary = dict(status='INCOMPLETE', rl_task_sha256=None, reset_set_sha256=reset_set.sha256, worlds=worlds, seed=seed,
                   iterations_requested=iterations, ppo=cfg, observation_width=env.num_obs, actions=env.num_actions)
    trigger = auto.Trigger(options.consecutive, options.rate) if options.mode != 'fixed' else None

    def note_capacity():
        record.doc.update(njmax=env.capacity['njmax'], nconmax=env.capacity['nconmax'],
                          bounds=dict(njmax=env.capacity['njmax_bound'], nconmax=env.capacity['nconmax_bound']))
        record.write()
        summary['capacity'] = record.doc
        print(f'[capacity] per world: njmax {env.capacity["njmax"]} (bound {env.capacity["njmax_bound"]}), nconmax '
              f'{env.capacity["nconmax"]} (bound {env.capacity["nconmax_bound"]}), worlds {worlds}', flush=True)

    runner = None
    try:
        summary['rl_task_sha256'] = rl_task_sha256(rl)
        # Arm joint speed limits behind the abnormal 2x test (None: undeclared by the model, the test is inactive).
        summary.update(velocity_limits=env.velocity_limits, velocity_limits_declared=any(v is not None for v in env.velocity_limits.values()),
                       workspace=env.workspace)
        note_capacity()
        checkpoint = Path(resume) if resume is not None else None
        with (out / 'curves.jsonl').open('w', encoding='utf-8') as curves:
            while True:
                if checkpoint is not None:
                    _RESTORING.append(checkpoint)
                try:
                    runner = _runner_class()(env, copy.deepcopy(cfg), log_dir=str(out / 'rsl_rl'), device=device)
                finally:
                    if checkpoint is not None:
                        _RESTORING.pop()
                runner.ars_started, runner.ars_gpu_hours, runner.ars_sampler_every, runner.ars_last = started, budget['gpu_hours'], sampler_every, None
                runner.ars_curves, runner.ars_trigger = curves, trigger
                runner.ars_bin_stages = (rl['task'].get('statistics') or {}).get('stages')
                if bc is not None:
                    from ars.app.learning.ppo import bc as bc_term
                    runner.ars_bc = runner.ars_state['bc'] = bc_term.install(
                        runner, bc['dataset'], bc.get('config'), out=out, pretrain_actor=checkpoint is None)
                if checkpoint is not None:
                    restored = restore(runner, checkpoint)
                    brief = {k: v for k, v in restored.items() if k != 'state_sha256'}
                    if record.doc['resizes']:
                        record.doc['resizes'][-1]['restore'] = brief
                    else:
                        record.doc['resume'] = brief
                        context.write('resume.json', restored)
                    record.write()
                    print('[restore]', json.dumps(brief), flush=True)
                first = runner.current_learning_iteration
                resize_to = None
                try:
                    with _stop_signals():
                        runner.learn(num_learning_iterations=UNLIMITED if iterations is None else iterations - first)
                    summary['status'] = 'COMPLETE'
                    break
                except (_Budget, _Stop) as stop:
                    runner.save(str(out / 'rsl_rl' / f'model_{runner.current_learning_iteration}.pt'))
                    summary['status'] = 'STOPPED' if isinstance(stop, _Stop) else 'BUDGET'
                    break
                except _Capacity as grown:
                    it = runner.current_learning_iteration
                    checkpoint = out / 'rsl_rl' / f'model_{it}.pt'
                    runner.save(str(checkpoint))
                    old = dict(njmax=env.capacity['njmax'], nconmax=env.capacity['nconmax'])
                    new = dict(old)
                    for kind, reason in grown.args[0].items():
                        key = auto.KINDS[kind][0]
                        new[key] = auto.grow(old[key], factor=options.factor, bound=env.capacity[key + '_bound'])
                    counts = runner.ars_last.get('capacity')
                    trigger.reset(grown.args[0])
                    resize = dict(iteration=it, old=old, new=new, reasons=grown.args[0], counts=counts,
                                  elapsed_s=time.time() - started, checkpoint=str(checkpoint))
                    record.doc['resizes'].append(resize)
                    record.write()
                    print('[capacity] resize', json.dumps(resize), flush=True)
                    resize_to = new
                # The rebuild runs after the except block: until it ends, the exception's traceback holds the frames of
                # runner.learn and the env step, so the old runner and env (and all their device memory) stay alive.
                if runner.writer is not None:
                    runner.writer.close()
                env.close()
                runner = env = None
                free_device_memory()
                with assembly.capacity_override(njmax=resize_to['njmax'], nconmax=resize_to['nconmax']):
                    env = build(worlds)
                note_capacity()
        elapsed = time.time() - started
        summary.update(iterations=runner.current_learning_iteration + 1, elapsed_s=elapsed, gpu_hours=elapsed / 3600,
                       last=runner.ars_last, sampler=env.sampler.stats(), diagnostics=None if env.execution is None else env.execution.diagnostics())
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        context.write('summary.json', summary)
        if env is not None:
            env.close()
    return summary
