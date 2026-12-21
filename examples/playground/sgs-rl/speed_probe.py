"""Speed probe of an SGS RL example: steps per second of the real training env (RLEnv with the spec's task.statistics) and where the time goes.

    python speed_probe.py <task.json> --spec <rl-spec.json> --reset-set <reset_set.json>
        --cache <dir> [--worlds 2048] [--steps 100] [--warmup 20] [--actions zero|random] [--action-scale 0.3]
        [--device cuda:0] [--no-graph] [--no-detail] [--geoms thread,pad] [--tau 0.6-1.0]

Names no robot, object or task: everything comes from the task, the rl-spec and the reset set. Prints one JSON line.

Timed pass: `--steps` policy steps after `--warmup` (kernel compilation, graph capture), the device synchronised only at
both ends. policy_steps_per_s counts worlds x policy steps (what PPO collects), physics_substeps_per_s worlds x policy
steps x decimation x scene substeps. Actions: zero (hold the reset pose; contacts stay as the reset set has them) or
uniform random in +-action-scale. `--tau a-b` starts every episode from the reset rows whose trajectory time tau lies in [a, b] only
(the cost of one stage of the task); the default is the env's own sampler.

Detail pass (same number of steps again, skipped with --no-detail): every stage of RLEnv.step is timed with a device
synchronisation around it (stage_ms, per policy step; the sum is a little above the timed pass), and after every policy
step the solver is read: contacts and constraint rows per world, solver iterations of the last substep against the cap,
pool sizes, and contacts by the kinds of the two bodies (robot / free / static). `--geoms a,b` also counts the contacts
that touch a geom whose name contains a or b.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from ars.app.learning.ppo import runner as ppo
from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
from ars.base.contracts.validate import read_json
from ars.base.tasks.definition import load_task


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("task", type=Path)
ap.add_argument("--spec", type=Path, required=True)
ap.add_argument("--reset-set", type=Path, required=True)
ap.add_argument("--cache", type=Path, required=True)
ap.add_argument("--worlds", type=int, default=2048)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--actions", choices=("zero", "random"), default="zero")
ap.add_argument("--action-scale", type=float, default=.3)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--no-graph", action="store_true", help="run physics and the reward/observation blocks without CUDA graphs")
ap.add_argument("--no-detail", action="store_true")
ap.add_argument("--geoms", default="", help="comma list of geom name fragments to count contacts for")
ap.add_argument("--tau", default="", help="trajectory time range to reset from, e.g. 0-0.2 or 0.6-1 (default: the env sampler)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
task = load_task(args.task)
reset_set = ResetSet(args.reset_set, args.device)
rl = ppo.rl_task(read_json(args.task), read_json(args.spec), reset_set.sha256)
cfg = ppo._merge(ppo.DEFAULT_PPO, rl["method"]["config"])
started = time.perf_counter()
env = RLEnv(task, rl, reset_set, worlds=args.worlds, device=args.device, cache=str(args.cache),
            gamma=cfg["algorithm"]["gamma"], seed=args.seed, use_cuda_graph=not args.no_graph)
build_s = time.perf_counter() - started
e = env.execution
W, device = env.num_envs, e.model.device


if args.tau:
    low, _, high = args.tau.partition("-")
    low, high = float(low), float(high or low)
    rows = torch.tensor([i for i, r in enumerate(reset_set.manifest["index"]) if low <= r["provenance"].get("tau", -1.) <= high],
                        device=env.device)
    if not len(rows):
        raise SystemExit(f"no reset rows at tau {args.tau}")
    env.sampler.sample = lambda n: rows[torch.randint(len(rows), (n,), device=env.device)]
    env.sampler.sample_where = lambda mask: rows[torch.randint(len(rows), (W,), device=env.device)]
    env.reset()


def sync():
    wp.synchronize_device(device)
    torch.cuda.synchronize(env.device)


def action():
    a = torch.zeros((W, env.num_actions), device=env.device)
    return a if args.actions == "zero" else a.uniform_(-args.action_scale, args.action_scale)


def run(steps):
    sync()
    t = time.perf_counter()
    for _ in range(steps):
        env.step(action())
    sync()
    return time.perf_counter() - t


warm_s = run(args.warmup)
env.pop_stats()
wall = run(args.steps)
stats = env.pop_stats()
substeps = env.decimation * e.config.substeps
out = dict(task=task.name if hasattr(task, "name") else str(args.task), worlds=W, steps=args.steps, actions=args.actions,
           tau=args.tau or None, cuda_graph=not args.no_graph, gpu=torch.cuda.get_device_name(env.device), decimation=env.decimation,
           scene_substeps=e.config.substeps, control_hz=env.control_hz, build_s=round(build_s, 1), warmup_s=round(warm_s, 1),
           wall_s=round(wall, 3), ms_per_policy_step=round(1e3 * wall / args.steps, 2),
           policy_steps_per_s=round(W * args.steps / wall), physics_substeps_per_s=round(W * args.steps * substeps / wall),
           episodes=stats["episodes"], success_rate=stats["success_rate"], abnormal_rate=stats["abnormal_rate"],
           truncated_overflow=stats["truncated_overflow"], solver_iteration_cap_steps=stats["solver_iteration_cap_steps"],
           gpu_mem_mib=round(torch.cuda.mem_get_info(env.device)[1] / 2 ** 20 - torch.cuda.mem_get_info(env.device)[0] / 2 ** 20))

if not args.no_detail:
    stage = {}

    def timed(name, call):
        def wrapper(*a, **k):
            sync()
            t = time.perf_counter()
            result = call(*a, **k)
            sync()
            stage[name] = stage.get(name, 0.) + time.perf_counter() - t
            return result
        return wrapper

    run_block = env._run
    env._joint_target = timed("action_target", env._joint_target)
    e.set_controls = timed("set_controls", e.set_controls)
    e.step = timed("physics", e.step)
    e.health_tensors = timed("health", e.health_tensors)
    env._run = lambda name, block, view: timed(f"block_{name}", run_block)(name, block, view)
    env.sampler.record_where = timed("sampler_record", env.sampler.record_where)
    env._reset_where = timed("reset_where", env._reset_where)

    mjw, mjm, model = getattr(e, "_mjw", None), getattr(e.solver, "mjw_model", None), getattr(e.solver, "mj_model", None)
    series = {k: [] for k in ("nacon", "nefc_mean", "nefc_max", "niter_mean", "niter_max", "ncollision")}
    kinds, named = {}, {f: [] for f in filter(None, args.geoms.split(","))}
    if mjw is not None:
        import mujoco
        ngeom = model.ngeom
        moving = np.zeros(model.nbody, bool)
        for b in range(1, model.nbody):
            moving[b] = model.body_dofnum[b] > 0 or moving[model.body_parentid[b]]
        root = np.arange(model.nbody)       # robot: every body of a kinematic tree that has an actuated joint
        for b in range(1, model.nbody):
            root[b] = b if model.body_parentid[b] == 0 else root[model.body_parentid[b]]
        driven = {root[model.jnt_bodyid[j]] for t, j in zip(model.actuator_trntype, model.actuator_trnid[:, 0]) if t == mujoco.mjtTrn.mjTRN_JOINT}
        kind = np.array(["robot" if root[b] in driven else "free" if moving[b] else "static" for b in range(model.nbody)])
        geom_kind = kind[model.geom_bodyid]
        geom_name = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(ngeom)]
        match = {f: np.array([f in n for n in geom_name]) for f in named}
    sync()
    t = time.perf_counter()
    for _ in range(args.steps):
        env.step(action())
        if mjw is None:
            continue
        sync()
        nacon = int(mjw.nacon.numpy()[0])
        nefc, niter = mjw.nefc.numpy(), mjw.solver_niter.numpy()
        series["nacon"].append(nacon / W)
        series["nefc_mean"].append(float(nefc.mean())); series["nefc_max"].append(int(nefc.max()))
        series["niter_mean"].append(float(niter.mean())); series["niter_max"].append(int(niter.max()))
        if getattr(mjw, "ncollision", None) is not None:
            series["ncollision"].append(int(mjw.ncollision.numpy()[0]) / W)
        geoms = mjw.contact.geom.numpy()[:nacon] % ngeom
        pair = np.sort(np.stack((geom_kind[geoms[:, 0]], geom_kind[geoms[:, 1]]), 1), 1)
        for key, count in zip(*np.unique(pair, axis=0, return_counts=True)):
            kinds.setdefault("-".join(key), []).append(count / W)
        for f, mask in match.items():
            named[f].append(float((mask[geoms[:, 0]] | mask[geoms[:, 1]]).sum()) / W)
    sync()
    detail_wall = time.perf_counter() - t
    mean = lambda v: round(float(np.sum(v)) / args.steps, 2)
    out["stage_ms"] = {k: round(1e3 * v / args.steps, 2) for k, v in sorted(stage.items(), key=lambda kv: -kv[1])}
    out["stage_ms"]["total_with_sync_and_readback"] = round(1e3 * detail_wall / args.steps, 2)
    if mjw is not None:
        out["solver"] = dict(
            contacts_per_world_mean=mean(series["nacon"]), contacts_per_world_peak_step=round(max(series["nacon"]), 2),
            broadphase_pairs_per_world_mean=mean(series["ncollision"]) if series["ncollision"] else None,
            contact_pool_per_world=int(mjw.naconmax) // W, contact_pool_peak_fill=round(max(series["nacon"]) * W / int(mjw.naconmax), 3),
            rows_per_world_mean=mean(series["nefc_mean"]), rows_per_world_max=int(max(series["nefc_max"])), rows_capacity=int(mjw.njmax),
            iterations_mean=mean(series["niter_mean"]), iterations_max=int(max(series["niter_max"])), iterations_cap=int(mjm.opt.iterations),
            geoms=int(ngeom), colliding_geoms=int(((model.geom_contype != 0) | (model.geom_conaffinity != 0)).sum()),
            geom_pairs_static=int(mjm.nxn_geom_pair.shape[0]) if hasattr(mjm, "nxn_geom_pair") else None,
            contacts_by_body_kinds={k: mean(v) for k, v in sorted(kinds.items())},
            contacts_touching={k: mean(v) for k, v in named.items()})
print(json.dumps(out), flush=True)
env.close()
