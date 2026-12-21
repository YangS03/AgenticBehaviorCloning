"""Dynamic trajectory rows checked many at a time (reset_sets.build with `batch`, `ars resets build --batch-device`):
the candidates are made one by one on the builder as before (trajectory_rows.dynamic_row: the expert state, its jitter
or recovery perturbation, the IK), and their checks (trajectory_rows.validate_dynamic: finite, initial penetration <=
PENETRATION_M, instant Goal not satisfied, check_steps control steps with body speeds under the limits) run for a whole
batch at once as the worlds of one multi-world execution on the GPU (MJWarp), the RL env's reset path
(WorldExecution.reset with caller rows; under spec.fixed_body_pose each world's board is first moved to its row's
recorded offset, root_pose.FixedBodyPose). The grasp-offset hold check (perturbations.still_held) runs on the same
worlds for the rows that passed: their hold-probe rows (perturbations.hold_probe, made with the candidate) step
`hold_s`, and perturbations.held_after judges the body poses. With build workers, the candidates of a round run on the
workers of a reset_pool.Pool. Other families and rest rows run as in a build without `batch`.

Rounds: a window of at most `worlds` unfinished quotas, in build order, makes one attempt each per round (attempt k of
a quota is its k-th, seed [seed, 99, trajectory, frame, k, rung], as in every build); a rejected candidate is retried
in the next round, and finished quotas are handed to the build in order and replaced from the plan, so rows reach the
journal as the build goes. The candidates are those of a CPU build; only the checks run on the other device, where
MJWarp (float32, its own contact set) may decide a borderline candidate differently.
"""
import numpy as np
import torch

from ars.base.contracts.learning.reset_set import COLUMNS


# Penetration query capacities per world (doubled whenever a query overflows them; Newton's automatic estimate needs
# about 45 MB per world for the YAM gear meshes, 5.6 GB at 128 worlds).
CONTACTS_PER_WORLD, TRIANGLE_PAIRS_PER_WORLD = 2048, 8192


class RowChecks:
    """validate_dynamic for many rows: `worlds` worlds of the builder's scene on `device`."""

    def __init__(self, builder, worlds, device, cache):
        self.builder, self.worlds, self.device, self.cache = builder, int(worlds), torch.device(device), cache
        self.capacity = dict(contacts_per_world=CONTACTS_PER_WORLD, triangle_pairs_per_world=TRIANGLE_PAIRS_PER_WORLD)
        self.solver_capacity = {}
        self.compile()

    def compile(self):
        """The worlds, with the scene's MuJoCo-Warp capacities or the raised ones (self.solver_capacity)."""
        import dataclasses
        from ars.app.learning.init_state.reset_sets import instant
        from ars.app.learning.speed import learning_speed
        from ars.app.learning.tasks.goal.rewards import GoalProgram
        from ars.world.scene.compiler import compile_scene
        scene = dataclasses.replace(self.builder.task.scene, **self.solver_capacity)
        # CUDA graphs: the hold check's 20 control steps take 2.1 s without them at 128 worlds (kernel launches),
        # 0.09 s with them
        self.e = learning_speed(compile_scene(scene, device=str(self.device), cache=self.cache,
                                              use_cuda_graph=self.device.type == 'cuda', num_worlds=self.worlds))
        self.pipeline()
        self.pose = None   # spec.fixed_body_pose: every world's board goes to its row's recorded offset, as in RL
        if self.builder.board is not None:
            from ars.app.learning.init_state.root_pose import FixedBodyPose
            self.pose = FixedBodyPose([{'carry': [], **entry} for entry in self.builder.board.entries], self.e, seed=0,
                                      device=self.device)
        self.program = GoalProgram(instant(self.builder.task.goal), self.e.snapshots()[0], self.worlds, self.device)

    def grow(self, health):
        """Double the per-world contact and constraint capacities (from the overflowing step's `health`) after an
        overflow (the worlds share one contact pool sized for the mean load, which a batch of deeply penetrating
        candidates exceeds) and recompile."""
        import sys
        self.solver_capacity = dict(mujoco_nconmax=2 * int(health['contact_capacity'][0]) // self.worlds,
                                    mujoco_njmax=2 * int(health['constraint_capacity'][0]))
        print(f'resets: MuJoCo-Warp capacity overflow in a batch; recompiled with {self.solver_capacity} and checked again',
              file=sys.stderr, flush=True)
        self.e.close()
        self.compile()

    def pipeline(self):
        from ars.world.physics.probes.inspection import penetration_pipeline
        self.collision = penetration_pipeline(self.e, **self.capacity)

    def penetration(self, state):
        """world_penetration with capacities that grow until no contact is lost."""
        import sys
        from ars.world.physics.probes.inspection import CapacityError, world_penetration
        while True:
            try:
                return world_penetration(self.e, state, self.collision)
            except CapacityError as exc:
                self.capacity = {name: 2 * value for name, value in self.capacity.items()}
                print(f'resets: {exc}; per-world capacities raised to {self.capacity}', file=sys.stderr, flush=True)
                self.pipeline()

    def initial(self, rows):
        out, start = {}, 0
        for column, field, size in COLUMNS:
            width = self.builder.layout.width(column)
            block = rows[:, start:start + width]; start += width
            shape = (len(rows), getattr(self.builder.layout, field)) + ((size,) if size > 1 else ())
            out[column] = torch.as_tensor(block.reshape(shape), dtype=torch.float32, device=self.device)
        return out

    def place_board(self, offsets=None):
        """Before a reset: the board of world k at offsets[k] ((n, entries, 3): dx, dy, yaw_rad), the others nominal."""
        if self.pose is None:
            return
        self.pose.offset.zero_()
        if offsets is not None and len(offsets):
            self.pose.offset[:len(offsets)] = torch.as_tensor(np.asarray(offsets), dtype=torch.float32, device=self.device)
        self.pose._write()

    def __call__(self, rows, params, after=False, offsets=None):
        """[(reason or None, measures)] per row (rows: (n, width) float32), in validate_dynamic's order of checks;
        with `after`, also the body_q of every world after the check steps (for comparisons). A batch that overflows
        the MuJoCo-Warp capacities is checked again with larger ones, so no candidate is rejected for the batch."""
        results, states = [], []
        for start in range(0, len(rows), self.worlds):
            chunk = np.asarray(rows[start:start + self.worlds], np.float32)
            board = () if offsets is None else (offsets[start:start + self.worlds],)
            while isinstance(checked := self.chunk(chunk, params, *board), dict):
                self.grow(checked)
            results += checked[0]
            states.append(checked[1])
        return (results, np.concatenate(states) if states else None) if after else results

    def chunk(self, chunk, params, offsets=None):
        from ars.app.learning.init_state.reset_sets import PENETRATION_M
        n = len(chunk)
        padded = np.concatenate([chunk, np.repeat(chunk[:1], self.worlds - n, 0)]) if n < self.worlds else chunk.copy()
        finite = np.isfinite(chunk).all(1)
        padded[~np.isfinite(padded).all(1)] = padded[np.isfinite(padded).all(1)][0] if finite.any() else 0.
        self.place_board(offsets)
        self.e.reset(list(range(self.worlds)), initial=self.initial(padded))
        with self.e.read_state() as state:
            depth = self.penetration(state)[:n]
        view = self.e.observe_tensors()
        self.program.reset()
        zero = torch.zeros(self.worlds, dtype=torch.float64, device=self.device)
        goal = self.program(view['body_q'], view['joint_q'], zero, view['joint_qd']).success[:n].cpu().numpy()
        self.e.health_signals()
        self.e.step(params['check_steps'])
        view = self.e.observe_tensors()
        health = self.e.health_signals()
        if np.any(health['overflow_bits']):
            return health
        body_q = view['body_q'][:n].double().cpu().numpy()
        body_qd = view['body_qd'][:n].double().cpu().numpy()
        results = []
        for k in range(n):
            speed = float(np.linalg.norm(body_qd[k][:, :3], axis=1).max(initial=0.))
            spin = float(np.linalg.norm(body_qd[k][:, 3:], axis=1).max(initial=0.))
            if not finite[k] or np.isnan(depth[k]):
                results.append(('nonfinite' if not finite[k] else 'fault', {}))
            elif depth[k] > PENETRATION_M:
                results.append(('penetration', dict(penetration_m=float(depth[k]))))
            elif goal[k]:
                results.append(('goal_satisfied', {}))
            elif health['nonfinite'][k] or not (np.isfinite(body_q[k]).all() and np.isfinite(body_qd[k]).all()):
                results.append(('nonfinite', {}))
            elif speed > params['max_speed_m_s'] or spin > params['max_angular_speed_rad_s']:
                results.append(('exploded', dict(speed_m_s=speed, angular_speed_rad_s=spin)))
            else:
                results.append((None, dict(penetration_m=float(depth[k]), speed_m_s=speed, angular_speed_rad_s=spin)))
        return results, body_q

    def hold(self, rows, steps):
        """body_q (n, bodies, 7) of every row before and after `steps` control steps, and whether each world stayed
        finite (perturbations.still_held on the worlds)."""
        before, after, finite = [], [], []
        for start in range(0, len(rows), self.worlds):
            chunk = np.asarray(rows[start:start + self.worlds], np.float32)
            n = len(chunk)
            padded = np.concatenate([chunk, np.repeat(chunk[:1], self.worlds - n, 0)])
            self.place_board()   # hold probes are rows that hold an object: nominal board (Builder.board_pin)
            while True:
                self.e.reset(list(range(self.worlds)), initial=self.initial(padded))
                first = self.e.observe_tensors()['body_q'][:n].double().cpu().numpy()
                self.e.health_signals()
                self.e.step(steps)
                health = self.e.health_signals()
                if not np.any(health['overflow_bits']):
                    break
                self.grow(health)
            last = self.e.observe_tensors()['body_q'][:n].double().cpu().numpy()
            before.append(first); after.append(last)
            finite.append(~np.asarray(health['nonfinite'][:n], bool) & np.isfinite(last).all((1, 2)))
        return np.concatenate(before), np.concatenate(after), np.concatenate(finite)

    def close(self):
        self.e.close()


def candidate(builder, current, key, attempt):
    """Attempt `attempt` of quota `key` before its checks: (outcome, (row, perturbation, held, rung, probe) or None
    when the candidate failed already, e.g. its IK); on the build's builder or on a pool worker's. A grasp offset
    (rung > 0 in grasp space) also gets its hold-probe row (perturbations.hold_probe), or the (reason, measure) of its
    rejection (IK), which counts only when the row passes its checks (as in the serial build)."""
    from ars.app.learning.init_state import perturbations, trajectory_rows
    from ars.app.learning.init_state.reset_sets import Rejected
    _, params, sources = current
    index, source = sources.sample(key, attempt)
    out = dict(attempt=attempt, seed=source['seed'], sample=index, t_s=source['t_s'], provenance=source['provenance'])
    try:
        row, perturbation = trajectory_rows.dynamic_row(builder, params, source['rng'], source)
    except Rejected as exc:
        out.update(reason=str(exc), measure=exc.measure)
        return out, None
    probe, rung = None, source.get('rung', 0)
    if rung > 0 and perturbation['space'] == 'grasp':
        try:
            probe = perturbations.hold_probe(builder, row, params['perturb']['tcp_floor_m'])
        except Rejected as exc:
            probe = (str(exc), exc.measure)
        except FloatingPointError:
            probe = ('nonfinite', {})
        except RuntimeError:
            probe = ('fault', {})
    return out, (row, perturbation, source.get('held'), rung, probe)


class Batched:
    """reset_sets.build runner (as _Serial / reset_pool.Pool) for `batch` {device, worlds}: see the module docstring.
    `skip` (set by the build) holds the quotas a resumed build replays from its journal. With a reset_pool.Pool (`pool`,
    build workers > 1) the candidates of a round (with their hold probes), and the serial rows, run on its workers."""

    def __init__(self, builder, batch, cache, pool=None):
        self.builder, self.batch, self.cache, self.pool = builder, batch, cache, pool
        self.worlds, self.checks, self.skip = int(batch.get('worlds', 512)), None, set()
        self.timing = dict(candidates_s=0., checks_s=0., hold_s=0., rounds=0, checked=0)

    def family(self, family, params, sources, setup):
        from collections import deque
        self.current = (family, params, sources)
        self.serial = family != 'trajectory' or params.get('state') != 'dynamic'
        if self.pool is not None:
            self.pool.family(family, params, sources, setup)
        if self.serial:
            return
        if self.checks is None:
            self.checks = RowChecks(self.builder, self.worlds, self.batch['device'], self.cache)
        self.waiting = deque((key, limit) for key, target, limit in sources.quotas() if target and key not in self.skip)
        self.active, self.outcomes, self.finished = {}, {}, set()

    def hold_rows(self, rows, steps):
        """RowChecks.hold on the worlds (made on first use): the hold checks of static trajectory frames
        (trajectories.held_frames) run in the training physics too."""
        if self.checks is None:
            self.checks = RowChecks(self.builder, self.worlds, self.batch['device'], self.cache)
        return self.checks.hold(rows, steps)

    def results(self, key, start, limit):
        family, params, sources = self.current
        if self.serial and self.pool is not None:
            yield from self.pool.results(key, start, limit)
            return
        if self.serial:
            from ars.app.learning.init_state.reset_sets import _evaluate
            for attempt in range(start, start + limit):
                yield _evaluate(self.builder, family, params, sources, key, attempt)
            return
        while limit and key not in self.finished:
            if not self.active and not self.waiting:
                raise RuntimeError(f'quota {key} is not in the batched plan')
            self.round()
        yield from self.outcomes.pop(key, [])[:limit]

    def round(self):
        """Refill the window from the plan, then one attempt for every quota in it: candidates on the builder (or the
        pool), checks and then the hold check of grasp offsets on the worlds."""
        import time
        _, params, _ = self.current
        while len(self.active) < self.worlds and self.waiting:
            key, limit = self.waiting.popleft()
            self.active[key], self.outcomes[key] = limit, []
        self.timing['rounds'] += 1
        started, keys = time.perf_counter(), list(self.active)
        calls = [(key, len(self.outcomes[key])) for key in keys]
        made = (self.pool.map('candidate', calls) if self.pool is not None
                else [candidate(self.builder, self.current, *call) for call in calls])
        for key, (out, _) in zip(keys, made):
            self.outcomes[key].append(out)
        made = [m for m in made if m[1] is not None]
        self.timing['candidates_s'] += time.perf_counter() - started
        started = time.perf_counter()
        # spec.fixed_body_pose: every trajectory row records its board offset (trajectory_rows.board_offset)
        offsets = [m[1][1]['fixed_body_offset'] for m in made if 'fixed_body_offset' in m[1][1]]
        board = dict(offsets=offsets) if offsets else {}
        checked = self.checks(np.stack([m[1][0] for m in made]), params, **board) if made else []
        self.timing['checks_s'] += time.perf_counter() - started; self.timing['checked'] += len(made)
        started = time.perf_counter()
        dropped = self.hold(made, checked, params)
        for k, ((out, (row, perturbation, *_)), (reason, measure)) in enumerate(zip(made, checked)):
            if k in dropped:
                reason, measure = dropped[k]
            if reason is None:
                out.update(row=row, record=dict(goal=False, **perturbation), rest=measure)
            else:
                out.update(reason=reason, measure=measure)
        self.timing['hold_s'] += time.perf_counter() - started
        give_up = params.get('goal_satisfied_give_up')
        for key, limit in list(self.active.items()):
            reasons = [o.get('reason') for o in self.outcomes[key]]
            if (reasons[-1] is None or len(reasons) >= limit
                    or (give_up and len(reasons) >= give_up and all(r == 'goal_satisfied' for r in reasons))):
                del self.active[key]
                self.finished.add(key)

    def hold(self, made, checked, params):
        """{index: (reason, measure)} of the grasp offsets (probe not None) that passed their checks but are not held
        (perturbations.still_held on the worlds) or whose hold probe was rejected."""
        from ars.app.learning.init_state import perturbations
        holding = [k for k, ((_, (*_, probe)), (reason, _)) in enumerate(zip(made, checked))
                   if reason is None and probe is not None]
        out = {k: made[k][1][4] for k in holding if isinstance(made[k][1][4], tuple)}
        holding = [k for k in holding if k not in out]
        if holding:
            perturb = params['perturb']
            before, after, finite = self.checks.hold(np.stack([made[k][1][4] for k in holding]),
                                                     perturbations.hold_steps(self.checks.e, perturb['hold_s']))
            for i, k in enumerate(holding):
                if not finite[i]:
                    out[k] = ('nonfinite', {})
                elif not perturbations.held_after(self.builder, before[i], after[i], made[k][1][2], perturb['tcp_floor_m']):
                    out[k] = ('dropped', {})
        return out

    def close(self):
        if self.checks is not None:
            self.checks.close()
        if self.pool is not None:
            self.pool.close()
