"""Default backend: bounded Levenberg-Marquardt on the instance's prepared MJCF (numpy + mujoco only).

Per iteration: weighted error e = [dp; w_r * rotvec] (orientation yields first), Sugihara damping
mu = (|e|^2 + 1e-6) * kappa, active-set joint limits (joints at a bound whose descent points outward are
frozen), a step clamp, backtracking on clip(q + s*dq), a tolerance stop and a stall stop (the merit decreased by
less than STALL_RELATIVE for STALL_STEPS accepted steps: an unreachable pose or a clearance equilibrium). Bounds are
the joint limits intersected with the continuity trust region (problem.Backend). A self-colliding choice is
repaired with distance rows for the model's own collision pairs (clearance `collision_distance`) while holding
position, and a choice whose position is still outside tolerance gets a position-priority polish: position first,
orientation only in the null space of the position task (task priority), so translate drags keep position and
let the orientation tilt. During a drag the warm-start solution is repaired / polished before any restart
(continuity first). Only budgeted warm-started frames cap each core solve and repair/polish pass at
`drag_fix_iterations` (default 2) iterations, with at most `drag_restarts` restarts. Unfinished repair continues
next frame; restarts reserve repair time and every phase retains the safety deadline.

Agent objective (objective.py, `residuals(ctx, q)`): strictly lexicographic. Until the TCP task is within tolerance
the iteration is the default one (the terms are not evaluated); afterwards the terms are minimised in the null space
of the TCP task, and a step is accepted only if the TCP stays within tolerance, no self-collision is added and the
terms decrease (stop: objective_iterations, or a relative decrease below OBJECTIVE_RELATIVE for STALL_STEPS steps).
The repair/polish stages never use the terms, so an objective cannot cost TCP accuracy or clearance.
"""
import time

import numpy as np

from ars.world.robots.ik.objective import Residuals, solve_with_fallback
from ars.world.robots.ik.problem import Backend, Kinematics, POSITION_SUCCESS_M

# Orientation weight (m/rad) while repairing a self-colliding solution: position and clearance come first.
ORIENTATION_REPAIR_WEIGHT = 0.05
# Stall stop: relative merit decrease below this for STALL_STEPS consecutive accepted steps.
STALL_RELATIVE = 1e-6
STALL_STEPS = 3
# Objective phase stop: relative decrease of the objective terms below this for STALL_STEPS accepted steps.
OBJECTIVE_RELATIVE = 1e-3


class LocalLM(Backend):
    name = 'local_lm'
    label = 'MuJoCo bounded per-instance kinematics (local_lm v2)'
    defaults = dict(orientation_weight=0.2, max_iterations=100, priority_iterations=60, collision_distance=0.01,
                    objective_iterations=20, objective_budget_ms=30., drag_fix_iterations=2,
                    drag_restarts=2)
    # Up to 40 % of a budgeted solve stays for repair/polish while the best choice collides or misses position.
    fix_reserve = 0.4

    def __init__(self, problem, objective=None, params=None):
        super().__init__(problem)
        for key in ('orientation_weight',):
            if isinstance(self.options[key], bool) or not self.options[key] > 0: raise ValueError(key + ' must be positive')
        for key in ('drag_fix_iterations', 'drag_restarts'):
            value = self.options[key]
            if isinstance(value, bool) or int(value) != value or not 0 <= value <= 64: raise ValueError(key + ' must be an integer in [0, 64]')
        self.kin = Kinematics(problem)
        self._lo, self._hi = self.lower, self.upper
        self.params = dict(params or {})
        self.objective, self.objective_state, self.use_objective = objective, {}, False
        self.built = self._build_objective() if objective is not None else None

    def _build_objective(self):
        objective = self.objective
        if objective.module is None: return None
        function = objective.entry('residuals')
        if function is None:
            objective.fail_build(ValueError('objective defines no residuals(ctx, q); local_lm uses the least-squares form '
                                            '(build(ctx) is mink-only)'))
            return None
        kin = self.kin
        ctx = objective.base_context(self, model=kin.model, data=kin.data, seed=None, previous=None, goal_local=None, qpos=None)
        residuals = Residuals(function, ctx, kin.pose, len(self.problem.joints))
        try:
            kin.pose(self.home); residuals.linearise(self.home)
        except Exception as exc:
            objective.fail_build(exc)
            return None
        return dict(residuals=residuals, ctx=ctx)

    def _prepare(self, qpos, goal, seed, previous, params):
        super()._prepare(qpos, goal, seed, previous, params)
        if self.use_objective and self.built is not None:
            ctx = self.built['ctx']
            ctx.seed = np.array(seed); ctx.previous = None if previous is None else np.array(previous)
            ctx.goal_local = (np.array(goal[0]), np.array(goal[1])); ctx.qpos = np.array(qpos)

    def nonfinite(self):
        return False

    def solve(self, seed, goal, *, qpos, previous=None, previous_goal=None, budget_s=None, params=None):
        self._core_cap = self.options['drag_fix_iterations'] if budget_s and previous is not None else None
        # Goal parameters select the backend instance (see LocalKinematics); this one is built for self.params.
        run = lambda budget: Backend.solve(self, seed, goal, qpos=qpos, previous=previous, previous_goal=previous_goal, budget_s=budget)
        return solve_with_fallback(self, run, budget_s=budget_s)

    def _terms(self):
        return self.built['residuals'] if self.use_objective and self.built is not None else None

    def _bounds(self, box):
        self._lo, self._hi = (self.lower, self.upper) if box is None else box

    def _clip(self, q):
        return np.clip(q, self._lo, self._hi)

    def _free(self, q, gradient):
        # Active set: a joint on a bound whose descent direction points outward is frozen this iteration.
        return ~(((q <= self._lo + 1e-9) & (gradient < 0)) | ((q >= self._hi - 1e-9) & (gradient > 0)))

    def _clamp(self, dq):
        largest = float(np.max(np.abs(dq))) if len(dq) else 0.
        limit = self.options['max_step']
        return dq * (limit / largest) if limit and largest > limit else dq

    def _converged(self, e):
        return np.linalg.norm(e[:3]) < self.options['position_tolerance'] and np.linalg.norm(e[3:]) < self.options['orientation_tolerance']

    @staticmethod
    def _secondary(step, base, free_rows, rw, jw, null, mu):
        """Add the objective step in the null space `null` of the higher tasks (free joint coordinates)."""
        b = jw[:, free_rows]
        projected = b @ null
        return step + projected.T @ np.linalg.solve(projected @ projected.T + mu * np.eye(len(rw)), -rw - b @ base)

    def _weighted(self, q, goal, end, weight=None, clearance=False, iterations_max=None):
        """Weighted LM; with `clearance`, distance rows keep the model's own collision pairs `collision_distance` apart."""
        kin, safe = self.kin, self.options['collision_distance']
        w = self.options['orientation_weight'] if weight is None else weight
        weights = np.array([1., 1., 1., w, w, w])
        terms = self._terms()
        check = terms is not None and self.options['collision_check']
        def evaluate(q):
            e = kin.error(q, goal)
            rows = [(safe - d, row) for d, row in kin.proximity(q, 2 * safe) if d < safe] if clearance else []
            return e, rows, float((weights * e) @ (weights * e)) + sum(r * r for r, _ in rows)
        def objective(q):
            # Poses kin.data at q first: the objective reads ctx.data (proximity uses its own data).
            kin.pose(q); v = terms.value(q)
            return float(np.dot(v, v))
        q = self._clip(q)
        e, rows, cost = evaluate(q)
        kappa = 1.; iterations = 0; stalls = 0; settled = 0; s = contacts = None
        ok = lambda e, rows: not rows and self._converged(e)
        for iterations in range(1, int(iterations_max or self.options['max_iterations']) + 1):
            primary = ok(e, rows)
            # Objective phase (lexicographic): only once the TCP task is within tolerance, and only steps that keep it
            # there, add no self-collision and decrease the objective terms. Before that the iteration is the default.
            if primary and terms is not None and s is None:
                s = objective(q); contacts = kin.contacts(q) if check else 0; kappa = 1.; stalls = 0
            if primary and (terms is None or s <= 1e-14 or settled >= int(self.options['objective_iterations'])):
                iterations -= 1; break
            if end is not None and time.perf_counter() > end: break
            kin.pose(q)
            matrix = kin.jacobian() * weights[:, None]; residual = weights * e
            if rows:
                matrix = np.vstack((matrix, np.array([row for _, row in rows])))
                residual = np.concatenate((residual, [r for r, _ in rows]))
            free = self._free(q, matrix.T @ residual)
            if not free.any(): break
            reduced = matrix[:, free]
            dq = np.zeros_like(q)
            damping = (cost + 1e-6) * kappa
            normal = reduced.T @ reduced + damping * np.eye(reduced.shape[1])
            step = np.linalg.solve(normal, reduced.T @ residual)
            if primary and terms is not None:
                rw, jw = terms.linearise(q, np.flatnonzero(free))  # kin.data is posed at q (above)
                if len(rw):
                    null = np.eye(len(step)) - np.linalg.solve(normal, reduced.T @ reduced)
                    step = self._secondary(step, step, free, rw, jw, null, (s + 1e-6) * kappa)
            dq[free] = step
            if not np.isfinite(dq).all(): raise ValueError('nonfinite IK iteration')
            dq = self._clamp(dq)
            phase = primary and terms is not None
            for scale in (1., .5, .25, .125, .0625):
                candidate = self._clip(q + scale * dq)
                e2, rows2, cost2 = evaluate(candidate)
                if phase:
                    s2 = objective(candidate) if ok(e2, rows2) else None
                    accept = s2 is not None and s2 < s and (not check or kin.contacts(candidate) <= contacts)
                else:
                    accept = cost2 < cost
                if accept:
                    before, after, relative = (s, s2, OBJECTIVE_RELATIVE) if phase else (cost, cost2, STALL_RELATIVE)
                    stalls = stalls + 1 if before - after <= relative * before else 0
                    q, e, rows, cost = candidate, e2, rows2, cost2; kappa = max(1e-5, kappa * .5)
                    if phase: s = s2
                    break
            else:
                kappa *= 10
                if kappa > 1e9: break
            settled += phase
            if stalls >= STALL_STEPS: break
        return q, iterations

    def _priority(self, q, goal, end, clearance=True, iterations_max=None):
        """Position (and clearance) first; orientation in their null space (Siciliano-Slotine two-task priority).

        The primary task stacks the position error and, with `clearance`, one distance row per collision pair of the
        model closer than `collision_distance`, so the polish never buys position with self-collision. Agent objective
        terms are not used here (they only act once the TCP task is within tolerance, in `_weighted`).
        """
        kin, safe = self.kin, self.options['collision_distance']
        tolerance = 0.5 * POSITION_SUCCESS_M
        def evaluate(q):
            e = kin.error(q, goal)
            rows = [(safe - d, row) for d, row in kin.proximity(q, 2 * safe) if d < safe] if clearance else []
            primary = np.concatenate((e[:3], [r for r, _ in rows]))
            return e, rows, float(np.linalg.norm(primary)), float(np.linalg.norm(e[3:]))
        e, rows, p, o = evaluate(q)
        kappa = 1.; iterations = 0; stalls = 0
        for iterations in range(1, int(iterations_max or self.options['priority_iterations']) + 1):
            if p < self.options['position_tolerance'] and o < self.options['orientation_tolerance']: iterations -= 1; break
            if end is not None and time.perf_counter() > end: break
            kin.pose(q)
            jacobian = kin.jacobian()
            jp, jr = jacobian[:3], jacobian[3:]
            residual = np.concatenate((e[:3], [r for r, _ in rows]))
            if rows: jp = np.vstack((jp, np.array([row for _, row in rows])))
            free = self._free(q, jp.T @ residual + 1e-3 * (jr.T @ e[3:]))
            if not free.any(): break
            jpf, jrf = jp[:, free], jr[:, free]
            n, m = int(free.sum()), jpf.shape[0]
            mu1 = (p * p + 1e-8) * kappa
            pinv_p = jpf.T @ np.linalg.inv(jpf @ jpf.T + mu1 * np.eye(m))
            dq1 = pinv_p @ residual
            null = np.eye(n) - pinv_p @ jpf
            jr_null = jrf @ null
            mu2 = (o * o + 1e-6) * kappa
            dq2 = jr_null.T @ np.linalg.solve(jr_null @ jr_null.T + mu2 * np.eye(3), e[3:] - jrf @ dq1)
            dq = np.zeros_like(q); dq[free] = dq1 + null @ dq2
            if not np.isfinite(dq).all(): raise ValueError('nonfinite IK iteration')
            dq = self._clamp(dq)
            for scale in (1., .5, .25, .125, .0625):
                candidate = self._clip(q + scale * dq)
                e2, rows2, p2, o2 = evaluate(candidate)
                # Lexicographic merit: primary until it is inside the band, then orientation within the band.
                accept = p2 < p - 1e-12 if p >= tolerance else p2 < tolerance and (o2 < o - 1e-12 or (o2 <= o and p2 < p))
                if accept:
                    before, after = (p, p2) if p >= tolerance else (o, o2)
                    stalls = stalls + 1 if before - after <= STALL_RELATIVE * before else 0
                    q, e, rows, p, o = candidate, e2, rows2, p2, o2; kappa = max(1e-5, kappa * .5); break
            else:
                kappa *= 10
                if kappa > 1e9: break
            if stalls >= STALL_STEPS: break
        return q, iterations

    def _needs_fix(self, best):
        return bool(best[3]) or float(np.linalg.norm(best[2][:3])) >= POSITION_SUCCESS_M

    def _core(self, seed, goal, end, box):
        self._bounds(box)
        return self._weighted(seed, goal, end, iterations_max=self._core_cap)

    def _polish(self, q, goal, end, box, cap=None):
        self._bounds(box)
        return self._priority(self._clip(q), goal, end, iterations_max=cap)

    def _repair(self, q, goal, end, box, cap=None):
        """Push colliding links apart (weighted, orientation yields more), then restore position with clearance kept."""
        self._bounds(box)
        q, first = self._weighted(q, goal, end, weight=ORIENTATION_REPAIR_WEIGHT, clearance=True,
                                  iterations_max=cap or self.options['priority_iterations'])
        q, second = self._priority(q, goal, end, iterations_max=cap)
        return q, first + second
