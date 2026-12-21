"""Agent IK objectives: one Python file (API_VERSION 1) with a backend-neutral least-squares form and a mink-native form.

    API_VERSION = 1

    def residuals(ctx, q):                    # both backends: extra terms driven towards zero
        return [{'r': r, 'weight': w, 'jacobian': J, 'name': 'elbow_up'}]   # weight/jacobian/name optional

    def build(ctx): return {'tasks': [...], 'limits': [...], 'constraints': [...]}   # optional, mink only
    def update(ctx, built): ...                                                     # optional, mink only

`residuals(ctx, q)` is called with `ctx.data` posed at the arm configuration `q` (mujoco.mj_kinematics + mj_comPos on
`ctx.model`; coordinates outside the IK chain keep their live values). Each term is a dict: `r` (k residuals, finite),
optional `weight` (scalar or k values, multiplies r; default 1), optional `jacobian` (k x len(ctx.joints), dr/dq in
the order of `ctx.joints`; numeric forward differences when missing) and `name`. A single dict or a list is accepted;
the term sizes must not change between calls. The TCP task keeps priority on both backends: local_lm is strictly
lexicographic (the terms are minimised in the null space of the TCP task once it is within tolerance, never at the
cost of TCP accuracy or self-collision), mink adds them as QP tasks next to its Elastic TCP constraint (exact while
feasible). `ctx.state` is a per-backend dict the file may use as a cache.

Backend use: local_lm needs `residuals`; mink uses `build` when the file defines it (native tasks/limits; the residual
terms are available there as `ctx.residual_tasks()`), else the residual terms as tasks over the ARS defaults.

The file is arbitrary Python executed in the worker with the user's privileges. It is only loaded when the
worker was started with the opt-in (`--allow-ik-objectives`), from a path that project loading confined to the
declaring scene's directory and whose SHA256 is part of the scene revision. Code never travels over the
command wire; goals may only carry JSON `params`.

Fail-safe: a load/build failure (including a missing entry point for the backend) keeps the ARS default objective
for the instance (`fallback.reason='build'`); per solve an exception, a non-finite value or a budget overrun (more
than 1.5x an explicit solve budget) redoes that solve with the default objective (`exception`/`nonfinite`/`budget`). Five
consecutive overruns disable the objective for the revision (`disabled`). Without a budget, only the backend
iteration and restart limits bound the solve; elapsed time does not select a result or trigger fallback.
"""
import copy
import hashlib
import importlib.util
from pathlib import Path
import time
import types

import mujoco
import numpy as np

API_VERSION = 1
MAX_OVERRUNS = 5
# Forward-difference step (rad or m per joint unit) for terms without a Jacobian.
NUMERIC_STEP = 1e-6


def _detail(exc):
    return f'{type(exc).__name__}: {exc}'[:500]


class Objective:
    """Verified objective bytes plus their parameters; module execution failures become a fallback."""

    def __init__(self, path, sha256, params=None, *, log=None):
        self.path = str(path); self.sha256 = sha256; self.params = copy.deepcopy(params or {})
        self.log = log or (lambda event: None)
        source = Path(path).read_bytes()
        if hashlib.sha256(source).hexdigest() != sha256:
            raise ValueError('IK objective file changed since the revision was prepared (SHA256 mismatch); reload the scene')
        self.source = source
        self.module = None; self.failure = None; self.overruns = 0; self.disabled = False
        try:
            spec = importlib.util.spec_from_file_location('ars_ik_objective_' + sha256[:16], path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if getattr(module, 'API_VERSION', None) != API_VERSION: raise ValueError(f'objective API_VERSION must be {API_VERSION}')
            for name in ('build', 'update', 'residuals'):
                if getattr(module, name, None) is not None and not callable(getattr(module, name)):
                    raise ValueError(f'objective {name} must be callable')
            if getattr(module, 'build', None) is None and getattr(module, 'residuals', None) is None:
                raise ValueError('objective must define residuals(ctx, q) and/or build(ctx)')
            self.module = module
        except Exception as exc:
            self.failure = dict(reason='build', detail=_detail(exc))
        self.log(dict(event='ik_objective_loaded', path=self.path, sha256=sha256, params=self.params, failure=self.failure))

    def entry(self, name):
        return None if self.module is None else getattr(self.module, name, None)

    def fail_build(self, exc):
        self.failure = dict(reason='build', detail=_detail(exc))
        self.log(dict(event='ik_objective_fallback', sha256=self.sha256, **self.failure))

    def base_context(self, backend, **extra):
        """Model facts shared by both backends (robot-local frame, arm order = ctx.joints)."""
        problem = backend.problem
        return types.SimpleNamespace(
            api_version=API_VERSION, backend=backend.name, instance=problem.instance, tcp=problem.tcp,
            joints=list(problem.joints), actuators=list(problem.actuators),
            qpos_indices=np.array(problem.qpos_indices), dof_indices=np.array(problem.dof_indices),
            lower=np.array(problem.lower), upper=np.array(problem.upper), tcp_frame=(problem.site, 'site'),
            home=np.array(problem.home), home_full=np.array(problem.home_full), centre=np.array(problem.centre),
            mount_pose=tuple(problem.mount_pose), params=copy.deepcopy(backend.params), state=backend.objective_state,
            log=lambda message: self.log(dict(event='ik_objective_log', sha256=self.sha256, message=str(message)[:500])),
            **extra)

    def context(self, backend, *, seed=None, goal=None, previous=None, qpos=None):
        """mink context: base facts plus the mink handles and ARS defaults."""
        d = backend.defaults_built
        ctx = self.base_context(
            backend, mink=backend.mink, model=backend.model, configuration=backend.configuration,
            data=backend.configuration.data,
            seed=None if seed is None else np.array(seed), previous=None if previous is None else np.array(previous),
            goal_local=None if goal is None else (np.array(goal[0]), np.array(goal[1])),
            qpos=None if qpos is None else np.array(qpos), dt=backend.dt,
            default_tasks=dict(frame=d['frame'], posture=d['posture'], extra=list(d['extra'])),
            default_limits=list(d['limits']), default_constraints=list(d['constraints']))
        ctx.residual_tasks = lambda: residual_tasks(self, backend, ctx)
        return ctx

    def build(self, backend):
        """mink: the objective's task set merged over the defaults, or None (fallback recorded) when it fails."""
        if self.module is None: return None
        try:
            ctx = self.context(backend)
            if self.entry('build') is None:
                # Shared least-squares form: the residual terms become mink tasks next to the ARS defaults.
                tasks = residual_tasks(self, backend, ctx)
                d = backend.defaults_built
                return dict(tasks=list(d['tasks']) + tasks, limits=list(d['limits']), constraints=list(d['constraints']),
                            raw=dict(tasks=tasks), residual_ctx=ctx)
            built = self.module.build(ctx) or {}
            if not isinstance(built, dict) or set(built) - {'tasks', 'limits', 'constraints'}:
                raise ValueError("build(ctx) must return a dict with keys among 'tasks', 'limits', 'constraints'")
            d = backend.defaults_built
            result = {key: list(built[key]) if key in built else list(d[key]) for key in ('tasks', 'limits', 'constraints')}
            result['raw'] = built; result['residual_ctx'] = ctx
            return result
        except Exception as exc:
            self.fail_build(exc)
            return None

    def update(self, backend, *, seed, goal, previous, qpos):
        ctx = backend.built.get('residual_ctx')
        if ctx is not None:
            # Per-solve facts for residual terms (and for update below); model handles stay the same objects.
            ctx.seed = np.array(seed); ctx.previous = None if previous is None else np.array(previous)
            ctx.goal_local = (np.array(goal[0]), np.array(goal[1])); ctx.qpos = np.array(qpos)
        update = self.entry('update')
        if update is not None and self.entry('build') is not None:
            update(self.context(backend, seed=seed, goal=goal, previous=previous, qpos=qpos), backend.built['raw'])


class Residuals:
    """Evaluates `residuals(ctx, q)` into stacked weighted rows; numeric Jacobian columns where a term has none.

    `pose(q)` must leave `ctx.data` posed at q (and return nothing). Rows: rw = w * r, Jw = w * dr/dq (arm columns).
    """

    def __init__(self, function, ctx, pose, size):
        self.function, self.ctx, self.pose, self.n = function, ctx, pose, size
        self.shape = None

    def _terms(self, q):
        value = self.function(self.ctx, np.array(q, dtype=float))
        terms = [value] if isinstance(value, dict) else list(value or [])
        rows = []
        for index, term in enumerate(terms):
            if not isinstance(term, dict) or 'r' not in term or set(term) - {'r', 'weight', 'jacobian', 'name'}:
                raise ValueError("residuals(ctx, q) must return dicts with 'r' and optional 'weight', 'jacobian', 'name'")
            r = np.atleast_1d(np.asarray(term['r'], dtype=float))
            if r.ndim != 1: raise ValueError(f'residual term {index}: r must be a vector')
            weight = np.broadcast_to(np.asarray(term.get('weight', 1.), dtype=float), r.shape).copy()
            jacobian = term.get('jacobian')
            if jacobian is not None:
                jacobian = np.asarray(jacobian, dtype=float)
                if jacobian.shape != (len(r), self.n): raise ValueError(f'residual term {index}: jacobian must be {len(r)} x {self.n}')
            if not (np.isfinite(r).all() and np.isfinite(weight).all() and (jacobian is None or np.isfinite(jacobian).all())):
                raise FloatingPointError(f'non-finite IK objective residual (term {index})')
            rows.append((r, weight, jacobian))
        shape = tuple(len(r) for r, _, _ in rows)
        if self.shape is None: self.shape = shape
        elif shape != self.shape: raise ValueError(f'residual term sizes changed from {self.shape} to {shape}')
        return rows

    def value(self, q):
        """Weighted residual vector at q (ctx.data already posed at q by the caller)."""
        rows = self._terms(q)
        return np.concatenate([w * r for r, w, _ in rows]) if rows else np.zeros(0)

    def linearise(self, q, columns=None):
        """(rw, Jw) at q; ctx.data posed at q on entry and on return. `columns` limits numeric differencing."""
        rows = self._terms(q)
        if not rows: return np.zeros(0), np.zeros((0, self.n))
        rw = np.concatenate([w * r for r, w, _ in rows])
        jacobian = np.zeros((len(rw), self.n))
        missing = [i for i, (_, _, j) in enumerate(rows) if j is None]
        offsets = np.cumsum([0] + [len(r) for r, _, _ in rows])
        for i, (r, w, j) in enumerate(rows):
            if j is not None: jacobian[offsets[i]:offsets[i + 1]] = w[:, None] * j
        if missing:
            columns = range(self.n) if columns is None else columns
            for column in columns:
                shifted = np.array(q, dtype=float); shifted[column] += NUMERIC_STEP
                self.pose(shifted)
                moved = self._terms(shifted)
                for i in missing:
                    r, w, _ = rows[i]
                    jacobian[offsets[i]:offsets[i + 1], column] = w * (moved[i][0] - r) / NUMERIC_STEP
            self.pose(q)
        return rw, jacobian


def residual_tasks(objective, backend, ctx):
    """The residual terms as mink tasks (weights folded into the residual; arm columns expanded to nv)."""
    function = objective.entry('residuals')
    if function is None: return []
    mink, model = backend.mink, backend.model
    qidx, didx = np.array(backend.problem.qpos_indices), np.array(backend.problem.dof_indices)
    scratch = mujoco.MjData(model)

    class ResidualTask(mink.Task):
        """Agent least-squares terms; numeric columns are differenced on a private MjData."""

        def __init__(self):
            super().__init__(cost=np.ones(1), gain=1.0, lm_damping=0.0)
            self.configuration = None
            def pose(q):
                scratch.qpos[:] = self.configuration.q; scratch.qpos[qidx] = q
                mujoco.mj_kinematics(model, scratch); mujoco.mj_comPos(model, scratch)
                ctx.data = scratch
            self.residuals = Residuals(function, ctx, pose, len(qidx))

        def _evaluate(self, configuration):
            self.configuration = configuration
            ctx.data = configuration.data
            q = configuration.q[qidx]
            try:
                rw, jw = self.residuals.linearise(q)
            finally:
                ctx.data = configuration.data
            full = np.zeros((len(rw), model.nv)); full[:, didx] = jw
            return rw, full

        def compute_error(self, configuration):
            return self._evaluate(configuration)[0]

        def compute_jacobian(self, configuration):
            return self._evaluate(configuration)[1]

        def compute_qp_residual(self, configuration):
            # One evaluation for error and Jacobian; mink's compute_qp_objective is derived from this.
            rw, jw = self._evaluate(configuration)
            return jw, -self.gain * rw, 0.0

    return [ResidualTask()]


def solve_with_fallback(backend, solve, *, budget_s):
    """Run `solve()` with the objective, redo it with the defaults on failure; returns the IkResult."""
    objective = backend.objective
    if objective is None:
        return solve(budget_s)
    sha = objective.sha256
    if backend.built is None or objective.disabled:
        backend.use_objective = False
        result = solve(budget_s)
        result.objective_sha256 = sha
        result.fallback = dict(objective.failure or dict(reason='disabled', detail='repeated budget overruns'))
        return result
    budget = None if budget_s is None else budget_s or float(backend.options['objective_budget_ms']) * 1e-3
    started = time.perf_counter(); reason = detail = None
    try:
        backend.use_objective = True
        result = solve(budget)
        elapsed = time.perf_counter() - started
        if budget is not None and elapsed > 1.5 * budget:
            reason, detail = 'budget', f'objective solve took {elapsed * 1e3:.1f} ms (budget {budget * 1e3:.1f} ms)'
        elif not (np.isfinite(result.q).all() and np.isfinite([result.position_error_m, result.orientation_error_rad]).all()):
            reason, detail = 'nonfinite', 'non-finite objective result'
        else:
            objective.overruns = 0
    except Exception as exc:
        text = str(exc).lower()
        nonfinite = isinstance(exc, FloatingPointError) or 'nan' in text or 'finite' in text or backend.nonfinite()
        reason = 'nonfinite' if nonfinite else 'exception'
        detail = _detail(exc)
    if reason is None:
        result.objective_sha256 = sha
        return result
    if reason == 'budget':
        objective.overruns += 1
        if objective.overruns >= MAX_OVERRUNS:
            objective.disabled = True
            objective.failure = dict(reason='disabled', detail=f'{MAX_OVERRUNS} consecutive budget overruns')
    else:
        objective.overruns = 0
    objective.log(dict(event='ik_objective_fallback', sha256=sha, reason=reason, detail=detail, disabled=objective.disabled))
    backend.use_objective = False
    result = solve(budget_s)
    result.objective_sha256 = sha
    result.fallback = dict(reason=reason, detail=detail, **({'disabled': True} if objective.disabled else {}))
    return result
