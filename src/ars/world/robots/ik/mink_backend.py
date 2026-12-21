"""Optional mink backend: tasks and limits solved as a QP per iteration (lazy `import mink`).

Default objective: the TCP frame task is an Elastic constraint (held exactly when feasible; orientation
penalty below the position penalty so orientation yields first), a posture task towards the pack home
keyframe in its null space and a damping task freezing coordinates outside the IK chain. Limits are the ARS
joint limits, a per-iteration step limit and, optionally, generic self-collision avoidance between the
distal and proximal links of the chain. An agent objective (objective.py) may replace or extend all of it: a
mink-native `build(ctx)`, or the backend-neutral `residuals(ctx, q)` terms added as tasks next to the defaults.
"""
import time

import mujoco
import numpy as np

from ars.world.robots.ik.objective import solve_with_fallback
from ars.world.robots.ik.problem import Backend, Kinematics, ORIENTATION_SCALE

REQUIREMENTS = ('mink', 'qpsolvers', 'daqp')


def load_mink():
    try:
        import mink
        import qpsolvers
        import daqp  # noqa: F401  (the QP solver used below)
    except ImportError as exc:
        raise ValueError('IK backend mink requires the optional ik-mink dependencies '
                         '(tools/env/requirements-ik-mink.txt: mink, qpsolvers, daqp)') from exc
    if 'daqp' not in qpsolvers.available_solvers:
        raise ValueError('IK backend mink requires the daqp QP solver')
    return mink


def versions():
    import importlib.metadata
    return {name: importlib.metadata.version(name) for name in REQUIREMENTS}


def _descendant(model, body, root):
    while body > 0:
        body = int(model.body_parentid[body])
        if body == root: return True
    return False


def collision_pairs(model, joints):
    """Distal subtree (from the third-last chain joint) against the chain root and first three joint bodies."""
    bodies = [int(model.jnt_bodyid[model.joint(j).id]) for j in joints]
    if len(bodies) < 4: return []
    distal = {b for b in range(model.nbody) if b == bodies[-3] or _descendant(model, b, bodies[-3])}
    proximal = {int(model.body_parentid[bodies[0]]), *bodies[:3]} - distal
    geoms = lambda chosen: [g for g in range(model.ngeom)
                            if int(model.geom_bodyid[g]) in chosen and (model.geom_contype[g] or model.geom_conaffinity[g])]
    first, second = geoms(distal), geoms(proximal)
    return [(first, second)] if first and second else []


class SceneLimit:
    """Project live-scene collision inequalities onto the robot-only IK variables."""

    def __init__(self, scene, kin, mink):
        self.scene, self.kin = scene, kin
        model = scene.rigid.mj_model
        self.configuration = mink.Configuration(model)
        self.dofs = model.jnt_dofadr[np.searchsorted(model.jnt_qposadr, scene.address)]
        pairs = [(np.flatnonzero(scene.robot).tolist(), np.flatnonzero(~scene.robot).tolist())]
        # Mink 1.4 bounds displacement per IK iteration (dt=1), independent of the servo period.
        # Close at most half the remaining clearance before recomputing the linearization.
        self.limit = mink.CollisionAvoidanceLimit(model, pairs, gain=.5)

    def sync(self):
        self.scene.sync(self.configuration.data)

    def compute_qp_inequalities(self, configuration, dt):
        from mink.limits.limit import Constraint
        data = self.configuration.data
        data.qpos[self.scene.address] = configuration.q[self.kin.qidx]
        self.configuration.update()
        constraint = self.limit.compute_qp_inequalities(self.configuration, dt)
        if constraint.G is None:
            return constraint
        G = np.zeros((len(constraint.h), configuration.model.nv))
        G[:, self.kin.didx] = constraint.G[:, self.dofs]
        return Constraint(G=G, h=constraint.h)


class MinkBackend(Backend):
    scene_limit = None
    name = 'mink'
    defaults = dict(orientation_penalty=1e2, position_penalty=1e3, posture_cost=0.1, max_iterations=60,
                    damping=1e-6, collision_avoidance=True, objective_budget_ms=30.,
                    drag_fix_iterations=2, drag_restarts=2)

    def __init__(self, problem, objective=None, params=None):
        super().__init__(problem)
        self.params = dict(params or {})
        self.mink = mink = load_mink()
        self.label = 'mink {mink} ({solver})'.format(mink=versions()['mink'], solver='daqp')
        model = mujoco.MjModel.from_xml_path(problem.model_xml)
        # ConfigurationLimit then reads the ARS limits (actuator range intersected with the joint range).
        for joint, low, high in zip(problem.joints, problem.lower, problem.upper):
            jid = model.joint(joint).id
            model.jnt_range[jid] = (low, high); model.jnt_limited[jid] = 1
        self.model = model
        self.kin = Kinematics(problem, model)
        self.configuration = mink.Configuration(model)
        self.dt = 1.0
        self.defaults_built = self._defaults()
        self.objective = objective
        self.use_objective = False
        self.objective_state = {}
        self.built = objective.build(self) if objective is not None else None

    def _defaults(self):
        mink, problem, o = self.mink, self.problem, self.options
        frame = mink.FrameTask(problem.site, 'site', position_cost=1.0, orientation_cost=ORIENTATION_SCALE, lm_damping=1.0)
        posture = mink.PostureTask(self.model, cost=float(o['posture_cost']))
        posture.set_target(np.array(problem.home_full))
        chain = set(problem.dof_indices)
        others = [i for i in range(self.model.nv) if i not in chain]
        extra = [mink.DampingTask(self.model, cost=np.where(np.isin(np.arange(self.model.nv), others), 1e3, 0.))] if others else []
        configuration_limit = mink.ConfigurationLimit(self.model)
        limits = [configuration_limit]
        if o['max_step']:
            limits.append(mink.VelocityLimit(self.model, {joint: float(o['max_step']) for joint in problem.joints}))
        if o['collision_avoidance']:
            pairs = collision_pairs(self.model, problem.joints)
            if pairs:
                limits.append(mink.CollisionAvoidanceLimit(self.model, pairs, minimum_distance_from_collisions=0.005,
                                                           collision_detection_distance=0.05))
        penalty = [float(o['position_penalty'])] * 3 + [float(o['orientation_penalty'])] * 3
        constraints = [mink.Elastic(frame, penalty=penalty)]
        tasks = ([posture] if o['posture_cost'] > 0 else []) + extra
        return dict(frame=frame, posture=posture, extra=extra, tasks=tasks, limits=limits, constraints=constraints,
                    configuration_limit=configuration_limit)

    def _prepare(self, qpos, goal, seed, previous, params):
        super()._prepare(qpos, goal, seed, previous, params)
        mink = self.mink
        target = mink.SE3.from_rotation_and_translation(mink.SO3(np.array(goal[1])), np.array(goal[0]))
        self.defaults_built['frame'].set_target(target)
        self.active = self.defaults_built
        if self.use_objective and self.built is not None:
            self.active = self.built
            self.objective.update(self, seed=seed, goal=goal, previous=previous, qpos=qpos)

    def nonfinite(self):
        """Whether a task of the active set reports a non-finite error or Jacobian (QP failures hide the cause)."""
        try:
            return any(not (np.isfinite(task.compute_error(self.configuration)).all()
                            and np.isfinite(task.compute_jacobian(self.configuration)).all()) for task in self.active['tasks'])
        except Exception:
            return False

    def solve(self, seed, goal, *, qpos, previous=None, previous_goal=None, budget_s=None, params=None):
        self._core_cap = self.options['drag_fix_iterations'] if budget_s and previous is not None else None
        # Goal parameters select the backend instance (see LocalKinematics); this one is built for self.params.
        run = lambda budget: Backend.solve(self, seed, goal, qpos=qpos, previous=previous, previous_goal=previous_goal, budget_s=budget)
        return solve_with_fallback(self, run, budget_s=budget_s)

    def _box(self, box):
        # The default ConfigurationLimit carries the trust region (objectives reuse it via ctx.default_limits).
        limit = self.defaults_built['configuration_limit']
        lower, upper = (self.lower, self.upper) if box is None else box
        limit.lower[self.kin.qidx] = lower; limit.upper[self.kin.qidx] = upper
        return lower, upper

    def _core(self, seed, goal, end, box):
        mink, o, kin = self.mink, self.options, self.kin
        lower, upper = self._box(box)
        full = np.array(kin.base); full[kin.qidx] = np.clip(seed, lower, upper)
        self.configuration.update(full)
        tasks, limits, constraints = self.active['tasks'], self.active['limits'], self.active['constraints']
        if self.scene_limit is not None:
            limits = [*limits, self.scene_limit]
        iterations = 0
        for iterations in range(1, int(self._core_cap or o['max_iterations']) + 1):
            e = kin.error(self.configuration.q[kin.qidx], goal)
            if not np.isfinite(e).all(): raise FloatingPointError('nonfinite IK error')
            if np.linalg.norm(e[:3]) < o['position_tolerance'] and np.linalg.norm(e[3:]) < o['orientation_tolerance']:
                iterations -= 1; break
            if end is not None and time.perf_counter() > end: break
            velocity = mink.solve_ik(self.configuration, tasks, self.dt, 'daqp', damping=float(o['damping']),
                                     limits=limits, constraints=constraints or None)
            if not np.isfinite(velocity).all(): raise FloatingPointError('nonfinite IK velocity')
            if np.max(np.abs(velocity)) < 1e-9: break
            self.configuration.integrate_inplace(velocity, self.dt)
        q = np.clip(self.configuration.q[kin.qidx].copy(), lower, upper)
        if not np.isfinite(q).all(): raise FloatingPointError('nonfinite IK solution')
        return q, iterations
