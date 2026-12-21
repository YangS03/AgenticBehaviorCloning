"""Model-generic IK facts and the restart/continuity policy shared by every backend.

Everything here comes from the instance binding, its TCP descriptor and the prepared MJCF: site, joints,
actuators, limits (actuator ctrlrange intersected with the joint range), mount pose, the pack home keyframe
and collision geoms. No robot names or axes are known here.
"""
from dataclasses import dataclass, field
import hashlib
import math
import time

import mujoco
import numpy as np
# numpy imports numpy.random lazily; loading it here keeps ~15 ms out of the first restart of a budgeted solve.
import numpy.random  # noqa: F401

# Success means the UI-03 IK contract; the tolerance stop is tighter so a success has margin.
POSITION_SUCCESS_M = 1e-3
ORIENTATION_SUCCESS_RAD = 1e-2
# Metres per radian when a goal step mixes translation and rotation (the orientation weight of local_lm).
ORIENTATION_SCALE = 0.2

# Options shared by all backends (backend-specific ones are added by each backend).
COMMON_OPTIONS = dict(
    max_step=0.4,                 # rad per iteration, all joints (step clamp / velocity limit)
    position_tolerance=1e-4,      # m, iteration stop
    orientation_tolerance=1e-3,   # rad, iteration stop
    restarts=8,                   # uniform random seeds after home and range centre
    local_restarts=2,             # seeds drawn inside the trust region around the seed
    # Trust region (continuity): an accepted solution moves at most max_joint_jump + jump_per_metre * goal step
    # (max |dq|, rad) from the seed. Continuous drags at 1 cm steps need well under 0.5 rad per solve while
    # branch switches measured 2.35-5.0 rad; a large paused move gets a
    # proportionally larger region. max_joint_jump None disables the guard (restarts may switch configuration).
    max_joint_jump=0.5,
    jump_per_metre=4.0,
    collision_check=True,         # report/prefer self-collision-free candidates (mj_collision)
)


def nearest_equivalent(q, reference, periodic):
    """`q` with every `periodic` coordinate (a hinge without limits) moved by whole turns to within pi of `reference`.

    The pose is unchanged; a motion from `reference` then turns such a joint the short way instead of the solver's
    winding (an unbounded search returned Kinova Gen3 targets 1.2e4 rad away, 2.5e6 motion steps)."""
    q = np.asarray(q, dtype=float)
    turns = np.where(periodic, np.round((q - np.asarray(reference, dtype=float)) / (2 * np.pi)), 0.)
    return q - turns * 2 * np.pi


def rotation_error(quaternion, wanted):
    """Rotation vector (rad) taking `quaternion` to `wanted`, both wxyz."""
    inverse = quaternion.copy(); inverse[1:] *= -1
    delta = np.empty(4); mujoco.mju_mulQuat(delta, wanted, inverse)
    if delta[0] < 0: delta *= -1
    norm = np.linalg.norm(delta[1:])
    return delta[1:] * (2 * np.arctan2(norm, delta[0]) / norm) if norm > 1e-12 else delta[1:] * 2


@dataclass(frozen=True)
class IkProblem:
    """Facts one backend needs; all derived from the binding/descriptor/prepared model."""
    model_xml: str
    site: str
    joints: tuple
    actuators: tuple
    qpos_indices: tuple
    dof_indices: tuple
    lower: tuple
    upper: tuple
    mount_pose: tuple
    home: tuple
    home_full: tuple
    centre: tuple
    coordinates: tuple            # (local qpos address, global joint_q index) for every bound coordinate
    instance: str = ''
    periodic: tuple = ()          # per joint: a hinge with neither joint nor actuator limit (continuous); () = none
    tcp: str = 'default'
    options: dict = field(default_factory=dict)

    @classmethod
    def from_binding(cls, binding, descriptor, options=None):
        model = mujoco.MjModel.from_xml_path(binding.kinematic_xml)
        lower, upper, periodic = [], [], []
        for joint, actuator in zip(descriptor['joints'], descriptor['actuators'], strict=True):
            native = model.joint(joint)
            if int(native.type[0]) not in (2, 3): raise ValueError('TCP requires scalar joints')
            low, high = binding.ranges[actuator] or (-np.inf, np.inf)
            if native.limited[0]: low, high = max(low, native.range[0]), min(high, native.range[1])
            if low > high: raise ValueError('empty actuator/joint limit intersection')
            lower.append(float(low)); upper.append(float(high))
            periodic.append(int(native.type[0]) == 3 and math.isinf(low) and math.isinf(high))
        qidx = tuple(int(model.joint(n).qposadr[0]) for n in descriptor['joints'])
        home_key = (getattr(binding, 'semantics', None) or {}).get('home')
        names = {model.key(i).name for i in range(model.nkey)}
        home_full = np.array(model.key(home_key).qpos) if home_key in names else model.qpos0.copy()
        home = np.clip(home_full[list(qidx)], lower, upper)
        centre = [0.5 * (lo + hi) if math.isfinite(lo) and math.isfinite(hi) else h for lo, hi, h in zip(lower, upper, home)]
        return cls(model_xml=str(binding.kinematic_xml), site=descriptor['site'], joints=tuple(descriptor['joints']),
                   actuators=tuple(descriptor['actuators']), qpos_indices=qidx,
                   dof_indices=tuple(int(model.joint(n).dofadr[0]) for n in descriptor['joints']),
                   lower=tuple(lower), upper=tuple(upper), mount_pose=tuple(float(v) for v in binding.mount_pose),
                   home=tuple(float(v) for v in home), home_full=tuple(float(v) for v in home_full),
                   centre=tuple(float(v) for v in centre),
                   coordinates=tuple((int(model.joint(name).qposadr[0]), int(index)) for name, index in binding.coordinates.items()),
                   instance=getattr(binding, 'instance', ''), tcp=descriptor.get('tcp', 'default'), options=dict(options or {}),
                   periodic=tuple(periodic))


@dataclass
class IkResult:
    q: np.ndarray
    position_error_m: float       # robot-local, same metric as the world residual
    orientation_error_rad: float
    iterations: int
    restarts: int
    collision_free: bool
    contacts: int
    joint_jump_rad: float         # max |q - seed|
    switch_jump_rad: float | None  # a rejected restart reached the target, this far from the seed
    budget_exhausted: bool
    backend: str
    trust_radius_rad: float | None = None
    objective_sha256: str | None = None
    fallback: dict | None = None
    time_ms: float = 0.


class Kinematics:
    """FK, Jacobian, pose error and self-collision on a private copy of the prepared MJCF."""

    def __init__(self, problem, model=None):
        self.problem = problem
        self.model = model or mujoco.MjModel.from_xml_path(problem.model_xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.site = m.site(problem.site).id
        self.qidx = np.array(problem.qpos_indices, dtype=int)
        self.didx = np.array(problem.dof_indices, dtype=int)
        # Bodies with the same nearest IK joint move together, including closed fingers.
        active = set(m.dof_bodyid[self.didx])
        link = np.zeros(m.nbody, dtype=int)
        for body in range(1, m.nbody):
            link[body] = body if body in active else link[m.body_parentid[body]]
        self._geom_link = link[m.geom_bodyid]
        self.lower = np.array(problem.lower); self.upper = np.array(problem.upper)
        self.base = np.array(problem.home_full)
        self._jp = np.zeros((3, self.model.nv)); self._jr = np.zeros((3, self.model.nv))

    def set_base(self, qpos):
        # Coordinates outside the IK chain (fingers, other joints) keep their live values.
        self.base = np.array(qpos, dtype=float)

    def pose(self, q):
        d = self.data
        d.qpos[:] = self.base; d.qpos[self.qidx] = q
        mujoco.mj_kinematics(self.model, d); mujoco.mj_comPos(self.model, d)
        quat = np.empty(4); mujoco.mju_mat2Quat(quat, d.site_xmat[self.site])
        return d.site_xpos[self.site].copy(), quat

    def error(self, q, goal):
        position, quat = self.pose(q)
        return np.concatenate((goal[0] - position, rotation_error(quat, goal[1])))

    def jacobian(self):
        # Valid for the configuration of the last pose() call.
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return np.vstack((self._jp[:, self.didx], self._jr[:, self.didx]))

    def proximity(self, q, detect):
        """[(distance, d distance / d q_arm)] for the model's own collision pairs closer than `detect` (m)."""
        model = self.model
        if getattr(self, '_near', None) is None or self._near[0] != detect:
            # Raised geom margins report near pairs; filters/excludes stay the model's own. The margins are swapped
            # into this private model only for the collision call (reloading a margin copy cost ~60 ms).
            self._near = (detect, np.maximum(model.geom_margin, detect), np.zeros_like(model.geom_gap), mujoco.MjData(model))
        _, margin, gap, d = self._near
        d.qpos[:] = self.base; d.qpos[self.qidx] = q
        mujoco.mj_kinematics(model, d); mujoco.mj_comPos(model, d)
        saved = model.geom_margin.copy(), model.geom_gap.copy()
        model.geom_margin[:] = margin; model.geom_gap[:] = gap
        try:
            mujoco.mj_collision(model, d)
        finally:
            model.geom_margin[:], model.geom_gap[:] = saved
        result, jp1, jp2 = [], np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for contact in d.contact[:d.ncon]:
            if contact.dist >= detect or self._geom_link[contact.geom1] == self._geom_link[contact.geom2]: continue
            b1, b2 = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            normal = np.array(contact.frame[:3])  # from geom1 towards geom2
            mujoco.mj_jac(model, d, jp1, None, contact.pos, b1); mujoco.mj_jac(model, d, jp2, None, contact.pos, b2)
            result.append((float(contact.dist), normal @ (jp2 - jp1)[:, self.didx]))
        return result

    def contacts(self, q):
        d = self.data
        d.qpos[:] = self.base; d.qpos[self.qidx] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_collision(self.model, d)
        if not d.ncon: return 0
        links = self._geom_link[d.contact.geom]
        return int(np.count_nonzero(links[:, 0] != links[:, 1]))


def _ok(e):
    return float(np.linalg.norm(e[:3])) < POSITION_SUCCESS_M and float(np.linalg.norm(e[3:])) < ORIENTATION_SUCCESS_RAD


def _score(e, contacts):
    # Lexicographic: full-pose success, self-collision free, position within tolerance, then residuals.
    p, o = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
    return (not _ok(e), contacts > 0, p >= POSITION_SUCCESS_M, p if p >= POSITION_SUCCESS_M else 0., o)


class Backend:
    """Warm start, trust region, deterministic restarts within a time budget, self-collision filter and continuity.

    Subclasses implement `_core(seed, goal, end, box) -> (q, iterations)` (solve inside the joint box) and may
    override `_prepare`, `_polish` and `_needs_fix`; `budget_s` bounds the whole solve (all phases). Continuity: every
    accepted solution stays within the trust radius
    r = max_joint_jump + jump_per_metre * |goal step| of the seed, where the goal step is the pose distance
    (m, plus orientation_scale m/rad) from the previous goal (or from the seed's TCP when there is none). The
    warm start is solved inside that box; restart solutions outside it are configuration switches: they are
    never taken, and one that reaches the target is reported (`switch_jump_rad`).
    """
    name = ''
    defaults = {}
    # Share of the solve budget kept back from the restarts while the current choice still needs the repair/polish
    # stages (`_needs_fix`); those stages then run until the end of the budget. Backends without them keep 0.
    fix_reserve = 0.

    def __init__(self, problem, objective=None):
        self.problem = problem
        unknown = set(problem.options) - set(COMMON_OPTIONS) - set(self.defaults)
        if unknown: raise ValueError(f'unknown {self.name} IK options {sorted(unknown)}')
        self.options = {**COMMON_OPTIONS, **self.defaults, **problem.options}
        jump = self.options['max_joint_jump']
        if jump is not None and (isinstance(jump, bool) or not jump > 0): raise ValueError('max_joint_jump must be positive or null')
        for key in ('jump_per_metre', 'max_step'):
            if isinstance(self.options[key], bool) or not self.options[key] >= 0: raise ValueError(key + ' must be non-negative')
        for key in ('restarts', 'local_restarts'):
            value = self.options[key]
            if isinstance(value, bool) or int(value) != value or not 0 <= value <= 64: raise ValueError(key + ' must be an integer in [0, 64]')
        self.home = np.array(problem.home); self.centre = np.array(problem.centre)
        self.lower = np.array(problem.lower); self.upper = np.array(problem.upper)
        # Unbounded hinges only: a caller's box (ik_track's per-step delta) keeps its own limits.
        self.periodic = (np.array(problem.periodic or [False] * len(problem.joints), dtype=bool)
                         & np.isinf(self.lower) & np.isinf(self.upper))

    def _prepare(self, qpos, goal, seed, previous, params):
        self.kin.set_base(qpos)

    def _polish(self, q, goal, end, box, cap=None):
        return None

    def _needs_fix(self, best):
        return False

    def _fix(self, best, goal, end, box, check, cap=None):
        """Repair a self-colliding choice, then polish a position outside tolerance (no-ops without those stages)."""
        iterations = 0
        if best[3] and hasattr(self, '_repair'):
            # Self-collision filter: no collision-free candidate inside the trust region so far; repair the choice.
            repaired = self._repair(best[1], goal, end, box, cap)
            iterations += repaired[1]
            candidate = self._candidate(repaired[0], goal, check)
            if candidate[0] < best[0]: best = candidate
        # The polish is bounded by priority_iterations and by the solve deadline.
        if float(np.linalg.norm(best[2][:3])) >= POSITION_SUCCESS_M:
            polished = self._polish(best[1], goal, end, box, cap)
            if polished is not None:
                iterations += polished[1]
                candidate = self._candidate(polished[0], goal, check)
                if candidate[0] < best[0]: best = candidate
        return best, iterations

    def radius(self, seed, goal, previous_goal):
        jump = self.options['max_joint_jump']
        if jump is None: return None
        if previous_goal is None:
            position, quat = self.kin.pose(seed); previous_goal = (position, quat.copy())
        step = float(np.linalg.norm(goal[0] - previous_goal[0])) + ORIENTATION_SCALE * float(np.linalg.norm(rotation_error(previous_goal[1], goal[1])))
        return float(jump) + float(self.options['jump_per_metre']) * step

    def _restart_seeds(self, seed, goal, box):
        key = np.round(np.concatenate(goal), 6).tobytes()
        rng = np.random.default_rng(int(hashlib.sha256(key).hexdigest()[:16], 16))
        finite = np.isfinite(self.lower) & np.isfinite(self.upper)
        low = np.where(finite, self.lower, -np.pi); high = np.where(finite, self.upper, np.pi)
        local = []
        if box is not None:
            lo = np.where(np.isfinite(box[0]), box[0], seed - np.pi); hi = np.where(np.isfinite(box[1]), box[1], seed + np.pi)
            local = [rng.uniform(lo, hi) for _ in range(int(self.options['local_restarts']))]
        far = [self.home, self.centre] + [rng.uniform(low, high) for _ in range(int(self.options['restarts']))]
        return local, far

    def _candidate(self, q, goal, check):
        e = self.kin.error(q, goal)
        contacts = self.kin.contacts(q) if check else 0
        return (_score(e, contacts), q, e, contacts)

    def solve(self, seed, goal, *, qpos, previous=None, previous_goal=None, budget_s=None, params=None):
        started = time.perf_counter()
        # One deadline for the whole solve (core, restarts, repair, polish); the restarts stop `reserve` earlier while
        # the best choice still needs repair/polish. A phase checks it before every iteration (overrun <= 1 iteration).
        end = started + budget_s if budget_s else None
        reserve = self.fix_reserve * budget_s if budget_s else 0.
        # Budgeted warm-started frames cap each repair/polish pass and the number of restarts.
        # Both backends cap the core at drag_fix_iterations (default 2); first frames keep their original limits.
        # Counts determine the work unless the safety deadline truncates it; unfinished repair continues next frame.
        cap = self.options.get('drag_fix_iterations') if previous is not None and budget_s else None
        most = int(self.options['drag_restarts']) if cap is not None else None
        seed = np.clip(np.asarray(seed, dtype=float), self.lower, self.upper)
        goal = (np.asarray(goal[0], dtype=float), np.asarray(goal[1], dtype=float))
        if previous_goal is not None:
            previous_goal = (np.asarray(previous_goal[0], dtype=float), np.asarray(previous_goal[1], dtype=float))
        self._prepare(qpos, goal, seed, previous, params or {})
        check = self.options['collision_check']
        radius = self.radius(seed, goal, previous_goal)
        box = None if radius is None else (np.maximum(self.lower, seed - radius), np.minimum(self.upper, seed + radius))
        q, iterations = self._core(seed, goal, end, box)
        best = self._candidate(nearest_equivalent(q, seed, self.periodic), goal, check)
        restarts, exhausted, switch = 0, False, None
        done = lambda: _ok(best[2]) and not best[3]
        if previous is not None and self._needs_fix(best):
            # Continuity first: a warm start from the previous accepted solution (a drag) is repaired/polished before
            # any restart; restarts then only replace it with a better-scored candidate inside the trust region.
            best, more = self._fix(best, goal, end, box, check, cap); iterations += more
        if not done():
            local, far = self._restart_seeds(seed, goal, box)
            for phase, seeds in (('local', local), ('far', far)):
                for start in seeds:
                    if most is not None and restarts >= most: break
                    limit = end - reserve if end is not None and self._needs_fix(best) else end
                    if limit is not None and time.perf_counter() > limit:
                        exhausted = True; break
                    q2, it2 = self._core(start, goal, limit, box if phase == 'local' else None); restarts += 1; iterations += it2
                    q2 = nearest_equivalent(q2, seed, self.periodic)
                    candidate = self._candidate(q2, goal, check)
                    distance = float(np.max(np.abs(q2 - seed))) if len(seed) else 0.
                    if radius is None or distance <= radius:
                        if candidate[0] < best[0]: best = candidate
                    elif _ok(candidate[2]) and not candidate[3] and (switch is None or distance < switch):
                        switch = distance
                    # A far solution is only diagnostic; one is enough to report the switch.
                    if done() or (switch is not None and phase == 'far'): break
                if exhausted or done() or switch is not None or (most is not None and restarts >= most): break
        best, more = self._fix(best, goal, end, box, check, cap); iterations += more
        _, q, e, contacts = best
        if not np.isfinite(q).all(): raise ValueError('nonfinite IK solution')
        q = nearest_equivalent(q, seed, self.periodic)
        if _ok(e) and not contacts: switch = None
        return IkResult(q=q, position_error_m=float(np.linalg.norm(e[:3])), orientation_error_rad=float(np.linalg.norm(e[3:])),
                        iterations=int(iterations), restarts=restarts, collision_free=contacts == 0, contacts=int(contacts),
                        joint_jump_rad=float(np.max(np.abs(q - seed))) if len(seed) else 0., switch_jump_rad=switch,
                        budget_exhausted=exhausted, backend=self.name, trust_radius_rad=radius,
                        time_ms=(time.perf_counter() - started) * 1e3)
