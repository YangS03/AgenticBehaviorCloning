"""Shared fixtures for the IK backend tests: prepared Menagerie arms as backend problems (no physics)."""
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import types

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / 'third_party/mujoco_menagerie'
_CACHE = {}


def mink_available():
    return all(importlib.util.find_spec(name) is not None for name in ('mink', 'qpsolvers', 'daqp'))


def menagerie_available():
    return (MENAGERIE / '.git').exists()


def prepared(pack):
    """(binding-like namespace, descriptor) of a content robot pack prepared from the Menagerie checkout."""
    if pack not in _CACHE:
        from ars.world.robots.manager import RobotManager
        cache = Path(tempfile.mkdtemp(prefix='ik-', dir=os.environ.get('ARS_TEST_TMP')))
        robot = RobotManager(MENAGERIE, cache).prepare(next((ROOT / 'content/robots').rglob(f'{pack}/manifest.json')))
        model = mujoco.MjModel.from_xml_path(str(robot.xml))
        semantics = robot.ir.semantics
        frame = (semantics.get('tcp_frames') or {}).get('default') or dict(
            site=semantics.get('tcp', {}).get('site', 'ars_tcp'), joints=semantics['joint_groups']['arm'],
            actuators=semantics['channels']['arm']['actuators'])
        ranges = {a['name']: tuple(a['ctrlrange']) if a['ctrllimited'] else None for a in robot.ir.actuators}
        binding = types.SimpleNamespace(kinematic_xml=str(robot.xml), ranges=ranges, semantics=semantics, instance='arm',
                                        mount_pose=(0., 0., 0., 0., 0., 0., 1.),
                                        coordinates={model.joint(j).name: int(model.joint(j).qposadr[0]) for j in range(model.njnt)})
        _CACHE[pack] = (binding, dict(site=frame['site'], joints=list(frame['joints']), actuators=list(frame['actuators']), tcp='default'))
    return _CACHE[pack]


def backend(pack, name='local_lm', options=None, objective=None, params=None):
    from ars.world.robots.ik import create_backend
    from ars.world.robots.ik.problem import IkProblem
    binding, descriptor = prepared(pack)
    problem = IkProblem.from_binding(binding, descriptor, options or {})
    return create_backend(name, problem, objective, params)


class Arm:
    """Ground-truth sampling on the backend's own kinematics (robot-local frame)."""

    def __init__(self, solver):
        self.b = solver; self.kin = solver.kin
        self.lower, self.upper = np.array(solver.problem.lower), np.array(solver.problem.upper)
        self.home = np.array(solver.problem.home); self.qpos = np.array(solver.problem.home_full)
        self.kin.set_base(self.qpos)

    def fk(self, q):
        p, quat = self.kin.pose(q)
        return p.copy(), quat.copy()

    def solve(self, seed, goal, previous=None, budget=None):
        return self.b.solve(seed, goal, qpos=self.qpos, previous=previous, budget_s=budget)

    def targets(self, per=20, seed=0):
        """Collision-free FK targets in six categories (low_near, close_body, singular, near_limit, far, general)."""
        rng = np.random.default_rng(seed); pool = []
        base = self.fk(self.home)[0]
        while len(pool) < 40 * per:
            q = rng.uniform(self.lower, self.upper)
            if self.kin.contacts(q): continue
            p, quat = self.fk(q)
            self.kin.pose(q); jac = self.kin.jacobian()
            pool.append((q, p, quat, math.sqrt(max(0., np.linalg.det(jac @ jac.T)))))
        cut = np.percentile([w for *_, w in pool], 10)
        reach = max(np.linalg.norm(p) for _, p, _, _ in pool)
        cats = {k: [] for k in ('low_near', 'close_body', 'singular', 'near_limit', 'far', 'general')}
        for q, p, quat, w in pool:
            rxy = math.hypot(p[0], p[1]); margin = np.min(np.minimum(q - self.lower, self.upper - q) / (self.upper - self.lower))
            c = ('low_near' if p[2] < base[2] * 0.4 and 0.3 * reach < rxy < 0.7 * reach else 'close_body' if rxy < 0.3 * reach
                 else 'singular' if w < cut else 'near_limit' if margin < 0.03 else 'far' if np.linalg.norm(p) > 0.85 * reach else 'general')
            cats[c].append((q, (p, quat)))
        return [(c, q, goal) for c, items in cats.items() for q, goal in items[:per]]

    def contorted(self, n, seed=1):
        rng = np.random.default_rng(seed)
        return [rng.uniform(self.lower, self.upper) for _ in range(n)]

    def line(self, a, b, quat, step=0.01):
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
        return [((1 - t) * a + t * b, quat) for t in np.linspace(0, 1, n)]

    def drag(self, goals, q0, budget=0.03):
        q = np.array(q0, dtype=float); rows = []
        for goal in goals:
            r = self.solve(q, goal, previous=q, budget=budget)
            rows.append((r, float(np.max(np.abs(r.q - q))))); q = r.q
        return rows


def ok(r):
    return r.position_error_m < 1e-3 and r.orientation_error_rad < 1e-2
