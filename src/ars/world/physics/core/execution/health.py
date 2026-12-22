"""Single-world health signals read from a live Execution (editor, pipeline, replay).

Produces the per-control-step row that :mod:`ars.base.sim.health` grades (``ars.run-health.v1`` signal contract; the
multi-world WorldExecution hook produces the same keys on device). Everything here is a host read of arrays the
state publish already copies, plus the backend's own contact list; nothing is stepped or mutated.
"""
from __future__ import annotations

from functools import cache

import numpy as np

INT_SIGNALS = frozenset(('nonfinite', 'particle_pass_through', 'deepest_pair', 'contact_count', 'contact_capacity',
    'constraint_count', 'constraint_capacity', 'overflow_events', 'overflow_bits',
    'solver_iterations', 'solver_iterations_cap'))


@cache
def _dtype(key):
    if key in ('step', 'limit_joint'):return np.int64
    if key == 'time_s':return np.float64
    if key in ('det_downgraded', 'robot_contact'):return np.bool_
    return np.int32 if key in INT_SIGNALS else np.float32


def _quat_to_mat(q):
    x, y, z, w = q.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(-1, 3, 3)


class SingleWorldSignals:
    """Reads the health signal row of a single-world Execution; keeps the sticky 'has contacted' body flags."""

    def __init__(self, execution, contacts):
        self.e = e = execution
        self.publication = None
        m = e.model
        import newton
        self.free = (m.joint_child.numpy()[m.joint_type.numpy() == int(newton.JointType.FREE)].astype(np.int64)
                     if m.joint_count else np.zeros(0, np.int64))
        robots = tuple(b.instance for b in e.model_bindings)
        labels = list(m.body_label)
        self.robot = np.array([i for i, n in enumerate(labels) if any(n.startswith(r + '/') for r in robots)], dtype=np.int64)
        self.free = self.free[~np.isin(self.free, self.robot)]
        # Contact body -1 denotes the world. Reserve the last slot for that sentinel.
        self.is_robot = np.zeros(m.body_count + 1, bool)
        self.is_robot[self.robot] = True
        self.is_free = np.zeros(m.body_count + 1, bool)
        self.is_free[self.free] = True
        self.robot_partners = np.zeros(m.body_count + 1, bool)
        self.instances = np.array([label.split('/', 1)[0] for label in labels], dtype=str)
        self.touched = np.zeros(m.body_count, bool)
        self.cuda = bool(m.device.is_cuda)
        self.mass = m.body_mass.numpy().astype(np.float64) if m.body_count else np.zeros(0)
        self.inertia = m.body_inertia.numpy().astype(np.float64) if m.body_count else np.zeros((0, 3, 3))
        self.com = m.body_com.numpy().astype(np.float64) if m.body_count else np.zeros((0, 3))
        self.gravity = m.gravity.numpy().astype(np.float64)[m.body_world.numpy()[self.free]] if len(self.free) else None
        # scalar joints with finite limits: (dof index, q index, lower, upper)
        self.joint_limits = self._joint_limits(m)
        self.edges = m.edge_indices.numpy()[:, 2:4] if getattr(m, 'edge_count', 0) else None
        self.edge_rest = None
        if self.edges is not None:
            rest = m.particle_q.numpy()
            self.edge_rest = np.linalg.norm(rest[self.edges[:, 0]] - rest[self.edges[:, 1]], axis=1)
        self.contacts = contacts
        self.iterations_cap = contacts.iterations_cap if contacts is not None else 0

    @staticmethod
    def _joint_limits(m):
        import newton
        if not m.joint_count:
            return np.zeros((0, 4))
        qstart, dstart, jtype = m.joint_q_start.numpy(), m.joint_qd_start.numpy(), m.joint_type.numpy()
        lower, upper = m.joint_limit_lower.numpy(), m.joint_limit_upper.numpy()
        scalar = {int(newton.JointType.PRISMATIC), int(newton.JointType.REVOLUTE)}
        rows = []
        for j in range(m.joint_count):
            if int(jtype[j]) not in scalar:
                continue
            d = int(dstart[j])
            lo, hi = float(lower[d]), float(upper[d])
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                rows.append((d, int(qstart[j]), lo, hi))
        return np.array(rows, dtype=np.float64).reshape(-1, 4)

    # ---- the row -------------------------------------------------------------------------------------------------
    def row(self, host):
        if self.publication is not None:
            return {k: v.copy() for k, v in self.publication.items()}
        e = self.e
        # Scalars here; one array per key in its signal dtype at the end (deepest_pair is already a (1, 2) array).
        out = dict(step=e.step_count, time_s=e.sim_time)
        body_q, body_qd = host['body_q'], host['body_qd']
        joint_q = host['joint_q']
        particle_q, particle_qd = host['particle_q'], host['particle_qd']
        out['nonfinite'] = sum(a.size - int(np.count_nonzero(np.isfinite(a))) for a in host.values() if a is not None)
        if e.model_bindings and host.get('joint_qd') is not None:  # a diverged robot is finite for a while
            from ars.world.physics.core.execution.speed_bounds import bound_of
            out['nonfinite'] += int(np.count_nonzero(np.abs(host['joint_qd']) > bound_of(e)))

        if e.config.particles:
            out['particle_pass_through'] = int(e.solver.pbf.measures.count.numpy()[0])

        depth = 0.0
        pair = np.array([[-1, -1]], np.int32)
        count = cap = nefc = njmax = bits = iters = 0
        robot_contact = False
        if self.contacts is not None:
            dist, geom, n0, n1, count, cap, nefc, njmax, bits, iters = self.contacts.read()
            if len(dist):
                free0, free1 = self.is_free[n0], self.is_free[n1]
                robot0, robot1 = self.is_robot[n0], self.is_robot[n1]
                isfree = free0 | free1
                robot_contact = bool(((robot0 & free1) | (robot1 & free0)).any())
                self.robot_partners[n1[robot0]] = True
                self.robot_partners[n0[robot1]] = True
                self.touched[n0[free0]] = True
                self.touched[n1[free1]] = True
                if isfree.any():
                    pen = np.where(isfree, -dist, -np.inf)
                    i = int(np.argmax(pen))
                    depth = max(0.0, float(pen[i]))
                    pair = geom[i:i+1].astype(np.int32)

        speed = up = energy = 0.0
        if body_qd is not None and len(self.free):
            v = body_qd[self.free, :3].astype(np.float64)  # Newton spatial velocity: linear first
            w = body_qd[self.free, 3:6].astype(np.float64)
            norms = np.linalg.norm(v, axis=1)
            speed = float(norms.max()) if np.isfinite(norms).all() else float('inf')
            touched = self.touched[self.free]
            up = float(v[touched, 2].max()) if touched.any() else 0.0
            mass = self.mass[self.free]
            ke = 0.5 * (mass * (norms ** 2)).sum()
            rotation = _quat_to_mat(body_q[self.free, 3:7])
            wb = np.einsum('nji,nj->ni', rotation, w)
            ke += .5 * np.einsum('ni,nij,nj->', wb, self.inertia[self.free], wb)
            com_world = body_q[self.free, :3] + np.einsum('nij,nj->ni', rotation, self.com[self.free])
            pe = -(mass * (np.einsum('ij,ij->i', com_world, self.gravity))).sum()
            energy = float(ke + pe)
        out.update(max_body_speed=speed, energy_j=energy, max_body_up_speed=up, max_contact_depth=depth,
                   deepest_pair=pair, contact_count=count, contact_capacity=cap, constraint_count=nefc,
                   constraint_capacity=njmax, overflow_events=1 if bits else 0, overflow_bits=bits,
                   solver_iterations=iters, solver_iterations_cap=self.iterations_cap, robot_contact=robot_contact)

        excess = 0.0
        limit_joint = -1
        if joint_q is not None and len(self.joint_limits):
            q = joint_q[self.joint_limits[:, 1].astype(np.int64)]
            excursions = np.maximum(0.0, np.maximum(self.joint_limits[:, 2] - q, q - self.joint_limits[:, 3]))
            if self.contacts is not None and excursions.max() > 0:
                excursions[self.contacts.driven_limits(self.joint_limits, q)] = 0.0
            excess = float(excursions.max())
            if excess > 0:limit_joint = int(self.joint_limits[excursions.argmax(), 1])
        out.update(limit_joint=limit_joint, joint_limit_excess=excess)

        pspeed = stretch = 0.0
        if particle_qd is not None and len(particle_qd):
            pspeed = float(np.linalg.norm(particle_qd, axis=1).max())
            if self.edges is not None and self.edge_rest is not None and len(self.edges):
                length = np.linalg.norm(particle_q[self.edges[:, 0]] - particle_q[self.edges[:, 1]], axis=1)
                rest = np.where(self.edge_rest > 0, self.edge_rest, np.inf)
                stretch = float(np.maximum(0.0, length / rest - 1.0).max())
        depth, excess, intersections = (e._cloth_health(e, particle_q, body_q) if e.config.cloths else (0., 0., 0))
        out.update(particle_penetration_m=depth, particle_surface_excess_m=excess, cloth_intersecting_triangles=intersections,
                   particle_max_speed=pspeed, particle_max_edge_stretch=stretch, det_downgraded=self.cuda)
        return {key: value if key == 'deepest_pair' else np.array([value], _dtype(key)) for key, value in out.items()}

    def touched_instances(self):
        return np.unique(self.instances[self.robot_partners[:-1]]).tolist()

    def reset(self):
        self.publication = None
        self.touched[:] = False
        self.robot_partners[:] = False


def _plain(value):
    """JSON-ready copy of an invariants row (NumPy arrays and scalars become lists and numbers)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item() if isinstance(value, np.generic) else value


def effect_health(effects, state):
    """A health sample's effect_health: {effect name: Effect.invariants(state)} for every active effect (empty when it
    declares nothing). A raising hook publishes {"error": "<type>: <message>"}; the run goes on (rubric G-1: its EFF
    rows are not judged)."""
    from ars.base.contracts.physics.effects import declared_rows
    out = {}
    for e in effects:
        try:
            row = declared_rows(e.info, e.invariants(state) or {})
        except Exception as exc:  # noqa: BLE001 - an effect's self-check never stops the simulation
            row = {'error': f'{type(exc).__name__}: {exc}'[:300]}
        out[e.info.name] = _plain(row)
    return out


def row_to_json(row):
    """Flatten a single-world signal row to plain JSON scalars for the state publish."""
    return {k: np.asarray(v).reshape(-1)[:2].tolist() if k == 'deepest_pair' else np.asarray(v).reshape(-1)[0].item()
            for k, v in row.items()}


def row_from_json(d, worlds=1):
    """Inverse of :func:`row_to_json` for replay records (one sample -> one grading row)."""
    return {k: np.asarray(v, dtype=_dtype(k)).reshape(worlds, 2) if k == 'deepest_pair'
            else np.asarray([v], dtype=_dtype(k)) for k, v in d.items() if k != 'robot_touched'}


def grade_records(samples, thresholds=None, *, names=None, worlds=1):
    """Grade recorded samples (dicts with a ``run_health`` row from :func:`row_to_json`); samples without one are skipped."""
    from ars.base.sim.health import Thresholds, grade
    samples = list(samples)
    rows = (row_from_json(s['run_health'], worlds) for s in samples if isinstance(s, dict) and isinstance(s.get('run_health'), dict))
    result = grade(rows, worlds, thresholds or Thresholds(), names=names)
    first = result['first_failure']
    if first is not None and 'joint' in first:
        joints = {i: name for s in samples for robot in s.get('model_robots', []) for name, i in robot['coordinates'].items()}
        first['joint'] = joints.get(first['joint'], first['joint'])
    return result


if __name__ == '__main__':
    import json
    import sys
    from ars.base.sim.health import Thresholds
    request = json.load(sys.stdin)
    from ars.base.sim.health import grade
    print(json.dumps(grade((row_from_json(r) for r in request['rows'] if r is not None), thresholds=Thresholds(**request['thresholds']))))
