"""Apply a task's seeded start-state draw (base.contracts.scene.start_state) to a reset single-world execution.

The owner calls ``apply_start(execution, spec, seed)`` right after ``execution.reset()`` (the worker ``reset`` command
with a ``start`` payload, or the in-process evaluation Env). Each attempt writes its draw on top of the scene's own
start (free-joint coordinates of the moved bodies, object joint coordinates, zero velocities; robots untouched) and is
checked with the reset-set row check (app.learning.init_state.reset_sets.Builder.validate): the written state must not
overlap (rubric PHY-01, ``PENETRATION_M``) and after ``settle_steps`` control steps no body outside the robots may move
more than REST_M / turn more than REST_DEG (PHY-02: an unsupported object falls, a pushed one slides; jointed parts
answer to their joints and the scene behaviour and are checked for overlap only). Both checks are
relative to the scene's own start measured the same way, so an overlap or a slow creep the authored scene already has
is not charged to the draw. The first accepted attempt is written again after a fresh reset, so the episode starts at
step 0 from exactly that state; with no accepted attempt the scene's own start is kept (``fallback``).

Everything here is a pure function of (scene, spec, seed) on one device: the draws come from the seeded generator and
the checks from the deterministic solver, so the same seed gives the same start (``digest``).
"""
import hashlib
import json
import weakref

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.threads import thread_joint_names
from ars.base.contracts.robots.acceptance import REST_DEG, REST_M
from ars.base.contracts.scene import start_state as contract
from ars.base.contracts.scene.rules import resolve

PENETRATION_M = .001   # rubric PHY-01 penetration_max_m (= reset_sets.PENETRATION_M; tests/unit/test_start_state.py)
BASELINE_SLACK_M = 1e-4  # an overlap the scene's own start has may deepen this much before it counts
_BASELINES = weakref.WeakKeyDictionary()  # execution -> {spec json: scene-start measure}


def _pose(row):
    return np.asarray(row[:3], float), Rotation.from_quat(row[3:7])


class _Plan:
    """What a spec moves in this execution: free-joint slices of the object groups and the object joints."""

    def __init__(self, execution, spec):
        from ars.world.physics.probes.inspection import (free_bodies, joint_layout, penetration_pipeline, shape_bodies,
                                                         welded_shapes)
        layout = joint_layout(execution)
        self.e = execution
        self.body_labels = layout['body_labels']
        robots = [r.name for r in (*getattr(execution.config, 'model_robots', ()), *getattr(execution.config, 'robots', ()))]
        self.robot_bodies = {i for i, label in enumerate(self.body_labels) if any(label.startswith(r + '/') for r in robots)}
        free = free_bodies(execution)
        self.free = free
        self.groups = []
        for index, entry in enumerate(spec['objects']):
            bodies = []
            for name in entry['bodies']:
                hits = [b for b, info in free.items() if info['label'] == name or info['label'].startswith(name + '/')]
                hits = [b for b in hits if b not in self.robot_bodies]
                if not hits:
                    raise ValueError(f'start_state.objects[{index}]: {name!r} is not a free body of the scene '
                                     f'(free bodies: {sorted(free[b]["label"] for b in free if b not in self.robot_bodies)[:20]})')
                bodies += [b for b in sorted(hits) if b not in bodies]
            self.groups.append(bodies + self._thread_carriers(bodies))
        moved = [b for g in self.groups for b in g]
        if len(set(moved)) != len(moved):
            raise ValueError('start_state.objects: a body is in two entries')
        joints = layout['joints']
        labels = [j['label'] for j in joints]
        self.joints = []
        for index, entry in enumerate(spec['joints']):
            row = joints[resolve(labels, entry['joint'])]
            if row['child'] in self.robot_bodies:
                raise ValueError(f'start_state.joints[{index}]: {entry["joint"]!r} is a robot joint (robot starts are scene initial_joints)')
            if row['type'] not in ('REVOLUTE', 'PRISMATIC'):
                raise ValueError(f'start_state.joints[{index}]: {entry["joint"]!r} is not a hinge or slide joint')
            self.joints.append((row['q_start'], row['lower'], row['upper'], entry))
        self.collision = penetration_pipeline(execution, publish=False)  # checkpoints digest the model
        self.welded = welded_shapes(execution)
        self.shape_bodies = shape_bodies(execution)
        # The rest check watches the loose objects (free bodies outside the robots): a jointed part answers to its
        # joint and the scene behaviour (a spring-return switch swings back by design), so only overlap checks it.
        self.watched = sorted(b for b in free if b not in self.robot_bodies)

    def _thread_carriers(self, bodies):
        """The hidden carriers of the threads whose counterpart is in ``bodies``: a carrier is a free body held at the
        thread axis of its counterpart, so a screwed pair moves as a whole only when the carrier moves with it."""
        behavior = self.e.config.behavior
        out = []
        for spec in behavior.threads if behavior is not None else ():
            if spec.counterpart.body == 'world' or resolve(self.body_labels, spec.counterpart.body) not in bodies:
                continue
            base = thread_joint_names(spec.id)['base']
            out += [b for b, info in self.free.items() if info['label'] == base]
        return out

    # ---- state
    def coordinates(self, base_q, base_body_q, spec, values):
        """joint_q of the scene start (``base_q``, ``base_body_q``) with one draw applied."""
        q = np.array(base_q, dtype=np.float64)
        for entry, bodies, (dx, dy, yaw) in zip(spec['objects'], self.groups, values['objects']):
            first = np.asarray(base_body_q[bodies[0]][:3], float)
            pivot = np.array([*(entry['pivot_m'] or first[:2]), 0.])
            turn = Rotation.from_euler('z', yaw)
            for body in bodies:
                position, rotation = _pose(base_body_q[body])
                self._place(q, body, turn.apply(position - pivot) + pivot + [dx, dy, 0.], turn * rotation)
        for (start, low, high, entry), offset in zip(self.joints, values['joints']):
            value = float(base_q[start]) + offset
            if not low - 1e-9 <= value <= high + 1e-9:
                raise ValueError(f'start_state.joints: {entry["joint"]!r} offset {offset:.6g} leaves the joint range '
                                 f'[{low:.6g}, {high:.6g}] (initial {float(base_q[start]):.6g})')
            q[start] = value
        return q

    def _place(self, q, body, position, rotation):
        """Free-joint coordinates putting ``body`` at a world pose (reset_sets.Builder.place)."""
        joint = self.free[body]
        p_pos, p_rot = _pose(joint['parent_pose'])
        c_pos, c_rot = _pose(joint['child_pose'])
        rot = p_rot.inv() * rotation * c_rot
        pos = p_rot.inv().apply(position + rotation.apply(c_pos) - p_pos)
        q[joint['q_start']:joint['q_start'] + 7] = [*pos, *rot.as_quat()]

    def write(self, q):
        self.e.reset()
        self.e.robots.apply_carry([(0, [float(v) for v in q])])

    def body_q(self):
        return np.asarray(self.e.snapshot()['body_q'], float)

    # ---- checks (reset_sets.Builder.penetration / validate)
    def overlaps(self):
        from ars.world.physics.probes.inspection import read_penetration
        with self.e.read_state() as state:
            rows = read_penetration(self.e, state, self.collision)['rows']
        out = {}
        for row in rows:
            pair = tuple(sorted(int(s) for s in row['shape_indices']))
            if row['collision_enabled'] and not set(pair) <= self.welded:
                out[pair] = max(out.get(pair, 0.), float(row['depth_mm']) / 1e3)
        return out

    def measure(self, settle_steps):
        """(overlaps {shape pair: depth m}, moved_m [bodies], turned_deg [bodies]) of the written state."""
        overlaps = self.overlaps()
        before = self.body_q()
        self.e.step(settle_steps)
        after = self.body_q()
        if not np.isfinite(after).all():
            return overlaps, None, None
        index = self.watched
        moved = np.linalg.norm(after[index, :3] - before[index, :3], axis=1)
        a, b = before[index, 3:], after[index, 3:]
        dot = np.clip(np.abs(np.sum(a * b, axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), 0., 1.)
        return overlaps, moved, np.degrees(2 * np.arccos(dot))

    def judge(self, measured, baseline):
        overlaps, moved, turned = measured
        if moved is None:
            return 'nonfinite', {}
        reference, base_moved, base_turned = baseline
        excess = {pair: depth for pair, depth in overlaps.items()
                  if depth > max(PENETRATION_M, reference.get(pair, 0.) + BASELINE_SLACK_M)}
        if excess:
            pair, depth = max(excess.items(), key=lambda kv: kv[1])
            labels = [self.body_labels[self.shape_bodies[s]] if self.shape_bodies[s] >= 0 else 'world' for s in pair]
            return 'penetration', dict(penetration_m=round(depth, 6), bodies=labels)
        slide = moved - base_moved
        spin = turned - base_turned
        k = int(np.argmax(np.maximum(slide / REST_M, spin / REST_DEG))) if len(slide) else 0
        if len(slide) and (slide[k] > REST_M or spin[k] > REST_DEG):
            return 'settle', dict(body=self.body_labels[self.watched[k]], moved_m=round(float(moved[k]), 6),
                                  turned_deg=round(float(turned[k]), 4))
        return None, {}


def _digest(execution):
    state = execution.snapshot()
    payload = json.dumps(dict(body_q=np.asarray(state['body_q'], np.float32).round(7).tolist(),
                              joint_q=np.asarray(state['joint_q'], np.float32).round(7).tolist()), separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def apply_start(execution, raw_spec, seed):
    """Draw, check and write the start of episode ``seed`` (execution freshly reset). Returns the owner record
    (ars.start-state.v1): the accepted draw, its attempt, the rejected attempts with their reasons, and the digest of
    the written state. World-tagged: never handed to a policy-tier caller."""
    spec = contract.validate(raw_spec)
    if type(seed) is not int or seed < 0:
        raise ValueError('start_state seed: a non-negative integer')
    plan = _Plan(execution, spec)
    snapshot = execution.snapshot()
    base_q, base_body_q = list(snapshot['joint_q']), [list(r) for r in snapshot['body_q']]
    cache = _BASELINES.setdefault(execution, {})  # off the execution: checkpoints audit its fields
    key = json.dumps(spec, sort_keys=True)
    if key not in cache:
        # The scene's own start measured exactly as a draw is (written, overlaps, settle), once per execution.
        plan.write(plan.coordinates(base_q, base_body_q, spec, contract.nominal(spec)))
        overlaps, moved, turned = plan.measure(spec['settle_steps'])
        if moved is None:
            raise ValueError("start_state: the scene's own start is not finite after the rest check")
        cache[key] = (overlaps, moved, turned)
    baseline = cache[key]
    rejected, accepted, values = [], None, None
    for attempt in range(spec['attempts']):
        candidate = contract.draw(spec, seed, attempt)
        q = plan.coordinates(base_q, base_body_q, spec, candidate)
        plan.write(q)
        reason, measure = plan.judge(plan.measure(spec['settle_steps']), baseline)
        if reason is None:
            accepted, values = attempt, candidate
            break
        rejected.append(dict(attempt=attempt, reason=reason, **measure))
    if accepted is None:
        values = contract.nominal(spec)
    plan.write(plan.coordinates(base_q, base_body_q, spec, values))
    return dict(schema=contract.SCHEMA, seed=seed, attempt=accepted, fallback=accepted is None,
                objects=[dict(bodies=entry['bodies'], x_m=v[0], y_m=v[1], yaw_deg=float(np.degrees(v[2])))
                         for entry, v in zip(spec['objects'], values['objects'])],
                joints=[dict(joint=entry['joint'], offset=v) for entry, v in zip(spec['joints'], values['joints'])],
                rejected=rejected, digest=_digest(execution))
