"""Reset-set builder: validated per-world initial states (ars.reset-set.v4) for one task.

Families (base.contracts.learning.reset_set.FAMILIES). `replay` takes states along an ars.replay.v1 report of the scene. The generated
reset families are: `reaching` (Cartesian workspace, downward cone, IK), `grasp` (held and lifted), `near_goal` (held
within 1.5 times the Goal tolerance), and `held_over_goal` (held object carried above the Goal); the OmniReset families
(`goal_dislodge`, `near_object`, `grasp_anywhere`, `reach_anywhere`) and `held_carry` are omnireset.py's. Held means
held whatever the end effector: the object follows a commanded lift of the TCP (Builder.held,
perturbations.static_held), no finger contacts. Task objects are the free bodies the Goal names as
subject; reaching and grasp move them on their support (x/y offset and yaw).

A candidate is written at rest and must not penetrate; generation then runs physics with the candidate's controls
(objects drop onto their support, the gripper reaches its command; grasp: descend, close, lift, hold). Its result with
zero velocity is the row, and every row is validated from the row itself: initial penetration <= PENETRATION_M
(rubric PHY-01), finite, and after `settle_steps` with the row's controls no body moves more than REST_M / REST_DEG
(PHY-02). A grasp only counts when the object rose with the gripper and stayed within SLIP_M of it: contact and
friction only, nothing welded or attached, contact parameters are the scene's.

The `trajectory` family writes rest or dynamic rows (params.state; trajectory_rows.py): a dynamic row is the
expert's moving state, not settled. The row kind is recorded per row (index[].state). Rows are dense in trajectory
time: one per recorded frame every `stride_s` (default 0.2 s, 5 Hz) up to the success step, plus every events.stride_s
(default 0.05 s, 20 Hz) inside the detected event windows (events.py; `events: false` turns them off), each with its
provenance.tau (time / success time); the family has no `count` and no time bins (trajectories.ResetSources).

Rows are written to a single-world Execution (reset, then apply_carry); the batched build (batched_rows.py) checks
dynamic trajectory rows over the worlds of a WorldExecution instead.

Parallel build (`workers` > 1): every attempt is a pure function of its attempt number (its seed and source derive
from it, and each attempt starts from a reset execution; trajectory rows number attempts per quota, the other families
build-wide), so worker processes, each with its own compiled scene, run attempts by number and the main process
consumes the outcomes in number order with the serial bookkeeping. A quota's attempts past its fill point are
discarded, so the set equals the serial one byte for byte. Batched build (`batch`): batched_rows.py.
"""
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.learning.reset_set import COLUMNS, FAMILIES, StateLayout, state_row
from ars.base.contracts.scene.rules import resolve
from ars.app.learning.init_state.fleet_reset_world import FleetResetWorld
from ars.app.learning.init_state import batched_rows, journal, omnireset, trajectory_rows
from ars.app.learning.init_state.family_sources import TRAJECTORY_FAMILIES, family_sources
from ars.app.learning.init_state.journal import write_npz
from ars.app.learning.init_state.reset_pool import Pool
from ars.world.physics.probes.inspection import state_names
from ars.world.robots.ik.problem import ORIENTATION_SUCCESS_RAD, POSITION_SUCCESS_M
from ars.base.contracts.robots.acceptance import REST_DEG, REST_M, SLIP_M
from ars.base.contracts.robots.playtest_config import read_config

PENETRATION_M = .001  # rubric PHY-01 penetration_max_m (tests/unit/test_reset_sets.py keeps them equal)
CONTACT_M = .001      # robot shapes closer than this to a body touch it (Builder.board_pin)
SETTLE_STEPS = 50
ATTEMPTS = 10         # candidates per requested state before a family stops short
MAX_OBJECT_TILT_DEG = 30.
PLACE = dict(object_xy_m=.1, drop_m=.003, relax_steps=100)
DEFAULTS = {
    'replay': dict(relax_steps=100),
    'trajectory': dict(trajectories=[], stride_s=.2, require_success=True, state='dynamic', events=True),
    'reaching': dict(PLACE, tcp_box=None),
    'grasp': dict(PLACE, depth_m=[0., .01], approach_m=.1, backoff_m=.005, lift_m=[.05, .15], move_steps=60,
                  dwell_steps=30, close_steps=100, hold_steps=300),
}
DEFAULTS['held_over_goal'] = dict(DEFAULTS['grasp'], move_steps=120, dwell_steps=60, above_goal_m=[.05, .15])
DEFAULTS['near_goal'] = dict(DEFAULTS['held_over_goal'], tolerance_scale=1.5)
DEFAULTS['trajectory_grasp'] = dict(trajectories=[], require_success=True, object_xy_m=.01, object_yaw_deg=15.,
                                    offset_m=.02, rotation_deg=11., finger_margin_m=.003, relax_steps=100, gripper='closed', open_fraction=.5)
# OmniReset families and held_carry (omnireset.py); max_tilt_deg, when not None, overrides the spec's
# max_object_tilt_deg for that family (the families placing parts at a random rest pose default it to 180).
DEFAULTS.update({name: dict({'max_tilt_deg': None}, **params) for name, params in omnireset.DEFAULTS.items()})
# Optional parameters: allowed in a spec and recorded in the manifest only when given.
# trajectory.penetration_check 'after_relax' (state rest only): the pre-relax check skips robot overlaps with held
# objects (the row check after the relax counts them, rejection 'penetration_after_relax').
# trajectory.goal_satisfied_give_up N: a quota whose first N attempts all ended goal_satisfied is abandoned (its
# remaining attempt numbers are skipped).
OPTIONS = {'trajectory': dict(penetration_check=('before_relax', 'after_relax'), goal_satisfied_give_up=None)}
# Tier tags of the manifest and build report (front.agent_terminal.backend.tags.TAGS): states and provenance are world state.
RESET_SET_FIELD_TAGS = {'*': 'world', 'schema': 'meta', 'seed': 'meta', 'scene_sha256': 'meta', 'task_sha256': 'meta',
                        'states': 'meta', 'layout': 'structure', 'families': 'structure', 'validation': 'structure',
                        'rejections': 'structure', 'timing': 'meta'}


class Rejected(Exception):
    """A candidate failed: args are its rejection reason and the measures that decided it."""
    def __init__(self, reason, **measure):
        super().__init__(reason)
        self.measure = measure


def _pose(transform):
    return np.asarray(transform[:3], float), Rotation.from_quat(transform[3:7])


def instant(goal):
    """The goal without hold_for/once/always/during wrappers (during: its condition): what one state satisfies."""
    from dataclasses import replace
    if goal.kind in ('hold_for', 'once', 'always', 'during'):
        return instant(goal.of[0])
    return replace(goal, of=tuple(instant(child) for child in goal.of)) if goal.of else goal


def leaves(goal):
    return [leaf for child in goal.of for leaf in leaves(child)] if goal.of else [goal]


class Builder(FleetResetWorld):
    def __init__(self, task, spec, *, device, cache):
        from ars.world.robots.ik.local import LocalKinematics
        from ars.world.robots.tcp import descriptors
        from ars.app.learning.speed import learning_speed
        from ars.world.scene.compiler import compile_scene
        self.task = task
        self.seed = spec.get('seed', 0)
        self.held_states = []
        # held objects of static trajectory frames by (trajectory, frame), and the batched build's hold-probe runner
        # (trajectories.held_frames)
        self.source_held, self.hold_rows = {}, None
        self.settle_steps = spec.get('settle_steps', SETTLE_STEPS)
        self.max_object_tilt_deg = spec.get('max_object_tilt_deg', MAX_OBJECT_TILT_DEG)
        self.e = e = learning_speed(compile_scene(task.scene, device=device, use_cuda_graph=device != 'cpu', cache=cache))
        snapshot = e.snapshot()
        self.actuators = sorted(i for b in e.model_bindings for i in b.actuators.values())
        self.layout = StateLayout(bodies=len(snapshot['body_q']), coords=len(snapshot['joint_q']),
                                  dofs=len(snapshot['joint_qd']), actuators=len(self.actuators), names=state_names(e))
        frames = [d for d in descriptors(e) if spec.get('robot') in (None, d['instance'])]
        if not frames:
            raise ValueError('no fixed-base robot with a TCP frame in this scene')
        self.tcp = frames[0]
        self.binding = next(b for b in e.model_bindings if b.instance == self.tcp['instance'])
        config = next((r for r in task.scene.model_robots if r.name == self.tcp['instance']), None)
        # The pack's playtest config decides whether a grasp's lift may discount servo sag (base.contracts.robots.acceptance).
        playtest = Path(config.pack).with_name('playtest.json') if config is not None else None
        self.playtest = read_config(playtest) if playtest is not None and playtest.exists() else {}
        ik = dict(getattr(config, 'ik', None) or {})
        # Any configuration reaching the target is a valid reset: no continuity guard from the seed.
        ik['options'] = {**ik.get('options', {}), 'max_joint_jump': None}
        self.ik = LocalKinematics(e, self.binding, self.tcp, ik=ik)
        self.arm_q = [self.binding.coordinates[j] for j in self.tcp['joints']]
        self.arm_u = [self.binding.actuators[a] for a in self.tcp['actuators']]
        self.lower, self.upper = np.array(self.ik.problem.lower), np.array(self.ik.problem.upper)
        self.grip = list(self.tcp['channels'].get('gripper', {}).get('actuators', []))
        self.labels = list(snapshot['body_names'])
        self.robot_bodies = {i for i, label in enumerate(self.labels)
                             if any(label.startswith(r.name + '/') for r in (*task.scene.model_robots, *task.scene.robots))}
        self.base = self.columns(np.asarray(state_row(snapshot, self.layout), np.float32))
        from ars.world.physics.probes.inspection import free_bodies, penetration_pipeline, shape_bodies, welded_shapes
        self.free = free_bodies(e)
        self.collision = penetration_pipeline(e)
        self.welded = welded_shapes(e)
        self.shape_bodies = shape_bodies(e)
        subjects = {resolve(self.labels, leaf.subject) for leaf in leaves(task.goal)
                    if leaf.kind in ('body_axis', 'object_link_axis', 'relative_pose')}
        names = spec.get('objects')
        self.objects = sorted(subjects & set(self.free)) if names is None else [resolve(self.labels, n) for n in names]
        if not self.objects or any(b not in self.free for b in self.objects):
            raise ValueError('task objects must be free bodies; name them in spec.objects')
        self.goal_bodies = subjects | {resolve(self.labels, leaf.frame) for leaf in leaves(task.goal)
                                      if leaf.kind in ('object_link_axis', 'relative_pose') and leaf.frame != 'world'}
        self.open, self.closed = self._gripper_ends(spec.get('gripper'))
        # spec.fixed_body_pose: the OmniReset families draw a board pose per attempt and record it (omnireset.py).
        self.board = omnireset.BoardPose(e, spec['fixed_body_pose'], self.labels) if spec.get('fixed_body_pose') else None
        local = np.asarray(self.tcp['local_pose'][:3], float)
        if np.linalg.norm(local) < .01:
            raise ValueError('TCP approach axis is undefined: the TCP site sits at its body origin')
        # Approach axis in the TCP frame: from the TCP body origin towards the site.
        self.approach = Rotation.from_quat(self.tcp['local_pose'][3:7]).inv().apply(local / np.linalg.norm(local))
        self.workspace = self.reachable_box()

    def source(self, row):
        cols = self.columns(row)
        self.source_poses = cols['body_q'].reshape(-1, 7).astype(float)
        self.write(cols['joint_q'], cols['ctrl'])
        self.e.step(1)
        contacts = self.contacts()
        self.allowed_supports = {body: self.goal_bodies | {
            c['shapes'][1 - side]['body_index'] for c in contacts for side, shape in enumerate(c['shapes'])
            if shape['body_index'] == body and c['constraint_active']}
            for body in self.objects}

    # ---- state access (single-world stand-in for R0's per-world reset) ----
    def columns(self, row):
        out, start = {}, 0
        for column, _, _ in COLUMNS:
            width = self.layout.width(column)
            out[column] = row[start:start + width]; start += width
        return out

    def write(self, q, ctrl, qd=None):
        """Reset, then joint coordinates, actuator inputs and joint velocities (zero when qd is None)."""
        self.e.reset()
        self.e.robots.apply_carry([(0, [float(v) for v in q])], controls=list(zip(self.actuators, map(float, ctrl))),
                                  velocities=() if qd is None else [(0, [float(v) for v in qd])])

    def body_q(self):
        return np.asarray(self.e.snapshot()['body_q'], float)

    def overlaps(self):
        from ars.world.physics.probes.inspection import read_penetration
        with self.e.read_state() as state:
            rows = read_penetration(self.e, state, self.collision)['rows']
        return rows

    def penetration(self, exempt=()):
        """Deepest counted overlap (m). Robot overlaps with an `exempt` body are not counted either."""
        rows = self.overlaps()

        def robot_on_exempt(row):
            a, b = (self.shape_bodies[s] for s in row['shape_indices'])
            return (a in self.robot_bodies and b in exempt) or (b in self.robot_bodies and a in exempt)
        # Overlaps between two shapes that never move (static scenery) are the same in every row: not counted (PHY-01).
        return max((r['depth_mm'] for r in rows if r['collision_enabled'] and not set(r['shape_indices']) <= self.welded
                    and not (exempt and robot_on_exempt(r))), default=0.) / 1e3

    def row(self):
        snapshot = self.e.snapshot()
        snapshot['body_qd'] = [[0.] * 6 for _ in snapshot['body_qd']]
        snapshot['joint_qd'] = [0.] * len(snapshot['joint_qd'])
        return np.asarray(state_row(snapshot, self.layout), np.float32), snapshot

    def validate(self, row):
        """Measures of one row (penetration_m, moved_m, turned_deg); raises Rejected: written at rest, it must not
        penetrate and must stay still."""
        if not np.isfinite(row).all():
            raise Rejected('nonfinite')
        cols = self.columns(row)
        self.write(cols['joint_q'], cols['ctrl'])
        penetration = self.penetration()
        if penetration > PENETRATION_M:
            raise Rejected('penetration', penetration_m=penetration)
        before = self.body_q()
        self.e.step(self.settle_steps)
        after = self.body_q()
        if not np.isfinite(after).all():
            raise Rejected('nonfinite')
        moved = float(np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max(initial=0.))
        a, b = before[:, 3:], after[:, 3:]
        dot = np.clip(np.abs(np.sum(a * b, axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), 0., 1.)
        turned = float(np.degrees(2 * np.arccos(dot)).max(initial=0.))
        if moved > REST_M or turned > REST_DEG:
            raise Rejected('settle', moved_m=moved, turned_deg=turned)
        return dict(penetration_m=penetration, moved_m=moved, turned_deg=turned)

    # ---- scene facts ----
    def contacts(self):
        from ars.world.physics.probes.contact_forces import read_contact_forces
        with self.e.read_state() as state:
            return read_contact_forces(self.e, state, max_contacts=4096)['contacts']

    def supports(self, contact, body):
        for side, shape in enumerate(contact['shapes']):
            other = contact['shapes'][1 - side]
            sign = 1 if side == 1 else -1
            if (shape['body_index'] == body
                    and other['body_index'] not in self.robot_bodies
                    and other['body_index'] in self.allowed_supports[body]
                    and contact['constraint_active'] and contact['force_normal_N'] > 0
                    and sign * contact['normal_world'][2] > 0 and sign * contact['force_world_N'][2] > 0):
                return True
        return False

    def robot_touches(self, bodies):
        """True when a robot shape is within CONTACT_M of a shape of `bodies` in the current state."""
        from ars.world.physics.probes.inspection import read_contact_gaps
        with self.e.read_state() as state:
            a, b, gaps = read_contact_gaps(self.e, state, self.collision)
        owner = [self.shape_bodies[int(s)] if s >= 0 else -1 for s in (*a, *b)]
        n = len(gaps)
        return any(gap < CONTACT_M and ((owner[k] in self.robot_bodies and owner[n + k] in bodies)
                                        or (owner[n + k] in self.robot_bodies and owner[k] in bodies))
                   for k, gap in enumerate(gaps))

    def board_pin(self, held):
        """Provenance of a trajectory row in the current state under spec.fixed_body_pose: a row where the robot holds
        an object (`held`) or touches a body the board offset moves (omnireset.BoardPose.moved) keeps the nominal
        board, fixed_body_offset 0 (RL resets it unchanged: moving the board under a grasp or a touch tears it); {}
        for any other row (trajectory_rows.board_offset draws and checks its offset)."""
        if self.board is None or not (held or self.robot_touches(self.board.moved)):
            return {}
        return dict(fixed_body_offset=[[0., 0., 0.] for _ in self.board.entries])

    def held(self, bodies):
        """The `bodies` held in the current state, whatever holds them: they follow a commanded lift of the TCP
        (perturbations.static_held with its DEFAULTS, on this builder). The current state is written back after."""
        from ars.app.learning.init_state import perturbations
        row = trajectory_rows.current_row(self)
        try:
            return perturbations.static_held(self, [row], list(bodies), perturbations.DEFAULTS)[0]
        finally:
            trajectory_rows.write_row(self, row)

    def plausible(self, poses, contacts, tilt_limit=None):
        tilt_max, clearance_min = 0., 0.
        tilt_limit = self.max_object_tilt_deg if tilt_limit is None else tilt_limit
        overlaps = self.overlaps()
        for body in self.objects:
            _, rotation = _pose(poses[body])
            source = _pose(self.source_poses[body])[1]
            up = rotation.apply(source.inv().apply([0., 0., 1.]))
            tilt = float(np.degrees(np.arccos(np.clip(up[2], -1., 1.))))
            if tilt > tilt_limit:
                raise Rejected('tilt', tilt_deg=tilt)
            support = [c for c in contacts if self.supports(c, body)]
            pairs = {tuple(sorted(s['shape_index'] for s in c['shapes'])) for c in support}
            clearance = -max((r['depth_mm'] / 1e3 for r in overlaps
                              if r['collision_enabled'] and tuple(sorted(r['shape_indices'])) in pairs), default=0.)
            if clearance < -PENETRATION_M:
                raise Rejected('below_support', clearance_m=clearance)
            if not support and not self.held([body]):
                raise Rejected('unsupported')
            tilt_max, clearance_min = max(tilt_max, tilt), min(clearance_min, clearance)
        return dict(tilt_deg=tilt_max, clearance_m=clearance_min)

    def goal_verdict(self, family, snapshot, params):
        from ars.base.tasks.goals import GoalEvaluator
        verdict = GoalEvaluator(instant(self.task.goal))(snapshot)
        if verdict.success:
            raise Rejected('goal_satisfied')
        if family == 'near_goal':
            for leaf in leaves(self.task.goal):
                metrics = GoalEvaluator(leaf)(snapshot).metrics
                if leaf.kind in ('body_axis', 'object_link_axis') and leaf.axis is None:
                    value = metrics['goal.value']
                    margin = 0. if None in (lo := leaf.lower, hi := leaf.upper) else (hi-lo)*.5*(params['tolerance_scale']-1.)
                    excess = max(lo-value if lo is not None else -math.inf, value-hi if hi is not None else -math.inf)-margin
                elif leaf.kind == 'relative_pose':
                    excess = metrics['goal.position_error'] - leaf.position_tolerance * params['tolerance_scale']
                else:
                    continue
                if excess > 0:
                    raise Rejected('goal_far', goal_excess_m=excess)
                if leaf.kind == 'relative_pose' and metrics['goal.angle_error'] > leaf.angle_tolerance * params['tolerance_scale']:
                    raise Rejected('goal_orientation')
        return verdict

    def reachable_box(self):
        """World Cartesian envelope of downward FK samples from this robot's joint limits."""
        rng = np.random.default_rng(0)
        points = []
        for q in rng.uniform(self.lower, self.upper, (1024, len(self.lower))):
            local = self.ik.read_kinematics('robot_fk', {'q': q.tolist()})['pose']
            rotation = Rotation.from_matrix(self.ik.mount_rotation) * Rotation.from_quat(local[3:])
            if rotation.apply(self.approach)[2] <= -.5:
                points.append(self.ik.mount_position + self.ik.mount_rotation @ local[:3])
        box = np.array([np.min(points, axis=0), np.max(points, axis=0)])
        box[0, 2] = max(box[0, 2], min(self.object_com(b)[2] for b in self.objects))
        return box

    def _gripper_ends(self, given):
        """(open, closed) actuator inputs: given, or measured: the ctrlrange end that spreads the fingers (and the
        TCP) further apart after one second is open."""
        if given is not None:
            return {a: float(given['open']) for a in self.grip}, {a: float(given['closed']) for a in self.grip}
        if not self.grip:
            return {}, {}
        facts = self.tcp.get('gripper')
        if facts is None:
            raise ValueError('gripper open/closed cannot be derived for this robot; give spec.gripper {open, closed}')
        spreads = []
        for end in (0, 1):
            self.e.reset()
            self.e.robots.set_actuator_controls(self.tcp['instance'], {a: self.binding.ranges[a][end] for a in self.grip})
            self.e.step(100)
            poses = self.body_q()
            points = [_pose(poses[f['body_index']])[1].apply(f['point']) + poses[f['body_index']][:3] for f in facts['fingers']]
            points.append(self.tcp_pose()[:3])
            spreads.append(max(np.linalg.norm(a - b) for a in points for b in points))
        if abs(spreads[0] - spreads[1]) < 1e-3:
            raise ValueError('gripper ctrlrange ends do not move the fingers; give spec.gripper {open, closed}')
        opened = int(spreads[1] > spreads[0])
        return ({a: float(self.binding.ranges[a][opened]) for a in self.grip},
                {a: float(self.binding.ranges[a][1 - opened]) for a in self.grip})

    # ---- candidate pieces ----
    def tcp_pose(self):
        from ars.world.robots.tcp import pose
        return np.asarray(pose(self.e, self.tcp), float)

    def place(self, q, body, position, rotation):
        """Free-joint coordinates putting `body` at a world pose (X_p * J(q) * X_c^-1 = pose)."""
        joint = self.free[body]
        p_pos, p_rot = _pose(joint['parent_pose']); c_pos, c_rot = _pose(joint['child_pose'])
        rot = p_rot.inv() * rotation * c_rot
        pos = p_rot.inv().apply(position + rotation.apply(c_pos) - p_pos)
        q[joint['q_start']:joint['q_start'] + 7] = [*pos, *rot.as_quat()]

    def move_objects(self, q, rng, params):
        body_q = self.body_q()
        for body in self.objects:
            position, rotation = _pose(body_q[body])
            shift = np.array([*rng.uniform(-params['object_xy_m'], params['object_xy_m'], 2), params['drop_m']])
            self.place(q, body, position + shift, Rotation.from_euler('z', rng.uniform(-np.pi, np.pi)) * rotation)

    def down(self, rng, tilt_deg):
        """TCP orientation with the approach axis pointing down, random yaw and a tilt up to tilt_deg."""
        rotation = Rotation.align_vectors([[0., 0., -1.]], [self.approach])[0]
        rotation = Rotation.from_euler('z', rng.uniform(-np.pi, np.pi)) * rotation
        axis = np.array([*rng.normal(size=2), 0.]); axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.radians(rng.uniform(0, tilt_deg))) * rotation

    def solve(self, position, rotation, previous=None, position_only=False):
        """Arm inputs placing the TCP at (position, rotation); Rejected('ik') beyond the IK tolerances (with
        position_only, the position tolerance alone)."""
        try:
            result = self.ik.solve(np.array([*position, *rotation.as_quat()]), previous=previous)
        except Exception as exc:   # the mink QP gives up on an unreachable target: an ik rejection, not a crash
            if type(exc).__name__ != 'NoSolutionFound':
                raise
            raise Rejected('ik') from None
        if result['position_error_m'] > POSITION_SUCCESS_M or (
                not position_only and result['orientation_error_rad'] > ORIENTATION_SUCCESS_RAD):
            raise Rejected('ik', position_error_m=result['position_error_m'], orientation_error_rad=result['orientation_error_rad'])
        return result['inputs']

    def arm(self, q, ctrl, inputs):
        for coordinate, actuator, name in zip(self.arm_q, self.arm_u, self.tcp['actuators']):
            q[coordinate] = inputs[name]; ctrl[self.actuators.index(actuator)] = inputs[name]

    def gripper(self, ctrl, values):
        for name, value in values.items():
            ctrl[self.actuators.index(self.binding.actuators[name])] = value

    def object_com(self, body, body_q=None):
        position, rotation = _pose((self.body_q() if body_q is None else body_q)[body])
        return position + rotation.apply(self.free[body]['com'])

    # ---- families: candidate (q, ctrl, info) ----
    def candidate(self, family, params, rng, source=None):
        if family in omnireset.FAMILIES:
            return omnireset.FAMILIES[family].candidate(self, params, rng, source)
        if self.board is not None:
            self.board.nominal_pose()
        self.e.reset()
        q, ctrl = self.base['joint_q'].astype(float), self.base['ctrl'].astype(float)
        info = {}
        if family == 'trajectory_grasp':
            return self.grasp_candidate(params, rng, source)
        if family == 'trajectory':
            return trajectory_rows.rest_candidate(self, params, rng, source)
        if family == 'replay':
            cols = self.columns(np.asarray(state_row(source, self.layout), np.float32))
            q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
            # Held at rest where the replay was: arm inputs are the measured arm joints, gripper keeps its input.
            self.arm(q, ctrl, {name: q[c] for c, name in zip(self.arm_q, self.tcp['actuators'])})
            return q, ctrl, info
        if family in ('near_goal', 'held_over_goal') and self.held_states:
            row, record, source_id = self.held_states[int(rng.integers(len(self.held_states)))]
            cols = self.columns(row)
            q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
            body = resolve(self.labels, record['object'])
            info.update(body=body, held_source=source_id, source_record=record)
            self.write(q, ctrl)
            body_q = self.body_q()
        else:
            self.move_objects(q, rng, params)
            body = self.objects[int(rng.integers(len(self.objects)))]
            self.write(q, ctrl)
            body_q = self.body_q()
            if family == 'reaching':
                box = self.workspace if params['tcp_box'] is None else np.asarray(params['tcp_box'])
                self.arm(q, ctrl, self.solve(rng.uniform(*box), self.down(rng, 60.)))
                self.gripper(ctrl, self.open if rng.random() < .5 else self.closed)
            else:
                rotation = self.down(rng, 0.)
                grasp = self.object_com(body, body_q) + np.array([0., 0., rng.uniform(*params['depth_m'])])
                info.update(body=body, grasp=grasp, rotation=rotation, lift=rng.uniform(*params['lift_m']))
                self.arm(q, ctrl, self.solve(grasp + [0., 0., params['approach_m']], rotation))
                self.gripper(ctrl, self.open)
        if family == 'held_over_goal':
            info['target'] = self.over_goal_target(body, rng, params)
        if family == 'near_goal':
            info['target'] = self.near_goal_target(body, rng, params)
            region = self.goal_regions()[body]
            f_pos, f_rot = self.goal_frame(region, body_q)
            local = f_rot.inv().apply(info['target'] - f_pos)
            top = region['upper'][2]
            local[2] = (local[2] if top is None else top) + rng.uniform(*params['above_goal_m'])
            info['approach_target'] = f_pos + f_rot.apply(local)
        info['object'] = self.labels[body]
        return q, ctrl, info

    def grasp_candidate(self, params, rng, source):
        q, ctrl, info = self.candidate('replay', params, rng, source['state'])
        perturbations = {}
        for body in self.objects:
            position, rotation = _pose(source['rest_poses'][body])
            shift = np.array([*rng.uniform(-params['object_xy_m'], params['object_xy_m'], 2), 0.])
            yaw = float(rng.uniform(-params['object_yaw_deg'], params['object_yaw_deg']))
            turned = Rotation.from_euler('z', yaw, degrees=True) * rotation
            self.place(q, body, position + shift, turned)
            perturbations[self.labels[body]] = dict(translation_m=shift.tolist(), yaw_deg=yaw)
        self.write(q, ctrl)
        body = source['body']
        position, rotation = _pose(self.body_q()[body])
        relative_position, relative_rotation = _pose(source['tcp_relative'])
        offset = rng.uniform(-params['offset_m'], params['offset_m'], 3)
        angles = rng.uniform(-params['rotation_deg'], params['rotation_deg'], 3)
        target_rotation = rotation * relative_rotation
        target = position + rotation.apply(relative_position) + target_rotation.apply(offset)
        target_rotation = target_rotation * Rotation.from_euler('xyz', angles, degrees=True)
        previous = {name: q[c] for c, name in zip(self.arm_q, self.tcp['actuators'])}
        self.arm(q, ctrl, self.solve(target, target_rotation, previous=previous))
        opened = params['gripper'] == 'random' and rng.random() < params['open_fraction']
        fingers = source['fully_open_q'] if opened else source['finger_open_q']
        for coordinate, value in fingers.items():
            q[coordinate] = value
        self.gripper(ctrl, self.open if opened else self.closed)
        info.update(body=body, object=self.labels[body], rest_position=position,
                    perturbation=dict(source='trajectory_grasp', tcp_relative=source['tcp_relative'],
                                      finger_q={str(k): v for k, v in source['finger_q'].items()},
                                      finger_margin_m=params['finger_margin_m'],
                                      perturbation=dict(tcp_translation_m=offset.tolist(), tcp_rotation_deg=angles.tolist(),
                                                        objects=perturbations)))
        if params['gripper'] == 'random':
            info['perturbation']['aperture'] = 'open' if opened else 'closed'
        return q, ctrl, info

    def grasp_geometry(self, info):
        body = info['body']
        contacts = self.contacts()     # before Builder.held, which writes the state back without contacts
        if info['perturbation'].get('aperture') != 'open' and not self.held([body]):
            raise Rejected('not_held')
        if not any(self.supports(c, body) for c in contacts):
            raise Rejected('lifted')
        moved = float(np.linalg.norm(self.body_q()[body, :3] - info['rest_position']))
        if moved > .01:
            raise Rejected('object_moved', object_moved_m=moved)
        q = np.asarray(self.e.snapshot()['joint_q'])[self.arm_q]
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise Rejected('joint_limits')
        penetration = self.penetration()
        if penetration > PENETRATION_M:
            raise Rejected('penetration', penetration_m=penetration)
        return dict(support_contacts=sum(self.supports(c, body) for c in contacts),
                    object_moved_m=moved)

    def goal_regions(self):
        """Sample one-sided placements at their finite boundary."""
        regions = {}
        for leaf in leaves(self.task.goal):
            if leaf.kind in ('body_axis', 'object_link_axis', 'relative_pose') and leaf.axis is None:
                body = resolve(self.labels, leaf.subject)
                frame = 'world' if leaf.kind == 'body_axis' else leaf.frame
                region = regions.setdefault(body, dict(frame=frame, lower=[None] * 3, upper=[None] * 3, rotation=None))
                if leaf.kind == 'relative_pose':
                    half = leaf.position_tolerance / math.sqrt(3)
                    region.update(lower=[p - half for p in leaf.position], upper=[p + half for p in leaf.position],
                                  rotation=Rotation.from_quat(leaf.quaternion))
                else:
                    region['lower'][leaf.index] = leaf.lower if leaf.lower is not None else leaf.upper
                    region['upper'][leaf.index] = leaf.upper if leaf.upper is not None else leaf.lower
        if not regions:
            raise ValueError('goal placement needs body_axis, object_link_axis or relative_pose goal leaves')
        return regions

    def over_goal_target(self, body, rng, params):
        region = self.goal_regions()[body]
        f_pos, f_rot = self.goal_frame(region, self.body_q())
        local = f_rot.inv().apply(self.body_q()[body, :3] - f_pos)
        for axis in range(3):
            lo, hi = region['lower'][axis], region['upper'][axis]
            if lo is not None:
                local[axis] = rng.uniform(lo, hi) if axis < 2 else hi
        local[2] += rng.uniform(*params['above_goal_m'])
        return f_pos + f_rot.apply(local)

    def near_goal_target(self, body, rng, params):
        region = self.goal_regions()[body]
        f_pos, f_rot = self.goal_frame(region, self.body_q())
        local = f_rot.inv().apply(self.body_q()[body, :3] - f_pos)
        for axis in range(3):
            lo, hi = region['lower'][axis], region['upper'][axis]
            if lo is not None:
                centre, radius = (lo + hi) / 2, (hi - lo) * .5 * params['tolerance_scale']
                if region['upper'][2] is not None:
                    local[axis] = rng.uniform(lo, hi) if axis < 2 else rng.uniform(hi, centre + radius)
                else:
                    local[axis] = rng.uniform(centre - radius, centre + radius)
        return f_pos + f_rot.apply(local)

    def goal_frame(self, region, poses):
        return ((np.zeros(3), Rotation.identity()) if region['frame'] == 'world'
                else _pose(poses[resolve(self.labels, region['frame'])]))

    def held_over_goal(self, body, params, poses):
        if not self.held([body]):
            raise Rejected('dropped')
        region = self.goal_regions()[body]
        f_pos, f_rot = self.goal_frame(region, poses)
        local = f_rot.inv().apply(poses[body, :3] - f_pos)
        for axis in range(2):
            lo, hi = region['lower'][axis], region['upper'][axis]
            if lo is not None and not lo <= local[axis] <= hi:
                raise Rejected('off_target')
        top = region['upper'][2]
        height = float(local[2] - top)
        if not params['above_goal_m'][0] - POSITION_SUCCESS_M <= height <= params['above_goal_m'][1] + POSITION_SUCCESS_M:
            raise Rejected('goal_height', above_goal_m=height)
        return dict(above_goal_m=height)

    def generate(self, family, params, info):
        """Physics after a candidate is written; raises Rejected for a failed grasp."""
        if family in omnireset.FAMILIES:
            return omnireset.FAMILIES[family].generate(self, params, info)
        self.e.step(params['relax_steps'])
        if 'held_source' in info:
            return dict(lift_m=info['source_record']['lift_m'], slip_m=info['source_record']['slip_m'],
                        held_source=info['held_source'], **self.carry_goal(family, params, info))
        if family not in ('grasp', 'held_over_goal', 'near_goal'):
            return {}
        body, lift, extra = info['body'], info['lift'], {}
        inputs = self.reach(info['grasp'], info['rotation'], params)
        # Deeper than the gripper reaches (a tall object, short fingers), the palm or a gripper link lands on the object
        # and the TCP stops short: grasp that much higher, backed off by backoff_m, so only the fingers touch it.
        up = -info['rotation'].apply(self.approach)
        short = float(np.dot(self.tcp_pose()[:3] - info['grasp'], up))
        if short > POSITION_SUCCESS_M:
            extra['raised_m'] = round(short + params['backoff_m'], 4)
            raised = info['grasp'] + (short + params['backoff_m']) * up
            inputs = self.reach(raised, info['rotation'], params, previous=inputs)
        self.e.robots.set_actuator_controls(self.tcp['instance'], self.closed)
        self.e.step(params['close_steps'])
        from ars.app.learning.init_state import perturbations
        start, closed = self.tcp_pose()[:3], self.body_q()
        # The lift is commanded from the closed grasp; the object must follow the TCP (perturbations.attached).
        self.reach(start + [0., 0., lift], info['rotation'], params, previous=inputs)
        if not perturbations.held_after(self, closed, self.body_q(), [body], lift):
            raise Rejected('dropped')
        held, _ = self.relative(body)
        # Hold slip as in base.contracts.robots.acceptance: the largest offset from the lifted grasp in the TCP frame.
        slip = 0.
        for _ in range(params['hold_steps'] // 10):
            self.e.step(10)
            slip = max(slip, float(np.linalg.norm(self.relative(body)[0] - held)))
        if slip > SLIP_M:
            raise Rejected('slip', slip_m=slip)
        if family in ('held_over_goal', 'near_goal'):
            extra.update(self.carry_goal(family, params, info))
        return dict(lift_m=round(float(lift), 4), slip_m=round(slip, 5), **extra)

    def carry_goal(self, family, params, info):
        body = info['body']
        if not self.held([body]):
            raise Rejected('dropped')
        tcp = self.tcp_pose()
        info['grasp_local'] = _pose(self.body_q()[body])[1].inv().apply(tcp[:3] - self.body_q()[body, :3])
        targets = [info['approach_target'], info['target']] if family == 'near_goal' else [info['target']]
        for index, position in enumerate(targets):
            tcp = self.tcp_pose()
            target = tcp[:3] + position - self.body_q()[body, :3]
            self.reach(target, Rotation.from_quat(tcp[3:]), params)
            if family == 'near_goal' and index == 0 and not self.held([body]):
                raise Rejected('dropped')
        self.e.step(params['hold_steps'])
        return self.held_over_goal(body, params, self.body_q()) if family == 'held_over_goal' else {}

    def family_geometry(self, family, params, info):
        if family in omnireset.FAMILIES:
            return omnireset.FAMILIES[family].check(self, params, info)
        if family == 'trajectory_grasp':
            return self.grasp_geometry(info)
        tcp = self.tcp_pose()
        if family == 'reaching':
            box = self.workspace if params['tcp_box'] is None else np.asarray(params['tcp_box'])
            if np.any(tcp[:3] < box[0]) or np.any(tcp[:3] > box[1]):
                raise Rejected('workspace')
            if Rotation.from_quat(tcp[3:]).apply(self.approach)[2] > -.5:
                raise Rejected('cone')
        if family == 'near_goal':
            body = info['body']
            position, rotation = _pose(self.body_q()[body])
            error = float(np.max(np.abs(tcp[:3] - position - rotation.apply(info['grasp_local']))))
            if error > .01:
                raise Rejected('grasp_frame', grasp_error_m=error)
            if not self.held([body]):
                raise Rejected('dropped')
            return dict(grasp_error_m=error)
        return {}

    def reach(self, position, rotation, params, previous=None):
        """Move the TCP to a pose through the arm's position servos: ramp to the IK solution, dwell, then once more to
        the target offset by the remaining error (the servos' gravity sag); returns the last inputs."""
        target = np.asarray(position, float)
        for _ in range(2):
            previous = self.solve(target, rotation, previous=previous)
            self.ramp(previous, params['move_steps'])
            self.e.step(params['dwell_steps'])
            target = target + (np.asarray(position, float) - self.tcp_pose()[:3])
        return previous

    def ramp(self, inputs, steps):
        names = self.tcp['actuators']
        robot = next(r for r in self.e.snapshot()['model_robots'] if r['instance'] == self.tcp['instance'])
        start = {n: robot['inputs'][n] for n in names}
        for k in range(1, steps + 1):
            self.e.robots.set_actuator_controls(self.tcp['instance'], {n: start[n] + (inputs[n] - start[n]) * k / steps for n in names})
            self.e.step()

    def relative(self, body):
        """Object centre of mass in the TCP frame, and in the world."""
        tcp = self.tcp_pose()
        com = self.object_com(body)
        return Rotation.from_quat(tcp[3:]).inv().apply(com - tcp[:3]), com

    def attempt(self, family, params, rng, source=None):
        """(row, provenance) of one accepted candidate; raises Rejected."""
        if family == 'trajectory' and params['state'] == 'dynamic':
            return trajectory_rows.attempt_dynamic(self, params, rng, source)
        # penetration_check after_relax (trajectory): the robot may start inside the held objects (a recorded grasp);
        # the relax settles them and the row check below still counts every pair.
        after_relax = family == 'trajectory' and params.get('penetration_check') == 'after_relax'
        try:
            q, ctrl, info = self.candidate(family, params, rng, source)
            self.write(q, ctrl)
            if family == 'trajectory':
                info['perturbation'] = dict(info.get('perturbation', {}),
                                            **trajectory_rows.board_offset(self, q, ctrl, None, source['held'], rng))
            penetration = self.penetration(source['held'] if after_relax else ())
            if penetration > PENETRATION_M:
                raise Rejected('penetration', penetration_m=penetration)
            box = params.get('tcp_box')
            if box is not None and not (np.all(box[0] <= self.tcp_pose()[:3]) and np.all(self.tcp_pose()[:3] <= box[1])):
                raise Rejected('workspace')
            extra = self.generate(family, params, info)
            row, snapshot = self.row()
            plausibility = self.plausible(np.asarray(snapshot['body_q']), self.contacts(), params.get('max_tilt_deg'))
            goal = self.goal_verdict(family, snapshot, params)
            plausibility.update(self.family_geometry(family, params, info))
            try:
                rest = self.validate(row)
            except Rejected as exc:
                if after_relax and str(exc) == 'penetration':
                    raise Rejected('penetration_after_relax', **exc.measure) from None
                raise
            self.plausible(self.body_q(), self.contacts(), params.get('max_tilt_deg'))
            if family == 'held_over_goal':
                self.held_over_goal(info['body'], params, self.body_q())
            self.family_geometry(family, params, info)
            self.goal_verdict(family, self.e.snapshot(), params)
            rest.update(plausibility)
        except FloatingPointError:
            raise Rejected('nonfinite') from None
        except RuntimeError as exc:
            # Latched execution fault (capacity overflow, nonfinite state): the next write resets it.
            raise Rejected('fault') from exc
        return row, dict(goal=bool(goal.success), **({'object': info['object']} if 'object' in info else {}),
                         **({'grasp_local': info['grasp_local'].tolist()} if 'grasp_local' in info else {}),
                         **({'moved': info['moved']} if 'moved' in info else {}), **info.get('perturbation', {}), **extra), rest

    def close(self):
        self.e.close()


def _evaluate(builder, family, params, sources, key, attempt):
    """Outcome of build-wide attempt number `attempt` (quota `key`) as a picklable dict: seed and source, then
    row/record/rest or the rejection reason and measure."""
    if family in TRAJECTORY_FAMILIES:
        source = sources.sample(key, attempt)
        seed, rng, state = source[1]['seed'], source[1]['rng'], source[1]
    else:
        source, seed = sources[attempt], [builder.seed, FAMILIES.index(family), attempt]
        rng, state = np.random.default_rng(seed), None if source is None else source[1]['state']
    out = dict(attempt=attempt, seed=seed)
    if source is not None:
        out.update(sample=source[0], t_s=source[1]['t_s'],
                   provenance=source[1]['provenance'] if family in TRAJECTORY_FAMILIES else {})
    try:
        out['row'], out['record'], out['rest'] = builder.attempt(family, params, rng, state)
    except Rejected as exc:
        out.update(reason=str(exc), measure=exc.measure)
    return out


class _Serial:
    """Attempts run in this process, in number order."""
    def __init__(self, builder):
        self.builder = builder

    def family(self, family, params, sources, setup):
        self.current = (family, params, sources)

    def results(self, key, start, limit):
        for attempt in range(start, start + limit):
            yield _evaluate(self.builder, *self.current, key, attempt)

    def close(self):
        pass


def _log(family, stat, started, attempts, done=False):
    where = family if 'frame' not in stat else f"{family} trajectory {stat['trajectory']} frame {stat['frame']}"
    state = (f" abandoned ({stat['abandoned']})" if 'abandoned' in stat else ' done') if done else ''
    rate = attempts / max(time.perf_counter() - started, 1e-9)
    print(f"resets {where}: accepted {stat['accepted']}/{stat['requested']}, attempts {stat['attempts']}{state}"
          f" ({rate:.1f} attempts/s)", file=sys.stderr, flush=True)


def default_workers(device):
    """CPU: one worker per usable core, at most 16; other devices: 1 (each worker holds its own model)."""
    if device != 'cpu':
        return 1
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    return max(1, min(cores, 16))


def family_params(family, request):
    """A family's parameters: its defaults (for trajectory those of its `state`) under the spec's `request`."""
    defaults = dict(DEFAULTS[family])
    options = OPTIONS.get(family, {})
    if family == 'trajectory':
        defaults, options = trajectory_rows.state_params(request, defaults, options)
    unknown = set(request) - set(defaults) - set(options)
    if unknown:
        raise ValueError(f'family {family}: unknown parameters {sorted(unknown)}')
    if 'penetration_check' in request and request['penetration_check'] not in options['penetration_check']:
        raise ValueError(f'{family}.penetration_check: one of {options["penetration_check"]}')
    return {**defaults, **request}


def build(task, spec, out, *, device, cache, spec_dir=None, workers=1, progress=0, batch=None, resume=False):
    """Build the reset set of `spec` (seed, settle_steps, robot, objects, gripper, families: {name: {count, ...}}) into
    `out` (reset_set.json, states.npz, report.json); returns the report. `workers` > 1: that many processes, same set;
    `batch` {device, worlds}: dynamic trajectory rows checked in batches of worlds (batched_rows.py). Outcomes are journaled in `out`/parts as quotas finish (journal.py) and the manifest is assembled from
    them; a stopped build assembles its rows so far (status PARTIAL), and `resume` continues it in the same `out`."""
    # spec.subsample ({seed} or {count, seed}) is read by subsample.py (a stratified subset of the built set), not by the build.
    unknown = set(spec) - {'seed', 'settle_steps', 'robot', 'objects', 'gripper', 'families', 'attempts', 'max_object_tilt_deg',
                           'fixed_body_pose', 'subsample'}
    families = spec.get('families')
    if unknown or not isinstance(families, dict) or not families or set(families) - set(FAMILIES):
        raise ValueError('spec: {seed, settle_steps, robot, objects, gripper, attempts, families: {' + ', '.join(FAMILIES) + '}}')
    if type(workers) is not int or workers < 1:
        raise ValueError('workers: expected a positive integer')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    builder = Builder(task, spec, device=device, cache=cache)
    runner, collector, timing, status = None, journal.Collector(), {}, 'PARTIAL'
    collector.held_states = builder.held_states
    parts = journal.Journal(out, dict(scene_sha256=task.scene_file_sha256, task_sha256=task.task_sha256, seed=builder.seed,
                                       layout=builder.layout.to_dict(), spec=spec, validation=dict(
                                           max_initial_penetration_m=PENETRATION_M, settle_steps=builder.settle_steps,
                                           finite=True), **({} if spec_dir is None else {'spec_dir': str(Path(spec_dir).resolve())})),
                            resume=resume)
    try:
        pool = Pool(workers, task, spec, device, cache) if workers > 1 else None
        runner = batched_rows.Batched(builder, batch, cache, pool) if batch else pool or _Serial(builder)
        builder.hold_rows = runner.hold_rows if batch else None
        if 'held_over_goal' in families:
            regions = builder.goal_regions()
            if any(regions[body]['upper'][2] is None for body in builder.objects):
                raise ValueError('held_over_goal needs a vertical Goal interval')
        for family in FAMILIES:
            if family not in families:
                continue
            request = dict(families[family])
            count = request.pop('count', None)
            if (count is None) != (family == 'trajectory'):
                raise ValueError(f'{family}.count: ' + ('none: one row per frame at stride_s' if family == 'trajectory'
                                                       else 'required'))
            report = request.pop('report', None)
            params = family_params(family, request)
            give_up = request.get('goal_satisfied_give_up')
            if give_up is not None and (type(give_up) is not int or give_up < 1):
                raise ValueError(f'{family}.goal_satisfied_give_up: expected a positive integer or null')
            if family == 'trajectory_grasp':
                if params['gripper'] not in ('closed', 'random'):
                    raise ValueError('trajectory_grasp.gripper: closed or random')
                fraction = params['open_fraction']
                if type(fraction) not in (int, float) or not 0 < fraction < 1:
                    raise ValueError('trajectory_grasp.open_fraction: expected a number in (0, 1)')
            if family == 'reaching' and params['tcp_box'] is None:
                params['tcp_box'] = builder.workspace.tolist()
            budget = spec.get('attempts', ATTEMPTS)
            sources, provenance = family_sources(builder, family, params, count, budget, report, spec_dir)
            plan = sources.quotas() if family in TRAJECTORY_FAMILIES else [(None, count, len(sources))]
            runner.skip = {key for (name, key) in parts.done if name == family}
            runner.family(family, params, sources, (count, budget, report, spec_dir, list(collector.held_states),
                                                    dict(builder.source_held)))
            declared = dict(params, requested=sum(target for _, target, _ in plan), robot=builder.tcp['instance'],
                            objects=[builder.labels[b] for b in builder.objects],
                            # dynamic rows are not judged by tilt (a tilt limit stood for "will settle")
                            **({} if params.get('state') == 'dynamic' else {'max_object_tilt_deg': builder.max_object_tilt_deg}),
                            gripper=dict(open=builder.open, closed=builder.closed), **({'report': report} if report else {}),
                            **({'fixed_body_pose': spec['fixed_body_pose']} if family in omnireset.FAMILIES and spec.get('fixed_body_pose') else {}))
            if family == 'trajectory_grasp' and params['gripper'] == 'closed':
                declared.pop('open_fraction')
            collector.family(family, dict(params=declared)); parts.family(family, dict(params=declared))
            started = time.perf_counter()
            # Attempt numbers (the seeds): per quota for trajectory rows (the same candidates on every runner),
            # build-wide for the other families; an abandoned quota skips its remaining numbers.
            start = 0
            for key, target, limit in plan:
                stat, consumed = journal.stat_of(key, target), []
                only_goal_satisfied = True
                replayed = parts.done.get((family, key))
                outcomes = iter(replayed) if replayed is not None else runner.results(key, 0 if key is not None else start,
                                                                                     limit if target else 0)
                for outcome in outcomes:
                    outcome = dict(outcome, **({'family_provenance': provenance} if provenance else {}))
                    consumed.append(outcome)
                    accepted = collector.outcome(family, stat, outcome)
                    only_goal_satisfied &= not accepted and outcome['reason'] == 'goal_satisfied'
                    if progress and stat['attempts'] % progress == 0:
                        _log(family, stat, started, collector.attempts[family])
                    if stat['accepted'] == target:
                        break
                    if give_up and only_goal_satisfied and stat['attempts'] >= give_up:
                        stat['abandoned'] = 'goal_satisfied'
                        break
                getattr(outcomes, 'close', lambda: None)()
                start += limit if 'abandoned' in stat else stat['attempts']
                collector.quota(family, stat)
                parts.quota(family, key, stat, consumed)
                if progress and target:
                    _log(family, stat, started, collector.attempts[family], done=True)
            elapsed, attempts = time.perf_counter() - started, collector.attempts[family]
            timing[family] = dict(wall_s=round(elapsed, 3), attempts=attempts, ms_per_attempt=round(1e3 * elapsed / max(attempts, 1), 1))
            parts.end(family, timing[family])
        status = 'COMPLETE'
    finally:
        if runner is not None:
            runner.close()
        builder.close()
        parts.flush()
        extra = dict(device=device, workers=workers, **({'batch': dict(batch, **runner.timing)} if batch and runner else {}))
        if status == 'PARTIAL' and collector.rows:
            try:    # a stopped build: its rows so far, then the error
                print(f"resets: stopped; {journal.assemble(out, status, extra)['counts']} rows assembled in {out}", file=sys.stderr)
            except Exception as exc:
                print(f'resets: stopped; assembling the journaled rows failed: {exc}', file=sys.stderr)
    return journal.assemble(out, status, extra)
