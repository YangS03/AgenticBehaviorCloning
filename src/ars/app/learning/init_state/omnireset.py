# SPDX-License-Identifier: Apache-2.0
"""OmniReset-style reset families (Yin et al. 2026, arXiv 2603.15789) for the reset-set builder (reset_sets.py), and
``held_carry`` (expert states with a held object, the TCP moved by a random pose offset and the held object with it).

Four generated families, each written in the frame of a task board (``frame``: a body label; default the world). The
OmniReset references are UWLab ``reset_states_cfg.py`` (line numbers of the OmniReset release):

- ``goal_dislodge`` (OmniReset Near-Goal, ObjectPartiallyAssembledEEGrasped, reset_states_cfg.py L352-391 and
  L602-611): a goal state from a successful expert trajectory, the subject knocked out of it by a random rigid
  dislodge in the Goal frame (lift along the frame z, spin about it, tilt about a random horizontal axis, x/y shift;
  optional screw coupling ``screw_pitch_m``; ``spin_min_deg``: |spin| at least this, e.g. half a tooth so the teeth
  cannot slide back into mesh): the part partially assembled. The TCP is at a sampled antipodal grasp of the
  dislodged part (``grasps.py``, as near_object; OmniReset's grasp dataset, not the expert's grasp), approached within
  ``approach_cone_deg`` of straight down, offset by ``grasp_offset_m`` per TCP axis and ``grasp_rotation_deg`` per
  roll/pitch/yaw (OmniReset +-1 cm, +-pi/32), fingers open and commanded closed, so they close on the part in the
  relax. After the relax the part stays within ``max_object_shift_m`` of its dislodged position (OmniReset 2.5 cm) and
  is held (it follows a commanded lift of the TCP; rejection ``dropped``). A part that falls back into the Goal is
  rejected (goal_satisfied): physics decides.
- ``near_object`` (OmniReset Near-Object, ObjectRestingEEGrasped, reset_states_cfg.py L234-265 and L571-576): the part
  at a random rest pose (as reach_anywhere), the TCP at an antipodal grasp of it (``grasps.py``) offset by
  ``offset_m`` per TCP axis and ``rotation_deg`` per roll/pitch/yaw (OmniReset +-2 cm, +-pi/16), gripper commanded
  closed for ``close_steps``; the part moves at most ``moved_m`` (OmniReset 1 cm).
- ``grasp_anywhere`` (OmniReset Stable Grasp, reset_states_cfg.py L268-308): the part at a random rest pose on the
  free board areas, picked by an antipodal grasp (``grasps.py``) through the arm's position servos (pre-grasp, descend,
  close, lift), then carried to a random TCP pose in ``hold_box_m``; accepted only when contact and friction hold it
  (it follows a commanded lift of the TCP, slip at most SLIP_M over ``hold_steps``).
- ``reach_anywhere`` (OmniReset Reaching, reset_states_cfg.py L193-231): the parts at random rest poses on the free
  board areas (by default a uniform random orientation, OmniReset's full SO(3); ``random_fraction`` < 1 keeps that
  share upright with a random yaw), dropped and relaxed, the TCP anywhere in ``tcp_box_m`` within a downward cone,
  gripper random.

Parts at random rest poses (``random_fraction`` > 0) may lie on their side: these families default ``max_tilt_deg``
to 180 (no tilt rejection).

Every candidate then goes through the builder's common path: initial penetration, generation physics, support or
hold, Goal not yet satisfied, and the row check (PHY-01 penetration, PHY-02 rest after ``settle_steps``),
plus joint limits here. Nothing is welded or attached; contact parameters are the scene's.

Board pose: with the builder spec's ``fixed_body_pose`` (rl-task ``init_state.fixed_body_pose`` entries) each attempt
of these families draws a per-entry planar offset and yaw, moves the board group with ``Execution.set_root_frames``
before placing anything (the parts are placed in the board frame, a goal state is moved with the board) and records
the offset as provenance ``fixed_body_offset`` ([[dx, dy, yaw_rad]] per entry). RL resets of such rows reuse the
recorded offset (``root_pose.FixedBodyPose``) instead of drawing one, so arm, parts and board stay consistent.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import grasps

FAMILY_NAMES = ('goal_dislodge', 'near_object', 'grasp_anywhere', 'reach_anywhere', 'held_carry')
_GRASP = dict(surface_samples=500, friction_deg=20., min_width_m=.004, width_margin_m=.008, approach_cone_deg=30.,
              min_grasp_height_m=.008, max_com_offset_m=.005, grasps=256)
_PICK = dict(_GRASP, approach_m=.08, depth_m=[-.004, .004], lift_m=.04, move_steps=60, dwell_steps=30, close_steps=100,
             hold_steps=200)
# A part at a random rest pose (OmniReset: full SO(3), random_fraction 1) may lie on its side: no tilt rejection.
_AT_REST = dict(frame=None, region_m=None, surface_z_m=None, random_fraction=1., drop_m=.003, max_tilt_deg=180.)
DEFAULTS = {
    'goal_dislodge': dict(_GRASP, trajectories=[], require_success=True, goal_samples=8, frame=None, lift_m=[0., .01],
                          spin_deg=[-10., 10.], spin_min_deg=0., tilt_deg=[0., 5.], xy_m=0., screw_pitch_m=None,
                          grasp_offset_m=.01, grasp_rotation_deg=5.625,
                          max_object_shift_m=.025, relax_steps=150, object=None),
    'near_object': dict(_GRASP, **_AT_REST, object_xy_m=.1, rest_steps=200, offset_m=.02, rotation_deg=11.25,
                        close_steps=200, moved_m=.01, open_fraction=0.),
    'grasp_anywhere': dict(_PICK, **_AT_REST, rest_steps=200, hold_box_m=None, hold_tilt_deg=20., relax_steps=10),
    # grasp_aligned (SGS Reaching, arXiv 2610.12465 App. A.2): the TCP at an antipodal grasp frame of the part
    # (IK), the gripper command uniform between closed and open (the part is not guaranteed held).
    'reach_anywhere': dict(_GRASP, **_AT_REST, tcp_box_m=None, cone_deg=60., relax_steps=300, grasp_aligned=False,
                           rest_steps=200),
    'held_carry': dict(trajectories=[], require_success=True, stride_s=.2, frame=None,
                       xyz_m=[[-.05, -.05, -.03], [.05, .05, .05]], yaw_deg=[-30., 30.], tilt_deg=[0., 10.],
                       relax_steps=50, hold_steps=100),
}


def _pose(transform):
    return np.asarray(transform[:3], float), Rotation.from_quat(transform[3:7])


def _rejected(*args, **kwargs):
    from ars.app.learning.init_state.reset_sets import Rejected
    return Rejected(*args, **kwargs)


# ---------------------------------------------------------------- board frame and its per-attempt pose
def planar_transform(pivot, offset):
    """(p, Rotation) of T = Trans(pivot + d) Rz(yaw) Trans(-pivot) for offset (dx, dy, yaw_rad) (as root_pose)."""
    rotation = Rotation.from_euler('z', offset[2])
    pivot = np.array([pivot[0], pivot[1], 0.])
    return pivot + [offset[0], offset[1], 0.] - rotation.apply(pivot), rotation


class BoardPose:
    """The builder spec's ``fixed_body_pose``: draw a per-attempt offset, move the roots (single-world execution)."""

    def __init__(self, execution, entries, body_labels=()):
        import torch
        self.e, self.entries = execution, entries
        labels = execution.root_frame_labels()
        self.groups = []
        for index, entry in enumerate(entries):
            roots = [l for name in entry['bodies'] for l in labels if l == name or l.split('/')[0] == name]
            if not roots:
                raise ValueError(f'fixed_body_pose[{index}].bodies: no root body {entry["bodies"]} (roots: {labels})')
            self.groups.append(roots)
        self.labels = [l for g in self.groups for l in g]
        # Body indices the offset moves: those of the groups' scene instances and of the carried bodies' instances.
        instances = {l.split('/')[0] for l in self.labels} | {c.split('/')[0] for e in entries for c in e.get('carry', ())}
        self.moved = {i for i, l in enumerate(body_labels) if l.split('/')[0] in instances}
        self.nominal = execution.root_frames(self.labels, nominal=True).clone()          # (1, n, 7) torch
        first = self.nominal[0, [self.labels.index(g[0]) for g in self.groups], :2].tolist()
        self.pivots = [e.get('pivot_m') or first[i] for i, e in enumerate(entries)]
        self.offsets = [[0., 0., 0.] for _ in entries]
        self.torch = torch

    def draw(self, rng):
        return [[float(rng.uniform(*e['x_m'])), float(rng.uniform(*e['y_m'])), math.radians(rng.uniform(*e['yaw_deg']))]
                for e in self.entries]

    def apply(self, offsets):
        frames = self.nominal.clone()
        k = 0
        for entry, (roots, pivot, offset) in enumerate(zip(self.groups, self.pivots, offsets)):
            p, r = planar_transform(pivot, offset)
            for _ in roots:
                pos, rot = _pose(frames[0, k].tolist())
                frames[0, k, :3] = self.torch.tensor(p + r.apply(pos))
                frames[0, k, 3:] = self.torch.tensor((r * rot).as_quat())
                k += 1
        self.e.set_root_frames(self.labels, frames.float())
        self.offsets = [list(o) for o in offsets]

    def nominal_pose(self):
        if any(any(v for v in o) for o in self.offsets):
            self.apply([[0., 0., 0.]] * len(self.entries))

    def transform(self, entry=0):
        return planar_transform(self.pivots[entry], self.offsets[entry])


def _frame(builder, params):
    """World (p, Rotation) of the family's frame body now (world when no frame is named)."""
    if params.get('frame') is None:
        return np.zeros(3), Rotation.identity()
    from ars.base.contracts.scene.rules import resolve
    return _pose(builder.body_q()[resolve(builder.labels, params['frame'])])


def _board_offset(builder, rng, info):
    """Draw and apply this attempt's board offset (when the spec randomises the board); recorded in provenance."""
    if builder.board is None:
        return
    builder.board.apply(builder.board.draw(rng))
    info['perturbation'] = dict(info.get('perturbation', {}), fixed_body_offset=[list(o) for o in builder.board.offsets])


# ---------------------------------------------------------------- gripper facts (measured once per builder)
def _body_grasps(builder, body, params):
    """Antipodal grasps of a body in its frame, cached per builder."""
    cache = builder.__dict__.setdefault('_omnireset_grasps', {})
    if body not in cache:
        shapes = builder.body_geometry(body)
        rng = np.random.default_rng([builder.seed, 7, body])
        points, normals = grasps.surface(shapes, params['surface_samples'], rng)
        width = builder.gripper_facts()['aperture'] - 2 * params['width_margin_m']
        found = grasps.antipodal(points, normals, min_width=params['min_width_m'], max_width=width,
                                 friction_deg=params['friction_deg'], count=20 * params['grasps'], rng=rng)
        # Closing lines near the centre of mass: the part does not swing about the finger axis while held.
        com = np.asarray(builder.free[body]['com'], float)
        found = [g for g in found if np.linalg.norm(np.cross(com - g[0], g[1])) <= params['max_com_offset_m']]
        cache[body] = (found[:params['grasps']], grasps.hulls(shapes))
        if not cache[body][0]:
            raise ValueError(f'no antipodal grasp of {builder.labels[body]} fits the gripper (aperture {width + 2 * params["width_margin_m"]:.3f} m)')
    return cache[body]


# ---------------------------------------------------------------- placing parts at rest on the board
def _lowest(builder, body, rotation):
    """Lowest hull point of ``body`` below its origin for a world rotation (m, negative or zero)."""
    cache = builder.__dict__.setdefault('_omnireset_hulls', {})
    if body not in cache:
        cache[body] = np.concatenate([h.points[h.vertices] for h in grasps.hulls(builder.body_geometry(body))])
    return float(rotation.apply(cache[body])[:, 2].min())


def _region_point(params, rng):
    regions = np.asarray(params['region_m'], float).reshape(-1, 4)
    area = (regions[:, 2] - regions[:, 0]) * (regions[:, 3] - regions[:, 1])
    x0, y0, x1, y1 = regions[rng.choice(len(regions), p=area / area.sum())]
    return np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])


def place_at_rest(builder, q, params, rng, info):
    """Every task object at a random x/y in ``region_m`` (frame coordinates), yaw uniform, upright (its source
    orientation) or, with probability ``random_fraction``, a uniform random orientation; its lowest point ``drop_m``
    above the support surface (``surface_z_m`` in the frame, default the object's lowest point in the source state).
    Without ``region_m``, a family with ``object_xy_m`` (near_object) draws x/y within that of the source position."""
    if params['region_m'] is None and params.get('object_xy_m') is None:
        raise ValueError('region_m (free board areas, frame x0 y0 x1 y1 rectangles) is required')
    # The board moves in the plane only (x, y, yaw), so heights are world heights and a uniform yaw stays uniform.
    f_pos, f_rot = _frame(builder, params)
    moved = {}
    for body in builder.objects:
        position, rotation = _pose(builder.source_poses[body])
        tumbled = rng.random() < params['random_fraction']
        turned = (Rotation.random(random_state=int(rng.integers(2 ** 31))) if tumbled
                  else Rotation.from_euler('z', rng.uniform(-np.pi, np.pi)) * rotation)
        if params['region_m'] is None:
            xy = f_rot.inv().apply(position - f_pos)[:2] + rng.uniform(-params['object_xy_m'], params['object_xy_m'], 2)
        else:
            xy = _region_point(params, rng)
        point = f_pos + f_rot.apply([*xy, 0. if params['surface_z_m'] is None else params['surface_z_m']])
        if params['surface_z_m'] is None:   # the support height of the source state (nominal board pose)
            point[2] = position[2] + _lowest(builder, body, rotation)
        point[2] += params['drop_m'] - _lowest(builder, body, turned)
        builder.place(q, body, point, turned)
        moved[builder.labels[body]] = dict(xy_m=xy.tolist(), tumbled=bool(tumbled))
    info['perturbation'] = dict(info.get('perturbation', {}), placed=moved)
    _any_support(builder)


def _any_support(builder):
    """A generated part may rest on anything but the robot (board, shafts, a neighbouring gear's teeth)."""
    builder.allowed_supports = {body: set(range(len(builder.labels))) - builder.robot_bodies - {body} for body in builder.objects}


def pick_grasp(builder, body, params, rng, pose=None):
    """(grasp centre (world), approach direction, TCP rotation, width, grasp index) of a random antipodal grasp of
    ``body`` at ``pose`` ((p, Rotation); default its current pose), at least ``min_grasp_height_m`` above its lowest point, approached within
    ``approach_cone_deg`` of straight down; Rejected('no_grasp') when none is."""
    position, rotation = _pose(builder.body_q()[body]) if pose is None else pose
    facts = builder.gripper_facts()                          # measured in sources(), before any candidate
    candidates, _ = builder._omnireset_grasps[body]
    floor = position[2] + _lowest(builder, body, rotation)
    for index in rng.permutation(len(candidates)):
        centre, closing, width = candidates[index]
        centre_w, closing_w = position + rotation.apply(centre), rotation.apply(closing)
        if centre_w[2] - floor < params['min_grasp_height_m']:
            continue
        approach = grasps.approach_for(closing_w, params['approach_cone_deg'], rng)
        if approach is not None:
            tcp_rotation = grasps.gripper_rotation(builder.approach, facts['closing'], approach, closing_w)
            return centre_w, approach, tcp_rotation, width, int(index)
    raise _rejected('no_grasp')


def pose_noise(rng, offset_m, rotation_deg):
    """(offset (3,), Rotation) of one OmniReset pose-noise draw: x/y/z uniform in +-offset_m, roll/pitch/yaw uniform in
    +-rotation_deg; applied in the TCP frame (``noisy_tcp``)."""
    return (rng.uniform(-offset_m, offset_m, 3),
            Rotation.from_euler('xyz', rng.uniform(-rotation_deg, rotation_deg, 3), degrees=True))


def noisy_tcp(position, rotation, noise):
    """The TCP pose (position, Rotation) moved by a ``pose_noise`` draw expressed in its own frame."""
    offset, turn = noise
    return np.asarray(position, float) + rotation.apply(offset), rotation * turn


def _joint_limits(builder):
    q = np.asarray(builder.joint_positions())[builder.arm_q]
    if np.any(q < builder.lower - 1e-6) or np.any(q > builder.upper + 1e-6):
        raise _rejected('joint_limits')


# ---------------------------------------------------------------- families
class ReachAnywhere:
    name = 'reach_anywhere'

    def sources(self, builder, params, count, attempts, spec_dir):
        if params['grasp_aligned']:
            builder.gripper_facts()               # resets the execution: measured here, never inside an attempt
            for body in builder.objects:
                _body_grasps(builder, body, params)
        return None

    def candidate(self, builder, params, rng, source):
        q, ctrl, info = builder.base['joint_q'].astype(float), builder.base['ctrl'].astype(float), {}
        _board_offset(builder, rng, info)
        builder.write(q, ctrl)
        place_at_rest(builder, q, params, rng, info)
        if params['grasp_aligned']:
            builder.gripper(ctrl, builder.open)
            body = builder.objects[int(rng.integers(len(builder.objects)))]
            info.update(body=body, object=builder.labels[body], rng=rng)
            return q, ctrl, info
        if params['tcp_box_m'] is None:
            raise ValueError('reach_anywhere.tcp_box_m ([[x, y, z] min, max] in the frame) is required')
        f_pos, f_rot = _frame(builder, params)
        box = np.asarray(params['tcp_box_m'], float)
        target = f_pos + f_rot.apply(rng.uniform(box[0], box[1]))
        builder.arm(q, ctrl, builder.solve(target, builder.down(rng, params['cone_deg'])))
        builder.gripper(ctrl, builder.open if rng.random() < .5 else builder.closed)
        info.update(body=builder.objects[0], object=builder.labels[builder.objects[0]])
        return q, ctrl, info

    def generate(self, builder, params, info):
        if not params['grasp_aligned']:
            builder.step(params['relax_steps'])
            return {}
        from ars.app.learning.init_state.reset_sets import PENETRATION_M
        body, rng = info['body'], info.pop('rng')
        builder.step(params['rest_steps'])                        # the parts come to rest, fingers open
        centre_w, _, tcp_rotation, width, index = pick_grasp(builder, body, params, rng)
        row, _ = builder.row()
        cols = builder.columns(row)
        q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
        builder.arm(q, ctrl, builder.solve(centre_w, tcp_rotation))
        aperture = float(rng.uniform())                           # 0 = closed command, 1 = open command
        builder.gripper(ctrl, {name: builder.closed[name] + aperture * (builder.open[name] - builder.closed[name])
                               for name in builder.open})
        builder.write(q, ctrl)
        penetration = builder.penetration()
        if penetration > PENETRATION_M:
            raise _rejected('penetration', penetration_m=penetration)
        builder.step(params['relax_steps'])
        info['perturbation'] = dict(info.get('perturbation', {}), grasp=index, width_m=round(width, 4),
                                    aperture=round(aperture, 4))
        return {}

    def check(self, builder, params, info):
        _joint_limits(builder)
        return {}


class GraspAnywhere:
    name = 'grasp_anywhere'

    def sources(self, builder, params, count, attempts, spec_dir):
        builder.gripper_facts()               # resets the execution: measured here, never inside an attempt
        for body in builder.objects:
            _body_grasps(builder, body, params)
        return None

    def candidate(self, builder, params, rng, source):
        q, ctrl, info = builder.base['joint_q'].astype(float), builder.base['ctrl'].astype(float), {}
        _board_offset(builder, rng, info)
        builder.write(q, ctrl)
        place_at_rest(builder, q, params, rng, info)
        builder.gripper(ctrl, builder.open)
        body = builder.objects[int(rng.integers(len(builder.objects)))]
        info.update(body=body, object=builder.labels[body], rng=rng)
        return q, ctrl, info

    def generate(self, builder, params, info):
        from ars.base.contracts.robots.acceptance import SLIP_M
        body, rng = info['body'], info.pop('rng')
        builder.step(params['rest_steps'])                        # the parts come to rest
        centre_w, approach, tcp_rotation, width, index = pick_grasp(builder, body, params, rng)
        grasp = centre_w + approach * rng.uniform(*params['depth_m'])
        # The servo moves of the pick are ``reset_sets`` ones (ramp to the IK solution, dwell, correct the servo sag).
        # The arm starts from the scene's home pose, so the pre-grasp is reached from above.
        inputs = builder.reach(grasp - approach * params['approach_m'], tcp_rotation, params)
        inputs = builder.reach(grasp, tcp_rotation, params, previous=inputs)
        builder.command_gripper(builder.closed)
        builder.step(params['close_steps'])
        start = builder.tcp_pose()[:3]
        inputs = builder.reach(start + [0., 0., params['lift_m']], tcp_rotation, params, previous=inputs)
        if not builder.held([body]):
            raise _rejected('dropped')
        if params['hold_box_m'] is None:
            raise ValueError('grasp_anywhere.hold_box_m ([[x, y, z] min, max] TCP box in the frame) is required')
        f_pos, f_rot = _frame(builder, params)
        box = np.asarray(params['hold_box_m'], float)
        target = f_pos + f_rot.apply(rng.uniform(box[0], box[1]))
        axis = np.array([*rng.normal(size=2), 0.]); axis /= np.linalg.norm(axis)
        turn = (Rotation.from_rotvec(axis * np.radians(rng.uniform(0, params['hold_tilt_deg'])))
                * Rotation.from_euler('z', rng.uniform(-np.pi, np.pi)))
        builder.reach(target, turn * Rotation.from_quat(builder.tcp_pose()[3:]), params, previous=inputs)
        held, _ = builder.relative(body)
        slip = 0.
        for _ in range(params['hold_steps'] // 10):
            builder.step(10)
            slip = max(slip, float(np.linalg.norm(builder.relative(body)[0] - held)))
        if slip > SLIP_M:
            raise _rejected('slip', slip_m=slip)
        if not builder.held([body]):
            raise _rejected('dropped')
        info['perturbation'] = dict(info.get('perturbation', {}), grasp=index, width_m=round(width, 4))
        return dict(slip_m=round(slip, 5))

    def check(self, builder, params, info):
        _joint_limits(builder)
        if not builder.held([info['body']]):
            raise _rejected('dropped')
        return {}


class NearObject:
    """OmniReset ObjectRestingEEGrasped (reset_states_cfg.py L234-265, L571-576): the part at rest, the TCP at a noisy
    antipodal grasp of it, gripper closed, the part moved at most ``moved_m`` by the closing. ``open_fraction``
    (OmniReset paper, arXiv 2603.15789 section 3.2: "gripper randomly open or closed"): the share of rows that start
    with the open command instead."""
    name = 'near_object'

    def sources(self, builder, params, count, attempts, spec_dir):
        if not 0. <= params['open_fraction'] <= 1.:
            raise ValueError('near_object.open_fraction: 0 to 1')
        builder.gripper_facts()               # resets the execution: measured here, never inside an attempt
        for body in builder.objects:
            _body_grasps(builder, body, params)
        return None

    def candidate(self, builder, params, rng, source):
        q, ctrl, info = builder.base['joint_q'].astype(float), builder.base['ctrl'].astype(float), {}
        _board_offset(builder, rng, info)
        builder.write(q, ctrl)
        place_at_rest(builder, q, params, rng, info)
        builder.gripper(ctrl, builder.open)
        body = builder.objects[int(rng.integers(len(builder.objects)))]
        info.update(body=body, object=builder.labels[body], rng=rng)
        return q, ctrl, info

    def generate(self, builder, params, info):
        from ars.app.learning.init_state.reset_sets import PENETRATION_M
        body, rng = info['body'], info.pop('rng')
        builder.step(params['rest_steps'])                        # the parts come to rest
        centre_w, _, tcp_rotation, width, index = pick_grasp(builder, body, params, rng)
        noise = pose_noise(rng, params['offset_m'], params['rotation_deg'])
        target = noisy_tcp(centre_w, tcp_rotation, noise)
        position, rotation = _pose(builder.body_q()[body])
        info['grasp_local'] = rotation.inv().apply(centre_w - position)     # the noise-free grasp, in the part frame
        row, _ = builder.row()
        cols = builder.columns(row)
        q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
        builder.arm(q, ctrl, builder.solve(*target))
        opened = params['open_fraction'] > 0 and rng.random() < params['open_fraction']
        builder.gripper(ctrl, builder.open if opened else builder.closed)
        builder.write(q, ctrl)
        penetration = builder.penetration()
        if penetration > PENETRATION_M:
            raise _rejected('penetration', penetration_m=penetration)
        info['rest_position'] = position
        builder.step(params['close_steps'])
        info['perturbation'] = dict(info.get('perturbation', {}), grasp=index, width_m=round(width, 4),
                                    **({'gripper': 'open' if opened else 'closed'} if params['open_fraction'] > 0 else {}),
                                    tcp_offset_m=[round(float(v), 5) for v in noise[0]],
                                    tcp_rotation_deg=[round(float(v), 3) for v in noise[1].as_euler('xyz', degrees=True)])
        return {}

    def check(self, builder, params, info):
        _joint_limits(builder)
        moved = float(np.linalg.norm(builder.body_q()[info['body'], :3] - info['rest_position']))
        if moved > params['moved_m']:
            raise _rejected('object_moved', object_moved_m=moved)
        return dict(object_moved_m=round(moved, 5))


class GoalSources:
    """Goal-satisfying states of successful expert trajectories (up to ``goal_samples`` per trajectory, evenly spaced
    from the recorded success on), with their supports, held objects and TCP pose."""

    def __init__(self, builder, params, count, attempts, directory):
        from ars.base.contracts.learning.reset_set import state_row
        from ars.base.tasks.goals import GoalEvaluator
        from ars.app.learning.init_state.reset_sets import instant
        from ars.app.learning.init_state.trajectories import load, outcome
        check = GoalEvaluator(instant(builder.task.goal))
        self.states = []
        for name in params['trajectories']:
            path = Path(directory) / name
            result = outcome(path)
            if params['require_success'] and result['state'] != 'succeeded':
                continue
            samples, digest = load(path, builder.labels)
            header = json.loads(path.read_bytes())
            step = result.get('step')
            tail = [s for s in samples if step is None or s['state']['step'] >= step] or samples[-1:]
            tail = [s for s in tail if check(s['state']).success]
            for i in np.unique(np.linspace(0, len(tail) - 1, min(len(tail), params['goal_samples'])).round().astype(int)):
                sample = tail[int(i)]
                row = np.asarray(state_row(sample['state'], builder.layout), np.float32)
                builder.source(row)
                cols = builder.columns(row)
                builder.write(cols['joint_q'], cols['ctrl'])
                self.states.append(dict(state=sample['state'], row=row, t_s=sample['t_s'], tcp=builder.tcp_pose(),
                                        held=builder.held(builder.objects),
                                        poses=builder.source_poses.copy(), supports=builder.allowed_supports,
                                        provenance=dict(source='goal_dislodge', trajectory_id=header.get('trajectory_id', digest),
                                                        trajectory_sha256=digest)))
        if not self.states:
            raise ValueError('goal_dislodge: no goal-satisfying sample in the successful trajectories')
        self.sources = [None] * (count * attempts)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, attempt):
        return None


class GoalDislodge:
    name = 'goal_dislodge'

    def sources(self, builder, params, count, attempts, spec_dir):
        builder.gripper_facts()               # resets the execution: measured here, never inside an attempt
        for body in builder.objects:
            _body_grasps(builder, body, params)
        builder._omnireset_goals = GoalSources(builder, params, count, attempts, spec_dir or '.')
        return builder._omnireset_goals

    def candidate(self, builder, params, rng, source):
        goals = builder._omnireset_goals.states
        pick = int(rng.integers(len(goals)))
        goal = goals[pick]
        if builder.board is not None:
            builder.board.nominal_pose()
        builder.source_poses = goal['poses']
        _any_support(builder)
        cols = builder.columns(goal['row'])
        q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
        info = dict(perturbation=dict(goal['provenance'], goal_sample=pick, goal_t_s=goal['t_s']))
        _board_offset(builder, rng, info)
        board_p, board_r = builder.board.transform() if builder.board is not None else (np.zeros(3), Rotation.identity())
        for body in builder.objects:                                   # the parts ride on the board
            p, r = _pose(goal['state']['body_q'][body])
            builder.place(q, body, board_p + board_r.apply(p), board_r * r)
        builder.write(q, ctrl)
        body = (builder.objects[int(rng.integers(len(builder.objects)))] if params['object'] is None
                else builder.labels.index(next(l for l in builder.labels if l == params['object'] or l.startswith(params['object'] + '/'))))
        position, rotation = _pose(builder.body_q()[body])
        _, f_rot = _frame(builder, params)
        axis = f_rot.apply([0., 0., 1.])
        spin = rng.uniform(*params['spin_deg'])
        if abs(spin) < params['spin_min_deg']:
            spin = math.copysign(params['spin_min_deg'], spin or 1.)
        spin = math.radians(spin)
        tilt_axis = np.cross(axis, f_rot.apply([math.cos(t := rng.uniform(0, 2 * np.pi)), math.sin(t), 0.]))
        tilt_axis /= np.linalg.norm(tilt_axis)
        tilt = math.radians(rng.uniform(*params['tilt_deg']))
        lift = rng.uniform(*params['lift_m'])
        if params['screw_pitch_m'] is not None:
            lift += abs(spin) / (2 * np.pi) * params['screw_pitch_m']
        shift = f_rot.apply([*rng.uniform(-params['xy_m'], params['xy_m'], 2), 0.]) if params['xy_m'] else np.zeros(3)
        turn = Rotation.from_rotvec(tilt_axis * tilt) * Rotation.from_rotvec(axis * spin)
        offset = lift * axis + shift

        def moved(p, r):   # D: turn about the subject origin, then translate
            return position + offset + turn.apply(p - position), turn * r

        p, r = moved(position, rotation)
        builder.place(q, body, p, r)
        # The TCP at a sampled antipodal grasp of the partially assembled part (OmniReset's grasp dataset), noisy.
        centre, _, grasp_r, width, index = pick_grasp(builder, body, params, rng, pose=(p, r))
        noise = pose_noise(rng, params['grasp_offset_m'], params['grasp_rotation_deg'])
        tcp_p, tcp_r = noisy_tcp(centre, grasp_r, noise)
        facts = builder.gripper_facts()
        for coordinate, value in zip(facts['finger_q'], facts['open_q']):
            q[coordinate] = value                     # open fingers commanded closed: they close on the part in the relax
        builder.gripper(ctrl, builder.closed)
        previous = {name: q[c] for c, name in zip(builder.arm_q, builder.tcp['actuators'])}   # IK from the goal pose
        builder.arm(q, ctrl, builder.solve(tcp_p, tcp_r, previous=previous))
        info.update(body=body, object=builder.labels[body], dislodged=p)
        info['perturbation'].update(lift_m=round(float(lift), 5), spin_deg=round(math.degrees(spin), 3),
                                    tilt_deg=round(math.degrees(tilt), 3), grasp=index, width_m=round(width, 4),
                                    tcp_offset_m=[round(float(v), 5) for v in noise[0]],
                                    tcp_rotation_deg=[round(float(v), 3) for v in noise[1].as_euler('xyz', degrees=True)])
        return q, ctrl, info

    def generate(self, builder, params, info):
        builder.step(params['relax_steps'])
        return {}

    def check(self, builder, params, info):
        _joint_limits(builder)
        shift = float(np.linalg.norm(builder.body_q()[info['body'], :3] - info['dislodged']))
        if shift > params['max_object_shift_m']:
            raise _rejected('object_moved', object_shift_m=shift)
        if not builder.held([info['body']]):
            raise _rejected('dropped', object_shift_m=shift)
        return dict(object_shift_m=round(shift, 5))


# ---------------------------------------------------------------- held_carry: held objects carried with the TCP
def check_held_carry(params, *, recorded_rows=False):
    """Parameter checks of held_carry (ValueError)."""
    box = np.asarray(params['xyz_m'], float)
    if box.shape != (2, 3) or np.any(box[0] > box[1]):
        raise ValueError('held_carry.xyz_m: [[x, y, z] min, [x, y, z] max] with min <= max')
    for name in ('yaw_deg', 'tilt_deg'):
        pair = params[name]
        if len(pair) != 2 or pair[0] > pair[1]:
            raise ValueError(f'held_carry.{name}: [min, max] with min <= max')
    if params['tilt_deg'][0] < 0:
        raise ValueError('held_carry.tilt_deg: angles >= 0')
    if not params['stride_s'] > 0:
        raise ValueError('held_carry.stride_s must be positive')
    if not recorded_rows and not params['trajectories']:
        raise ValueError('held_carry.trajectories: at least one expert trajectory')
    if params['relax_steps'] < 0 or params['hold_steps'] < 10:
        raise ValueError('held_carry: relax_steps >= 0, hold_steps >= 10')


def carry_rigidly(old_tcp, new_tcp, pose):
    """(p, Rotation) of a body pose (p, Rotation) that keeps its pose relative to the TCP moved from old_tcp to new_tcp
    (each (p, Rotation))."""
    (p0, r0), (p1, r1), (p, r) = old_tcp, new_tcp, pose
    turn = r1 * r0.inv()
    return p1 + turn.apply(np.asarray(p, float) - p0), turn * r


def tcp_offset(params, rng, frame_rotation):
    """(shift (3,), turn Rotation) of one draw: shift uniform in ``xyz_m`` (frame axes), turn = a tilt drawn from
    ``tilt_deg`` about a random horizontal axis after a yaw drawn from ``yaw_deg`` about the vertical."""
    box = np.asarray(params['xyz_m'], float)
    shift = frame_rotation.apply(rng.uniform(box[0], box[1]))
    angle = rng.uniform(0., 2 * np.pi)
    tilt = Rotation.from_rotvec(np.array([math.cos(angle), math.sin(angle), 0.]) * np.radians(rng.uniform(*params['tilt_deg'])))
    return shift, tilt * Rotation.from_euler('z', rng.uniform(*params['yaw_deg']), degrees=True)


class HeldSources:
    """Expert states (every ``stride_s`` of each successful trajectory up to its success) in which the robot holds a
    task object (trajectories.held_frames: gripper-agnostic), with their TCP pose and support facts."""

    def __init__(self, builder, params, count, attempts, directory):
        from ars.base.contracts.learning.reset_set import state_row
        from ars.app.learning.init_state.trajectories import held_frames, load, outcome, stride_frames
        self.states = []
        for name in params['trajectories']:
            path = Path(directory) / name
            result = outcome(path)
            if params['require_success'] and result['state'] != 'succeeded':
                continue
            samples, digest = load(path, builder.labels)
            header = json.loads(path.read_bytes())
            step = result.get('step')
            samples = [s for s in samples if step is None or s['state']['step'] <= step]
            times = np.array([s['t_s'] for s in samples], float)
            times -= times[0]
            frames = stride_frames(times, params['stride_s'])
            holding = held_frames(builder, samples, times, frames, digest)
            for i in frames:
                if not holding[i]:
                    continue
                row = np.asarray(state_row(samples[i]['state'], builder.layout), np.float32)
                builder.source(row)
                self.states.append(dict(row=row, tcp=builder.tcp_pose(), held=list(holding[i]), poses=builder.source_poses.copy(),
                                        supports=builder.allowed_supports,
                                        provenance=dict(source='held_carry', source_trajectory_id=header.get('trajectory_id', digest),
                                                        source_t_s=float(times[i]), source_tau=float(times[i] / times[-1]))))
        if not self.states:
            raise ValueError('held_carry: no held object in the expert states of the successful trajectories')
        self.sources = [None] * (count * attempts)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, attempt):
        return None


class HeldCarry:
    name = 'held_carry'

    def sources(self, builder, params, count, attempts, spec_dir):
        check_held_carry(params)
        builder._held_carry = HeldSources(builder, params, count, attempts, spec_dir or '.')
        return builder._held_carry

    def candidate(self, builder, params, rng, source):
        state = builder._held_carry.states[int(rng.integers(len(builder._held_carry.states)))]
        if builder.board is not None:
            builder.board.nominal_pose()
        builder.source_poses, builder.allowed_supports = state['poses'], state['supports']
        cols = builder.columns(state['row'])
        q, ctrl = cols['joint_q'].astype(float), cols['ctrl'].astype(float)
        info = dict(perturbation=dict(state['provenance']))
        _board_offset(builder, rng, info)
        board_p, board_r = builder.board.transform() if builder.board is not None else (np.zeros(3), Rotation.identity())
        old_tcp = _pose(state['tcp'])
        _, f_rot = _frame(builder, params)
        shift, turn = tcp_offset(params, rng, f_rot)
        on_board = (board_p + board_r.apply(old_tcp[0]), board_r * old_tcp[1])
        new_tcp = (on_board[0] + shift, turn * on_board[1])
        held = state['held']
        for body in builder.objects:
            pose = _pose(state['poses'][body])
            if body in held:
                builder.place(q, body, *carry_rigidly(old_tcp, new_tcp, pose))
            else:                                                       # the parts ride on the board
                builder.place(q, body, board_p + board_r.apply(pose[0]), board_r * pose[1])
        previous = {name: q[c] for c, name in zip(builder.arm_q, builder.tcp['actuators'])}
        builder.arm(q, ctrl, builder.solve(*new_tcp, previous=previous))
        info.update(body=held[0], object=builder.labels[held[0]], held=held)
        info['perturbation'].update(held=[builder.labels[b] for b in held], tcp_shift_m=[round(float(v), 5) for v in shift],
                                    tcp_turn_deg=round(math.degrees(turn.magnitude()), 3))
        return q, ctrl, info

    def generate(self, builder, params, info):
        from ars.base.contracts.robots.acceptance import SLIP_M
        builder.step(params['relax_steps'])
        if not builder.held(info['held']):
            raise _rejected('dropped')
        start = {body: builder.relative(body)[0] for body in info['held']}
        slip = 0.
        for _ in range(params['hold_steps'] // 10):
            builder.step(10)
            slip = max(slip, max(float(np.linalg.norm(builder.relative(b)[0] - start[b])) for b in info['held']))
        if slip > SLIP_M:
            raise _rejected('slip', slip_m=slip)
        return dict(slip_m=round(slip, 5))

    def check(self, builder, params, info):
        _joint_limits(builder)
        if not builder.held(info['held']):
            raise _rejected('dropped')
        return {}


FAMILIES = {f.name: f for f in (GoalDislodge(), NearObject(), GraspAnywhere(), ReachAnywhere(), HeldCarry())}
