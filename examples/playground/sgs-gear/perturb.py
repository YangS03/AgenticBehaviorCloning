"""Per-trial start perturbations for the SGS board tasks, shared by the UR5e and the YAM experts.

A trial's `start` record holds the keys it used:
  board_xy_m [dx, dy], board_yaw_deg   the board and everything on it moved rigidly about the board origin (world
                                       origin at the nominal pose); the board is a fixed body: set_board_pose moves it
                                       with the execution's root-frame API (same as rl-task
                                       init_state.fixed_body_pose); board_scene is the scene-edit fallback
  neighbour_phase_deg {gear_small, gear_large}
                                       the two board gears turned on their 'spin' hinge, uniform over one tooth pitch
                                       (18 deg / 6 deg), independent; a start-state edit (set_start)
  xy, yaw                              the loose object's start pose in the board frame (set_start)
Goals are written in the board frame (object_link_axis frame='board/board'), so they hold for any board pose.
Mapping onto per-world RL resets: hinge angles and the loose object's pose are joint_q entries; the board pose is the
pose of a fixed body (per-world fixed-body pose randomisation)."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PITCH_DEG = dict(gear_small=360. / 20, gear_large=360. / 60)
BOARD_XY_M = .05
BOARD_YAW_DEG = 15.


def neighbour_phase(rng):
    """Board gear angles (deg) on their hinge, uniform over one tooth pitch."""
    return {name: float(rng.uniform(-pitch / 2, pitch / 2)) for name, pitch in PITCH_DEG.items()}


def board_pose(rng):
    return dict(board_xy_m=rng.uniform(-BOARD_XY_M, BOARD_XY_M, 2).tolist(), board_yaw_deg=float(rng.uniform(-BOARD_YAW_DEG, BOARD_YAW_DEG)))


def to_world(start, point):
    """World point of a board-frame point under the start's board pose."""
    yaw = math.radians(start.get('board_yaw_deg', 0.))
    dx, dy = start.get('board_xy_m', (0., 0.))
    x, y = point[0], point[1]
    return [dx + math.cos(yaw) * x - math.sin(yaw) * y, dy + math.sin(yaw) * x + math.cos(yaw) * y, *point[2:]]


def yaw_rotation(start):
    return Rotation.from_euler('z', start.get('board_yaw_deg', 0.), degrees=True)


def board_scene(scene, start, moved):
    """Write the scene with the objects in `moved` (board and all it carries) moved to the start's board pose, next to
    `scene` (pack paths are relative). Returns the path; the nominal pose returns `scene` itself."""
    if not any(start.get('board_xy_m', (0., 0.))) and not start.get('board_yaw_deg', 0.):
        return Path(scene)
    data = json.loads(Path(scene).read_text(encoding='utf-8'))
    for entry in data['objects']:
        if entry['name'] in moved:
            entry['position'] = to_world(start, entry['position'])
            entry['quaternion'] = (yaw_rotation(start) * Rotation.from_quat(entry.get('quaternion', [0., 0., 0., 1.]))).as_quat().tolist()
    dx, dy = start.get('board_xy_m', (0., 0.))
    path = Path(scene).with_name(f"scene-board-{dx * 1000:+.0f}{dy * 1000:+.0f}{start.get('board_yaw_deg', 0.):+.0f}.json")
    path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')
    return path


def moves_board(start):
    return bool(any(start.get('board_xy_m', (0., 0.))) or start.get('board_yaw_deg', 0.))


def set_board_pose(execution, start, roots):
    """Move the non-free roots of the scene instances `roots` (board, gears on their shafts) to the start's board pose
    with the execution's root-frame API (rl-task init_state.fixed_body_pose, pivot = board origin). Returns False when
    the execution has no such API (then use board_scene before compiling)."""
    if not moves_board(start):
        return True
    if not hasattr(execution, 'set_root_frames'):
        return False
    import torch
    labels = [label for label in execution.root_frame_labels() if label.split('/')[0] in roots]
    frames = execution.root_frames(labels)
    for k in range(frames.shape[1]):
        p, q = frames[0, k, :3].cpu().numpy(), frames[0, k, 3:].cpu().numpy()
        frames[:, k, :3] = torch.as_tensor(to_world(start, p.tolist()), dtype=frames.dtype)
        frames[:, k, 3:] = torch.as_tensor((yaw_rotation(start) * Rotation.from_quat(q)).as_quat(), dtype=frames.dtype)
    execution.set_root_frames(labels, frames)
    return True


def joint_start(execution, suffix):
    """joint_q index of the joint whose label ends with /<suffix>."""
    labels, starts = list(execution.model.joint_label), execution.model.joint_q_start.numpy()
    [index] = [i for i, label in enumerate(labels) if label.endswith('/' + suffix)]
    return int(starts[index])


def set_start(execution, *, joints=None, free=None):
    """One reset into the compiled start with hinge `joints` {label suffix: rad} and the free joint `free` = (suffix,
    position or None to keep it, quaternion xyzw) changed."""
    q = [float(v) for v in execution.snapshot()['joint_q']]
    for suffix, value in (joints or {}).items():
        q[joint_start(execution, suffix)] += float(value)
    if free:
        suffix, position, quaternion = free         # position: [x, y] keeps the height, None keeps all of it
        i = joint_start(execution, suffix)
        q[i:i + len(position or ())] = [float(v) for v in position or ()]
        q[i + 3:i + 7] = [float(v) for v in quaternion]
    execution.reset()
    execution.robots.apply_carry([(0, q)])


def phase_joints(phase_deg):
    return {f'{name}/spin': math.radians(angle) for name, angle in phase_deg.items()}
