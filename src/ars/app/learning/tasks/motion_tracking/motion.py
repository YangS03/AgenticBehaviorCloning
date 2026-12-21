# Copyright 2026 The SuperMimic Authors
# Modifications copyright 2026 the ARS authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# The goal window (goal_window, goal) is ported from hybridrobotics/supermimic@5fb9229
# src/supermimic/representations.py (goal_window_indices, motion_goal_window, motion_anchor_window,
# assemble_anchor_window); the clip loader follows mjlab's MotionLoader (mjlab_research@379c55e). See ../../NOTICE.
"""Reference motion clips for tracking: mjlab's ``.npz`` motion format (per frame root_pos_w, root_quat_w (wxyz),
root_lin_vel_w (root link origin), root_ang_vel_w, joint_pos, joint_vel; plus joint_names and fps), all clips of a set
concatenated on the device. Frame ``t`` of the set is clip ``clip_of(t)``; ``ends[i]`` is clip i's exclusive end."""
from pathlib import Path

import numpy as np
import torch

from ars.app.learning.tasks.motion_tracking import quat

FIELDS = ('root_pos_w', 'root_quat_w', 'root_lin_vel_w', 'root_ang_vel_w', 'joint_pos', 'joint_vel')
GOAL_FRAMES = 10  # goal window: GOAL_FRAMES reference frames GOAL_STRIDE motion steps apart
GOAL_STRIDE = 5


class MotionSet:
    def __init__(self, files, joint_names, device):
        files = [Path(f) for f in files]
        if not files:
            raise ValueError('no motion files')
        clips, fps = [], None
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                missing = [k for k in (*FIELDS, 'joint_names', 'fps') if k not in data.files]
                if missing:
                    raise ValueError(f'{path}: motion file lacks {missing}')
                clip = {k: data[k] for k in FIELDS}
                if [str(n) for n in data['joint_names']] != list(joint_names):
                    raise ValueError(f'{path}: motion joints are not the robot joints {list(joint_names)}')
                fps = float(data['fps']) if fps is None else fps
                if float(data['fps']) != fps:
                    raise ValueError(f'{path}: fps {float(data["fps"])} differs from {fps}')
            if len(clip['joint_pos']) < 2:
                raise ValueError(f'{path}: a clip needs two frames')
            clips.append(clip)
        for k in FIELDS:
            setattr(self, k, torch.tensor(np.concatenate([c[k] for c in clips]), dtype=torch.float32, device=device))
        self.fps = fps
        self.names = [f.stem for f in files]
        self.ends = torch.tensor(np.cumsum([len(c['joint_pos']) for c in clips]), device=device)
        self.starts = torch.cat([self.ends.new_zeros(1), self.ends[:-1]])
        self.frames = int(self.ends[-1])

    def clip_of(self, t):
        return torch.searchsorted(self.ends, t, right=True).clamp(max=len(self.ends) - 1)

    def goal_window(self, t):
        """Frame indices t, t+stride, ... (E, GOAL_FRAMES), clamped to the last frame of each frame's clip."""
        last = self.ends[self.clip_of(t)] - 1
        offsets = torch.arange(GOAL_FRAMES, device=t.device) * GOAL_STRIDE
        return torch.minimum(t[:, None] + offsets, last[:, None])

    def goal(self, t, root_pos, root_quat):
        """The tracking goal at frames ``t`` for robots whose root link is at (root_pos, root_quat wxyz):
        ``content`` (E, GOAL_FRAMES * 2J) = per window frame [joint_pos, joint_vel]; ``rel_pos`` (E, GOAL_FRAMES * 3) and
        ``rel_ori`` (E, GOAL_FRAMES * 6, rot6d) = the reference root in the robot root frame. The actor goal is
        [content, rel_ori]."""
        idx = self.goal_window(t)
        content = torch.cat([self.joint_pos[idx], self.joint_vel[idx]], -1).flatten(1)
        n = idx.shape[1]
        rel_pos, rel_quat = quat.relative(root_pos[:, None].expand(-1, n, -1), root_quat[:, None].expand(-1, n, -1),
                                          self.root_pos_w[idx], self.root_quat_w[idx])
        return content, rel_pos.flatten(1), quat.rot6d(rel_quat).flatten(1)
