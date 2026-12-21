# SPDX-License-Identifier: Apache-2.0
"""Per-row episode time limit: ceil(TIME_LIMIT_MARGIN x the expert's policy steps left from the row to
its trajectory's success) + TIME_LIMIT_SLACK policy steps, capped by the spec horizon. The success time of a trajectory
is the t_end_s of its rows (reset-set provenance, init_state.recordings), else t_s / tau, which holds for tau measured
from t = 0 (the largest one, so a trajectory cut before its end still counts to its success); a stage set's tau starts at
the stage start, so it needs t_end_s.

Rows of the other families follow the same rule. A row whose provenance names the trajectory point it was made from
(source_trajectory_id and source_t_s: held_carry, the backend families) counts from that point. A row without one
(reach_anywhere, near_object, grasp_anywhere, goal_dislodge, ...) gets the full-expert (bin0) limit: the limit of the
earliest row of the longest trajectory. Only a set without trajectory rows keeps the horizon."""
import math

import numpy as np
import torch

TIME_LIMIT_MARGIN, TIME_LIMIT_SLACK = 1.5, 100     # = evaltau --margin 1.5


def expert_steps_left(manifest, period):
    """(rows,) the expert's policy steps from each reset row to its trajectory's success: (the trajectory's success time
(t_end_s, else t_s / tau) - the row's t_s) / period. A family row counts from its source point, else the full expert
(module docstring). NaN only when the set has no trajectory rows."""
    success, start = {}, {}
    for r in manifest['index']:
        p = r['provenance']
        if p.get('trajectory_id') and p.get('t_s') is not None:
            trajectory = p['trajectory_id']
            start[trajectory] = min(start.get(trajectory, math.inf), p['t_s'])
            if p.get('t_end_s') is not None or p.get('tau'):
                end = p['t_end_s'] if p.get('t_end_s') is not None else p['t_s'] / p['tau']
                success[trajectory] = max(success.get(trajectory, 0.), end)
    full = max((success[t] - start[t] for t in success), default=None)      # the bin0 row: earliest row, longest trajectory
    out = []
    for r in manifest['index']:
        p = r['provenance']
        end, t_s = success.get(p.get('trajectory_id')), p.get('t_s')
        if end is None or t_s is None:
            end, t_s = success.get(p.get('source_trajectory_id')), p.get('source_t_s')
        if end is None or t_s is None:
            end, t_s = full, 0.
        out.append(math.nan if end is None or t_s is None else max(0., end - t_s) / period)
    return np.array(out, dtype=np.float64).reshape(-1)


def row_limits(manifest, *, decimation, control_hz, horizon, device):
    """(rows,) long episode limit per reset row in control steps."""
    left = expert_steps_left(manifest, decimation / control_hz)
    policy = np.where(np.isnan(left), np.inf, np.ceil(TIME_LIMIT_MARGIN * np.nan_to_num(left) - 1e-9) + TIME_LIMIT_SLACK)
    return torch.as_tensor(np.minimum(policy * decimation, horizon), dtype=torch.long, device=device)
