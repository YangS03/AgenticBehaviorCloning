# SPDX-License-Identifier: Apache-2.0
"""Reset rows that start in the goal (rl-task init_state.exclude_start_success): RLEnv excludes them from its sampler,
so no episode pays a free success at its first step (a stage set's final event row, for example)."""
import torch


def start_success(backend, reset_set, extra_columns, steps, decimation, hz):
    """(rows,) bool: reset rows whose goal holds on the row or within ``steps`` policy steps of holding the row's inputs
    (zero action), through the Backend in chunks of its worlds (write_rows, reset_goal, step, goal). Run it before the
    env's first reset: it leaves the worlds in the last chunk's state. hz: control rate (a float64 tensor, as RLEnv)."""
    W, dev = backend.worlds, backend.device
    count = len(reset_set)
    out = torch.zeros(count, dtype=torch.bool, device=dev)
    worlds = torch.arange(W, device=dev)
    for start in range(0, count, W):
        ids = torch.arange(start, min(start + W, count), device=dev)
        pick = ids[worlds % len(ids)]   # a short last chunk repeats its rows
        initial = {column: values[pick] for column, values in reset_set.columns.items()}
        initial.update({c: reset_set.extra[c][pick] for c in extra_columns})
        backend.write_rows(initial, worlds=worlds)
        backend.reset_goal(worlds)
        hit = torch.zeros(W, dtype=torch.bool, device=dev)
        for k in range(steps + 1):
            if k:
                backend.step(decimation)
            hit |= backend.goal(backend.view(), torch.full((W,), k * decimation, dtype=torch.long, device=dev).double() / hz).success
        out[ids] = hit[:len(ids)]
    return out
