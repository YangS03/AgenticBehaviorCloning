# SPDX-License-Identifier: Apache-2.0
"""Shared setup of the vision scripts: a batched execution of a YAM shared-board task plus the camera observations
of ``cameras.json`` randomised by ``render.json`` (``--dr off`` = nominal images)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def camera_rows(size=None):
    """The camera rows of cameras.json, every camera resized to ``size`` [w, h] when given."""
    rows = json.loads((HERE / 'cameras.json').read_text())['cameras']
    return [dict(row, size=list(size)) if size else row for row in rows]


def render_spec(dr):
    from ars.base.contracts.learning.render_randomization import validate
    return validate(json.loads((HERE / 'render.json').read_text())) if dr else {}


def build(task_path, worlds, cache, *, size=None, dr=True, seed=0, device='cuda:0', kinds=('rgb',), show_collision=False):
    """(fleet, CameraObservations) for ``worlds`` worlds of the task; every camera of cameras.json is observed."""
    from ars.app.evaluation.fleet import FleetEnv
    from ars.app.learning.cameras import CameraObservations
    from ars.base.tasks.definition import load_task
    fleet = FleetEnv(load_task(Path(task_path)), num_worlds=worlds, device=device, cache=Path(cache))
    rows = camera_rows(size)
    fields = [f'camera.{row["id"]}.{kind}' for row in rows for kind in kinds]
    cameras = CameraObservations(fleet.execution, rows, fields, render_spec(dr), seed=seed, device=device,
                                 show_collision=show_collision)
    return fleet, cameras


def reset_all(fleet, cameras):
    import torch
    e = fleet.execution
    cameras.reset_where(torch.ones(cameras.worlds, dtype=torch.bool, device=cameras.device),
                        e.observe_tensors()['body_q'])
