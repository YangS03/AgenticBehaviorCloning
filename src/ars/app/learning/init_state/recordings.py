# SPDX-License-Identifier: Apache-2.0
"""Reset sets from expert recordings made on a task's own simulation (ars.trajectory.v1): every row the recorded state
as it is, moving (state 'dynamic', family 'trajectory'), with the task's extra columns.

    build(out_dir, recordings, task, every_s=.2, events=None, stage=None, tau='rows', order='recording')

A recording is used when it succeeded and fits the task's layout (task.layout, a StateLayout with names: its recorded
body_names are the layout's bodies, after MuJoCo's world body if recorded, and its joint_q, joint_qd and ctrl have the
layout's widths; recordings carry no joint or actuator names); others are listed as skipped with the difference. The
scene_sha256 of a recording is not compared (it hashes compiled model bytes, absolute mesh paths included). Rows of a
recording:

- one every ``every_s`` of recording time (a multiple of its control_dt_s), from its first sample;
- ``events`` (True or {stride_s}): plus the samples inside its critical windows (events.windows: each gripper's finger
  bodies over task.objects, from MuJoCo kinematics of the recorded joint_q) every stride_s;
- ``stage`` ({name, dir}): only the samples of that stage, from its start to its event, the event sample last
  (<dir>/<recording dir name>.json: trajectory_id and stages [{name, start, event}], as a task's segmentation writes);
- minus the samples task.keep() drops (states that already succeed, for example).

tau, the SGS strata and row_limits' expert steps left: (t_s - t0) / (t_end - t0), t0 = 0 or the stage start, t_end =
the recording's last sample (tau='recording') or its last kept row (tau='rows'); each row's provenance carries t0_s and
t_end_s (the success time row_limits counts to). order: 'recording' (recordings in the
given order, samples ascending) or 'tau' (by tau, then the recording's seed).

The task supplies a Recorded (a subclass in its own folder): the layout of its simulation (mujoco_layout() of a
MuJoCo model), the manifest's scene_sha256 (provenance),
the recording keys it reads and row(), which turns a sample into the row's columns. A row's ``control_state`` (the
recorded stack state, init_state.control_state.FIELDS x channels) is stored in the shared layout (rows, channels,
FIELDS) with ``control_channels`` = task.control_channels, so RLEnv resumes the recorded ramps; every other column the
row returns beyond body_q, body_qd, joint_q, joint_qd and ctrl is an extra column its backend restores
(ResetSet.extra, Backend.columns).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ars.app.learning.init_state.control_state import FIELDS
from ars.base.records.samples import SCHEMA as SAMPLES


class Recorded:
    """A task's view of its expert recordings. Subclasses set the attributes and override row(); the rest is optional."""

    scene_sha256 = None      # the manifest's scene_sha256 (the task's scene files; provenance)
    layout = None            # base.contracts.learning.reset_set.StateLayout with names (mujoco_layout(model))
    keys = ('joint_q', 'joint_qd', 'ctrl', 'phase')   # recording columns row() and provenance() read
    control_channels = None  # names of the recorded control_state channels (the stack's), when rows carry one
    dtypes = {}              # column -> numpy dtype (default float32)
    params = {}              # added to the manifest's family params (scene, extra_columns, ...)
    # events and penetration: the MuJoCo model (mujoco.MjModel), finger body ids per gripper, the object body ids the
    # windows are taken over
    mujoco_model, fingers, objects = None, None, None

    def row(self, header, z, k):
        """{column: array} of sample k (z: the keys read)."""
        raise NotImplementedError

    def provenance(self, header, z, k, row):
        """Task fields added to a row's provenance."""
        return {}

    def keep(self, header, z, k):
        """False drops sample k (applied before tau is taken)."""
        return True

    def penetration(self, row):
        """The row's deepest initial contact (m); default MuJoCo C on task.mujoco_model at the row's joint_q."""
        return penetration(self.mujoco_model, row['joint_q'])

    def report(self, rows):
        """Task fields added to build_report.json (rows: [(columns, provenance)])."""
        return {}


def read_columns(path, keys):
    """{key: values} of the asked keys of an ars.samples.v1 file only: a column as its NumPy array (samples first), any
    other key as a list (None where absent)."""
    import io
    import zipfile
    out = {}
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read('header.json'))
        if header.get('schema') != SAMPLES:
            raise ValueError(f'{path}: not {SAMPLES}')
        count = header['count']
        for key in keys:
            index = header['keys'].index(key)
            if key in header['columns']:
                out[key] = np.lib.format.read_array(io.BytesIO(archive.read(f'{index}.npy')), allow_pickle=False)
                continue
            rows, values = json.loads(archive.read(f'{index}.json')), [None] * count
            for row, end in zip(rows, [r[0] for r in rows[1:]] + [count]):
                if len(row) == 2:
                    values[row[0]:end] = [row[1]] * (end - row[0])
            out[key] = values
    return out


def read(traj_dir, keys):
    """(header, {key: column}) of an ars.trajectory.v1 recording; the samples are checked against the header's SHA-256."""
    traj_dir = Path(traj_dir)
    header = json.loads((traj_dir / 'trajectory.json').read_bytes())
    path = traj_dir / header['samples']['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != header['samples']['sha256']:
        raise ValueError(f'{path}: SHA-256 differs from trajectory.json')
    return header, read_columns(path, keys)


def penetration(model, q):
    """Deepest contact (m, >= 0) of a MuJoCo model at joint positions q."""
    import mujoco
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_fwdPosition(model, d)
    return float(max(0., -d.contact.dist[:d.ncon].min())) if d.ncon else 0.


def mujoco_layout(model):
    """The StateLayout (with names) of a MuJoCo model's state as reset rows: every body but the world, every joint with
    its qpos / qvel widths, every actuator."""
    import mujoco
    from ars.base.contracts.learning.reset_set import StateLayout
    widths = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3)}
    joints = [[model.joint(j).name, *widths.get(int(model.jnt_type[j]), (1, 1))] for j in range(model.njnt)]
    return StateLayout(bodies=model.nbody - 1, coords=model.nq, dofs=model.nv, actuators=model.nu, names=dict(
        bodies=[model.body(b).name for b in range(1, model.nbody)], joints=joints,
        actuators=[model.actuator(a).name for a in range(model.nu)]))


def recording_difference(layout, z):
    """'' when a recording's columns (z: body_names, joint_q, joint_qd, ctrl) fit layout, else the difference."""
    bodies = list(layout.names['bodies'])
    recorded = list(z['body_names'][0] or [])
    if recorded[:1] == ['world'] and bodies[:1] != ['world']:
        recorded = recorded[1:]
    out = []
    if recorded != bodies:
        i = next((i for i, (a, b) in enumerate(zip(recorded, bodies)) if a != b), min(len(recorded), len(bodies)))
        out.append(f'body names differ from #{i} ({len(recorded)} recorded, {len(bodies)} in the layout)')
    out += [f'{k} width {z[k].shape[1]}, layout {w}' for k, w in
            (('joint_q', layout.coords), ('joint_qd', layout.dofs), ('ctrl', layout.actuators)) if z[k].shape[1] != w]
    return '; '.join(out)


def mujoco_bodies(model, q, qd, ctrl=None):
    """(body_q (bodies, 7) [x y z qw qx qy qz], body_qd (bodies, 6) [linear, angular] world frame) of every body but
    the world, by MuJoCo C forward dynamics at (q, qd, ctrl)."""
    import mujoco
    d = mujoco.MjData(model)
    d.qpos[:], d.qvel[:] = q, qd
    if ctrl is not None:
        d.ctrl[:] = ctrl
    mujoco.mj_forward(model, d)
    v = np.zeros((model.nbody - 1, 6))
    for b in range(1, model.nbody):
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, b, v[b - 1], 0)
    return np.concatenate([d.xpos[1:], d.xquat[1:]], 1), np.concatenate([v[:, 3:], v[:, :3]], 1)


def event_samples(task, joint_q, dt, stride_s):
    """Samples inside the critical windows of a recording (events.windows per gripper of task.fingers over
    task.objects, from MuJoCo kinematics of joint_q), every stride_s. Returns (samples, windows)."""
    import mujoco
    from ars.app.learning.init_state import events as E
    from ars.app.learning.init_state.trajectories import stride_frames
    m = task.mujoco_model
    d = mujoco.MjData(m)
    n = len(joint_q)
    times = np.arange(n) * dt
    flat = [b for f in task.fingers for b in f]
    fb, ob = np.zeros((n, len(flat), 3)), np.zeros((n, len(task.objects), 3))
    for k in range(n):
        d.qpos[:] = joint_q[k]
        mujoco.mj_kinematics(m, d)
        fb[k], ob[k] = d.xpos[flat], d.xpos[task.objects]
    wins, lo = [], 0
    for f in task.fingers:
        pts = fb[:, lo:lo + len(f)]
        lo += len(f)
        aperture = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1).max(axis=(1, 2))
        wins += E.windows(times, aperture, pts.mean(1), ob)
    return [k for k in stride_frames(times, stride_s) if any(a <= times[k] <= b for a, b in wins)], sorted(wins)


def _stage(stage, path, header):
    seg = json.loads((Path(stage['dir']) / f'{Path(path).name}.json').read_bytes())
    st = next((s for s in seg['stages'] if s['name'] == stage['name']), None)
    if seg.get('trajectory_id') != header['trajectory_id'] or st is None or st.get('event') is None:
        raise ValueError(f'{path}: the stages file names another recording, or stage {stage["name"]} has no event')
    return st['start'], st['event']


def build(out_dir, recordings, task, *, every_s=.2, events=None, stage=None, tau='rows', order='recording'):
    """Write out_dir/reset_set.json (ars.reset-set.v4), states.npz and build_report.json; returns the manifest."""
    from ars.app.learning.init_state import events as E
    from ars.app.learning.init_state.reset_sets import write_npz
    from ars.base.contracts.learning.reset_set import SCHEMA, validate_reset_set
    if tau not in ('rows', 'recording') or order not in ('recording', 'tau'):
        raise ValueError("tau: 'rows' or 'recording'; order: 'recording' or 'tau'")
    ev = None if events in (None, False) else E.params(events)
    keys = tuple(dict.fromkeys(('phase', 'body_names', 'joint_q', 'joint_qd', 'ctrl', *task.keys)))
    acc, used, skipped = [], [], []
    for path in recordings:
        header, z = read(path, keys)
        if difference := recording_difference(task.layout, z):
            skipped.append(dict(trajectory=str(path), reason='other_layout', difference=difference))
            continue
        if header['outcome']['state'] != 'succeeded':
            skipped.append(dict(trajectory=str(path), reason='not_succeeded'))
            continue
        dt, n = header['control_dt_s'], header['count']
        stride = int(round(every_s / dt))
        if stride < 1 or abs(stride * dt - every_s) > 1e-9:
            raise ValueError(f'every_s {every_s} is not a multiple of the samples\' {dt} s')
        grid = set(range(0, n, stride))
        extra, wins = event_samples(task, z['joint_q'], dt, ev['stride_s']) if ev else ([], [])
        if stage is None:
            lo, hi, last = 0, None, set()
        else:
            lo, hi = _stage(stage, path, header)
            last = {hi}
        keep = sorted(k for k in grid | set(extra) | last
                      if lo <= k and (hi is None or k <= hi) and (k in last or task.keep(header, z, k)))
        if not keep:
            skipped.append(dict(trajectory=str(path), reason='no_rows'))
            continue
        t0 = lo * dt
        t_end = (n - 1) * dt if tau == 'recording' else keep[-1] * dt
        seed = header['source']['task'].get('seed') if isinstance(header['source'].get('task'), dict) else None
        for k in keep:
            columns = task.row(header, z, k)
            t_s = k * dt
            prov = dict(trajectory_id=header['trajectory_id'], tau=round((t_s - t0) / (t_end - t0), 6) if t_end > t0 else 0.,
                        t_s=round(t_s, 4), t0_s=round(t0, 4), t_end_s=round(t_end, 4), sample=int(k), grid='grid' if k in grid else 'event' if k in extra else 'stage_event',
                        phase=z['phase'][k], seed=seed, trajectory=os.path.basename(str(path).rstrip('/')))
            prov.update(task.provenance(header, z, k, columns))
            prov['penetration_m'] = round(task.penetration(columns), 6)
            acc.append((columns, prov))
        used.append(dict(trajectory=str(path), trajectory_id=header['trajectory_id'], seed=seed, samples=n, sim_s=(n - 1) * dt,
                         rows=len(keep), t_end_s=t_end, event_rows=sum(k not in grid for k in keep), event_windows=len(wins)))
    if not acc:
        raise ValueError(f'no successful recording of the task layout: {skipped}')
    if order == 'tau':
        acc = [acc[i] for i in sorted(range(len(acc)), key=lambda i: (acc[i][1]['tau'], acc[i][1]['seed'] or 0))]
    names = list(acc[0][0])
    arrays = {}
    for c in names:
        a = np.stack([np.asarray(r[c]) for r, _ in acc]).astype(task.dtypes.get(c, np.float32))
        if c == 'control_state':
            if task.control_channels is None or a.shape[1:] != (len(FIELDS), len(task.control_channels)):
                raise ValueError(f'control_state rows {a.shape[1:]}: expected (FIELDS, channels) with task.control_channels')
            a = np.ascontiguousarray(a.transpose(0, 2, 1))
        arrays[c] = a
    if 'control_state' in arrays:
        arrays['control_channels'] = np.asarray(task.control_channels)
    os.makedirs(out_dir, exist_ok=True)
    sha = write_npz(f'{out_dir}/states.npz', arrays)
    shared = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'ctrl')
    params = dict(source='ars.trajectory.v1 expert recordings (init_state.recordings)', every_s=every_s, events=ev,
                  stage=stage, tau=tau, require_success=True, dynamic=True,
                  trajectories=used, extra_columns=[c for c in names if c not in shared and c != 'control_state'],
                  control_channels=task.control_channels if 'control_state' in arrays else None)
    params.update(task.params)
    pen = [p['penetration_m'] for _, p in acc]
    manifest = dict(schema=SCHEMA, scene_sha256=task.scene_sha256, task_sha256=None, seed=0, layout=task.layout.to_dict(),
                    families={'trajectory': dict(count=len(acc), params=params)},
                    validation=dict(max_initial_penetration_m=max(pen), settle_steps=0, finite=True),
                    states=dict(path='states.npz', sha256=sha, count=len(acc)),
                    index=[dict(id=i, family='trajectory', state='dynamic', provenance=p) for i, (_, p) in enumerate(acc)],
                    rejections={'trajectory': {r: sum(s['reason'] == r for s in skipped) for r in sorted({s['reason'] for s in skipped})}}
                    if skipped else {})
    validate_reset_set(manifest)
    Path(f'{out_dir}/reset_set.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    taus = np.array([p['tau'] for _, p in acc])
    report = dict(rows=len(acc), used=used, skipped=skipped, every_s=every_s, events=ev, stage=stage,
                  per_tau_group=np.bincount(np.minimum((taus * 20).astype(int), 19), minlength=20).tolist(),
                  per_phase={ph: sum(str(p['phase']) == ph for _, p in acc) for ph in sorted({str(p['phase']) for _, p in acc})},
                  max_penetration_mm=round(1e3 * max(pen), 3))
    report.update(task.report(acc))
    Path(f'{out_dir}/build_report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return manifest
