"""Segment-trial checkpoints over the worker protocol (engine-free).

A worker with boundary checkpoints (`ars worker --boundary-checkpoints`, compile_scene(checkpoints='boundaries')) runs
ars.command.v1 trial commands unchanged, guarded robot_motion included, and adds two ars.command.v2 commands:
  checkpoint_save {label, expected_step?}  whole-scene capture at the next paused command boundary; any connection,
                             not journalled, so the trial's command record and replay are unchanged.
  checkpoint_restore {path}  (lease) load a save, also into a new worker on the same physics identity: scene config,
                             model, device, graph mode and the ARS/Newton sources. The lease drops, the generation
                             advances, restored TCP/joint intents continue under it.
"""
import time
import uuid

from ars.app.runtime.session.worker_client import WorkerClient

SETTLED_SPEED = .05  # rad/s or m/s for a settled boundary


def _command(name, payload, generation):
    return dict(schema='ars.command.v2', request_id='segment-' + uuid.uuid4().hex, generation=generation,
                name=name, payload=payload)


def save_segment(client, *, generation, label, expected_step=None):
    """checkpoint_save at the worker's next command boundary. Returns the receipt (path, checkpoint_id, sha256, step,
    time_s, generation, config_sha256, bytes, capture_s, write_s, expiring_continuations); ValueError when refused
    (playing, an editor transaction open, no boundary checkpoints, expected_step already passed, capture refused)."""
    payload = dict(label=label)
    if expected_step is not None:payload['expected_step'] = expected_step
    result = client.exchange('command', _command('checkpoint_save', payload, generation), timeout=None)
    if result.get('status') != 'APPLIED':
        reason = result.get('error') or result.get('outcome') or 'worker supplied no reason'
        raise ValueError(f"checkpoint_save {result['status']}: {reason}")
    return result['data']


def restore_segment(client, path, *, reacquire=True):
    """Restore the save at `path` into the worker behind `client`, which holds the lease, and acquire the lease again
    (the restore drops it). ValueError when refused, e.g. another physics identity: replay the prefix instead.
    Returns the receipt (generation, step, time_s, restore_s, branch, parent). Afterwards commands carry
    receipt['generation'], and the episode evaluator is reset and seeded with the source trial's samples up to
    receipt['step'] (OnlineEvaluator.seed)."""
    generation = client.exchange('display')['data']['generation']
    result = client.exchange('command', _command('checkpoint_restore', dict(path=str(path)), generation), timeout=None)
    if result.get('status') != 'APPLIED':
        raise ValueError(f"checkpoint_restore {result.get('status')}: {result.get('error') or result.get('outcome') or 'worker supplied no reason'}")
    if reacquire:
        acquired = client.exchange('acquire')
        if acquired.get('status') != 'ACQUIRED':
            raise ConnectionError(f"lease after restore {acquired.get('status')}: {acquired.get('error')}")
    return result['data']


def worker_checkpoints(mode, definition, device, use_cuda_graph='auto'):
    """The `checkpoints` argument of a worker for the revision `definition` (WorkerProcess, ars worker) that runs with
    `use_cuda_graph` (True, False or 'auto': the worker's cuda_graph_supported decision): a boundary checkpoint mode
    stays on only where the scene's physics has a provider for all its state on `device` in that graph mode
    (world.physics.core.registry check_combination, checkpoint_preflight - the installation's own refusals such as VBD
    history on Newton 1.9, KG-PHY-009 - and the checkpoint profile, as compile_scene checks them); elsewhere the
    worker runs without checkpoints and a segment trial replays its prefix. Any other mode is returned unchanged. A
    check that only holds on the live solver (source pins) can still fail in the worker, which then starts without
    checkpoints (session/worker.serve)."""
    if not (mode.enabled and mode.protocol == 'boundaries'):
        return mode.value
    from ars.base.project.loading import load_project
    try:
        config = load_project(definition)[0]
    except (ValueError, OSError, KeyError, TypeError):
        return False
    return config_checkpoints(mode, config, device, use_cuda_graph)


def config_checkpoints(mode, config, device, use_cuda_graph='auto'):
    """worker_checkpoints for a loaded `config` (also an episode replay on another device than the recording)."""
    if not (mode.enabled and mode.protocol == 'boundaries'):
        return mode.value
    from ars.base.contracts.checkpoint import assess_configuration
    from ars.world.physics.core.registry import check_combination, checkpoint_preflight
    from ars.world.scene.compiler import cuda_graph_supported
    try:
        graph = (cuda_graph_supported(config, device, checkpoints=mode.value) if use_cuda_graph == 'auto'
                 else bool(use_cuda_graph) and str(device).startswith('cuda'))
        check_combination(config, None, mode, graph, device=device)
        checkpoint_preflight(config)
        issues = assess_configuration(config, device=device, use_cuda_graph=graph, num_worlds=None)['issues']
    except (ValueError, OSError, KeyError, TypeError):
        return False
    return False if issues else mode.value


def _speed(sample):
    return max((abs(v) for field in ('joint_qd','body_qd','particle_qd') for v in _flat(sample.get(field, ()))), default=0.)


def _flat(values):
    for value in values:
        if isinstance(value, (list, tuple)):
            yield from _flat(value)
        else:
            yield value


class SettledGoals:
    """Goal labels to save at a boundary: after a label first holds, the first settled published
    sample (playback paused, joint, body and particle velocities within SETTLED_SPEED) returns the labels waiting for it."""

    def __init__(self):
        self.held = set()
        self.pending = []

    def observe(self, sample, goal_results):
        new = sorted(label for label, value in goal_results.items() if value is True and label not in self.held)
        self.held.update(new)
        self.pending.extend(new)
        if not self.pending or sample['playback'].get('running') or _speed(sample) > SETTLED_SPEED:
            return None
        labels, self.pending = self.pending, []
        return labels


class BoundarySaves:
    """Receipts for worker Goal captures, agent marks and the final save."""

    def __init__(self, access):
        self.access = access
        self.receipts = []

    def save_now(self, label, sample):
        started = time.monotonic()
        row = dict(label=label, requested_step=sample['step'])
        try:
            with WorkerClient(self.access, timeout=35.) as client:
                row.update(save_segment(client, generation=sample['generation'], label=label, expected_step=sample['step']))
        except Exception as error:  # noqa: BLE001 - a refused save is evidence in the outcome, never a trial failure
            row['error'] = f'{type(error).__name__}: {error}'
        row['wall_s'] = time.monotonic() - started
        self.receipts.append(row)
        return row

    def finish(self, sample):
        """Take the last save after playback pauses and return all receipts."""
        self.save_now('trial-end', sample)
        return self.receipts
