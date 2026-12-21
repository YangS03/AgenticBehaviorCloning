"""Checkpoint lifecycle on the existing command/transaction owner."""
from copy import deepcopy
import logging
import time
import uuid

from ars.base.contracts.checkpoint import MAX_RETAINED_BYTES
from ars.base.records.checkpoint.store import (read_checkpoint, write_checkpoint, write_config, write_receipt, register_branch,
                                               query_checkpoints, export_checkpoints)

log = logging.getLogger(__name__)


class OperationCheckpoints:
    def __init__(self, service):
        self.service = service
        self.branch = uuid.uuid4().hex
        self.parent = None
        self.retained = {}
        self.used_bytes = 0
        self.pending = None
        self.undo_prefix = []
        write_config(service.context, service.execution.config)
        register_branch(service.context, self.branch)

    def query(self, payload):
        result = query_checkpoints(self.service.context.path, payload['branch'] or self.branch,
                                 limit=payload['limit'], cursor=payload['cursor'],
                                 start_step=payload['start_step'], end_step=payload['end_step'])
        p = self.pending
        result['pending'] = {k:p[k] for k in ('transaction_id','generation','step')} if p else None
        return result

    def export(self, payload):
        return export_checkpoints(self.service.context, payload['branch'] or self.branch,
                                  start_step=payload['start_step'], end_step=payload['end_step'])

    def _undo_records(self):
        history = self.service.history
        records = {row['id']: row for row in history.records}
        ids = self.undo_prefix + history.path[:history.cursor]
        # A missing predecessor is a boundary, never a reason to skip a step.
        valid = []
        for key in reversed(ids):
            if key not in records or not records[key].get('checkpoint'):
                break
            valid.append(records[key])
        return list(reversed(valid))

    def history_snapshot(self):
        result = self.service.history.snapshot()
        records = self._undo_records()
        result.update(mode='checkpoint', can_undo=bool(records) and result['active'] is None,
                      can_redo=False, checkpoint_undo_depth=len(records),
                      checkpoint_path=[row['id'] for row in records])
        return result

    def undo(self, expected_version):
        s = self.service
        if s.history.active:
            raise ValueError('finish active transaction before checkpoint undo')
        if s.history.version != expected_version:
            raise ValueError('stale history version')
        records = self._undo_records()
        if not records:
            raise ValueError('checkpoint undo boundary reached')
        was_running = s.running
        restored = self.restore(records[-1]['checkpoint']['path'])
        self.undo_prefix = [row['id'] for row in records[:-1]]
        # Restore and branch publication finished on the same physics owner.
        # No old input can cross the new generation. The worker retains this
        # command's lease; disconnect and recording failures still stop play.
        if was_running:
            s.running = True
            s.pause_reason = ''
            s.restart_schedule()
        restored.update(running=s.running, speed=s.speed, reacquire_control=False)
        result = self.history_snapshot()
        result['physical_restore'] = restored
        return result

    def reset_branch(self):
        branch = uuid.uuid4().hex
        try:
            register_branch(self.service.context, branch)
        except Exception as exc:
            self.service.running = False
            self.service.execution.checkpoints.publication_failed(exc)
            raise
        if self.pending:
            self.service.history.used_ids.add(self.pending['transaction_id'])
            self.pending = None
        self.branch = branch
        self.parent = None
        self.undo_prefix = []

    def begin(self, command, target):
        s = self.service
        h = s.history
        p = command.payload
        if h.active:
            active = h.active
            if (active['id'] == p['transaction_id'] and active.get('begin_action') == p['action']
                    and active['generation'] == command.generation and active.get('checkpoint')):
                return deepcopy(active['checkpoint'])
            raise ValueError('another operation is active or begin content conflicts')
        if p['transaction_id'] in h.used_ids:
            raise ValueError('transaction_id already used')
        port = s.execution.checkpoints
        port.require_action(p['action'])
        capability = None
        if port.gates_file_scope:
            capability = s.execution.checkpoint_capabilities()
            if not capability['complete'] or not capability['scopes']['file']:
                raise ValueError('checkpoint built file scope is blocked')
        pending = self.pending
        if pending and (pending['transaction_id'] != p['transaction_id'] or pending['action'] != p['action']
                        or pending['generation'] != command.generation or pending['segment'] != h.segment):
            raise ValueError('pending checkpoint intent conflicts; retry original intent or reset')
        try:
            if pending is None:
                started = time.perf_counter()
                write_receipt(s.context, 'begin', command.request_id,
                    dict(event='begin', transaction_id=p['transaction_id'], generation=command.generation,
                         step=s.execution.step_count, action=p['action']))
                capture_started = time.perf_counter()
                checkpoint = s.execution.capture_checkpoint()
                capture_s = time.perf_counter() - capture_started
                self._evict(checkpoint.nbytes)
                pending = dict(transaction_id=p['transaction_id'],action=deepcopy(p['action']),
                    generation=command.generation,segment=h.segment,step=checkpoint.step,
                    checkpoint=checkpoint,started=started,capture_s=capture_s,receipt=None)
                self.pending = pending
            checkpoint = pending['checkpoint']
            if pending['receipt'] is None:
                write_started = time.perf_counter()
                pending['receipt'] = write_checkpoint(s.context, checkpoint, transaction_id=p['transaction_id'],
                                                     branch=self.branch, parent=self.parent)
                pending['write_s'] = time.perf_counter()-write_started
            receipt = {**pending['receipt'], 'ready':True, 'generation':command.generation,
                       'capture_s':pending['capture_s'], 'write_s':pending['write_s'],
                       'begin_to_ready_s':time.perf_counter()-pending['started']}
            if capability is not None:
                receipt.update(continuation=capability['continuation'],
                    scope_qualification=deepcopy(capability['scope_qualification']),
                    admission=deepcopy(capability['admission']), mode=deepcopy(capability['mode']))
            write_receipt(s.context, 'ready', command.request_id, receipt)
        except Exception as exc:
            s.running = False
            s.pause_reason = 'checkpoint preparation failed: ' + str(exc)
            raise
        h.begin(p['transaction_id'], command.generation, target, p['action']['name'])
        h.active.update(checkpoint=receipt, begin_action=p['action'], config_sha256=s.execution.config.sha256)
        port.bind_operation(h.active)
        self.retained[receipt['checkpoint_id']] = checkpoint
        self.used_bytes += checkpoint.nbytes
        self.parent = receipt['checkpoint_id']
        self.pending = None
        return deepcopy(receipt)

    def _evict(self, nbytes):
        """Drop the oldest in-memory copies until `nbytes` more fit; their blobs stay on disk."""
        while self.retained and self.used_bytes + nbytes > MAX_RETAINED_BYTES:
            checkpoint_id, old = next(iter(self.retained.items()))
            del self.retained[checkpoint_id]
            self.used_bytes -= old.nbytes
            log.info('evicted in-memory checkpoint %s (%d bytes); the blob stays on disk', checkpoint_id, old.nbytes)

    def restore(self, path):
        s = self.service
        started = time.perf_counter()
        s.pause('checkpoint restore')
        s.history.boundary('checkpoint restore isolates old input')
        checkpoint, metadata = read_checkpoint(path)
        capability = None
        if s.execution.checkpoints.gates_file_scope:
            capability = s.execution.checkpoint_capabilities()
            if not capability['complete'] or not capability['scopes']['file']:
                raise ValueError('checkpoint built file scope is blocked')
        # IK scratch has no continuation ownership; rebuild from restored joints.
        s._tcp_solvers.clear()
        s.execution.restore_checkpoint(checkpoint)
        branch = uuid.uuid4().hex
        receipt = dict(event='restored', branch=branch, parent=metadata['checkpoint_id'],
                       generation=s.execution.generation, step=s.execution.step_count,
                       time_s=s.execution.sim_time, restore_s=time.perf_counter()-started,
                       running=False, reacquire_control=True)
        if capability is not None:
            receipt.update(continuation=capability['continuation'],
                scope_qualification=deepcopy(capability['scope_qualification']),
                admission=deepcopy(capability['admission']))
        try:
            # Publish the event before the branch. A failed publication cannot
            # expose a usable new branch or permit further physical steps.
            write_receipt(s.context, 'restored', uuid.uuid4().hex,
                          {**receipt, 'event':'restore_prepared', 'status':'PENDING_BRANCH_COMMIT'})
            register_branch(s.context, branch, parent_path=path)
        except Exception as exc:
            s.running = False
            s.pause_reason = 'checkpoint restore publication failed'
            s.execution.checkpoints.publication_failed(exc)
            raise
        if self.pending:
            self.service.history.used_ids.add(self.pending['transaction_id'])
            self.pending = None
        self.branch = branch
        self.parent = metadata['checkpoint_id']
        self.undo_prefix = []
        return receipt


class SegmentCheckpoints(OperationCheckpoints):
    """Boundary checkpoints (CheckpointMode protocol 'boundaries'): ars.command.v1 commands run unchanged,
    checkpoint_save captures the whole scene at a paused command boundary into this run's checkpoint store
    and checkpoint_restore loads one, also into a new worker on the same physics identity. No undo."""

    def begin(self, command, target):
        raise ValueError('boundary checkpoints have no operation transactions')

    def undo(self, expected_version):
        raise ValueError('boundary checkpoints have no physical undo')

    def save(self, label, *, request_id):
        """Capture on the owner thread at a control or command boundary. receipt_count includes a command in progress."""
        s = self.service
        if s.running:
            raise ValueError('checkpoint_save requires paused playback (a command boundary)')
        if s.history.active:
            raise ValueError('finish the active transaction before checkpoint_save')
        e = s.execution
        started = time.perf_counter()
        checkpoint = e.capture_checkpoint(fault=False)
        capture_s = time.perf_counter() - started
        written = time.perf_counter()
        description = label if len(label) > 200 else None
        label = label[:200]
        receipt = write_checkpoint(s.context, checkpoint, transaction_id='save-' + request_id,
                                   branch=self.branch, parent=self.parent, kind='boundary', label=label,
                                   description=description)
        if description is not None:
            receipt['description'] = description
        write_s = time.perf_counter() - written
        self.parent = receipt['checkpoint_id']
        # Continuations bound to this generation (waypoint plans, motion observations) cannot cross a restore.
        expiring = sorted(name for name, value in (('waypoint_plans', s._waypoint_plans),
                                                   ('motion_observation', s._motion_observation)) if value)
        receipt.update(event='saved', label=label, generation=e.generation, receipt_count=s._sequence, time_s=e.sim_time,
                       config_sha256=e.config.sha256, bytes=checkpoint.nbytes, capture_s=capture_s, write_s=write_s,
                       expiring_continuations=expiring)
        write_receipt(s.context, 'saved', request_id, receipt)
        return deepcopy(receipt)

    def restore(self, path):
        receipt = super().restore(path)
        s = self.service
        # IK caches rebuild from the restored joints; generation-bound continuations expire.
        s._robot_read_solvers.clear()
        s._waypoint_plans.clear()
        s._motion_observation = None
        return receipt
