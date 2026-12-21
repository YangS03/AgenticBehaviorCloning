"""Exploration-only state of a live worker: labelled whole-scene snapshots, and the dirty mark of physics-free writes.

A snapshot is the boundary-checkpoint capture of the whole scene (base.sim.checkpoint.composer.SceneCheckpoints: robots, objects,
contacts and solver carry, actuator inputs, TCP goals, constraint and particle state where that owner supports the
scene), kept in this worker's memory under a label; a restore copies it back and checks the result bitwise against the
capture. Debug state writes are app/runtime/control/set_state.py; they mark the state here.

Both exist to try local variants after a failed step, never inside judged evidence: a restore or set_state marks the
session state dirty until the next reset; the worker refuses them while a trial runs and refuses to start a trial on a
dirty state (app/runtime/session/worker.py), so no trial can depend on them. `marks` lists the set_state writes since the
reset; the published state carries them (`set_state`), so a recording that captured one shows it.
"""
from collections import OrderedDict
import re

from ars.app.runtime.control import set_state

MAX_SNAPSHOTS = 4
LABEL = re.compile(r'[A-Za-z0-9_.-]{1,64}')
NOT_FOR_TRIALS = 'exploration only: a trial refuses to start until a reset'


class ExploreState:
    def __init__(self, service):
        self.service = service
        self.snapshots = OrderedDict()  # label -> (checkpoint, info)
        self.dirty = None  # {'by', 'step'} after a restore or set_state, until the next reset
        self.marks = []  # [{'step', 'instance'}] of each set_state since the reset
        self._collision = None

    def reset(self):
        """The reset start state is clean again; snapshots stay (they are checked against the scene on restore)."""
        self.dirty = None
        self.marks = []

    def mark(self, by, instance=None):
        step = self.service.execution.step_count
        self.dirty = dict(by=by, step=step)
        if by == 'set_state':
            self.marks.append(dict(step=step, instance=instance))

    def set_state(self, payload):
        """Debug only, no physics: app/runtime/control/set_state.py (published state carries the marks)."""
        return set_state.apply(self.service, payload)

    def _require_live(self):
        s = self.service
        if s.checkpoints is not None or s.segments is not None:
            raise ValueError('exploration tools need the live editor worker (this one runs with scene checkpoints)')
        if not set_state.single_world(s.execution):
            raise ValueError('exploration tools need a single-world scene')

    def _pipeline(self):
        if self._collision is None:
            self._collision = set_state.pipeline(self.service.execution)
        return self._collision

    # ---------- snapshots ----------
    def _owner(self):
        execution = self.service.execution
        self._pipeline()
        try:
            return execution.scene_snapshots()
        except (ValueError, RuntimeError) as exc:
            issues = [i.get('code') or i.get('reason') for i in execution.checkpoint_capabilities().get('issues', [])]
            raise ValueError(f'snapshots are not supported in this scene: {exc}' + (f' ({", ".join(map(str, issues))})' if issues else '')) from None

    def _capture(self):
        execution = self.service.execution
        self._owner()
        try:
            return execution.capture_checkpoint(fault=False)
        except ValueError as exc:
            if 'rebuild required' not in str(exc) and 'replaced' not in str(exc):
                raise
            execution.scene_snapshots(rebuild=True)  # the scene's live buffers changed (e.g. a static edit): new owner
            return execution.capture_checkpoint(fault=False)

    def handle(self, payload):
        self._require_live()
        action, label = payload['action'], payload.get('label')
        if action == 'list':
            return self.listing()
        if label not in self.snapshots and action in ('restore', 'drop'):
            raise ValueError(f'no snapshot {label!r}; saved: {list(self.snapshots)}')
        if action == 'drop':
            del self.snapshots[label]
            return self.listing()
        if action == 'save':
            return self.save(label)
        return self.restore(label)

    def listing(self):
        return dict(snapshots=[dict(label=k, **info) for k, (_, info) in self.snapshots.items()], max=MAX_SNAPSHOTS,
                    dirty=self.dirty)

    def save(self, label):
        s, execution = self.service, self.service.execution
        if label not in self.snapshots and len(self.snapshots) >= MAX_SNAPSHOTS:
            raise ValueError(f'at most {MAX_SNAPSHOTS} snapshots; drop one of {list(self.snapshots)} first')
        if getattr(execution, 'body_drag_state', None) and execution.body_drag_state() is not None:
            raise ValueError('release the body drag before a snapshot')
        checkpoint = self._capture()
        info = dict(step=execution.step_count, time_s=round(float(execution.sim_time), 6), bytes=checkpoint.nbytes,
                    from_dirty=self.dirty is not None)
        self.snapshots[label] = (checkpoint, info)
        self.snapshots.move_to_end(label)
        return dict(saved=label, **info)

    def restore(self, label):
        s, execution = self.service, self.service.execution
        checkpoint, info = self.snapshots[label]
        s.interrupt_history('explore restore'); s.pause('explore restore')
        s.release_rigid_drags('explore restore')  # the body drag is not part of a snapshot
        self._owner()
        try:
            execution.restore_checkpoint(checkpoint)  # verifies the restored capture bitwise, else rolls back
        except ValueError as exc:
            if 'identity' in str(exc) or 'rebuild' in str(exc) or 'replaced' in str(exc):
                raise ValueError(f'snapshot {label!r} belongs to an earlier build of this scene ({exc}); save it again') from None
            raise
        self._forget_plans()
        s.history.boundary('explore restore')
        self.mark(f"restore {label}")
        return dict(restored=label, step=execution.step_count, time_s=round(float(execution.sim_time), 6), exact=True,
                    note=NOT_FOR_TRIALS)

    def _forget_plans(self, instance=None):
        """IK scratch and generation-bound plans rebuild from the new joints (as a checkpoint restore does)."""
        s = self.service
        for key in [k for k in s._tcp_solvers if instance is None or k[0] == instance]:
            del s._tcp_solvers[key]
        s._robot_read_solvers.clear()
        s._waypoint_plans.clear()
        s._motion_observation = None
