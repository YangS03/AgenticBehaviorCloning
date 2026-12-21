"""Single-world cable cutting at ARS control boundaries (base.contracts.scene.cables cut_force_n, cutters).

After every control step the cable cutting effect (world.physics.effects.common.cutting.cables) reads the flex contacts; for each cut
it finds, the piece splits into two pieces and the model is rebuilt: the rigid and robot state is carried as rigid
cutting carries it (world.physics.effects.common.cutting.effect), the vertex positions and velocities piece by piece. The pieces are
published as `pieces` ({cable: {piece: rest length in m}}) and the cuts as `cut_history` (cable, parent, s in m from
the cable start, children, step, world position, cutter bodies and their forces).

With checkpoints every topology carries the cut history (provider `cable_cuts`); restore_checkpoint into another
topology first rebuilds the pieces from the saved history, restores into that build and only then replaces the live
one. reset() rebuilds the uncut cables.

Sim cost: every cut rebuilds and recompiles the model; `rebuild_seconds` lists the wall time of each cut's rebuild and
state carry (perf_counter, this instance only; not part of the cut history, so recordings and checkpoints do not
depend on it).
"""
from contextlib import contextmanager
from copy import deepcopy
import json
import time


def _normal(history):
    return json.loads(json.dumps(history))


class _Geometry:
    def __init__(self, history):
        self.history = history


class CableCuttingExecution:
    def __init__(self, config, build, backend):
        """backend: the cable cutting backend (world.physics.effects.common.cutting.cables, from solvers.assembly)."""
        self.cut_backend = backend
        self.build = build
        self.cuts = backend.CableCuts(config)
        self.execution = build(self.cuts)
        self.revision = 0
        self.rebuild_seconds = []

    def __getattr__(self, name):
        return getattr(self.execution, name)

    @property
    def motion_monitor(self):
        return self.execution.motion_monitor

    @motion_monitor.setter
    def motion_monitor(self, value):
        self.execution.motion_monitor = value

    @property
    def geometry(self):
        """The cut state as rigid cutting's ``geometry``: ``history`` in its JSON form, as recordings store it (a
        recorded sample compares equal to the live topology it was taken in)."""
        return _Geometry(_normal(self.cuts.history))

    @property
    def environment_version(self):
        return self.execution.environment_version + self.revision

    def _replace(self, cuts, candidate):
        monitor = self.execution.motion_monitor
        if monitor is not None:
            monitor.end_topology()
            self.execution.motion_monitor = None
        old = self.execution
        self.cuts, self.execution = cuts, candidate
        self.revision += 1
        old.close()

    def _cut(self):
        found = self.cut_backend.cuts_after_step(self.execution)
        if not found:
            return
        sources = {}
        for name, s, evidence in found:
            coordinates = self.cuts.coordinates(self.cuts.piece(name))
            for child in self.cuts.split(name, s, **evidence):
                sources[child.name] = (name, coordinates)
        start = time.perf_counter()
        candidate = self.build(self.cuts)
        try:
            self.cut_backend.carry(self.execution, candidate, self.cuts, sources)
        except BaseException:
            candidate.close()
            raise
        self.rebuild_seconds.append(time.perf_counter() - start)
        self._replace(self.cuts, candidate)

    def step(self, count=1):
        if type(count) is not int or count < 0:
            raise ValueError('step count must be a nonnegative integer')
        for _ in range(count):
            self.execution.step(1)
            self._cut()

    def snapshot(self):
        state = self.execution.snapshot()
        state.update(pieces=self.cuts.lengths(), cut_history=deepcopy(self.cuts.history))
        return state

    def restore_geometry(self, history):
        """The pieces of a recorded cut history, for drawing recorded samples (no state is carried)."""
        if _normal(self.cuts.history) == _normal(history):
            return
        cuts = self.cut_backend.CableCuts(self.config)
        cuts.replay(history)
        self._replace(cuts, self.build(cuts))

    def reset(self):
        if not self.cuts.history:
            self.execution.reset()
            return
        cuts = self.cut_backend.CableCuts(self.config)
        candidate = self.build(cuts)
        candidate.generation = self.generation + 1
        self._replace(cuts, candidate)

    # ---------------------------------------------------------------- checkpoints
    @property
    def checkpoints(self):
        """The live topology's checkpoint port, with validate() accepting checkpoints of another topology."""
        port = self.execution.checkpoints
        return None if port is None else _CablePort(self, port)

    def _same(self, checkpoint):
        return _normal(self.cut_backend.saved_history(checkpoint)) == _normal(self.cuts.history)

    def _candidate(self, checkpoint):
        cuts = self.cut_backend.CableCuts(self.config)
        cuts.replay(self.cut_backend.saved_history(checkpoint))
        candidate = self.build(cuts)
        candidate.generation = self.execution.generation
        if not candidate.checkpoints_enabled:
            candidate.scene_snapshots()
        return cuts, candidate

    def restore_checkpoint(self, checkpoint):
        if self._same(checkpoint):
            return self.execution.restore_checkpoint(checkpoint)
        cuts, candidate = self._candidate(checkpoint)
        try:
            result = candidate.restore_checkpoint(checkpoint)
        except BaseException:
            candidate.close()
            raise
        self._replace(cuts, candidate)
        return result

    @contextmanager
    def checkpoint_action(self, transaction):
        """The live execution's action barrier; a cut inside the action hands the permit to the new topology
        (world.physics.effects.common.cutting.effect.carry_state), so it is withdrawn from whichever topology is live at the end."""
        with self.execution.checkpoint_action(transaction):
            try:
                yield
            finally:
                self.cut_backend.withdraw_permit(self.execution)

    def validate_checkpoint(self, checkpoint):
        """Prevalidates without writing the live execution; another topology is validated on a throwaway build."""
        if self._same(checkpoint):
            return self.execution.checkpoints.validate(checkpoint)
        _, candidate = self._candidate(checkpoint)
        try:
            candidate.checkpoints.validate(checkpoint)
        finally:
            candidate.close()


class _CablePort:
    """base.contracts.physics.seam.CheckpointPort of a cable cutting execution: the live topology's port, except
    validate."""

    def __init__(self, owner, port):
        self._owner, self._port = owner, port

    def __getattr__(self, name):
        return getattr(self._port, name)

    def validate(self, checkpoint):
        self._owner.validate_checkpoint(checkpoint)
