"""Single-world cutting at ARS control boundaries. Rebuilds retain joint and body state.

With checkpoints, every topology the wrapper builds has the cutting effect's provider (world.physics.effects.common.cutting.checkpoint),
so a checkpoint carries the cut state next to the native state. restore_checkpoint into another topology first rebuilds
the pieces from the saved cut history and open kerfs, restores into that build and only then replaces the live one."""

from contextlib import contextmanager
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


class CuttingExecution:
    def __init__(self, config, build, backend):
        self.cut_backend = backend
        self.build = build
        self.geometry = self.cut_backend.Pieces(config)
        self.execution = build(self.geometry)
        self.revision = 0
        self._bind()

    def _bind(self):
        self.cut_bodies = self.cut_backend.CutBodies(self.execution)
        self.ids = self.cut_bodies.ids
        for blade in self.config.blades:
            if blade.body not in self.ids:
                raise ValueError("unknown blade body: " + blade.body)

    def __getattr__(self, name):
        return getattr(self.execution, name)

    @property
    def motion_monitor(self):
        return self.execution.motion_monitor

    @motion_monitor.setter
    def motion_monitor(self, value):
        self.execution.motion_monitor = value

    @property
    def environment_version(self):
        return self.execution.environment_version + self.revision

    def _rebuild(self, parents):
        candidate = self.build(self.geometry, carry=True)
        self.cut_bodies.carry_to(candidate, parents)
        monitor = self.execution.motion_monitor
        if monitor is not None:
            monitor.end_topology()
            self.execution.motion_monitor = None
        old = self.execution
        self.execution = candidate
        self.revision += 1
        self._bind()
        old.close()

    def _edges(self, poses):
        for blade in self.config.blades:
            b = poses[self.ids[blade.body]]
            r = Rotation.from_quat(b[3:])
            world = r.apply(blade.edge) + b[:3]
            for name, p in self.geometry.parts.items():
                if p.spec.fracture:
                    continue
                obj = poses[self.ids[name]]
                inv = Rotation.from_quat(obj[3:]).inv()
                yield (
                    blade,
                    p,
                    inv.apply(world - obj[:3]),
                    inv.apply(r.apply(blade.feed)),
                    world,
                    r.apply(blade.feed),
                )

    def _cut(self):
        if not self.config.blades:
            impacts = self.cut_bodies.cuts()
            if impacts:
                parents = {}
                for name, sites in impacts:
                    parents.update(self.geometry.divide(name, sites=sites))
                if parents:
                    self._rebuild(parents)
            return
        poses = self.cut_bodies.poses()
        edges = list(self._edges(poses))
        openings = self.geometry.openings
        changed = False
        impacts = self.cut_bodies.cuts()
        cuts = []
        forces = np.zeros((len(self.ids), 6), np.float32)
        old = self.geometry.edges
        self.geometry.edges = {(b.body, p.name): e for b, p, e, _, _, _ in edges}
        contacts = None
        for blade, part, edge, feed, world, direction in edges:
            last = old.get((blade.body, part.name))
            if last is None:
                continue
            delta = (edge - last).mean(axis=0)
            pair = (part.name, blade)
            if pair in openings:
                kerf = openings[pair]
                coords = kerf.project(edge)
                _, ymin, _, _ = kerf.section.bounds()
                incoming = kerf.inside_plane(last, blade.half_thickness)
                current = kerf.inside_plane(edge, blade.half_thickness)
                if current is None or (delta @ kerf.axes[1] < 0 and
                                       coords[:, 1].max() < ymin - blade.half_thickness):
                    del openings[pair]
                    changed = True
                    continue
                if incoming is None:
                    continue
                previous_remaining = kerf.remaining
                length = kerf.advance(incoming, current)
            else:
                key = (blade.body, part.name)
                trace = self.geometry.approach.setdefault(key, [])
                bounds = np.array(part.shape.bounding_box()).reshape(2, 3)
                gap = self.config.contact_gap + blade.half_thickness
                if np.any(edge.min(axis=0) > bounds[1] + gap) or np.any(edge.max(axis=0) < bounds[0] - gap):
                    trace[:] = [edge]
                    continue
                if not trace:
                    trace.append(last)
                if not np.array_equal(trace[-1], edge):
                    trace.append(edge)
                if delta @ feed <= abs(
                    delta @ np.cross(feed, (edge[1] - edge[0]) / np.linalg.norm(edge[1] - edge[0]))
                ):
                    continue
                if contacts is None:
                    contacts = self.cut_bodies.contacts()
                force = 0.0
                for c in contacts:
                    if {s["body"] for s in c["shapes"]} != {blade.body, part.name}:
                        continue
                    w = world[1] - world[0]
                    at = np.asarray(c["point_world_m"]) - world[0]
                    nearest = world[0] + w * np.clip(at @ w / (w @ w), 0.0, 1.0)
                    if (
                        np.linalg.norm(nearest - c["point_world_m"])
                        <= blade.half_thickness + self.config.contact_gap
                    ):
                        force += c["force_normal_N"] * abs(np.dot(c["normal_world"], direction))
                if force < part.spec.entry_force_n:
                    continue
                self.geometry.entries[:] = self.geometry.entries[-19:] + [dict(
                    step=int(self.execution.step_count), piece=part.name, force_n=float(force),
                    required_n=float(part.spec.entry_force_n))]
                kerf = next(
                    (
                        k
                        for k in part.kerfs
                        if np.max(np.abs(k.project(edge)[:, 2])) <= blade.half_thickness and k.axes[1] @ feed > 0
                    ),
                    None,
                )
                if kerf is None:
                    kerf = self.cut_backend.Kerf(part.shape, edge, feed)
                    if kerf.section.is_empty():
                        continue
                    part.kerfs.append(kerf)
                previous_remaining = kerf.remaining
                for previous, current in zip(trace, trace[1:]):
                    start = kerf.inside_plane(previous, blade.half_thickness)
                    end = kerf.inside_plane(current, blade.half_thickness)
                    if start is not None and end is not None:
                        kerf.advance(start, end)
                trace.clear()
                openings[pair] = kerf
                changed = True
                if len(kerf.islands) == 1:
                    continue
                length = 0.0
            complete = kerf.complete
            if complete or (previous_remaining is not kerf.remaining and kerf.severed_island(previous_remaining)):
                normal = kerf.axes[2]
                rotation = Rotation.from_quat(poses[self.ids[part.name], 3:])
                world_normal = rotation.apply(normal)
                if world_normal[np.argmax(abs(world_normal))] > 0:
                    normal = -normal
                cuts.append((part.name, normal, float(normal @ kerf.origin), None if complete else kerf))
            elif length:
                for name, sign in ((blade.body, -1.0), (part.name, 1.0)):
                    i = self.ids[name]
                    force = sign * part.spec.cutting_force_n_per_m * length * direction
                    center = poses[i, :3] + Rotation.from_quat(poses[i, 3:]).apply(self.cut_bodies.local_centers[i])
                    forces[i] += np.r_[force, np.cross(world.mean(0) - center, force)]
        if impacts or cuts or changed:
            parents = {}
            for name, sites in impacts:
                parents.update(self.geometry.divide(name, sites=sites))
            for name, normal, offset, kerf in cuts:
                targets = (
                    [name]
                    if name in self.geometry.parts
                    else [child for child, parent in parents.items() if parent == name]
                )
                for target in targets:
                    if target != name:
                        halves = self.geometry.parts[target].shape.split_by_plane(normal, offset)
                        if any(half.is_empty() for half in halves):
                            continue
                    children = self.geometry.divide(target, normal, offset, stroke=kerf)
                    if not children:
                        continue
                    parents.pop(target, None)
                    parents.update((child, name) for child in children)
            old_ids = self.ids
            if changed or parents:
                self._rebuild(parents)
            forces = np.asarray(
                [forces[old_ids[n]] if n in old_ids else np.zeros(6) for n in self.ids], np.float32
            )
        self.cut_bodies.apply_wrenches(forces)

    def step(self, count=1):
        if type(count) is not int or count < 0:
            raise ValueError("step count must be a nonnegative integer")
        for _ in range(count):
            self.execution.step(1)
            self._cut()

    def snapshot(self):
        state = self.execution.snapshot()
        state.update(
            pieces=self.geometry.volumes(),
            piece_shapes=self.geometry.shapes(),
            cut_history=deepcopy(self.geometry.history),
            kerfs={k: [s.state() for s in p.kerfs] for k, p in self.geometry.parts.items() if p.kerfs},
        )
        return state

    def restore_geometry(self, history):
        if self.geometry.history == history:
            return
        geometry = self.cut_backend.Pieces(self.config, self.geometry.originals)
        for event in history:
            geometry.divide(event["parent"], event.get("normal"), event.get("offset"), event.get("groups"), sites=event.get("sites"))
        candidate = self.build(geometry)
        old = self.execution
        self.geometry, self.execution = geometry, candidate
        self.revision += 1
        self._bind()
        old.close()

    def reset(self):
        if not self.geometry.history and not self.geometry.openings:
            self.execution.reset()
            self.geometry.edges.clear()
            self.geometry.approach.clear()
            for part in self.geometry.parts.values():
                part.kerfs.clear()
            self.execution.cut_wrenches.zero_()
            return
        geometry = self.cut_backend.Pieces(self.config, self.geometry.originals)
        candidate = self.build(geometry)
        candidate.generation = self.generation + 1
        self.execution.close()
        self.geometry, self.execution = geometry, candidate
        self.revision += 1
        self._bind()

    # ---------------------------------------------------------------- checkpoints
    @property
    def checkpoints(self):
        """The live topology's checkpoint port, with validate() accepting checkpoints of another topology."""
        port = self.execution.checkpoints
        return None if port is None else _CutCheckpointPort(self, port)

    def restore_checkpoint(self, checkpoint):
        if self.cut_backend.same_topology(self.geometry, checkpoint):
            return self.execution.restore_checkpoint(checkpoint)
        geometry, candidate = self._candidate(checkpoint)
        try:
            result = candidate.restore_checkpoint(checkpoint)
        except BaseException:
            candidate.close()
            raise
        monitor = self.execution.motion_monitor
        if monitor is not None:
            monitor.end_topology()
            self.execution.motion_monitor = None
        old = self.execution
        self.geometry, self.execution = geometry, candidate
        self.revision += 1
        self._bind()
        old.close()
        return result

    @contextmanager
    def checkpoint_action(self, transaction):
        """The live execution's action barrier; a cut inside the action hands the permit to the new topology, so the
        permit is withdrawn from whichever topology is live at the end."""
        with self.execution.checkpoint_action(transaction):
            try:
                yield
            finally:
                self.cut_backend.withdraw_permit(self.execution)

    def _candidate(self, checkpoint):
        """Pieces rebuilt from a checkpoint's cut state and the execution built for them (not yet restored)."""
        geometry = self.cut_backend.restored_pieces(self.config, checkpoint, self.geometry.originals)
        candidate = self.build(geometry)
        candidate.generation = self.execution.generation
        if not candidate.checkpoints_enabled:
            candidate.scene_snapshots()
        return geometry, candidate

    def validate_checkpoint(self, checkpoint):
        """Prevalidates without writing the live execution; another topology is validated on a throwaway build."""
        if self.cut_backend.same_topology(self.geometry, checkpoint):
            return self.execution.checkpoints.validate(checkpoint)
        _, candidate = self._candidate(checkpoint)
        try:
            candidate.checkpoints.validate(checkpoint)
        finally:
            candidate.close()


class _CutCheckpointPort:
    """base.contracts.physics.seam.CheckpointPort of a cutting execution: the live topology's port, except validate."""

    def __init__(self, owner, port):
        self._owner, self._port = owner, port

    def __getattr__(self, name):
        return getattr(self._port, name)

    def validate(self, checkpoint):
        self._owner.validate_checkpoint(checkpoint)
