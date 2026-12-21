"""MuJoCo execution state used by rigid cutting."""

import json
from functools import cached_property

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.effects import CUTTING, Effect, effect
from ars.base.sim.solvers import mujoco_solver
from ars.world.physics.effects.common.cutting.geometry import Kerf as Kerf
from ars.world.physics.effects.common.cutting.pieces import Pieces as Pieces
from ars.world.physics.probes.contact_forces import read_contact_forces


def _slots(model):
    q, d = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    bodies = list(model.body_label)
    slots = {}
    for j, child in enumerate(model.joint_child.numpy()):
        slots.setdefault(bodies[child], []).append(tuple(slice(int(v[j]), int(v[j + 1])) for v in (q, d, q)))
    return slots


def _carry_solver(old, new, state):
    # Cut pieces are free roots without actuators, delay lines or yielding springs.
    new._step = old._step
    cpu = old.use_mujoco_cpu
    src, dst = (s.mj_data if cpu else s.mjw_data for s in (old, new))
    new._update_mjc_data(dst, new.model, state)
    for name in ("act", "ctrl", "plastic", "history", "mocap_pos", "mocap_quat"):
        source, target = getattr(src, name), getattr(dst, name)
        if cpu:
            target[:] = source
        elif source.size:
            wp.copy(target, source)
    if cpu:
        dst.time = src.time
    else:
        wp.copy(dst.time, src.time)

    def rows(solver, labels):
        return {labels[index]: row for row, index in enumerate(solver.mjc_body_to_newton.numpy()[0]) if index >= 0}

    before, after = rows(old, old.model.body_label), rows(new, new.model.body_label)
    names = [name for name in after if name in before]

    def indices(model, mapping):
        bodies = [mapping[name] for name in names]
        dofs = [int(model.body_dofadr[b]) + j for b in bodies for j in range(model.body_dofnum[b])]
        return bodies, dofs

    ob, od = indices(old.mj_model, before)
    nb, nd = indices(new.mj_model, after)
    if new.enable_sleeping:
        import mujoco_warp
        from mujoco_warp._src.sleep import update_sleep

        # Refresh the new pose-dependent arrays before any sleeping tree can skip kinematics.
        mujoco_warp.forward(new.mjw_model, dst)
        trees = dst.tree_asleep.numpy()
        previous = src.tree_asleep.numpy()
        for a, b in zip(old.mj_model.body_treeid[ob], new.mj_model.body_treeid[nb], strict=True):
            if a >= 0:
                trees[0, b] = previous[0, a]
        dst.tree_asleep.assign(trees)
        update_sleep(new.mjw_model, dst)
    for name, source, target in (("qacc_warmstart", od, nd), ("qfrc_applied", od, nd),
                                 ("cdof_dot", od, nd), ("cvel", ob, nb), ("xfrc_applied", ob, nb)):
        a, b = getattr(src, name), getattr(dst, name)
        if cpu:
            b[target] = a[source]
        else:
            values = b.numpy()
            values[0, target] = a.numpy()[0, source]
            b.assign(values)


class BodyMapping:
    def __init__(self, old_execution, new_execution, parents, source_ids):
        self.old, self.new = old_execution, new_execution
        old, new = self.old.model, self.new.model
        self.source_ids = source_ids
        self.weights = np.ones(len(source_ids))
        old_mass, new_mass = old.body_mass.numpy(), new.body_mass.numpy()
        for i, name in enumerate(new.body_label):
            if name in parents:
                self.weights[i] = new_mass[i] / old_mass[source_ids[i]]

    @cached_property
    def solver_providers(self):
        return self.old.solver_checkpoint_providers(), self.new.solver_checkpoint_providers()

    def carry_checkpoint(self, previous, current):
        if type(previous).checkpoint is Effect.checkpoint:
            return
        before, after = self.solver_providers
        source = previous.checkpoint(self.old, before)
        if source is not None:
            target = current.checkpoint(self.new, after)
            fields = {field.name: field for field in source.capture()}
            target.validate(fields, self.old.step_count)
            target.restore(fields, self.old.step_count)

    def wrenches(self, rows):
        return rows[self.source_ids] * self.weights[:, None]


def carry_state(old, new, parents):
    # A cut inside a checkpointed action continues that action on the new topology.
    new._checkpoint_operation, new._checkpoint_permit = old._checkpoint_operation, old._checkpoint_permit
    src, dst = _slots(old.model), _slots(new.model)
    q = old.state_0.joint_q.numpy()
    d = old.state_0.joint_qd.numpy()
    speeds = new.state_0.joint_qd.numpy().copy()
    targets = old.control.joint_target_q.numpy()
    coordinates, commands = [], []
    shifts = {child: effect(new, CUTTING.name).pieces.parts[child].origin for child in parents}
    for name, rows in dst.items():
        for (nq, nd, nt), (oq, od, ot) in zip(rows, src[parents.get(name, name)], strict=True):
            pose = q[oq]
            if name in shifts:
                pose = pose.copy()
                pose[:3] += Rotation.from_quat(pose[3:]).apply(shifts[name])
            coordinates.append((nq.start, pose))
            speeds[nd] = d[od]
            if nt.stop > nt.start:
                commands.append((nt.start, targets[ot]))
    new.robots.apply_carry(coordinates, targets=commands, rebuild=True)
    old_pose = old.state_0.body_q.numpy()
    old_vel = old.state_0.body_qd.numpy()
    old_com = old.model.body_com.numpy()
    new_com = new.model.body_com.numpy()
    for state in (new.state_0, new.state_1):
        state.joint_qd.assign(speeds)
        newton.eval_fk(new.model, state.joint_q, state.joint_qd, state)
        actual = state.body_qd.numpy()
        corrected = speeds.copy()
        for child, parent in parents.items():
            i = list(new.model.body_label).index(child)
            j = list(old.model.body_label).index(parent)
            offset = Rotation.from_quat(old_pose[j, 3:]).apply(shifts[child] + new_com[i] - old_com[j])
            velocity = old_vel[j, :3] + np.cross(old_vel[j, 3:], offset)
            dstart = dst[child][0][1].start
            corrected[dstart : dstart + 3] += velocity - actual[i, :3]
        state.joint_qd.assign(corrected)
        newton.eval_fk(new.model, state.joint_q, state.joint_qd, state)
    for attr in ("joint_target_qd", "joint_f"):
        source = getattr(old.control, attr, None)
        if source is not None:
            src_values = source.numpy()
            values = getattr(new.control, attr).numpy().copy()
            for name, rows in dst.items():
                for (_, nd, _), (_, od, _) in zip(rows, src[parents.get(name, name)], strict=True):
                    values[nd] = src_values[od]
            getattr(new.control, attr).assign(values)
    if old.model_bindings:
        wp.copy(new.control.mujoco.ctrl, old.control.mujoco.ctrl)
    for (instance, name), cap in old._gripper_caps.items():
        from ars.world.physics.probes.actuator_effort import EffortCap

        new.robots.set_actuator_effort_cap(instance, name, EffortCap(new, instance, name), cap.limits)
    if old._static_positions.version:
        for name, pose in old.static_positions().items():
            new.set_static_position(name, pose[:3])
        new._static_positions.version = old._static_positions.version
    old_ids = {name: i for i, name in enumerate(old.model.body_label)}
    source_ids = [old_ids[parents.get(name, name)] for name in new.model.body_label]
    if old._health is not None:
        last = old.health_signals()
        new.health_signals()
        # The completed step belongs to the previous contact layout. Preserve its
        # measurements; shape indices are meaningful only within that layout.
        new._health.publication = last
        new._health.publication["deepest_pair"] = np.full_like(last["deepest_pair"], -1)
        new._health.touched[:] = old._health.touched[source_ids]
        new._health.robot_partners[:-1] = old._health.robot_partners[source_ids]
        new._health.robot_partners[-1] = old._health.robot_partners[-1]
    mapping = BodyMapping(old, new, parents, source_ids)
    owners = [(dest, effect(old, dest.info.name)) for dest in new.effects]
    if old.config.particles:
        owners.append((new.solver, old.solver))
    for dest, previous in owners:
        dest.carry_from(previous, mapping)
    old_rigid, new_rigid = (mujoco_solver(e.solver) for e in (old, new))
    # Equality rows follow Newton constraints. Ignore the inactive kinematic welds
    # Newton appends for free roots (one more after each split).
    old_eq, new_eq = (s.mjc_eq_to_newton_eq.numpy()[0] for s in (old_rigid, new_rigid))
    rows = np.flatnonzero(new_eq >= 0)
    if rows.size:
        source = {int(eq): row for row, eq in enumerate(old_eq) if eq >= 0}
        sources = [source[int(eq)] for eq in new_eq[rows]]
        active = new_rigid.mjw_data.eq_active.numpy()
        active[:, rows] = old_rigid.mjw_data.eq_active.numpy()[:, sources]
        new_rigid.mjw_data.eq_active.assign(active)
        if new_rigid.use_mujoco_cpu:
            new_rigid.mj_data.eq_active[rows] = old_rigid.mj_data.eq_active[sources]
    new._odom_steps[:] = old._odom_steps
    for field in ("_odometry", "_body_twists", "_parked"):
        for key, value in getattr(old, field).items():
            getattr(new, field)[key][:] = value
    for drag in old.rigid_drag_state():
        if drag["active"]:
            new.drag_rigid(drag["body"], drag["target"][:3], drag["target"][3:])
    new.step_count = old.step_count
    new._skipped_substeps = old._skipped_substeps
    new.generation = old.generation

def withdraw_permit(execution):
    """Ends the action permit of the topology live at the end of a checkpointed action (a cut hands it over)."""
    execution._checkpoint_permit = False


def same_topology(pieces, checkpoint):
    """Whether a checkpoint's cut state has the live pieces' topology (cut history, parts, open kerf planes)."""
    from ars.world.physics.effects.common.cutting.checkpoint import saved_state, state_of, topology
    state, live = saved_state(checkpoint), json.loads(json.dumps(state_of(pieces)))
    return topology(state) == topology(live) and state["next_id"] == live["next_id"]


def restored_pieces(config, checkpoint, originals):
    """Pieces rebuilt from a checkpoint's cut history, with its kerfs, openings and blade traces."""
    from ars.world.physics.effects.common.cutting.checkpoint import apply_state, saved_state
    state = saved_state(checkpoint)
    pieces = Pieces(config, originals)
    for event in state["history"]:
        pieces.divide(event["parent"], event.get("normal"), event.get("offset"), event.get("groups"), sites=event.get("sites"))
    if [p[0] for p in state["parts"]] != list(pieces.parts):
        raise ValueError("checkpoint cut history does not rebuild its pieces")
    apply_state(pieces, state, config.blades)
    return pieces


class Cutting(Effect):
    """The cut state of one compiled topology (base.contracts.physics.effects CUTTING): no hooks; the cutting wrapper
    (world.scene.cutting) cuts between control steps. Its checkpoint provider saves the pieces' cut state and the cut
    wrenches."""
    info = CUTTING
    execution = None  # the topology it belongs to (fracture.cutting_effect sets it)

    def __init__(self, pieces):
        self.pieces = pieces

    def invariants(self, state):
        """EFF-02: each cuttable's volume is its pieces' plus the discarded fragments'; EFF-09: every kerf entry met
        its entry force; EFF-06b: each cuttable's pieces are bodies of the compiled model (what the renderers draw)."""
        pieces = self.pieces
        ledger = [dict(quantity=f'{name} volume', unit='m3', initial=pieces.initial_volume(name), sources=0.,
                       sinks=pieces.dropped.get(name, 0.), parts=rows, tol_abs=1e-12)
                  for name, rows in pieces.volumes().items()]
        transitions = [dict(kind='cut', step=row['step'], measured=dict(entry_force_n_min=row['force_n']),
                            required=dict(entry_force_n_min=row['required_n'])) for row in pieces.entries]
        drawn = {}
        if self.execution is not None:
            bodies = set(self.execution.model.body_label)
            for piece in pieces.parts.values():
                row = drawn.setdefault(piece.spec.name, dict(pieces=0, physical_pieces=0))
                row['physical_pieces'] += 1
                row['pieces'] += piece.name in bodies
        return dict(ledger=ledger, bounds=[], rest={}, transitions=transitions, drawn=drawn)

    def carry_from(self, previous, mapping):
        # Pieces are shared by the old and rebuilt executions.
        mapping.new.cut_wrenches.assign(mapping.wrenches(mapping.old.cut_wrenches.numpy()))

    def cuts(self):
        return []

    def checkpoint(self, execution, providers):
        from ars.world.physics.effects.common.cutting.checkpoint import CuttingCheckpoint
        return CuttingCheckpoint(execution, self.pieces)


class CutBodies:
    """Body indices, host-space kinematics and force exchange for one compiled topology."""

    def __init__(self, execution):
        self.execution = execution
        self.ids = {name: i for i, name in enumerate(execution.model.body_label)}
        self.local_centers = execution.model.body_com.numpy()
        self.cuts = effect(execution, CUTTING.name).cuts

    def poses(self):
        return self.execution.state_0.body_q.numpy()

    def contacts(self):
        return read_contact_forces(self.execution, self.execution.state_0, max_contacts=4096)["contacts"]

    def apply_wrenches(self, forces):
        self.execution.cut_wrenches.assign(forces)

    def carry_to(self, candidate, parents):
        carry_state(self.execution, candidate, parents)
        # Rigid cuts also carry MuJoCo's solver internals (cable cuts share carry_state but not this).
        _carry_solver(mujoco_solver(self.execution.solver), mujoco_solver(candidate.solver), candidate.state_0)
