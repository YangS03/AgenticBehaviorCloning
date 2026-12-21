"""Read current native rigid contacts without reusing solver collision buffers."""
import math
import newton
import warp as wp


class MuJoCoReadback:
    """Single-world native state for offline physics probes, outside the timed step."""

    def __init__(self, execution):
        import mujoco
        from ars.base.sim.solvers import mujoco_solver
        self.execution = execution
        self.rigid = mujoco_solver(execution.solver)
        self.mj_model = self.rigid.mj_model
        self.cuda = not self.rigid.use_mujoco_cpu
        self.host = mujoco.MjData(self.mj_model) if self.cuda else None

    def data(self):
        if not self.cuda:
            return self.rigid.mj_data
        import mujoco_warp
        mujoco_warp.get_data_into(self.host, self.mj_model, self.rigid.mjw_data)
        self.host.time = self.execution.sim_time
        return self.host

    def joint_starts(self):
        joints = self.rigid.mjc_jnt_to_newton_jnt.numpy()[0]
        return self.execution.model.joint_q_start.numpy()[joints]

    def geom_labels(self):
        labels = self.execution.model.shape_label
        return [labels[i] for i in self.rigid.mjc_geom_to_newton_shape.numpy()[0]]

    def synchronize(self):
        if self.cuda:
            wp.synchronize_device(self.execution.model.device)

    def warning_count(self):
        if self.cuda:
            return 0
        from mujoco import mjtWarning as W
        warnings = self.rigid.mj_data.warning
        return sum(int(warnings[w].number) for w in (W.mjWARN_CONTACTFULL, W.mjWARN_CNSTRFULL))

    def overflow_since(self, initial_warnings):
        if not self.cuda:
            return self.warning_count() - initial_warnings
        from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS
        d = self.rigid.mjw_data
        return int(bool(int(d.overflow.numpy()[0]) & MUJOCO_CAPACITY_BITS)
                   or d.nacon.numpy()[0] > d.naconmax or d.nefc.numpy().max() > d.njmax)


def contact_gaps(model, state, collision=None, *, normals=False):
    """(shape0, shape1, separation m) of every contact the collision pipeline finds in a single-world state, overlaps
    negative [build tier; world]. Same locking and `collision` reuse as penetration()."""
    if model.world_count > 1:
        raise ValueError('penetration inspection requires a single world')
    # private: publishing its capacities would mutate the live model (checkpoint fixed-model digest)
    collision = newton.CollisionPipeline(model, broad_phase='nxn', publish_capacity=False) if collision is None else collision
    contacts = collision.contacts()
    collision.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    if count >= contacts.rigid_contact_max:
        raise RuntimeError('contact capacity reached; penetration inspection is incomplete')
    distance = wp.empty(contacts.rigid_contact_max, dtype=wp.float32, device=model.device)
    newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
    gaps = distance.numpy()[:count]
    if not all(math.isfinite(float(gap)) for gap in gaps):
        raise RuntimeError('nonfinite contact separation')
    result = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count], gaps
    return (*result, contacts.rigid_contact_normal.numpy()[:count]) if normals else result


def read_contact_gaps(execution, state, collision=None):
    """contact_gaps of an execution's single-world state [build tier; world]."""
    return contact_gaps(execution.model, state, collision)


def penetration(model, state, collision=None):
    """Caller holds the execution owner/device lock for the entire operation. Repeated queries may pass the
    `collision` pipeline of an earlier one (penetration_pipeline): building one compiles its kernels."""
    a, b, gaps = contact_gaps(model, state, collision)
    count = len(gaps)
    pairs = zip(a, b, gaps)
    shape_body = model.shape_body.numpy()
    def label(shape):
        if shape < 0:return 'world'
        return str(model.shape_label[shape])
    def owner(shape):
        body = int(shape_body[shape]) if shape >= 0 else -1
        return str(model.body_label[body]) if body >= 0 else label(shape).split('/')[-1]
    rows = []
    for a, b, gap in pairs:
        a,b = int(a),int(b)
        if gap < 0:
            rows.append({'depth_mm':round(-float(gap)*1000.,4), 'between':[owner(a),owner(b)],
                         'shapes':[label(a),label(b)], 'shape_indices':[a,b]})
    rows.sort(key=lambda row:(-row['depth_mm'],row['shape_indices']))
    return {'schema':'ars.penetration.v1','measurement':'MEASURED','backend':'newton_native',
            'contact_count':count,'rows':rows,'worst_penetration_mm':rows[0]['depth_mm'] if rows else 0.}


def penetration_pipeline(execution, contacts_per_world=None, triangle_pairs_per_world=None, *, publish=True):
    """A collision pipeline for repeated penetration queries of one execution; capacities per world when given
    (Newton's automatic estimate otherwise, which grows to GBs for mesh scenes with many worlds). publish=False leaves
    the model's contact capacity unset, for a model a checkpoint owner has already digested."""
    worlds = max(1, int(execution.model.world_count))
    sizes = {name: value * worlds for name, value in (('rigid_contact_max', contacts_per_world),
                                                       ('max_triangle_pairs', triangle_pairs_per_world)) if value}
    if not sizes:
        return newton.CollisionPipeline(execution.model, broad_phase='nxn', publish_capacity=publish)
    return newton.CollisionPipeline(execution.model, broad_phase='nxn', verify_buffers=False,
                                    publish_capacity=publish, **sizes)


class CapacityError(RuntimeError):
    """A penetration query lost contacts: rigid contact slots, triangle pairs or the contact reducer were full."""


def free_bodies(execution):
    """Bodies on a free joint: label, joint_q start, joint frames in parent and child (xyz + xyzw) and the centre of
    mass in the body frame, so a caller can write a body pose as joint coordinates [build tier; structure]."""
    model = execution.model
    kinds, children, starts = model.joint_type.numpy(), model.joint_child.numpy(), model.joint_q_start.numpy()
    x_p, x_c, com = model.joint_X_p.numpy(), model.joint_X_c.numpy(), model.body_com.numpy()
    return {int(children[j]): dict(label=str(model.body_label[int(children[j])]), q_start=int(starts[j]),
                                   parent_pose=x_p[j].tolist(), child_pose=x_c[j].tolist(), com=com[int(children[j])].tolist())
            for j in range(model.joint_count) if int(kinds[j]) == int(newton.JointType.FREE)}


# Newton fills joint_velocity_limit with 1e6 when a model declares none (newton.ModelBuilder joint default); any value at
# or above this sentinel counts as undeclared.
UNDECLARED_VELOCITY_LIMIT = 1e5


def joint_velocity_limits(execution):
    """Declared speed limit per joint DOF (all worlds), inf where the model declares none [build tier; structure]."""
    return [v if v < UNDECLARED_VELOCITY_LIMIT else math.inf for v in map(float, execution.model.joint_velocity_limit.numpy())]


def state_names(execution):
    """One world's state column names in order (base.contracts.learning.reset_set layout.names): body labels, joint
    labels with their joint_q / joint_qd widths, imported robots' actuators (ctrl columns) as '<robot>/<actuator>'
    [build tier; structure]."""
    model = execution.model
    worlds = max(1, int(model.world_count))
    bodies, joints = model.body_count // worlds, model.joint_count // worlds
    q = [int(x) for x in model.joint_q_start.numpy()[:joints]] + [model.joint_coord_count // worlds]
    qd = [int(x) for x in model.joint_qd_start.numpy()[:joints]] + [model.joint_dof_count // worlds]
    labels = list(model.joint_label)
    actuators = sorted((i, f'{b.instance}/{a}') for b in execution.model_bindings if getattr(b, 'world_id', 0) == 0
                       for a, i in b.actuators.items())
    return dict(bodies=[str(x) for x in list(model.body_label)[:bodies]],
                joints=[[str(labels[j]), q[j + 1] - q[j], qd[j + 1] - qd[j]] for j in range(joints)],
                actuators=[name for _, name in actuators])


def joint_rows(execution):
    """Label, type name and joint_q/joint_qd starts per joint (all worlds) [build tier; structure]."""
    model = execution.model
    kinds, q, qd = model.joint_type.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    return [dict(label=str(label), type=newton.JointType(int(kinds[j])).name, q_start=int(q[j]), qd_start=int(qd[j]))
            for j, label in enumerate(model.joint_label)]


def joint_layout(execution):
    """Body labels, and per joint its label, type name, joint_q / joint_qd starts, child body and first-DOF limits
    (all worlds) [build tier; structure]."""
    model = execution.model
    kinds, q, qd, child = (model.joint_type.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy(),
                           model.joint_child.numpy())
    lower, upper, dofs = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy(), len(model.joint_limit_lower)
    joints = [dict(label=str(label), type=newton.JointType(int(kinds[j])).name, q_start=int(q[j]), qd_start=int(qd[j]),
                   child=int(child[j]), lower=float(lower[qd[j]]) if qd[j] < dofs else 0.,
                   upper=float(upper[qd[j]]) if qd[j] < dofs else 0.)
              for j, label in enumerate(model.joint_label)]
    return dict(body_labels=[str(v) for v in model.body_label], joints=joints)


def shape_bodies(execution):
    """Owning body index per shape (-1: world) [build tier; structure]."""
    return [int(body) for body in execution.model.shape_body.numpy()]


def welded_shapes(execution):
    """Shapes that never move: on the world or on bodies joined to it by fixed joints only (joints are parent-first)
    [build tier; structure]."""
    model = execution.model
    welded = {-1}
    for kind, parent, child in zip(model.joint_type.numpy(), model.joint_parent.numpy(), model.joint_child.numpy()):
        if int(kind) == int(newton.JointType.FIXED) and int(parent) in welded:
            welded.add(int(child))
    return {shape for shape, body in enumerate(model.shape_body.numpy()) if int(body) in welded}


def read_penetration(execution, state, collision=None):
    """Annotate geometric overlaps with solver filtering [build tier; world/structure]."""
    from ars.base.sim.solvers import mujoco_solver
    result = penetration(execution.model, state, collision)
    rigid = mujoco_solver(execution.solver)
    allowed = None
    if rigid is not None:
        mapping = rigid.mjc_geom_to_newton_shape.numpy()[0]
        geoms = rigid.mjw_model.nxn_geom_pair.numpy()
        contact_pairs = rigid.mjw_model.nxn_pairid.numpy()[:, 0] > -2
        allowed = {tuple(sorted(map(int, mapping[pair]))) for pair in geoms[contact_pairs]}
    for row in result['rows']:
        row['collision_enabled'] = allowed is None or tuple(sorted(row['shape_indices'])) in allowed
    return result


def world_penetration(execution, state, collision=None):
    """Deepest counted overlap (m) per world of a multi-world execution, as Builder.penetration counts it in one world
    (penetration() then read_penetration()): solver-enabled shape pairs only, overlaps between two shapes that never
    move not counted, depths rounded to 1e-4 mm; NaN for a world with a nonfinite separation [build tier; world]."""
    import numpy as np
    from ars.base.sim.solvers import mujoco_solver
    model = execution.model
    collision = newton.CollisionPipeline(model, broad_phase='nxn') if collision is None else collision
    contacts = collision.contacts()
    collision.collide(state, contacts)
    counters = contacts.contact_counters.numpy()
    count, narrow = int(counters[0]), collision.narrow_phase
    pairs = 0 if narrow.triangle_pairs_count is None else int(narrow.triangle_pairs_count.numpy()[0])
    if count >= contacts.rigid_contact_max or counters[2] or pairs > narrow.max_triangle_pairs:
        raise CapacityError(f'contact capacity reached (contacts {count}/{contacts.rigid_contact_max}, triangle pairs '
                            f'{pairs}, reducer overflow {int(counters[2])}); penetration inspection is incomplete')
    distance = wp.empty(contacts.rigid_contact_max, dtype=wp.float32, device=model.device)
    newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
    gaps = distance.numpy()[:count].astype(float)
    a, b = (np.asarray(s.numpy()[:count], np.int64) for s in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1))
    worlds = model.shape_world.numpy()
    world = np.where(a >= 0, worlds[np.maximum(a, 0)], -1)
    world = np.where(world >= 0, world, np.where(b >= 0, worlds[np.maximum(b, 0)], -1))
    out = np.zeros(model.world_count)
    np.maximum.at(out, world[(~np.isfinite(gaps)) & (world >= 0)], np.inf)
    out[np.isinf(out)] = np.nan
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = np.isfinite(gaps) & (gaps < 0) & (world >= 0)
    rigid = mujoco_solver(execution.solver)
    if rigid is not None:
        mapping = rigid.mjc_geom_to_newton_shape.numpy()
        pairs = rigid.mjw_model.nxn_geom_pair.numpy()[rigid.mjw_model.nxn_pairid.numpy()[:, 0] > -2]
        allowed = np.sort(mapping[:, pairs], axis=-1).reshape(-1, 2).astype(np.int64)
        span = int(max(model.shape_count, 1)) + 1
        keep &= np.isin(lo * span + hi, allowed[:, 0] * span + allowed[:, 1])
    welded = np.zeros(model.shape_count + 1, bool)
    welded[[s for s in welded_shapes(execution)]] = True        # index -1 (the world) is the last entry
    keep &= ~(welded[lo] & welded[hi])
    depth = np.round(-gaps[keep] * 1000., 4) / 1e3
    np.maximum.at(out, world[keep], depth)
    return out


def contact_overrides(execution):
    """Collidable shape pairs whose contacts use the other shape's condim/friction/solref/solimp because it has the
    higher MuJoCo priority, one row per overridden shape and applied parameter set [build tier; structure]."""
    from ars.base.sim.solvers import mujoco_solver
    rigid = mujoco_solver(execution.solver)
    if rigid is None:
        return []
    m, labels = rigid.mj_model, execution.model.shape_label
    shape = rigid.mjc_geom_to_newton_shape.numpy()[0]
    ids = rigid.mjw_model.nxn_pairid.numpy()[:, 0]
    pairs, ids = rigid.mjw_model.nxn_geom_pair.numpy()[ids > -2], ids[ids > -2]
    rounded = lambda values: [round(float(v), 6) for v in values]
    params = lambda g: dict(condim=int(m.geom_condim[g]), friction=rounded(m.geom_friction[g]),
                            solref=rounded(m.geom_solref[g]), solimp=rounded(m.geom_solimp[g]))
    # An explicit <pair> (MJCF-authored, or ARS restitution against a support) replaces the priority rule; its runtime
    # values live on MuJoCo-Warp's model on both backends.
    explicit = {k: getattr(rigid.mjw_model, 'pair_' + k).numpy()[0] for k in ('friction', 'solref', 'solimp')} if m.npair else {}
    explicit_params = lambda j: dict(condim=int(m.pair_dim[j]), friction=rounded(explicit['friction'][j][[0, 2, 3]]),
                                     solref=rounded(explicit['solref'][j]), solimp=rounded(explicit['solimp'][j]))
    rows = {}
    for (a, b), pair in zip(pairs, ids):
        if m.geom_priority[a] == m.geom_priority[b]:
            continue
        win, lose = (a, b) if m.geom_priority[a] > m.geom_priority[b] else (b, a)
        own, applied = params(lose), params(win) if pair < 0 else explicit_params(pair)
        if own != applied:
            row = rows.setdefault((int(lose), str(applied)), dict(shape=str(labels[shape[lose]]), own=own, applied=applied, by=[]))
            row['by'].append(f"{labels[shape[win]]} (priority {int(m.geom_priority[win])})")
    return list(rows.values())


def body_geometry(execution, bodies):
    """Collision geometry grouped by body, in local shape frames [build tier; structure]."""
    import numpy as np
    model = execution.model
    flags, owners = model.shape_flags.numpy(), model.shape_body.numpy()
    kinds, scales, transforms = model.shape_type.numpy(), model.shape_scale.numpy(), model.shape_transform.numpy()
    geometry = {body: [] for body in bodies}
    for index, body in enumerate(owners):
        if body not in geometry or not int(flags[index]) & int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        kind = newton.GeoType(int(kinds[index]))
        shape = dict(kind=kind.name.lower(), scale=scales[index].astype(float), local=transforms[index].astype(float))
        if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            shape['vertices'] = np.asarray(model.shape_source[index].vertices) * scales[index]
        geometry[body].append(shape)
    return geometry


def geometry_extent(shapes, pose, direction):
    """Outermost collision surface projected onto a world-space unit direction."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    position, rotation = np.asarray(pose[:3]), Rotation.from_quat(pose[3:])
    extents = []
    for shape in shapes:
        local = shape['local']
        axis = Rotation.from_quat(local[3:]).inv().apply(rotation.inv().apply(direction))
        scale, kind = shape['scale'], shape['kind']
        if kind == 'sphere':
            extent = scale[0]
        elif kind == 'ellipsoid':
            extent = np.linalg.norm(axis * scale)
        elif kind == 'box':
            extent = np.dot(np.abs(axis), scale)
        elif kind == 'capsule':
            extent = scale[0] + abs(axis[2]) * scale[1]
        elif kind == 'cylinder':
            extent = np.linalg.norm(axis[:2]) * scale[0] + abs(axis[2]) * scale[1]
        elif kind == 'cone':
            extent = max(axis[2] * scale[1], np.linalg.norm(axis[:2]) * scale[0] - axis[2] * scale[1])
        else:
            extent = np.max(shape['vertices'] @ axis)
        extents.append(np.dot(position + rotation.apply(local[:3]), direction) + extent)
    return float(max(extents))
