"""Rigid contact partners of free roots at a coupled rest observation."""
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.threads import is_thread_part


def _contacts(execution):
    from ars.base.sim.solvers import mujoco_solver
    rigid = mujoco_solver(execution.solver)
    model = execution.model
    if rigid is None:
        from .inspection import contact_gaps
        with execution.read_state() as state:
            a, b, gaps, normals = contact_gaps(model, state, normals=True)
        touching = gaps <= 0
        pairs = np.column_stack((a[touching], b[touching]))
        vertical = normals[touching, 2]
    else:
        import mujoco as mj
        from .inspection import MuJoCoReadback
        readback = MuJoCoReadback(execution)
        native = readback.data()
        m = readback.mj_model
        data = mj.MjData(m)
        data.qpos[:] = native.qpos
        data.mocap_pos[:] = native.mocap_pos
        data.mocap_quat[:] = native.mocap_quat
        mj.mj_fwdPosition(m, data)
        shapes = rigid.mjc_geom_to_newton_shape.numpy()[0]
        touching = data.contact.dist <= data.contact.includemargin
        pairs = shapes[data.contact.geom[touching]]
        vertical = data.contact.frame[touching, 2]
    return pairs, vertical


def rest_snapshot(execution):
    snap = execution.snapshot()
    if not snap.get('free_root_bodies') or not (snap.get('particle_spans') or snap.get('rod_spans')):
        return snap
    model = execution.model
    owners = model.shape_body.numpy()
    pairs, vertical = _contacts(execution)
    thread = np.array([[s >= 0 and is_thread_part(model.shape_label[s]) for s in pair] for pair in pairs], dtype=bool)
    kept = ~thread.reshape(-1, 2).any(axis=1)
    pairs, vertical = pairs[kept], vertical[kept]
    roots = {i: i for i in snap['free_root_bodies']}
    for parent, child in zip(model.joint_parent.numpy(), model.joint_child.numpy()):
        if parent in roots:
            roots[child] = roots[parent]
    supports = {}
    for (a, b), up in zip(pairs, vertical):
        for shape, partner, normal_z in ((a, b, -up), (b, a, up)):
            if normal_z < -.5:  # Downward-facing contact; lateral contacts can brace a leaning body.
                continue
            body = owners[shape] if shape >= 0 else -1
            other = owners[partner] if partner >= 0 else -1
            if body not in roots or roots[body] == roots.get(other):
                continue
            label = (model.body_label[roots.get(other, other)] if other >= 0 else
                     model.shape_label[partner] if partner >= 0 else 'floor')
            supports.setdefault(model.body_label[roots[body]], set()).add(str(label))
    for body, root in roots.items():
        label = model.body_label[body]
        if snap.get('particle_loads', {}).get(label, (0, 0, 0))[2] > 0:
            supports.setdefault(model.body_label[root], set()).add('upward particle load')
    particle_solver = getattr(execution.solver, 'pbf', None)
    stages = getattr(particle_solver, 'stages', ((None, particle_solver, None),))
    for _, stage, _ in stages:
        measures = getattr(stage, 'measures', None)
        for cavity in getattr(measures, 'cavities', ()):
            _immersed(snap, cavity, roots, supports)
    snap['rest_supports'] = {label: sorted(names) for label, names in supports.items()}
    return snap


def _immersed(snap, cavity, roots, supports):
    pose = snap['body_q'][cavity.body]
    bodies = [b for b in roots if roots.get(cavity.body) != roots[b]]
    if not bodies:
        return
    local = Rotation.from_quat(pose[3:]).inv().apply(np.asarray(snap['body_q'])[bodies, :3] - pose[:3])
    cells = np.floor((local - cavity.origin) / cavity.r).astype(int)
    for i in np.flatnonzero(np.all((cells >= 0) & (cells < cavity.grid.shape), axis=1)):
        if cavity.grid[tuple(cells[i])] != 1:
            continue
        height = local[i, cavity.up] * cavity.sign - cavity.floor
        for name, region in snap['particle_regions'].items():
            if region.get('volumes_ml', {}).get(cavity.name, 0) > 0 and height <= region['levels'][cavity.name]:
                supports.setdefault(snap['body_names'][roots[bodies[i]]], set()).add(name)
