"""Read-only cloth geometry and final FBA contact rows on the execution owner."""
import numpy as np



def contact_rows(execution, start, end, points):
    return contact_measurement(execution, start, end, points)[:3]


def contact_measurement(execution, start, end, points):
    solver = execution.solver.soft if execution.config.fba_coupling else execution.solver
    count = solver._contact_count
    if not count:return [], 0., 0, 0.
    particle = solver._contact_particle_d.numpy()[:count]
    shape = solver._contact_shape_d.numpy()[:count]
    mask = (shape>=0)&(particle>=start)&(particle<end)
    indices = np.flatnonzero(mask)
    if not len(indices):return [], 0., count, 0.
    normal = solver._contact_normal_d.numpy()[:count][mask].astype(float)
    offset = solver._contact_offset_d.numpy()[:count][mask]
    ids = particle[mask]
    positions = points[ids].astype(float)
    radii = execution.model.particle_radius.numpy()
    radius = radii[ids].astype(float)
    if solver._contact_extra is not None:
        extra, weights = (a.numpy()[indices] for a in solver._contact_extra)
        for neighbors, alpha in zip(extra.T, weights.T):
            used = neighbors >= 0
            positions[used] += alpha[used, None] * (points[neighbors[used]] - points[ids[used]])
            radius[used] += alpha[used] * (radii[neighbors[used]] - radii[ids[used]])
    if solver._shape_radius_d is not None:
        override = solver._shape_radius_d.numpy()[shape[mask]]
        radius = np.where(override >= 0, override, radius)
    depth = offset - np.einsum('ij,ij->i', normal, positions)
    penetration = max(0., float(depth.max()))
    excess = max(0., float((depth - radius - execution.model.shape_margin.numpy()[shape[mask]]).max()))
    lam = solver._nsn_lam_apply_d.numpy()[:3*count].reshape(count,3)[mask].astype(float)
    t1 = solver._contact_tangent1_d.numpy()[:count][mask]
    t2 = solver._contact_tangent2_d.numpy()[:count][mask]
    force = -normal*lam[:,0,None]-t1*lam[:,1,None]-t2*lam[:,2,None]
    bodies = execution.model.shape_body.numpy()[shape[mask]]
    rows = []
    for body in np.unique(bodies):
        selected = bodies==body
        rows.append(dict(body='world' if body<0 else str(execution.model.body_label[body]), rows=int(selected.sum()),
                         normal_N=float(lam[selected,0].sum()), tangent_N=float(np.linalg.norm(lam[selected,1:],axis=1).sum()),
                         Fz_N=float(force[selected,2].sum())))
    return rows, penetration, count, excess


def rest_geometry(execution, start, end):
    model = execution.model
    faces = model.tri_indices.numpy()
    faces = faces[(faces[:,0]>=start)&(faces[:,0]<end)]-start
    rest = model.particle_q.numpy()[start:end].astype(float)
    return faces, rest
