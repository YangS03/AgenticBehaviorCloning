"""Articulated contact mobility for Newton implicit MPM."""
import warp as wp
import warp.sparse as sparse


@wp.func
def _point(column: wp.spatial_vector, offset: wp.vec3):
    return wp.spatial_top(column) + wp.cross(wp.spatial_bottom(column), offset)


@wp.kernel
def _blocks(ids: wp.array[int], bodies: wp.array[int], pos: wp.array[wp.vec3], pose: wp.array[wp.transform],
            com: wp.array[wp.vec3], jac: wp.array2d[wp.spatial_vector], weighted: wp.array2d[wp.spatial_vector],
            scale: float, groups: int, rows: wp.array[int], cols: wp.array[int],
            values: wp.array[wp.mat33], transpose: wp.array[wp.mat33]):
    i, group = wp.tid()
    slot = i * groups + group
    rows[slot] = -1
    cols[slot] = -1
    if ids[i] < 0 or ids[i] >= bodies.shape[0]:
        return
    b = bodies[ids[i]]
    if b < 0:
        return
    offset = pos[i] - wp.transform_point(pose[b], com[b])
    j = wp.mat33()
    jt = wp.mat33()
    active = bool(False)
    for k in range(3):
        dof = 3 * group + k
        if dof < jac.shape[1]:
            a = _point(jac[b, dof], offset)
            w = _point(weighted[b, dof], offset)
            active = active or wp.length_sq(a) > 0.0 or wp.length_sq(w) > 0.0
            for n in range(3):
                j[n, k] = a[n]
                jt[k, n] = scale * w[n]
    if active:
        rows[slot] = i
        cols[slot] = group
        values[slot] = j
        transpose[slot] = jt


@wp.kernel
def _generalized(impulses: wp.array[wp.spatial_vector], weighted: wp.array2d[wp.spatial_vector],
                 delta: wp.array[float]):
    k = wp.tid()
    v = float(0.)
    for b in range(impulses.shape[0]):
        v += wp.dot(weighted[b, k], impulses[b])
    delta[k] = v


@wp.kernel
def _velocity(free: wp.array[wp.spatial_vector], jac: wp.array2d[wp.spatial_vector], delta: wp.array[float],
              out: wp.array[wp.spatial_vector]):
    b = wp.tid()
    v = free[b]
    for k in range(delta.shape[0]):
        v += jac[b, k] * delta[k]
    out[b] = v


class LinkInertia:
    def __init__(self, masses, solver):
        self.masses = masses
        self.bodies = solver.mpm.collider_body_index
        self.com = solver.model.body_com
        self.delta = wp.empty(masses.nv, dtype=float, device=solver.model.device)

    def refresh(self, state):
        self.masses.refresh(state)

    def operator(self, state, scratch, cell_volume):
        nv = self.masses.nv
        if not nv:
            return None
        nodes = scratch.collider_ids.shape[0]
        groups = (nv + 2) // 3
        rows, cols = (wp.empty(nodes * groups, dtype=int) for _ in range(2))
        values, transpose = (wp.empty(nodes * groups, dtype=wp.mat33) for _ in range(2))
        wp.launch(_blocks, (nodes, groups), [scratch.collider_ids, self.bodies,
                  scratch.collider_position_field.dof_values, state.body_q, self.com, self.masses.jac,
                  self.masses.weighted, cell_volume, groups, rows, cols, values, transpose])
        return (sparse.bsr_from_triplets(nodes, groups, rows, cols, values),
                sparse.bsr_from_triplets(groups, nodes, cols, rows, transpose))

    def collider_velocity(self, free, impulse, out):
        if self.masses.nv:
            wp.launch(_generalized, self.delta.shape, [impulse, self.masses.weighted, self.delta], device=out.device)
        wp.launch(_velocity, out.shape, [free, self.masses.jac, self.delta, out], device=out.device)
