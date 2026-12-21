"""Projected solves for compliant cloth contacts in force units."""
import numpy as np
import warp as wp

from ..kernels.core import compute_lam_apply_kernel


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
""")
def _publish_row():
    ...


@wp.kernel
def _check_contacts(force: wp.array[wp.float64], mu: wp.array[wp.float64], cap: wp.float64,
                    invalid: wp.array[wp.float64]):
    c = wp.tid()
    normal = force[3 * c]
    bound = wp.min(cap, mu[c] * normal)
    if normal < 0. or normal > cap or wp.abs(force[3 * c + 1]) > bound or wp.abs(force[3 * c + 2]) > bound:
        wp.atomic_max(invalid, 0, wp.float64(1.))


@wp.kernel
def _prepare(matrix: wp.array2d[wp.float64], offsets: wp.array[int], columns: wp.array[int],
             values: wp.array[wp.float64], sparse: bool, rhs: wp.array[wp.float64],
             force: wp.array[wp.float64], rows: int, residual: wp.array[wp.float64],
             diagonal: wp.array[wp.float64]):
    row = wp.tid()
    start = int(0)
    end = rows
    if sparse:
        start = offsets[row]
        end = offsets[row + 1]
    value = rhs[row]
    diag = wp.float64(0.)
    for j in range(start, end):
        col = j
        entry = wp.float64(0.)
        if sparse:
            col = columns[j]
            entry = values[j]
        else:
            entry = matrix[row, col]
        value -= entry * force[col]
        if col == row:
            diag = entry
    residual[row] = value
    diagonal[row] = diag


@wp.kernel
def _sweep(matrix: wp.array2d[wp.float64], offsets: wp.array[int], columns: wp.array[int],
           values: wp.array[wp.float64], sparse: bool, residual: wp.array[wp.float64],
           diagonal: wp.array[wp.float64], mu: wp.array[wp.float64], contacts: int, rows: int,
           cap: wp.float64, force: wp.array[wp.float64], increment: wp.array[wp.float64]):
    lane = wp.tid()
    width = wp.block_dim()
    for sweep in range(256):
        change = wp.float64(0.)
        for row in range(rows):
            diag = diagonal[row]
            if lane == 0:
                old = force[row]
                new = old
                if diag > 0.:
                    new = old + residual[row] / diag
                    if row < 3 * contacts:
                        if row % 3 == 0:
                            new = wp.clamp(new, wp.float64(0.), cap)
                        else:
                            bound = wp.min(cap, mu[row // 3] * force[3 * (row // 3)])
                            new = wp.clamp(new, -bound, bound)
                increment[0] = new - old
                force[row] = new
            _publish_row()
            delta = increment[0]
            change = wp.max(change, diag * wp.abs(delta))
            # Updating f[row] subtracts delta times the corresponding column of the symmetric Schur matrix.
            if delta != 0.:
                if sparse:
                    for j in range(offsets[row] + lane, offsets[row + 1], width):
                        residual[columns[j]] -= values[j] * delta
                else:
                    for col in range(lane, rows, width):
                        residual[col] -= matrix[row, col] * delta
            _publish_row()
        if change < 1.e-7:
            break


@wp.kernel
def _weigh_entries(rows: wp.array[int], directions: wp.array[wp.vec3], alpha: wp.array[wp.float32],
                   slot_offsets: wp.array[int], slot_entries: wp.array[int], slot_alpha: wp.array2d[wp.float32],
                   y: wp.array[wp.float64], entries: wp.array2d[wp.float64]):
    # Direction and force of each entry of the particle lists: the rows, then the further slots of shared rows. The
    # product is left to the sum, where the compiler fuses the two.
    e = wp.tid()
    n = y.shape[0]
    if e < n:
        row = rows[e]
        scale = wp.float64(alpha[row]) * y[row]
    else:
        k = e - n
        if k >= slot_offsets[slot_offsets.shape[0] - 1]:
            return
        row = slot_entries[k] // slot_alpha.shape[1]
        scale = wp.float64(slot_alpha[row, slot_entries[k] % slot_alpha.shape[1]]) * y[row]
    axis = wp.vec3d(directions[row])
    for i in range(3):
        entries[e, i] = axis[i]
    entries[e, 3] = scale


@wp.kernel
def _gather_force(rank: wp.array[int], offsets: wp.array[int], slot_offsets: wp.array[int], rows: int,
                  entries: wp.array2d[wp.float64], packed: wp.array2d[wp.float64]):
    # J^T y on the contact particles only, in list order. The components share instructions as separate threads.
    p, i = wp.tid()
    r = rank[p]
    if r < 0:
        return
    total = wp.float64(0.)
    for e in range(offsets[p], offsets[p + 1]):
        total += entries[e, 3] * entries[e, i]
    if slot_offsets:
        extra = wp.float64(0.)
        for k in range(slot_offsets[p], slot_offsets[p + 1]):
            extra += entries[rows + k, 3] * entries[rows + k, i]
        total += extra
    packed[r, i] = total


@wp.func_native("""
#ifdef __CUDA_ARCH__
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
#endif
    return v;
""")
def _sum_lanes(v: wp.float64) -> wp.float64:
    ...


@wp.kernel
def _restricted_mv(w: wp.array2d[wp.float64], b: wp.array[wp.vec3d], width: int, out: wp.array[wp.vec3d]):
    i = wp.tid()
    row = i // width
    lane = i % width
    total = wp.vec3d()
    for j in range(lane, w.shape[1], width):
        total += w[row, j] * b[j]
    for k in range(3):
        total[k] = _sum_lanes(total[k])
    if lane == 0:
        out[row] = total


@wp.kernel
def _apply_j(x: wp.array[wp.vec3d], rank: wp.array[int], particle: wp.array[int], alpha: wp.array[wp.float32],
             directions: wp.array[wp.vec3], slots: wp.array2d[int], weights: wp.array2d[wp.float32],
             compliance: wp.array[wp.float64], y: wp.array[wp.float64], wy: wp.array[wp.float64]):
    i = wp.tid()
    val = wp.float64(alpha[i]) * x[rank[particle[i]]]
    if slots:
        for k in range(1, slots.shape[1]):
            p = slots[i, k]
            if p >= 0:
                val += wp.float64(weights[i, k]) * x[rank[p]]
    wy[i] = wp.dot(val, wp.vec3d(directions[i])) + compliance[i] * y[i]


@wp.func
def _project_contact(x: wp.array[wp.float64], wx: wp.array[wp.float64], rhs: wp.array[wp.float64],
                     diag: wp.array[wp.float64], c: int, mu: wp.float64, cap: wp.float64, step: wp.float64):
    i = 3 * c
    f = wp.vec3d()
    for k in range(3):
        f[k] = x[i+k]
        if diag[i+k] > 0.:
            f[k] += step * (rhs[i+k] - wx[i+k]) / diag[i+k]
    f[0] = wp.clamp(f[0], wp.float64(0.), cap)
    bound = wp.min(cap, mu * f[0])
    f[1] = wp.clamp(f[1], -bound, bound)
    f[2] = wp.clamp(f[2], -bound, bound)
    return f


@wp.kernel
def _measure_step(z: wp.array[wp.float64], wz: wp.array[wp.float64], y: wp.array[wp.float64],
                  wy: wp.array[wp.float64], x: wp.array[wp.float64], rhs: wp.array[wp.float64],
                  diag: wp.array[wp.float64], mu: wp.array[wp.float64], cap: wp.float64,
                  terms: wp.array2d[wp.float64]):
    # The line-search terms of each contact: step norm, curvature, restart and residual.
    c = wp.tid()
    projected = _project_contact(z, wz, rhs, diag, c, mu[c], cap, wp.float64(1.))
    norm = wp.float64(0.)
    curvature = wp.float64(0.)
    restart = wp.float64(0.)
    err = wp.float64(0.)
    for k in range(3):
        j = 3*c+k
        delta = z[j] - y[j]
        norm += delta * diag[j] * delta
        curvature += delta * (wz[j] - wy[j])
        restart += delta * diag[j] * (z[j] - x[j])
        err = wp.max(err, wp.abs(projected[k] - z[j]) * diag[j])
    terms[c, 0] = norm
    terms[c, 1] = curvature
    terms[c, 2] = restart
    terms[c, 3] = err


@wp.func_native("""
#ifdef __CUDA_ARCH__
    for (int offset = 16; offset; offset >>= 1) {
        double other = __shfl_down_sync(0xffffffff, v, offset);
        if (v < other) v = other;
    }
#endif
    return v;
""")
def _max_lanes(v: wp.float64) -> wp.float64:
    ...


@wp.kernel
def _sum_terms(terms: wp.array2d[wp.float64], stats: wp.array[wp.float64]):
    # One lane group per term adds in a fixed order, so the step does not depend on thread timing.
    term, lane = wp.tid()
    width = wp.block_dim()
    total = wp.float64(0.)
    if term < 3:
        for c in range(lane, terms.shape[0], width):
            total += terms[c, term]
        total = _sum_lanes(total)
    else:
        for c in range(lane, terms.shape[0], width):
            total = wp.max(total, terms[c, term])
        total = _max_lanes(total)
    if lane == 0:
        stats[term] = total


@wp.kernel
def _choose_step(stats: wp.array[wp.float64], state: wp.array[wp.float64], active: wp.array[int]):
    norm = stats[0]
    curvature = stats[1]
    # A quadratic has directional curvature d^T W d. Reject a step exceeding its local Lipschitz bound.
    step = state[0]
    if step * curvature > norm:
        state[0] = wp.float64(.9) * norm / curvature
        state[2] = wp.float64(-1.)
    else:
        age = state[1] + wp.float64(1.)
        if stats[2] < 0.:
            age = wp.float64(0.)
        state[1] = age
        state[2] = age / (age + wp.float64(3.))
        state[3] = stats[3]
        step = wp.min(wp.float64(1.), step * wp.float64(2.))
        if curvature > 0.:
            step = wp.min(step, wp.float64(.9) * norm / curvature)
        state[0] = step
    state[4] += wp.float64(1.)
    active[0] = int(state[3] >= 1.e-7 and state[4] < 256.)


@wp.func
def _accept_row(j: int, beta: wp.float64, z: wp.array[wp.float64], wz: wp.array[wp.float64], x: wp.array[wp.float64],
                wx: wp.array[wp.float64], y: wp.array[wp.float64], wy: wp.array[wp.float64]):
    if beta >= 0.:
        y[j] = z[j] + beta * (z[j] - x[j])
        wy[j] = wz[j] + beta * (wz[j] - wx[j])
        x[j] = z[j]
        wx[j] = wz[j]


@wp.kernel
def _accept_step(state: wp.array[wp.float64], z: wp.array[wp.float64], wz: wp.array[wp.float64],
                 x: wp.array[wp.float64], wx: wp.array[wp.float64], y: wp.array[wp.float64], wy: wp.array[wp.float64]):
    _accept_row(wp.tid(), state[2], z, wz, x, wx, y, wy)


@wp.kernel
def _next_step(state: wp.array[wp.float64], z: wp.array[wp.float64], wz: wp.array[wp.float64],
               x: wp.array[wp.float64], wx: wp.array[wp.float64], y: wp.array[wp.float64], wy: wp.array[wp.float64],
               rhs: wp.array[wp.float64], diag: wp.array[wp.float64], mu: wp.array[wp.float64], cap: wp.float64):
    # Accept the last proposal, unless its step was rejected, and propose the next one from the extrapolated point.
    c = wp.tid()
    for k in range(3):
        _accept_row(3*c+k, state[2], z, wz, x, wx, y, wy)
    f = _project_contact(y, wy, rhs, diag, c, mu[c], cap, state[0])
    for k in range(3):
        z[3*c+k] = f[k]


@wp.kernel
def _start_step(state: wp.array[wp.float64], active: wp.array[int]):
    state[0] = wp.float64(1.)
    state[1] = wp.float64(0.)
    state[2] = wp.float64(-1.)
    state[3] = wp.float64(1.e30)
    state[4] = wp.float64(0.)
    active[0] = 1


# Threads per block. A block runs on one multiprocessor with few double-precision units, so a few hundred contacts are
# spread over many small blocks instead of filling one or two large ones.
LANES = 32


class ProjectedRepair:
    """Accelerated projected repair in force units on the exact rows of one contact layout."""

    def __init__(self, s, contacts):
        from ..kernels.core import add_scaled_f64_kernel, compose_W_csr_kernel

        ls, dev, n = s._linear_solver, s._device, 3 * contacts
        self.solver, self.ls, self.n = s, ls, n
        self.diag, self.y, self.wy, self.wx, self.z, self.wz = [wp.empty(n, dtype=wp.float64, device=dev) for _ in range(6)]
        # Line search state holds the step size, momentum age, extrapolation, residual and iteration count.
        self.terms = wp.empty((contacts, 4), dtype=wp.float64, device=dev)
        self.stats, self.state = [wp.zeros(size, dtype=wp.float64, device=dev) for size in (4, 5)]
        self.active = wp.empty(1, dtype=int, device=dev)
        identity = wp.array(np.arange(n + 1, dtype=np.int32), device=dev)
        slots, weights = ls._row_slots[:2] if ls._row_slots is not None else (None, None)
        inputs = [identity, identity, ls._row_particle_d, ls._row_dir_d, ls._row_alpha_d, ls._isodof_rank_d,
                  ls._Wi_v, slots, weights, int(slots is not None)]
        wp.launch(compose_W_csr_kernel, n, inputs, [self.diag], device=dev)
        wp.launch(add_scaled_f64_kernel, n, [ls._row_compliance, wp.float64(1.), self.diag], device=dev)
        ls.reserve_lambda_correction()
        k = ls._Wi_v.shape[0]
        self.packed, self.response = [wp.zeros(k, dtype=wp.vec3d, device=dev) for _ in range(2)]
        self.packed_components = wp.array(ptr=self.packed.ptr, shape=(k, 3), dtype=wp.float64, device=dev)
        # Every row lists its first particle and, on shared rows, up to E further ones.
        self.entries = wp.empty((n * (1 if weights is None else weights.shape[1]), 4), dtype=wp.float64, device=dev)
        self.graph = None
        if wp.get_device(dev).is_cuda and wp.is_conditional_graph_supported():
            with wp.ScopedCapture(device=dev) as capture:
                wp.capture_while(self.active, self.iteration)
            self.graph = capture.graph

    def iteration(self):
        s, dev, n = self.solver, self.ls.device, self.n
        contacts = n // 3
        force, rhs, mu, cap = s._nsn_lam_apply_d, s._nsn_r_d, s._contact_mu_d, s.lambda_cap or float('inf')

        wp.launch(_next_step, contacts, [self.state, self.z, self.wz, force, self.wx, self.y, self.wy, rhs, self.diag,
                  mu, cap], block_dim=LANES, device=dev)
        self.multiply(self.z, self.wz)
        wp.launch(_measure_step, contacts, [self.z, self.wz, self.y, self.wy, force, rhs, self.diag, mu, cap, self.terms],
                  block_dim=LANES, device=dev)
        lanes = LANES if wp.get_device(dev).is_cuda else 1
        wp.launch(_sum_terms, (4, lanes), [self.terms, self.stats], block_dim=lanes, device=dev)
        wp.launch(_choose_step, 1, [self.stats, self.state, self.active], device=dev)

    def multiply(self, y, wy):
        ls, dev = self.ls, self.ls.device
        slots, weights, slot_offsets, slot_entries = ls._row_slots or (None, None, None, None)
        wp.launch(_weigh_entries, self.entries.shape[0], [ls._isodof_row_indices_d, ls._row_dir_d, ls._row_alpha_d,
                  slot_offsets, slot_entries, weights, y, self.entries], block_dim=LANES, device=dev)
        wp.launch(_gather_force, (ls.n, 3), [ls._isodof_rank_d, ls._isodof_row_offsets_d, slot_offsets, self.n,
                  self.entries, self.packed_components], block_dim=LANES, device=dev)
        # The Schur build already computed A^-1 on every particle touched by these rows.
        k = ls._Wi_v.shape[0]
        width = 32 if wp.get_device(dev).is_cuda else 1
        wp.launch(_restricted_mv, k * width, [ls._Wi_v, self.packed, width, self.response], block_dim=width, device=dev)
        wp.launch(_apply_j, self.n, [self.response, ls._isodof_rank_d, ls._row_particle_d, ls._row_alpha_d, ls._row_dir_d,
                  slots, weights, ls._row_compliance, y, wy], block_dim=LANES, device=dev)

    def solve(self, dt):
        solver = self.solver
        force = solver._nsn_lam_apply_d
        wp.launch(compute_lam_apply_kernel, self.n, [solver._lam_coulomb_persistent_d,
                  solver._omega_coulomb_persistent_d, dt], [force], device=self.ls.device)
        wp.launch(_start_step, 1, [self.state, self.active], device=self.ls.device)
        wp.copy(self.y, force, count=self.n)
        self.multiply(self.y, self.wx)
        wp.copy(self.wy, self.wx)
        if self.graph is None:
            wp.capture_while(self.active, self.iteration)
        else:
            wp.capture_launch(self.graph)
        wp.launch(_accept_step, self.n, [self.state, self.z, self.wz, force, self.wx, self.y, self.wy], device=self.ls.device)
        wp.launch(_save, self.n, [force, dt], [solver._nsn_lam_d, solver._nsn_omega_d], device=self.ls.device)


@wp.kernel
def _save(force: wp.array[wp.float64], dt: wp.float64, lam: wp.array[wp.float64], omega: wp.array[wp.float64]):
    i = wp.tid()
    lam[i] = force[i] / (dt * dt)
    omega[i] = wp.float64(1.)


def repair(solver, contacts, bilateral, dt):
    """Replace a Newton step that would apply tension or exceed the Coulomb bounds."""
    ls = solver._linear_solver
    rows = 3 * contacts + bilateral
    device = solver._device
    force = solver._nsn_lam_apply_d
    cap = solver.lambda_cap or float('inf')
    invalid = solver._nsn_dlam_d[:1]
    invalid.zero_()
    wp.launch(_check_contacts, contacts, [force, solver._contact_mu_d, cap], [invalid], device=device)
    if not invalid.numpy()[0]:
        return
    wp.launch(compute_lam_apply_kernel, rows, [solver._lam_coulomb_persistent_d,
              solver._omega_coulomb_persistent_d, dt], [force], device=device)
    matrix = offsets = columns = values = None
    if ls.sparse_W:
        csr = ls.W_sparse[0]
        offsets, columns, values = csr.offsets, csr.columns, csr.values
    else:
        matrix = ls.W_device_view()
    storage = [matrix, offsets, columns, values, ls.sparse_W]
    residual = solver._nsn_rhs_d
    diagonal = solver._nsn_precond_d
    wp.launch(_prepare, rows, [*storage, solver._nsn_r_d, force, rows, residual, diagonal], device=device)
    width = 256 if wp.get_device(device).is_cuda else 1
    wp.launch(_sweep, width, [*storage, residual, diagonal, solver._contact_mu_d, contacts, rows,
              cap, force, solver._nsn_dlam_d], block_dim=width, device=device)
    wp.launch(_save, rows, [force, dt], [solver._nsn_lam_d, solver._nsn_omega_d], device=device)


@wp.kernel
def support_direction(shape: wp.array[int], previous: wp.array[wp.float64], force: wp.array[wp.float64], delta: wp.array[wp.float64]):
    r = 3 * wp.tid()
    if shape[r // 3] >= 0:
        delta[r] = wp.max(wp.float64(0.), force[r] - previous[r])


# Round the per-contact product before accumulating it, as in the original scatter.
@wp.func_native("""
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    volatile double product = a * b;
    return product;
#endif
""")
def _normal_work(a: wp.float64, b: wp.float64) -> wp.float64:
    ...


@wp.kernel
def support_work(delta: wp.array[wp.float64], residual: wp.array[wp.float64], load: wp.array[wp.vec3],
                 response: wp.array[wp.vec3], work: wp.array[wp.float64]):
    lane = wp.tid()
    width = wp.block_dim()
    normal = wp.float64(0.)
    displacement = wp.float64(0.)
    for i in range(lane, delta.shape[0] // 3, width):
        normal += _normal_work(delta[3*i], residual[3*i])
    for i in range(lane, load.shape[0], width):
        displacement += wp.dot(wp.vec3d(load[i]), wp.vec3d(response[i]))
    normal = _sum_lanes(normal)
    displacement = _sum_lanes(displacement)
    if lane == 0:
        work[0] = normal
        work[1] = displacement


@wp.func
def support_step(work: wp.array[wp.float64]):
    if work[1] > 0.:
        return wp.max(wp.float64(0.), work[0] / work[1])
    return wp.float64(0.)


@wp.kernel
def support_update(work: wp.array[wp.float64], delta: wp.array[wp.float64], dt: wp.float64,
                   force: wp.array[wp.float64], lam: wp.array[wp.float64], omega: wp.array[wp.float64]):
    r = 3 * wp.tid()
    d = support_step(work) * delta[r]
    if d > 0.:
        force[r] += d
        lam[r] = force[r] / (dt * dt)
        omega[r] = wp.float64(1.)


@wp.kernel
def support_displace(work: wp.array[wp.float64], response: wp.array[wp.vec3], load: wp.array[wp.vec3],
                     x: wp.array[wp.vec3], rhs: wp.array[wp.vec3]):
    i = wp.tid()
    step = wp.float32(support_step(work))
    x[i] += step * response[i]
    rhs[i] += step * load[i]
