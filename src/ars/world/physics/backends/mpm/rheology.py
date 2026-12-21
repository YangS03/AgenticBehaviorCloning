"""Cell-colored contact and plastic stress sweeps on Newton's Q1/P0 grid."""

import warp as wp
import warp.fem as fem
import warp.sparse as sparse
from newton.solvers import SolverImplicitMPM
from newton._src.solvers.implicit_mpm import solve_rheology as rheology
from newton._src.solvers.implicit_mpm.density_measurement import make_grid_volume_kernel
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import make_contact_cell_keys_kernel


@wp.func
def contains_node(offsets: wp.array[int], columns: wp.array[int], cell: int, node: int):
    for entry in range(offsets[cell], offsets[cell + 1]):
        if columns[entry] == node:
            return True
    return False


def grid_contact_keys(domain, partition):
    @fem.cache.dynamic_kernel(suffix=(domain.name, partition.name))
    def assign(domain_arg: domain.ElementIndexArg, partition_arg: partition.PartitionArg,
               incident_offsets: wp.array[int], incident_elements: wp.array[int],
               strain_offsets: wp.array[int], strain_nodes: wp.array[int],
               node_offsets: wp.array[int], node_cells: wp.array[int],
               contact_offsets: wp.array[int], contact_nodes: wp.array[int],
               keys: wp.array[int], rows: wp.array[int], counts: wp.array[int]):
        row = wp.tid()
        beg = contact_offsets[row]
        end = contact_offsets[row + 1]
        cell = counts.shape[0] - 1
        if end > beg:
            node = contact_nodes[beg]
            for entry in range(node_offsets[node], node_offsets[node + 1]):
                candidate = node_cells[entry]
                fits = bool(True)
                for j in range(beg + 1, end):
                    if not contains_node(strain_offsets, strain_nodes, candidate, contact_nodes[j]):
                        fits = False
                if fits:
                    cell = candidate
                    break
            if cell == counts.shape[0] - 1:
                # Q1 support at an S2 vertex or edge midpoint belongs to every incident cell.
                element = domain.element_index(domain_arg, incident_elements[incident_offsets[row]])
                cell = partition.partition_node_index(partition_arg, element)
            wp.atomic_add(counts, cell + 1, 1)
        keys[row] = cell
        rows[row] = row

    return assign


class CheckedMomentum(rheology._NesterovAcceleration):
    def extrapolate(self, offset):
        # The plain stopping sweep retains the preceding direction for a continuing solve.
        if offset != rheology._NESTEROV_RESTART_INTERVAL - 2:
            self.extrapolate_launch.set_param_at_index(0, offset)
            self.extrapolate_launch.launch()


@wp.kernel
def check_progress(residual: wp.array2d[float], size: float, tolerance: float,
                   batch: int, window: int, reference: wp.array[float],
                   iterations: wp.array[int], running: wp.array[int]):
    rms2 = residual[0, 0] / size
    peak2 = residual[1, 0]
    count = iterations[0] + batch
    absolute2 = tolerance * tolerance
    converged = rms2 <= absolute2 and peak2 <= absolute2
    # Extend a used budget only while the error halves over the most recent half-budget.
    error = wp.max(rms2, peak2)
    stalled = bool(False)
    if count >= window and count % (window // 2) == 0:
        stalled = not (error < 0.25 * reference[0])
    if count % (window // 2) == 0:
        reference[0] = error
    iterations[0] = count
    running[0] = int(not converged and not stalled)


def solve_until_converged(gs, contact, acceleration, operator, tolerance, budget, use_graph, flag, verbose, store):
    device = gs.device
    batch = rheology._NESTEROV_RESTART_INTERVAL
    window = ((budget + 2 * batch - 1) // (2 * batch)) * 2 * batch
    reference = fem.borrow_temporary(store, shape=(1,), dtype=float, device=device)
    iterations = fem.borrow_temporary(store, shape=(1,), dtype=int, device=device)
    running = fem.borrow_temporary(store, shape=(1,), dtype=int, device=device)
    iterations.zero_()
    running.fill_(1)

    def sweep():
        for offset in range(batch):
            acceleration.extrapolate(offset - 1)
            contact.solve()
            gs.solve()
        residual = gs.eval_residual()
        acceleration.check_restart(residual)
        wp.launch(check_progress, 1, [residual, float(1 + operator.size), tolerance,
                                     batch, window, reference, iterations, running], device=device)

    def iterate(compliance):
        gs.use_compliance = compliance
        wp.capture_while(running, sweep)

    graph = None
    if use_graph:
        with rheology._ScopedDisableGC():
            if device.is_capturing:
                if flag is None:
                    wp.capture_while(running, sweep)
                else:
                    wp.capture_if(flag, on_true=lambda: iterate(True), on_false=lambda: iterate(False))
            else:
                with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                    wp.capture_while(running, sweep)
                graph = capture.graph
                wp.capture_launch(graph)
    else:
        while running.numpy()[0]:
            sweep()
    if verbose and not device.is_capturing:
        norms = rheology._nonlinear_solver_result_norms(gs.eval_residual().numpy(), (1 + operator.size) ** 0.5)
        rheology.logger.info("%s terminated after %s iterations with residuals %s, %s",
                             gs.name, int(iterations.numpy()[0]), *norms)
    running.release()
    iterations.release()
    reference.release()
    return graph


class CellContactMPM(SolverImplicitMPM):
    def __init__(self, model, config, **kwargs):
        super().__init__(model, config, **kwargs)
        if model.device.is_cuda and 'grid' in self._density_measurements():
            # Sort by cell and particle, then add in float32. RUN_TO_RUN uses binned sums.
            module = make_grid_volume_kernel(self._scratchpad.grid).module
            options = module.options
            mode = wp.DeterministicMode.GPU_TO_GPU
            # Each particle contributes to at most a 3 x 3 x 3 stencil.
            records = max(options['deterministic_max_records'], 27)
            if mode != options['deterministic'] or records != options['deterministic_max_records']:
                wp.set_module_options({'deterministic': mode, 'deterministic_max_records': records}, module=module)

    def _contact_cells(self, scratch):
        device = self.model.device
        partition = scratch._strain_space_restriction.space_partition
        restriction = scratch._collision_space_restriction
        count = scratch.collider_node_count
        offsets = wp.zeros(partition.node_count() + 1, dtype=int, device=device)
        keys = wp.empty(2 * count, dtype=int, device=device)
        rows = wp.empty_like(keys)
        contact = scratch.collider_matrix
        if self.gs_colored_contacts:
            pic = scratch.collision_pic
            wp.launch(make_contact_cell_keys_kernel(pic.domain, partition, 1, scratch.pic_domain_element_indices),
                      count, [pic.domain.element_index_arg_value(device), partition.partition_arg_value(device),
                              restriction.space_partition.space_node_indices(), pic.cell_particle_indices,
                              pic.cell_indices, contact.offsets, keys, rows, offsets], device=device)
        else:
            strain = scratch.strain_matrix
            transpose = scratch.transposed_strain_matrix
            sparse.bsr_set_transpose(dest=transpose, src=strain)
            incident = restriction.node_arg_value(device)
            wp.launch(grid_contact_keys(restriction.domain, partition), count,
                      [restriction.domain.element_index_arg_value(device), partition.partition_arg_value(device),
                       incident.dof_element_offsets, incident.dof_element_indices, strain.offsets, strain.columns,
                       transpose.offsets, transpose.columns, contact.offsets, contact.columns, keys, rows, offsets],
                      device=device)
        wp.utils.radix_sort_pairs(keys, rows, count)
        wp.utils.array_scan(offsets, offsets, inclusive=True)
        return offsets, rows

    def _solve_rheology(self, scratch, rigidity_operator):
        if (self._separate_worlds or self.tolerance <= 0 or self.max_iterations < 1 or self.velocity_basis != 'Q1' or self.strain_basis != 'P0'
                or self.solver not in (('gs',), ('gauss-seidel',))
                or not (self.gs_colored_contacts or self.collider_basis == 'S2')
                or self._rheology_acceleration != 'nesterov'):
            return super()._solve_rheology(scratch, rigidity_operator)

        self._apply_strain_basis_transform(scratch, scratch.strain_basis_transform, scratch.strain_stress_transform)
        offsets, rows = self._contact_cells(scratch)
        momentum = rheology.MomentumData(scratch.inv_mass_matrix, scratch.velocity_field.dof_values)
        strain = rheology.RheologyData(
            strain_mat=scratch.strain_matrix, transposed_strain_mat=scratch.transposed_strain_matrix,
            compliance_mat=scratch.compliance_matrix, strain_node_volume=scratch.strain_node_particle_volume,
            yield_params=scratch.strain_yield_parameters_field.dof_values,
            unilateral_strain_offset=scratch.unilateral_strain_offset, color_offsets=scratch.color_offsets,
            color_blocks=scratch.color_indices, elastic_strain_delta=scratch.elastic_strain_delta_field.dof_values,
            plastic_strain_delta=scratch.plastic_strain_delta_field.dof_values, stress=scratch.stress_field.dof_values,
            has_viscosity=True, has_dilatancy=True, has_compliance=self._has_compliance,
            strain_velocity_node_count=self._velocity_nodes_per_strain_sample, strain_nodes_per_cell=1,
            include_unconverged_strain=self.carry_residual_strain == 'unconverged')
        collision = rheology.CollisionData(
            collider_mat=scratch.collider_matrix, transposed_collider_mat=scratch.transposed_collider_matrix,
            collider_friction=scratch.collider_friction, collider_adhesion=scratch.collider_adhesion,
            collider_normals=scratch.collider_normal_field.dof_values, collider_velocities=scratch.collider_velocity,
            rigidity_operator=rigidity_operator, collider_impulse=scratch.impulse_field.dof_values,
            colored_cell_offsets=offsets, colored_cell_rows=rows, colored_velocity_nodes_per_cell=8)

        device = self.model.device
        store = self.temporary_store
        gates = rheology._EnvironmentGates(device)
        contact = rheology._SubgridContactSolver(momentum, collision, store, gates)
        contact.apply_initial_guess()
        operator = rheology._DelassusOperator(strain, momentum, scratch.delassus_scale, store)
        flag = None
        if strain.compliance_mat.nnz == 0:
            variants = (False,)
        elif isinstance(self._has_compliance, wp.array):
            if self._use_cuda_graph and device.is_capturing:
                flag = self._has_compliance
                variants = (False, True)
            else:
                variants = (bool(self._has_compliance.numpy()[0]),)
        else:
            variants = (self._has_compliance,)

        gs = rheology._GaussSeidelSolver(operator, store, contact, variants, gates)
        gs.apply_initial_guess()
        acceleration = CheckedMomentum(momentum, strain, collision, gates, store)
        acceleration.reset()
        if rigidity_operator is None:
            # Free granular flow is calibrated with Newton's configured iteration limit.
            graph = rheology._run_solver_loop(gs, contact, self.max_iterations, self.tolerance,
                                              (1 + operator.size) ** 0.5, self._use_cuda_graph, self.verbose,
                                              store, acceleration=acceleration, compliance_flag=flag)
        else:
            graph = solve_until_converged(gs, contact, acceleration, operator, self.tolerance, self.max_iterations,
                                          self._use_cuda_graph, flag, self.verbose, store)
        acceleration.release()
        gs.release()
        contact.release()
        operator.postprocess_stress_and_strain()
        operator.release()
        self._unapply_strain_basis_transform(scratch, scratch.strain_basis_transform)
        return graph
