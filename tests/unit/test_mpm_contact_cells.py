"""Grid contact ownership and reproducible volume deposition."""
import os
import unittest

import numpy as np
import warp as wp
import warp.fem as fem

from ars.world.physics.backends.mpm.rheology import grid_contact_keys


class ContactCells(unittest.TestCase):
    def test_edge_and_empty_strain_cell(self):
        device = wp.get_device(os.environ.get('ARS_TEST_DEVICE', 'cpu'))
        grid = fem.Grid3D(res=wp.vec3i(3, 1, 1))
        domain = fem.Cells(grid)
        partition = fem.make_space_partition(fem.make_polynomial_space(grid, degree=0).topology, device=device)

        def indices(values):
            return wp.array(values, dtype=int, device=device)

        # The first two cells share node 0. Only cell 1 also owns node 2.
        # Cell 2 has a contact at node 3 and no strain entries. Row 2 is empty.
        keys = wp.empty(3, dtype=int, device=device)
        rows = wp.empty_like(keys)
        counts = wp.zeros(4, dtype=int, device=device)
        wp.launch(grid_contact_keys(domain, partition), 3,
                  [domain.element_index_arg_value(device), partition.partition_arg_value(device),
                   indices([0, 1, 2, 2]), indices([1, 2]),
                   indices([0, 2, 4, 4]), indices([0, 1, 0, 2]),
                   indices([0, 2, 3, 4, 4]), indices([0, 1, 0, 1]),
                   indices([0, 2, 3, 3]), indices([0, 2, 3]), keys, rows, counts], device=device)
        np.testing.assert_array_equal(keys.numpy(), [1, 2, 3])
        np.testing.assert_array_equal(counts.numpy(), [0, 0, 1, 1])


class GridVolume(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda'), 'CUDA MPM')
    def test_repeat_grid_volume(self):
        import newton
        from newton._src.solvers.implicit_mpm.density_measurement import make_grid_volume_kernel
        from ars.world.physics.backends.mpm.rheology import CellContactMPM

        rng = np.random.default_rng(7)
        q = rng.uniform(0., .04, (2048, 3))
        builder = newton.ModelBuilder()
        CellContactMPM.register_custom_attributes(builder)
        builder.add_particles(q.tolist(), np.zeros_like(q).tolist(), [.001] * len(q), radius=[.002] * len(q))
        model = builder.finalize(device=os.environ['ARS_TEST_DEVICE'])
        solver = CellContactMPM(model, CellContactMPM.Config(voxel_size=.015625, volume_recovery_time=.06))
        grid = solver._scratchpad.grid
        density = wp.zeros(grid.cell_count(), dtype=float, device=model.device)
        # One stencil gives the single-particle weights. Powers of two scale them exactly.
        positions = wp.full(len(q), wp.vec3(.02), dtype=wp.vec3, device=model.device)
        volumes = np.exp2(rng.integers(-36, -12, len(q))).astype(np.float32)

        def deposit(values):
            density.zero_()
            wp.launch(make_grid_volume_kernel(grid), len(values),
                      [grid.cell_arg_value(model.device), positions, wp.array(values, device=model.device),
                       model.particle_flags, None, solver.voxel_size, density], device=model.device)
            return density.numpy()

        weights = deposit(np.ones(1, np.float32))
        self.assertGreater(np.count_nonzero(weights), 1)
        reference = np.zeros_like(weights)
        for volume in volumes:
            reference += volume * weights
        for _ in range(3):
            np.testing.assert_array_equal(deposit(volumes), reference)
