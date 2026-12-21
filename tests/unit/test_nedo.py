"""Experimental NeDO backend (scene field vbd_backend "nedo"; ars.world.physics.backends.nedo.solver).

Scene contract, weights path and torch shim run everywhere. The solver tests need torch, newton-neural and
ARS_NEDO_CHECKPOINT (the research-only weights) and skip without them.
"""
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.backends.nedo import solver as nedo

ROOT = Path(__file__).resolve().parents[2]
CLEARANCE = nedo.DEFAULTS['swept_clearance_m']


def _nedo_missing():
    try:
        import torch  # noqa: F401
        import newton_neural  # noqa: F401
    except ImportError as exc:
        return f'needs torch and newton-neural ({exc})'
    path = os.environ.get(nedo.CHECKPOINT_ENV, '')
    if not path or not os.path.isfile(path):
        return f'needs {nedo.CHECKPOINT_ENV} (NeDO weights)'
    return None


MISSING = _nedo_missing()


def _scene(**extra):
    cloth = dict(name='towel', position=[0, 0, .004], size=[.1, .1], cells=[4, 4], areal_density=.3,
                 particle_radius=.004, tri_ke=25., tri_ka=50., tri_kd=0., edge_ke=7.5e-6, edge_kd=0.)
    return dict(schema_version=1, bodies=[], solver='vbd', solver_iterations=10, cloths=[cloth], **extra)


class SceneContract(unittest.TestCase):
    def test_defaults_keep_the_fingerprint(self):
        config = SceneConfig.from_dict(_scene())
        self.assertEqual((config.vbd_backend, config.particle_body_dat), ('vbd', 'all'))
        self.assertNotIn('vbd_backend', config.to_dict())
        self.assertNotIn('particle_body_dat', config.to_dict())
        self.assertNotIn('nedo_iterations', config.to_dict())

    def test_nedo_iterations_requires_nedo(self):
        with self.assertRaisesRegex(ValueError, "nedo_iterations applies to vbd_backend 'nedo' only"):
            SceneConfig.from_dict(_scene(nedo_iterations=30))

    def test_particle_body_dat(self):
        for value in ('all', 'bodies', 'off'):
            config = SceneConfig.from_dict(_scene(vbd_backend='nedo', particle_body_dat=value))
            self.assertEqual(config.to_dict().get('particle_body_dat', 'all'), value)
        with self.assertRaisesRegex(ValueError, "particle_body_dat must be"):
            SceneConfig.from_dict(_scene(vbd_backend='nedo', particle_body_dat=False))
        with self.assertRaisesRegex(ValueError, "vbd_backend 'nedo' only"):
            SceneConfig.from_dict(_scene(particle_body_dat='off'))
        with self.assertRaisesRegex(ValueError, "vbd_backend must be"):
            SceneConfig.from_dict(_scene(vbd_backend='neural'))

    def test_vbd_backend_never_imports_torch(self):
        # The default backend builds Newton's SolverVBD; importing the shim module loads neither torch nor newton-neural.
        code = ('import sys, newton, warp as wp\n'
                'from ars.base.contracts.scene.config import SceneConfig\n'
                'from ars.world.physics.core import assembly; from ars.world.physics.backends.nedo import solver as nedo\n'
                'b = newton.ModelBuilder(); b.add_cloth_grid(pos=wp.vec3(0.,0.,1.), rot=wp.quat_identity(), vel=wp.vec3(0.),'
                ' dim_x=2, dim_y=2, cell_x=.1, cell_y=.1, mass=.01); b.color(); model = b.finalize(device="cpu")\n'
                f'config = SceneConfig.from_dict({_scene()!r})\n'
                'solver = assembly.vbd_solver(model, config)\n'
                'print(type(solver).__name__, "torch" in sys.modules, "newton_neural" in sys.modules)\n')
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.split()[-3:], ['SolverVBD', 'False', 'False'])


class Weights(unittest.TestCase):
    def test_checkpoint_path(self):
        with mock.patch.dict(os.environ, {nedo.CHECKPOINT_ENV: ''}):
            with self.assertRaisesRegex(RuntimeError, nedo.CHECKPOINT_ENV):
                nedo.checkpoint_path()
        with mock.patch.dict(os.environ, {nedo.CHECKPOINT_ENV: str(ROOT / 'no-such-nedo.pt')}):
            with self.assertRaisesRegex(RuntimeError, 'is not a file'):
                nedo.checkpoint_path()
        with mock.patch.dict(os.environ, {nedo.CHECKPOINT_ENV: __file__}):
            self.assertEqual(nedo.checkpoint_path(), Path(__file__))


class TorchShim(unittest.TestCase):
    def test_new_torch_is_left_alone(self):
        precision = types.SimpleNamespace()
        self.assertFalse(nedo._torch_tf32_switch(types.SimpleNamespace(fp32_precision='ieee'), precision))
        self.assertEqual(vars(precision), {})

    def test_old_torch_drives_allow_tf32(self):
        class Float32Products:
            def __init__(self, tensor_float):
                self._tensor_float = tensor_float
        matmul = types.SimpleNamespace(allow_tf32=False)
        precision = types.SimpleNamespace(Float32Products=Float32Products)
        self.assertTrue(nedo._torch_tf32_switch(matmul, precision))
        with Float32Products(True):
            self.assertTrue(matmul.allow_tf32)
            with Float32Products(True):  # nested, same value: nothing written, nothing restored
                self.assertTrue(matmul.allow_tf32)
            self.assertTrue(matmul.allow_tf32)
        self.assertFalse(matmul.allow_tf32)
        self.assertFalse(precision.tensor_float_products(types.SimpleNamespace(type='cuda')))
        matmul.allow_tf32 = True
        self.assertTrue(precision.tensor_float_products(types.SimpleNamespace(type='cuda')))
        self.assertFalse(precision.tensor_float_products(types.SimpleNamespace(type='cpu')))


@unittest.skipIf(MISSING, MISSING)
class Solver(unittest.TestCase):
    """The shim defaults on a 12 x 12 cloth (2 cm cells) on a ground plane, Newton level, 300 Hz."""

    @classmethod
    def setUpClass(cls):
        import warp as wp
        cls.device = os.environ.get('ARS_TEST_DEVICE') or ('cuda:0' if wp.is_cuda_available() else 'cpu')
        cls.S = nedo.solver_class()

    def model(self, height=.004, velocity=0.):
        import newton
        import warp as wp
        b = newton.ModelBuilder()
        b.add_ground_plane()
        b.add_cloth_grid(pos=wp.vec3(0., 0., height), rot=wp.quat_identity(), vel=wp.vec3(0., 0., velocity), dim_x=12,
                         dim_y=12, cell_x=.02, cell_y=.02, mass=.2 * .02 * .02, tri_ke=10., tri_ka=20., tri_kd=0.,
                         edge_ke=1e-3, edge_kd=0., particle_radius=.004)
        b.color()
        return b.finalize(device=self.device)

    def run_steps(self, model, solver, steps, dt=1 / 300):
        import newton
        pipe = newton.CollisionPipeline(model)
        contacts = pipe.contacts()
        s0, s1, control = model.state(), model.state(), model.control()
        speeds, depth = [], 0.
        for _ in range(steps):
            s0.clear_forces()
            pipe.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, dt)
            s0, s1 = s1, s0
            speeds.append(float(np.linalg.norm(s0.particle_qd.numpy(), axis=1).max()))
            depth = max(depth, float((.004 - s0.particle_q.numpy()[:, 2]).max()))
        return np.array(speeds), depth

    def test_nedo_iterations(self):
        from ars.world.physics.core import assembly
        model = self.model()
        for value in (None, 30, nedo.DEFAULTS['iterations'] + 10):
            config = SceneConfig.from_dict(_scene(vbd_backend='nedo', nedo_iterations=value))
            self.assertEqual(config.to_dict().get('nedo_iterations'), value)
            self.assertEqual(assembly.vbd_solver(model, config).iterations, value or nedo.DEFAULTS['iterations'])

    def test_defaults(self):
        model = self.model()
        solver = self.S(model)
        self.assertEqual(solver.iterations, nedo.DEFAULTS['iterations'])
        self.assertEqual(solver.particle_optimizer.history_at_step_start, 'carry')
        self.assertEqual(Path(solver.particle_optimizer.checkpoint), nedo.checkpoint_path())
        self.assertEqual(solver._body_dat, 'all')
        with self.assertRaisesRegex(ValueError, 'particle_body_dat'):
            self.S(model, particle_body_dat='yes')

    def test_failed_tf32_validation_retries_and_keeps_fp32(self):
        model = self.model()
        if not model.device.is_cuda:
            self.skipTest('TF32 requires CUDA')
        solver = self.S(model)
        optimizer = solver.particle_optimizer
        deployed, check = optimizer._deployed_call, optimizer._check
        checked = []

        def inaccurate(*inputs):
            direction, scale = deployed(*inputs)
            return direction + 1., scale

        def record_check(inputs, outputs):
            checked.append(optimizer.precision.value)
            check(inputs, outputs)

        optimizer._deployed_call = inaccurate
        with mock.patch.object(optimizer, '_check', record_check), self.assertLogs(nedo.__name__, level='WARNING') as log:
            self.run_steps(model, solver, 2)
        self.assertEqual(checked, ['tf32', 'fp32'])
        self.assertEqual(len(log.records), 1)
        self.assertEqual(solver.diagnostics()['precision'], 'fp32')
        self.assertIn('more than 0.02', solver.diagnostics()['precision_fallback'])

    def test_cloth_rests_with_contact_damping_in_the_model(self):
        model = self.model()
        speeds, _ = self.run_steps(model, self.S(model), 150)
        print('NEDO_REST_SPEED', speeds[-50:].max(), file=sys.stderr)
        self.assertLess(speeds[-50:].max(), 1e-3, speeds[-50:].max())

    def test_truncation_at_the_division_plane(self):
        # A 20 mm update straight through a 2 mm static plate (top at z = 1 mm), cloth 6 mm above it: "all" stops it
        # above the plate; "bodies" skips static shapes and False truncates nothing.
        import newton
        import warp as wp
        final = {}
        for dat in ('all', 'bodies', False):
            b = newton.ModelBuilder()
            b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., 0.), wp.quat_identity()), hx=.1, hy=.1, hz=.001)
            b.add_cloth_grid(pos=wp.vec3(-.02, -.02, .006), rot=wp.quat_identity(), vel=wp.vec3(0.), dim_x=4, dim_y=4,
                             cell_x=.01, cell_y=.01, mass=.2 * .01 * .01, tri_ke=10., tri_ka=20., tri_kd=0., edge_ke=1e-3,
                             edge_kd=0., particle_radius=.004)
            b.color()
            model = b.finalize(device=self.device)
            solver = self.S(model, particle_body_dat=dat)
            pipe = newton.CollisionPipeline(model)
            contacts = pipe.contacts()
            state = model.state()
            pipe.collide(state, contacts)
            q = state.particle_q.numpy()
            step = np.tile(np.float32([0., 0., -.02]), (len(q), 1))
            solver.pos_prev_collision_detection.assign(q)
            solver.particle_displacements.assign(step)
            state.particle_q.assign(q + step)
            solver._penetration_free_truncation(state, contacts)
            final[dat] = state.particle_q.numpy()[:, 2]
        self.assertGreater(final['all'].min(), .001, final['all'])
        np.testing.assert_allclose(final['bodies'], q[:, 2] - .02, atol=1e-6)
        np.testing.assert_allclose(final[False], q[:, 2] - .02, atol=1e-6)


    def test_truncation_planes_at_the_pose_of_the_particle_solve(self):
        # one_way moves a body before the particle solve and restores state_in.body_q to the previous pose; the contact
        # rows and the contact energy use state_out.body_q. A plate on a body, top at z = 1 mm in the previous pose and
        # raised to 4 mm in this step's pose; cloth 6 mm above the origin, a 20 mm update straight down. Planes at the
        # previous pose (between 6 and 1 mm) let the cloth end inside the raised plate; at this step's pose they hold it
        # above 4 mm.
        solver, contacts, state, _ = self.plate_and_cloth(.003)
        q = state.particle_q.numpy()
        step = np.tile(np.float32([0., 0., -.02]), (len(q), 1))
        solver.pos_prev_collision_detection.assign(q)
        solver.particle_displacements.assign(step)
        state.particle_q.assign(q + step)
        solver._penetration_free_truncation(state, contacts)
        self.assertGreater(state.particle_q.numpy()[:, 2].min(), .004, state.particle_q.numpy()[:, 2])


    def plate_solver(self, *, mesh=False, plate=None, anchors=False, cloth_x=0., **mesh_options):
        # A 2 mm plate on a body and a 4 x 4 cloth at z = 6 mm.
        import newton
        import warp as wp
        b = newton.ModelBuilder()
        body = b.add_body(xform=wp.transform(wp.vec3(0., 0., 0.), wp.quat_identity()))
        if mesh:
            b.add_shape_mesh(body=body, mesh=newton.Mesh.create_box(.1, .1, .001) if plate is None else plate,
                             **mesh_options)
        else:
            b.add_shape_box(body=body, hx=.1, hy=.1, hz=.001)
        b.add_cloth_grid(pos=wp.vec3(cloth_x - .02, -.02, .006), rot=wp.quat_identity(), vel=wp.vec3(0.), dim_x=4, dim_y=4,
                         cell_x=.01, cell_y=.01, mass=.2 * .01 * .01, tri_ke=10., tri_ka=20., tri_kd=0., edge_ke=1e-3,
                         edge_kd=0., particle_radius=.004)
        if anchors:
            b.particle_mass[12] = 0.
            b.particle_flags[13] |= int(newton.ParticleFlags.KINEMATIC)
        b.color()
        model = b.finalize(device=self.device)
        return self.S(model, integrate_with_external_rigid_solver=True)  # as one_way

    def plate_and_cloth(self, raised, *, mesh=False, **options):
        import newton
        solver = self.plate_solver(mesh=mesh, **options)
        model = solver.model
        pipe = newton.CollisionPipeline(model, enable_rigid_soft_full_surface_contact=mesh)
        contacts = pipe.contacts()
        state, moved = model.state(), model.state()
        moved.body_q.assign(np.float32([[0., 0., raised, 0., 0., 0., 1.]]))
        solver._step_state_out = moved
        pipe.collide(moved, contacts)
        return solver, contacts, state, moved

    def test_body_truncation_keeps_the_tangential_motion(self):
        # A 20 mm update down and 5 mm sideways onto the plate: the plane stops the normal part only, so the cloth
        # still slides 5 mm (scaling the whole update froze squeezed particles, KG-CLOTH-009).
        solver, contacts, state, _ = self.plate_and_cloth(0.)
        q = state.particle_q.numpy()
        step = np.tile(np.float32([.005, 0., -.02]), (len(q), 1))
        solver.pos_prev_collision_detection.assign(q)
        solver.particle_displacements.assign(step)
        state.particle_q.assign(q + step)
        solver._penetration_free_truncation(state, contacts)
        final = state.particle_q.numpy()
        self.assertGreater(final[:, 2].min(), .001, final[:, 2])
        np.testing.assert_allclose(final[:, 0] - q[:, 0], .005, atol=1e-6)

    def test_rest_penetration_balances_the_trained_law(self):
        # The cubic law's load ke p^2 / r at the returned depth carries the particle's weight.
        p = nedo.rest_penetration(mass=7.5e-6, gravity=9.81, radius=.004, ke=1750.)
        self.assertAlmostEqual(1750. * p * p / .004, 7.5e-6 * 9.81, delta=1e-12)

    def test_swept_particles_pushed_in_front_of_the_plate(self):
        # The plate's pose of this step spans 4.5-6.5 mm, so it has moved over the cloth at 6 mm: the cloth is pushed
        # 5 um in front of the plate's top (a particle left exactly on the face counts as inside the hull), and
        # nowhere else.
        solver, contacts, state, moved = self.plate_and_cloth(.0055)
        q = state.particle_q.numpy()
        solver._push_swept_particles(state, contacts, moved.body_q)
        final = state.particle_q.numpy()
        np.testing.assert_allclose(final[:, 2], .0065 + CLEARANCE, atol=5e-7)
        np.testing.assert_array_equal(final[:, :2], q[:, :2])


    def test_swept_mesh_contact_side(self):
        import warp as wp
        for direction in (-1, 1):
            for travel in (.0055, .0065, .0075):
                start = .006 - direction * .006
                end = start + direction * travel
                solver, contacts, state, moved = self.plate_and_cloth(end, mesh=True)
                state.body_q.assign(np.float32([[0., 0., start, 0., 0., 0., 1.]]))
                expected = state.particle_q.numpy().copy()
                expected[:, 2] = end + direction * (.001 + CLEARANCE)
                solver._push_swept_particles(state, contacts, moved.body_q)
                np.testing.assert_allclose(state.particle_q.numpy(), expected, atol=5e-7)

        # With no crossing, the closest physical face is 1 mm away along +X.
        solver, contacts, state, moved = self.plate_and_cloth(0., mesh=True, scale=wp.vec3(.1, 1., 30.),
            xform=wp.transform(wp.vec3(-.009, 0., 0.), wp.quat_identity()))
        solver._push_swept_particles(state, contacts, moved.body_q)
        np.testing.assert_allclose(state.particle_q.numpy()[12], [.001 + CLEARANCE, 0., .006], atol=5e-7)

    def test_plate_sweep_respects_pins_and_kinematic_targets(self):
        import warp as wp
        for mesh in (False, True):
            solver, contacts, state, moved = self.plate_and_cloth(.0075, mesh=mesh, anchors=True)
            expected = state.particle_q.numpy()
            expected[13, 2] += .0002
            control = solver.model.control()
            control.particle_target_q = wp.array(expected, dtype=wp.vec3, device=solver.device)
            solver.step(state, moved, control, contacts, 1/600)
            np.testing.assert_array_equal(moved.particle_q.numpy()[12:14], expected[12:14])

    def test_mesh_sweep_exits_one_slab_then_enters_another(self):
        import newton
        box = newton.Mesh.create_box(.1, .1, .001)
        slabs = newton.Mesh(np.concatenate((box.vertices, box.vertices + [0., 0., .006])),
                            np.concatenate((box.indices, box.indices + len(box.vertices))))
        solver, contacts, state, moved = self.plate_and_cloth(-.006, mesh=True, plate=slabs)
        state.body_q.assign(np.float32([[0., 0., .006, 0., 0., 0., 1.]]))
        solver.step(state, moved, None, contacts, 1/600)
        relative_z = moved.particle_q.numpy()[12, 2] - moved.body_q.numpy()[0, 2]
        self.assertAlmostEqual(relative_z, .005 - CLEARANCE, delta=5e-7)

    def test_rotating_thin_mesh_sweeps_stationary_particle(self):
        import newton
        box = newton.Mesh.create_box(.0005, .0005, .005)
        plate = newton.Mesh(box.vertices + [.1, 0., .006], box.indices)
        solver, contacts, state, moved = self.plate_and_cloth(0., mesh=True, plate=plate)
        q = state.particle_q.numpy()
        q[:, 0] += .1
        state.particle_q.assign(q)
        angle = np.deg2rad(10.)
        for frame, half in ((state, -angle/2), (moved, angle/2)):
            frame.body_q.assign(np.float32([[0., 0., 0., 0., 0., np.sin(half), np.cos(half)]]))
        solver._push_swept_particles(state, contacts, moved.body_q)
        normal = np.array([-np.sin(angle), np.cos(angle), 0.])
        expected = q[12] + (.0005 + CLEARANCE - q[12].dot(normal)) * normal
        np.testing.assert_allclose(state.particle_q.numpy()[12], expected, atol=5e-7)

    def test_rotating_mesh_keeps_searching_after_a_crossing_needs_no_push(self):
        import newton
        angle = np.deg2rad(10.)
        center_y = .1 * np.sin(angle) - .0015
        last = newton.Mesh.create_box(.001, .0005, .002)
        last_pos = last.vertices + [.1 * np.cos(angle), center_y, .006]
        first = newton.Mesh.create_box(.00035, .006, .002)
        first_pos = first.vertices + [.09975, -.009, .006]
        for plate in (newton.Mesh(last_pos, last.indices),
                      newton.Mesh(np.vstack((first_pos, last_pos)),
                                  np.concatenate((first.indices, last.indices + len(first_pos))))):
            solver = self.plate_solver(mesh=True, plate=plate, cloth_x=.1)
            state, moved = solver.model.state(), solver.model.state()
            for frame, half in ((state, angle/2), (moved, -angle/2)):
                frame.body_q.assign(np.float32([[0., 0., 0., 0., 0., np.sin(half), np.cos(half)]]))
            pipe = newton.CollisionPipeline(solver.model, soft_contact_max=16384,
                                            enable_rigid_soft_full_surface_contact=True)
            contacts = pipe.contacts()
            pipe.collide(moved, contacts)
            solver.step(state, moved, None, contacts, 1/600)
            x, y, _ = moved.particle_q.numpy()[12]
            local_y = x * np.sin(angle) + y * np.cos(angle)
            self.assertAlmostEqual(local_y - center_y, -(.0005 + CLEARANCE), delta=5e-7)

    def test_self_contact_truncation_as_newton(self):
        # Two 8 x 8 layers 3 mm apart, a static box far below (body DAT stays on, no contact rows). A 6 mm update
        # drives the top layer through the bottom one: the override must truncate it exactly as Newton's
        # self-contact DAT does (division planes + bound), so the top layer stays above the bottom one.
        import newton
        import warp as wp
        b = newton.ModelBuilder()
        b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., -1.), wp.quat_identity()), hx=.1, hy=.1, hz=.001)
        for z in (.05, .053):
            b.add_cloth_grid(pos=wp.vec3(-.04, -.04, z), rot=wp.quat_identity(), vel=wp.vec3(0.), dim_x=8, dim_y=8,
                             cell_x=.01, cell_y=.01, mass=.2 * .01 * .01, tri_ke=10., tri_ka=20., tri_kd=0., edge_ke=1e-3,
                             edge_kd=0., particle_radius=.002)
        b.color()
        model = b.finalize(device=self.device)
        solver = self.S(model, particle_enable_self_contact=True, particle_self_contact_margin=.004,
                        particle_self_contact_gap=.002)
        self.assertEqual(solver._body_dat, 'all')
        pipe = newton.CollisionPipeline(model)
        contacts = pipe.contacts()
        state = model.state()
        pipe.collide(state, contacts)
        solver._collision_detection_penetration_free(state)
        q = state.particle_q.numpy()
        top = q[:, 2] > .052
        step = np.zeros_like(q)
        step[top, 2] = -.006
        final = {}
        for name, truncate in (('ars', solver._penetration_free_truncation),
                               ('newton', lambda s, c: newton.solvers.SolverVBD._penetration_free_truncation(
                                   solver, s, c))):
            solver.particle_displacements.assign(step)
            state.particle_q.assign(q + step)
            truncate(state, contacts)
            final[name] = state.particle_q.numpy()
        np.testing.assert_array_equal(final['ars'], final['newton'])
        bound = solver._self_contact_query_radius * solver.dat_conservative_bound_relaxation * .5
        self.assertLessEqual(float(np.linalg.norm(final['ars'] - q, axis=1).max()), bound + 1e-7)
        self.assertGreater(final['ars'][top, 2].min(), final['ars'][~top, 2].max())

    def test_squeezed_patch_leaves_the_rest_of_the_cloth_alone(self):
        # Two 40 x 40 layers (7 mm cells) on the ground and a static 16 mm block whose bottom is 2 mm above the ground,
        # inside the stack: the squeezed particles keep a gradient that cannot go to zero. With upstream group
        # statistics they set the gradient RMS of the whole cloth and its step scale, and the cloth away from the block
        # flies off (median speed up to 0.56-0.61 m/s, lifted 4.6-6.5 cm in 300 steps, 2 runs); with the clipped
        # statistics it stays as without the squeeze (0.09 m/s settling transient, <= 1.1 cm).
        import newton
        import warp as wp
        b = newton.ModelBuilder()
        b.add_ground_plane()
        b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., .022), wp.quat_identity()), hx=.008, hy=.008, hz=.02)
        n, cell = 40, .007
        for z in (.0025, .007):
            b.add_cloth_grid(pos=wp.vec3(-n * cell / 2, -n * cell / 2, z), rot=wp.quat_identity(), vel=wp.vec3(0.),
                             dim_x=n, dim_y=n, cell_x=cell, cell_y=cell, mass=.165 * cell * cell, tri_ke=158.,
                             tri_ka=135., tri_kd=0., edge_ke=1e-5, edge_kd=0., particle_radius=.002)
        b.color()
        model = b.finalize(device=self.device)
        model.soft_contact_ke, model.soft_contact_mu = 1000., .5
        solver = self.S(model, particle_enable_self_contact=True, particle_self_contact_margin=.004,
                        particle_self_contact_gap=0.)
        pipe = newton.CollisionPipeline(model)
        contacts = pipe.contacts()
        s0, s1, control = model.state(), model.state(), model.control()
        far = np.abs(model.particle_q.numpy()[:, :2]).max(axis=1) > .06
        speed = 0.
        for _ in range(300):
            s0.clear_forces()
            pipe.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1 / 600)
            s0, s1 = s1, s0
            speed = max(speed, float(np.median(np.linalg.norm(s0.particle_qd.numpy()[far], axis=1))))
        lift = float(s0.particle_q.numpy()[far, 2].max())
        print('NEDO_SQUEEZE far speed', speed, 'lift', lift, file=sys.stderr)
        self.assertLess(speed, .2)
        self.assertLess(lift, .02)

    def test_statistics_unclipped_without_a_squeeze(self):
        # Resting and falling cloth: no particle reaches gradient_clip times the gradient_quantile norm, so the network
        # gets the upstream statistics.
        import torch
        import warp as wp
        for height, velocity in ((.004, 0.), (.2, -1.)):
            model = self.model(height, velocity)
            solver = self.S(model)
            optimizer, clipped = solver.particle_optimizer, []
            upstream = optimizer.clip_statistics

            def clip_statistics():
                upstream()
                clipped.append(not torch.equal(wp.to_torch(optimizer._clipped), wp.to_torch(optimizer._gradient)))
            optimizer.clip_statistics = clip_statistics
            self.run_steps(model, solver, 60)
            self.assertEqual(len(clipped), 60 * solver.iterations)
            self.assertFalse(any(clipped), (height, sum(clipped)))

if __name__ == '__main__':
    unittest.main()
