import unittest

import newton
import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.particles.coupling import append_particles, prepare
from ars.world.physics.core.particles.measures import container_regions
from ars.world.physics.core.particles.registry import SOLVERS, material
from ars.world.physics.core.particles.registry import adapter
from ars.world.physics.backends.mpm.solver import SolverPlasticMPM


def scene(*materials, volume=10):
    return SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', particles=[
        dict(name=name, material=name, fill=dict(container='cup', volume_ml=volume)) for name in materials],
        # The 3 mm walls need 12 substeps; the estimated cost (a GPU frame) is not under test here.
        particle_options=dict(min_rtf=.01)))


def cup(config, *empty):
    b = newton.ModelBuilder()
    for k, label in enumerate(('cup', *empty)):
        body = b.add_body(xform=wp.transform((.1*k, 0, 0), wp.quat_identity()), label=label)
        for pos, extent in [((0, 0, -.0015), (.028, .028, .0015)), ((-.0265, 0, .0425), (.0015, .028, .0425)),
                            ((.0265, 0, .0425), (.0015, .028, .0425)), ((0, -.0265, .0425), (.025, .0015, .0425)),
                            ((0, .0265, .0425), (.025, .0015, .0425))]:
            b.add_shape_box(body, xform=wp.transform(pos, wp.quat_identity()), hx=extent[0], hy=extent[1], hz=extent[2])
    spans = append_particles(b, config)
    return b.finalize(device='cpu'), spans


class GranularTest(unittest.TestCase):
    def test_materials(self):
        for name in ('sand', 'rice', 'beans', 'sugar', 'cereal'):
            kind = material(name)
            self.assertEqual((kind.phase, kind.solver), ('granular', 'mpm'))
        self.assertIs(adapter('mpm'), SolverPlasticMPM)
        self.assertEqual(SOLVERS['mpm'], f'{SolverPlasticMPM.__module__}:SolverPlasticMPM')
        with self.assertRaises(KeyError):
            adapter(SOLVERS['mpm'])  # solver ids only, not import paths
        with self.assertRaises(TypeError):
            SOLVERS['mpm'] = 'os:system'  # the table is read-only

    def test_composite_water_and_rice_with_two_way_and_checkpoint_arrays(self):
        from dataclasses import replace
        from ars.world.physics.core.particles.coupling import CompositeParticleSolver
        config = scene('water', 'rice')
        config = replace(config, particle_options=replace(config.particle_options, coupling='two_way', min_rtf=.01,
                                                          containers=('bowl',)))
        with wp.ScopedDevice('cpu'):
            m, spans = cup(config, 'bowl')
            comp, report = prepare(m, config, spans)
            self.assertIsInstance(comp, CompositeParticleSolver)
            self.assertEqual(report['solvers'], ['mpm', 'pbf'])
            self.assertEqual(report['coupling'], 'two_way')
            self.assertEqual(set(comp.measures.regions(m.particle_qd.numpy()).keys()), {'water', 'rice'})
            # Both solvers measure every container, and a Goal region may name one of them.
            for row in comp.measures.regions(m.particle_qd.numpy()).values():
                self.assertIn('cup', row['volumes_ml'])
                self.assertIn('bowl', row['volumes_ml'])
            from types import SimpleNamespace
            masks = container_regions(SimpleNamespace(solver=SimpleNamespace(pbf=comp)), ['bowl'])
            self.assertEqual(masks['bowl']['body'], 'bowl')
            # Shared Reaction instance across both stages
            self.assertIsNotNone(comp.feed)
            for _, stage, _ in comp.stages:
                self.assertIs(stage.feed, comp.feed)
            # Per-stage namespaced checkpoint arrays
            ck = comp.checkpoint_arrays()
            self.assertTrue(any(k.startswith('mpm.') for k in ck))
            self.assertTrue(any(k.startswith('pbf.') for k in ck))
            # Two-way MPM needs the contact response assembly binds (link inertia from the rigid solver).
            import mujoco
            from ars.world.physics.backends.mpm.link_inertia import LinkInertia
            rigid = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=True)
            mujoco.mj_forward(rigid.mj_model, rigid.mj_data)
            for _, stage, _ in comp.stages:
                if hasattr(stage, 'bind_contact_response'):
                    stage.bind_contact_response(LinkInertia(stage.feed.effective_masses(rigid), stage))
            a, b = m.state(), m.state()
            comp.reset(a)
            for _, stage, _ in comp.stages:
                stage.step(a, b, None, None, 1/240)
            comp.check()

    def test_grains_rest_in_cup(self):
        config = scene('beans', 'rice')
        with wp.ScopedDevice('cpu'):
            m, spans = cup(config)
            mpm, report = prepare(m, config, spans)
            self.assertIsInstance(mpm, SolverPlasticMPM)
            # 3 mm wall, 5 mm voxel contact: a wall moves at most 4 mm per substep.
            self.assertEqual(report['total_substeps'], 12)
            a, b = m.state(), m.state()
            mpm.reset(a)
            for _ in range(10):
                mpm.step(a, b, None, None, 1/240)
                a, b = b, a
            mpm.check()
            self.assertTrue(np.isfinite(a.particle_q.numpy()).all())
            regions = mpm.measures.regions(a.particle_qd.numpy())
            for name in ('beans', 'rice'):
                self.assertEqual(regions[name]['fractions']['cup'], 1., name)
            self.assertEqual(int(mpm.measures.count.numpy()[0]), 0)
            # Each span carries the friction of its own material.
            friction = m.mpm.friction.numpy()
            for name, start, _ in spans:
                self.assertAlmostEqual(float(friction[start]), material(name).params['friction'], places=5)
            # Cup contacts use the lower material wall friction.
            walls = mpm.mpm.collider_materials(0)['friction'].numpy()
            expected = min(material(name).params['wall_friction'] for name, _, _ in spans)
            np.testing.assert_allclose(walls, expected, rtol=1e-6)
