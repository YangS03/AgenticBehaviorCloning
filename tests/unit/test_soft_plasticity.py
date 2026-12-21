"""Plastic particle materials (dough on Newton implicit MPM): catalogue, registry rows and the scene hook."""
import unittest

import newton
import numpy as np

from ars.base.contracts import solvers
from ars.base.contracts.checkpoint import CheckpointMode
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.particles import registry
from ars.world.physics.core.particles.coupling import append_particles, prepare
from ars.world.physics.core.registry import check_combination


def scene(*materials):
    return SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', particles=[
        dict(name=f'{m}{i}', material=m, fill=dict(volume_ml=1, region=[[i * .1, 0, 0], [i * .1 + .02, .02, .02]]))
        for i, m in enumerate(materials)]))


class SoftPlasticity(unittest.TestCase):
    def test_every_material_selects_a_registered_solver(self):
        self.assertEqual(set(registry.SOLVERS), set(solvers.PARTICLE_SOLVERS))
        for kind in registry.REGISTRY.values():
            self.assertIn(kind.solver, solvers.PARTICLE_SOLVERS, kind.name)
        dough = registry.material('dough')
        self.assertEqual((dough.phase, dough.solver), ('plastic', 'mpm'))
        self.assertFalse(solvers.PBF_MATERIAL.experimental)

    def test_mpm_runs_under_the_cuda_graph(self):
        off = CheckpointMode.parse(False)
        for config, graph, device in ((scene('dough'), False, 'cuda:0'), (scene('dough'), True, 'cpu'),
                                      (scene('dough'), True, 'cuda:0'), (scene('rice'), True, 'cuda:0'),
                                      (scene('water'), True, 'cuda:0')):
            check_combination(config, None, off, graph, device=device)

    def test_dough_particles_carry_the_material(self):
        config = scene('dough')
        builder = newton.ModelBuilder()
        spans = append_particles(builder, config)
        model = builder.finalize(device='cpu')
        params = registry.material('dough').params
        self.assertEqual(spans, [('dough0', 0, model.particle_count)])
        for name in ('young_modulus', 'yield_stress', 'viscosity', 'friction', 'yield_pressure'):
            np.testing.assert_allclose(getattr(model.mpm, name).numpy(), params[name], rtol=1e-6, err_msg=name)

    def test_composite_water_and_dough(self):
        from dataclasses import replace
        import warp as wp
        from ars.world.physics.core.particles.coupling import CompositeParticleSolver
        config = scene('water', 'dough')
        config = replace(config, particle_options=replace(config.particle_options, min_rtf=.01))
        builder = newton.ModelBuilder()
        spans = append_particles(builder, config)
        with wp.ScopedDevice('cpu'):
            model = builder.finalize(device='cpu')
            comp, report = prepare(model, config, spans)
            self.assertIsInstance(comp, CompositeParticleSolver)
            self.assertEqual(report['solvers'], ['mpm', 'pbf'])
            self.assertEqual(set(comp.measures.regions(model.particle_qd.numpy()).keys()), {'water0', 'dough1'})
            self.assertIn('dough1', comp.volume_ratios())
            a, b = model.state(), model.state()
            comp.reset(a)
            for _, stage, _ in comp.stages:
                stage.step(a, b, None, None, 1/240)
            comp.check()
            ck = comp.checkpoint_arrays()
            self.assertTrue(any(k.startswith('mpm.') for k in ck))
            self.assertTrue(any(k.startswith('pbf.') for k in ck))


if __name__ == '__main__':
    unittest.main()
