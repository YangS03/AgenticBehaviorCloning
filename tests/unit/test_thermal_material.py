"""The same particle-wise response is compiled on CPU and CUDA."""
import os
import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from ars.world.physics.core.particles.materials.thermal import BUTTER, CHOCOLATE


class MeltingCurves(unittest.TestCase):
    def test_cold_to_melted_curve_per_particle(self):
        for material in (BUTTER, CHOCOLATE):
            lo, hi = material.interval
            temperatures = np.linspace(lo-1., hi+1., 1001)
            field = wp.array(temperatures + 273.15, dtype=wp.float64, device='cpu')
            state = SimpleNamespace(particle_temperature=field)
            fields = SimpleNamespace(**{name: wp.zeros(len(field), dtype=float, device=field.device)
                                        for name in material.mutable_parameters})
            material.update_material(state, fields, 0, len(temperatures))
            shear = fields.young_modulus.numpy()/(2.*(1.+fields.poisson_ratio.numpy()))
            for j, values in enumerate((shear, fields.yield_stress.numpy(), fields.viscosity.numpy())):
                with self.subTest(material=material.name, coefficient=j):
                    np.testing.assert_allclose(values[[0,-1]], [material.cold[j],material.melted[j]], rtol=2.e-5)
                    changes = np.diff(np.log(values))
                    self.assertLessEqual(changes.max(), 2.e-6)
                    self.assertLess(-changes.min(), .03)

    def test_scripted_publisher_supplies_the_material_array(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from ars.base.contracts.physics.effects import Effect, EffectInfo
        from ars.base.project.loading import load_project
        from ars.world.physics.core.registry import build_effects
        from ars.world.scene.compiler import compile_scene

        class Script(Effect):
            info = EffectInfo('script', 'stage', '')

            def __init__(self, execution):
                self.particle_temperature = wp.full(execution.model.particle_count, 293.15,
                                                    dtype=wp.float64, device=execution.model.device)

        def factories(*args, **kwargs):
            return (*build_effects(*args, **kwargs), Script)

        scene = Path(__file__).resolve().parents[2]/'examples/fluids-granular/thermal-material/scene.json'
        cfg, _ = load_project(scene)
        cache = os.environ.get('ARS_CACHE_ROOT') or self.enterContext(TemporaryDirectory())
        with patch('ars.world.physics.core.registry.build_effects', factories):
            execution = compile_scene(cfg, device='cpu', cache=Path(cache), warmup=False, use_cuda_graph=False)
        self.addCleanup(execution.close)
        source = execution.effects[-1].particle_temperature
        source.assign(np.resize([278.15, 308.15], len(source)))
        for state in (execution.state_0, execution.state_1):
            self.assertIs(state.particle_temperature, source)
        stage = execution.solver.pbf
        for update, start, end in stage.material_updates:
            update(execution.state_0, stage.material_parameters, start, end)
        stress = stage.material_parameters.yield_stress.numpy()
        self.assertGreater(stress[0], 90000.)
        self.assertAlmostEqual(stress[1], .475, places=5)
