"""Material damping of a free spinning sheet and a supported 30 cm flap."""
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene


class RayleighTests(unittest.TestCase):
    def sheet(self, gravity, alpha=0.):
        nx, ny = 16, 4
        supported = [j * (nx + 1) + i for j in range(ny + 1) for i in range(5)]
        cloth = dict(name='sheet', position=[0., 0., .6], size=[.40, .10], cells=[nx, ny],
                     sets=[dict(name='supported', indices=supported)], areal_density=.55, particle_radius=.005,
                     tri_ke=150., tri_ka=130., tri_kd=0., edge_ke=1.8e-5, edge_kd=0.)
        data = dict(schema_version=1, solver='fba', control_hz=60, substeps=4, solver_iterations=12,
                    gravity=gravity, bodies=[], cloths=[cloth],
                    fba=dict(stretching_model='neohookean', rayleigh_alpha=alpha, rayleigh_beta=.012))
        ctx = RunContext.create(task_id='fba-rayleigh', repository=Path(__file__).resolve().parents[2],
                                candidate_commit='a' * 40)
        ex = compile_scene(SceneConfig.from_dict(data), device=os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu'),
                           use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(ex.close)
        return ex

    def test_free_spin(self):
        ex = self.sheet(0.)
        q = ex.state_0.particle_q.numpy()
        mass = ex.model.particle_mass.numpy()
        centre = np.average(q, weights=mass, axis=0)
        velocity = np.cross([0., 2., 0.], q - centre)
        ex.state_0.particle_qd.assign(velocity.astype(np.float32))
        ex.step(6)
        final = ex.state_0.particle_qd.numpy()
        retained = np.sum(mass[:, None] * final**2) / np.sum(mass[:, None] * velocity**2)
        self.assertAlmostEqual(retained, 1., delta=.02)

    def test_overhang(self):
        ex = self.sheet(-9.81, alpha=3.5)
        effect(ex, 'particle_constraints').pin('sheet', 'supported', (ex.state_0, ex.state_1))
        q = ex.state_0.particle_q.numpy().copy()  # on the CPU numpy() is a view of the live state
        tip = q[:, 0] == q[:, 0].max()
        ex.step(60)
        drop = (q[tip, 2] - ex.state_0.particle_q.numpy()[tip, 2]).mean()
        self.assertGreater(drop, .20)
