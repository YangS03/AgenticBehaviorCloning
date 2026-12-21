import os
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT/'examples/soft-goods/porous-sponge'
sys.path.insert(0, str(EXAMPLE))
from motion import pin, advance, DIP, SQUEEZE


class PorousAbsorption(unittest.TestCase):
    def test_dip_squeeze_restore(self):
        scene = load_project(EXAMPLE/'scene.json')[0]
        scene = replace(scene, substeps=int(os.environ.get('ARS_PORE_SUBSTEPS', scene.substeps)))
        ctx = RunContext.create(task_id='porous-absorb', candidate_commit='a' * 40, repository=ROOT)
        e = compile_scene(scene, device=os.environ.get('ARS_FBA_TEST_DEVICE','cuda:0'),
                          use_cuda_graph=False, cache=ctx.cache, checkpoints=True)
        self.addCleanup(e.close)
        bath = effect(e, 'porous_absorption')
        pores = bath.pores
        dry = e.model.particle_mass.numpy().sum()
        pin(e)
        for _ in advance(e, DIP):
            pass
        wet = int(pores.stored_nl.sum())
        gain = e.model.particle_mass.numpy().sum() - dry
        self.assertGreater(wet, 0)
        self.assertAlmostEqual(gain, wet*1.e-9, delta=wet*1.e-11)
        goal = Goal.parse(dict(kind='liquid_volume', subject='water', container='@absorbed:sponge',
                               lower=wet*1.e-6-.000001, upper=wet*1.e-6+.000001))
        goal.bind(scene)
        self.assertTrue(GoalEvaluator(goal)(e.snapshot()).success)
        checkpoint = e.capture_checkpoint()
        saved = pores.stored_nl.copy()
        wet_fraction = pores.wet_fraction.copy()
        original = pores.exchange
        min_spacing = np.inf
        max_speed = total_ke = bound_ke = 0.
        mass = bath.lc.entity_kinds[0].density * pores.parcel_nl*1.e-12

        def audited_exchange(nodes, speeds, drops, active, spacing):
            nonlocal min_spacing, max_speed, total_ke, bound_ke
            consumed, released, x, v = original(nodes, speeds, drops, active, spacing)
            if len(released):
                active[consumed] = False
                occupied = np.vstack((drops[active],x))
                nearest = cKDTree(occupied).query(x,k=2)[0][:,1]
                min_spacing = min(min_spacing, nearest.min())
                self.assertGreaterEqual(nearest.min(), spacing)
                # The mean normal speed through a tet's faces cannot exceed its fastest
                # vertex speed relative to its translating centre.
                tv = speeds[pores.tets].astype(np.float64)
                rel = np.linalg.norm(tv-tv.mean(axis=1,keepdims=True),axis=2).max()
                vmax = np.linalg.norm(speeds,axis=1).max()+rel
                ke = .5*mass*np.sum(v*v)
                bound = .5*mass*len(v)*vmax**2
                self.assertLessEqual(ke, bound+1.e-15)
                total_ke += ke
                bound_ke += bound
                max_speed = max(max_speed, np.linalg.norm(v,axis=1).max())
            return consumed, released, x, v

        curve = []
        predicted = []
        with patch.object(pores, 'exchange', audited_exchange):
            for label,last in advance(e, SQUEEZE):
                if last:
                    q = e.state_0.particle_q.numpy()
                    c = q[pores.tets].astype(np.float64)
                    j = np.linalg.det(c[:,1:]-c[:,:1])/pores.rest_det
                    vol = int(pores.stored_nl.sum())
                    self.assertEqual(vol, bath.lc.sink_absorbed_q.numpy()[0])
                    self.assertEqual(vol+bath.lc.rem_q.numpy().sum(), bath.lc.init_vol_q_host.sum())
                    pore_nl = np.maximum(j*pores.rest_nl-pores.solid,0.)
                    predicted.append(np.minimum(saved, wet_fraction*pore_nl).sum()*1.e-6)
                    curve.append((np.average(j,weights=pores.rest_nl), vol, np.ptp(q[:,2])))
        self.assertTrue(wet > curve[0][1] > curve[1][1] > curve[2][1] > 0, curve)
        self.assertLess(curve[2][2], .024*.56)
        self.assertGreater(curve[-1][2], .024*.85)
        self.assertLess(e.model.tet_materials.numpy()[:,0].mean(), bath.dry_material[:,0].mean())
        active = bath.pbf.model.particle_flags.numpy().astype(bool)
        free = bath.states[0].particle_q.numpy()[active]
        inside = (np.abs(free[:,:2]) < [.053,.033]).all(axis=1) & (free[:,2] < .024)
        self.assertGreater(inside.mean(), .99)
        print(f'substeps={scene.substeps} uptake_nl={wet} gain_kg={gain:.9f} curve={curve} '
              f'predicted_retained_ml={predicted} gap_m={min_spacing:.7f} speed_m_s={max_speed:.6f} '
              f'KE_J={total_ke:.8g} bound_J={bound_ke:.8g} in_basin={inside.mean():.6f}')
        e.restore_checkpoint(checkpoint)
        np.testing.assert_array_equal(pores.stored_nl, saved)
        np.testing.assert_array_equal(pores.wet_fraction, wet_fraction)
        for _ in advance(e, SQUEEZE):
            pass
        self.assertEqual(pores.stored_nl.sum(), curve[-1][1])
        e.reset()
        self.assertEqual(pores.stored_nl.sum(), 0)
        np.testing.assert_allclose(e.model.particle_mass.numpy().sum(), dry)

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda_pbf_graph_parity(self):
        scene = load_project(EXAMPLE / 'scene.json')[0]
        ctx = RunContext.create(task_id='porous-graph', candidate_commit='a' * 40, repository=ROOT)
        e_g = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=ctx.cache)
        e_e = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e_g.close)
        self.addCleanup(e_e.close)
        bath_g = effect(e_g, 'porous_absorption')
        bath_e = effect(e_e, 'porous_absorption')
        bath_e._pbf_graphs = False
        e_g.step(20)
        e_e.step(20)
        self.assertIsInstance(bath_g._pbf_graphs, dict)
        self.assertGreater(len(bath_g._pbf_graphs), 0)
        for a, b in ((e_g.state_0.particle_q.numpy(), e_e.state_0.particle_q.numpy()),
                     (bath_g.states[0].particle_q.numpy(), bath_e.states[0].particle_q.numpy())):
            scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
            self.assertLessEqual(float(np.max(np.abs(a - b) / scale)), 1e-6)
        self.assertEqual(int(bath_g.pores.stored_nl.sum()), int(bath_e.pores.stored_nl.sum()))
