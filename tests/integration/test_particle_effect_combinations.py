"""Cross-effect readouts use the same particle state and physical units."""
import json
import os
from dataclasses import replace
from pathlib import Path
from runpy import run_path
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.particles import WaterPhase
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEMOS = Path(__file__).resolve().parents[2] / 'examples/fluids-granular'


class ParticleEffectCombinations(unittest.TestCase):
    def build(self, scene):
        ex = compile_scene(scene, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                           use_cuda_graph=False, checkpoints='boundaries',
                           cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(ex.close)
        return ex

    def test_heated_water_evaporates(self):
        raw = json.loads((DEMOS/'boiling/scene.json').read_text())
        raw['particles'][0]['phase_change']['surface_m_s'] = 0.
        raw['thermal'] = dict(nodes=[dict(name='water', capacity_j_k=.01, initial_k=293.15, power_w=30.)])
        raw['gas'] = json.loads((DEMOS/'gas-lid/scene.json').read_text())['gas']
        ex = self.build(SceneConfig.from_dict(raw))
        ex.step(3)
        snap = ex.snapshot()
        self.assertGreater(snap['temperature_k']['water'], 373.15)
        self.assertGreater(snap['gas']['emitted'], 0)
        self.assertGreater(snap['particle_regions']['water']['volumes_ml']['@evaporated'], 0.)

    def test_contained_volume_with_phase_change(self):
        scene, _ = load_project(DEMOS/'contained-release/scene.json')
        water, = scene.particles
        ex = self.build(replace(scene, particles=(replace(water, phase_change=WaterPhase(0., 0.)),)))
        advance = run_path(str(DEMOS/'contained-release/drive.py'))['advance']
        for _ in range(16):
            advance(ex)
            row = ex.snapshot()['particle_regions']['content']
            if row['active']:
                break
        self.assertGreater(row['active'], 0)
        self.assertEqual(round(row['volumes_ml']['@active'] * 1e6), row['emitter']['emitted_nl'])

    def test_grain_volume_with_evaporating_water(self):
        raw = json.loads((DEMOS/'jet-on-dough/scene.json').read_text())
        raw['particles'][1].update(material='rice', name='rice')
        raw['particles'][0]['phase_change'] = dict(heat_w=0., surface_m_s=0.)
        ex = self.build(SceneConfig.from_dict(raw))
        ex.step()
        row = ex.snapshot()['particle_regions']['rice']
        self.assertGreater(row['active'], 0)
        self.assertAlmostEqual(sum(row['volumes_ml'][k] for k in ('in_flight', 'spilled')),
                               row['active'] * .004**3 * 1e6)

    def test_partial_evaporation_emitter_volume(self):
        raw = json.loads((DEMOS/'jet-on-dough/scene.json').read_text())
        water, _ = raw['particles']
        raw['particles'] = [water]
        water['phase_change'] = dict(heat_w=135.42, temperature_c=100., surface_m_s=0.)
        ex = self.build(SceneConfig.from_dict(raw))
        ex.step()
        row = ex.snapshot()['particle_regions']['water']
        self.assertGreater(row['volumes_ml']['@evaporated'], 0.)
        self.assertEqual(row['emitter']['active_nl'], round(row['emitter']['active_ml'] * 1e6))
