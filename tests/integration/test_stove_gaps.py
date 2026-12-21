"""Stove showcase regressions for boiling, release, MPM boundaries and tree discovery."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from ars.base.contracts.scene.behavior import ObjectBehavior, Script
from ars.base.project.loading import load_project
from ars.base.tasks.definition import load_task
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / 'examples/fluids-granular'


class StoveGaps(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def build(self, config):
        execution = compile_scene(config, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                                  use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(execution.close)
        return execution

    def test_evaporated_goal(self):
        scene = DEMOS / 'boiling/scene.json'
        goal = dict(kind='liquid_volume', subject='water', container='@evaporated', lower=1., upper=6.)
        path = self.tmp / 'task.json'
        path.write_text(json.dumps(dict(schema='ars.task.v1', name='boil', scene=str(scene),
                                        scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
                                        goal=goal, max_steps=60, instructions=['Boil water.'])))
        self.assertEqual(load_task(path).goal.to_dict(), goal)

    def test_release_from_behavior_with_mpm(self):
        scene, _ = load_project(DEMOS / 'contained-release/scene.json')
        other, _ = load_project(DEMOS / 'jet-on-dough/scene.json')
        script = self.tmp / 'behavior.py'
        script.write_text("API_VERSION = 1\ndef step(ctx):\n    if ctx.q('rig/slide') > .052:\n"
                          "        ctx.open_release('content')\n")
        behavior = ObjectBehavior(script=Script(str(script), hashlib.sha256(script.read_bytes()).hexdigest()))
        dough = other.particles[1]
        dough = replace(dough, fill=replace(dough.fill, region=((.1, 0., .15), (.124, .024, .174))))
        ex = self.build(replace(scene, particles=scene.particles + (dough,), behavior=behavior))
        self.assertEqual(ex.solver.pbf.measures.emitters['content'].emitted_count(), 0)
        ex.robots.set_actuator_controls('rig', {'open_gate': .075})
        ex.step(16)
        row = ex.snapshot()['particle_regions']['content']
        self.assertEqual(row['emitter']['emitted_nl'], 12345678)

    def test_mpm_ellipsoid_contact(self):
        rig = self.tmp / 'rig'
        shutil.copytree(DEMOS / 'contained-release', rig)
        xml = rig / 'rig/model.xml'
        xml.write_text(xml.read_text().replace('name="tray" size=".16 .10 .005"',
                                               'name="tray" type="ellipsoid" size=".16 .10 .04"'))
        scene, _ = load_project(rig / 'scene.json')
        other, _ = load_project(DEMOS / 'jet-on-dough/scene.json')
        dough = other.particles[1]
        fill = replace(dough.fill, region=((.052, -.012, .050), (.076, .012, .074)))
        ex = self.build(replace(scene, particles=(replace(dough, fill=fill),)))
        initial_floor = ex.state_0.particle_q.numpy()[:, 2].min()
        ex.step(12)
        z = ex.state_0.particle_q.numpy()[:, 2]
        self.assertGreater(z.min(), .025)
        self.assertLess(z.min(), initial_floor - dough.spacing_m)

    def test_fracture_boundaries(self):
        path = ROOT / 'content/capabilities/tree/3.5.4.jsonl'
        node = json.loads(path.read_text(encoding='utf-8').splitlines()[0])
        boundaries = {r['to'] for r in node['relations'] if r['type'] == 'boundary'}
        self.assertLessEqual({'3.2.2.6', '3.5.3'}, boundaries)
