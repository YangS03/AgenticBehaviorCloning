"""The public rigid-contact sample across a fracture rebuild."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.scene.config import SolverOptions
from ars.base.project.loading import load_project
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2] / 'examples/articulated/special-objects/brittle-egg/scene.json'


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'CUDA graph')
class FractureGraphSample(unittest.TestCase):
    def test_rebuild_sample_matches_eager(self):
        scene = load_project(SCENE)[0]
        egg = replace(scene.cuttables[0], position=(0., 0., .37),
                      fracture=replace(scene.cuttables[0].fracture, max_fragments=9))
        scene = replace(scene, cuttables=(egg,), solver_options=SolverOptions(deterministic='run_to_run'))
        samples = []
        with tempfile.TemporaryDirectory() as tmp:
            for graph in (False, True):
                ex = compile_scene(scene, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=graph,
                                   cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp)))
                try:
                    for _ in range(40):
                        ex.step()
                        if ex.revision:
                            break
                    self.assertEqual(ex.revision, 1)
                    with ex.read_state() as state:
                        samples.append(read_contact_forces(ex, state, max_contacts=4096))
                finally:
                    ex.close()
        self.assertTrue(samples[0]['sample_valid'])
        self.assertEqual(samples[0], samples[1])
