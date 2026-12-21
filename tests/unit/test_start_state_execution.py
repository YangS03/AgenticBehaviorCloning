"""compile_scene(warmup=False): the start-state execution of renders and inspection equals a warmed one's start state."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class StartStateExecutionTest(unittest.TestCase):
    def compile(self, name, **kwargs):
        from ars.base.project.loading import load_project
        from ars.base.records.artifacts import RunContext
        from ars.world.scene.compiler import compile_scene
        tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, tmp, True)
        ctx = RunContext.create(task_id='start-state', candidate_commit='0' * 40, root=tmp / 'runs', cache=tmp / 'cache')
        config = load_project(ROOT / 'tests/fixtures' / name)[0]
        execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache, **kwargs)
        self.addCleanup(execution.close)
        return execution

    def test_same_start_state(self):
        """Free bodies and a robot (forward kinematics of its initial joints): snapshot and render description match."""
        from ars.world.render.scene import render_scene
        for name in ('drop.json', 'franka-panda.json'):
            with self.subTest(scene=name):
                warmed, cold = self.compile(name), self.compile(name, warmup=False)
                a, b = warmed.snapshot(), cold.snapshot()
                self.assertEqual(a['body_names'], b['body_names'])
                for key in ('body_q', 'joint_q'):
                    if key in a:
                        np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]), err_msg=key)
                self.assertEqual(render_scene(warmed).body_labels, render_scene(cold).body_labels)

    def test_refused_where_a_step_or_world_copy_needs_it(self):
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        config = load_project(ROOT / 'tests/fixtures/drop.json')[0]
        for flags in (dict(num_worlds=2), dict(checkpoints=True), dict(use_cuda_graph=True)):
            with self.subTest(**flags), self.assertRaises(ValueError):
                compile_scene(config, device='cpu', cache=Path(tempfile.gettempdir()), warmup=False,
                              **{'use_cuda_graph': False, **flags})


if __name__ == '__main__':
    unittest.main()
