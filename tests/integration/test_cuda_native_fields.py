"""Exercise actual nonempty robot state through the public CUDA checkpoint path."""
from pathlib import Path
import os
import unittest
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.physics.backends.mujoco.cuda_codec import INTEGRATION_FIELDS, CONTINUATION_FIELDS

ROOT = Path(__file__).resolve().parents[2]
OBSERVATIONS = []


class NativeFields(unittest.TestCase):
    def check_robot(self, name):
        import warp as wp
        device = os.environ.get('ARS_CHECKPOINT_DEVICE', 'cuda:0')
        if not wp.get_device(device).is_cuda:
            self.skipTest('CUDA native checkpoint fields require a CUDA device')
        graph = os.environ.get('ARS_CHECKPOINT_GRAPH') == '1'
        root = Path(os.environ['ARS_TEST_TMP'])
        ctx = RunContext.create(task_id='native-fields-'+name,
            candidate_commit='a' * 40,
            root=root/'runs', cache=Path(os.environ.get('ARS_CACHE_ROOT',str(root/'cache'))), repository=ROOT)
        config = load_project(ROOT/'examples/mobile-robots/multi_robots/scenes'/f'{name}.json')[0]
        e = compile_scene(config, device=device, use_cuda_graph=graph, cache=ctx.cache, checkpoints=True)
        row = dict(case=name, device=str(e.model.device), requested_graph=graph,
                   config_sha256=config.sha256, fields=[], status='RUNNING')
        OBSERVATIONS.append(row)
        try:
            self.assertTrue(e.model.device.is_cuda)
            self.assertEqual(e.captured, graph)
            e.step(20)
            self.assertEqual(e.steps_replayed if graph else e.steps_eager, 20)
            point = e.capture_checkpoint()
            native = e._checkpoints.mujoco.warp
            signature = native._signature()
            live_signature = e._checkpoints._address_signature()
            for name in INTEGRATION_FIELDS + CONTINUATION_FIELDS:
                value = getattr(e.solver.mjw_data, name)
                original = value.numpy().copy()
                field = dict(name=name, shape=list(original.shape), dtype=str(original.dtype),
                             size=original.size, original_nonzero=int(np.count_nonzero(original)))
                row['fields'].append(field)
                if not original.size:
                    field['status'] = 'EMPTY_NOT_EXERCISED'
                    continue
                changed = original.copy()
                changed.flat[0] = not bool(changed.flat[0]) if original.dtype.kind == 'b' else changed.flat[0]+.125
                value.assign(changed)
                self.assertNotEqual(value.numpy().tobytes(), original.tobytes(), name)
                e.restore_checkpoint(point)
                self.assertEqual(value.numpy().tobytes(), original.tobytes(), name)
                self.assertEqual(e.capture_checkpoint(), point, name)
                self.assertEqual(native._signature(), signature, name)
                self.assertEqual(e._checkpoints._address_signature(), live_signature, name)
                self.assertEqual(e.step_count, point.step)
                self.assertEqual(e.captured, graph)
                field['status'] = 'PASS'
            exercised = {f['name'] for f in row['fields'] if f['status'] == 'PASS'}
            self.assertTrue({'ctrl','eq_active','mocap_pos','mocap_quat','cvel','cdof_dot'} <= exercised)
            row.update(status='PASS', actual_graph=e.captured, replays=e.steps_replayed,
                       step=e.step_count, generation=e.generation)
        finally:
            e.close()

    def test_panda(self):self.check_robot('franka-panda')
    def test_xarm7(self):self.check_robot('ufactory-xarm7')
    def test_wxai(self):self.check_robot('trossen-wxai-biarm')
