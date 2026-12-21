"""Texture-SDF resource guards on the panda-ring one-way scene, and the typed VBD checkpoint refusal (KG-PHY-009).

The VBD-backed OneWay restore/fault classes (Guards, MixedComponents, the production-capture prewrite check) were
retired with the Newton 1.9 upgrade: VBD checkpoints are rebuilt later on the new cloth stack (checkpoint v3)."""
from pathlib import Path
import unittest
import os
import numpy as np
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.physics.coupling.one_way.texture_sdf_history import TextureSdfHistory
DEVICE=os.environ.get('ARS_TEST_DEVICE','cpu')
GRAPH=os.environ.get('ARS_TEST_GRAPH','0')=='1'
wp.config.enable_cuda=DEVICE!='cpu'
ROOT=Path(os.environ.get('ARS_TEST_REPO',Path(__file__).resolve().parents[2]))
def cache_root():
    return RunContext.create(task_id='one-way-checkpoint-test',
        candidate_commit='a' * 40,repository=ROOT).cache

class ResourceGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c=load_project((ROOT/'examples/soft-goods/panda-ring/source-28.json'))[0]
        cls.e=compile_scene(c,device=DEVICE,use_cuda_graph=GRAPH,cache=cache_root())
        cls.h=TextureSdfHistory(cls.e.model);cls.h.check_live()
        assert cls.e.captured==GRAPH
    @classmethod
    def tearDownClass(cls):cls.e.close()
    def tearDown(self):self.h.check_live()
    def test_texture_samples_changed(self):
        t=self.h.entries[0][0];shape=(t.depth,t.height,t.width)+((t.num_channels,) if t.num_channels>1 else ())
        old=np.empty(shape,dtype=np.dtype(t.dtype.__name__));t.copy_to(old)
        changed=old.copy();changed.flat[0]+=.01;t.copy_from(changed)
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:t.copy_from(old)
    def test_table_metadata_changed(self):
        table=self.h.table;saved=wp.clone(table);old=table.numpy().copy();changed=old.copy();changed['voxel_radius'][0]+=.01;table.assign(changed)
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:wp.copy(table,saved)
    def test_indirection_content_changed(self):
        slots=self.h.entries[0][2];old=slots.numpy().copy();changed=old.copy();changed.flat[0]^=1;slots.assign(changed)
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:slots.assign(old)
    def test_texture_owner_replaced(self):
        owners=self.e.model._texture_sdf_coarse_textures;old=owners[0];owners[0]=owners[1]
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:owners[0]=old
    def test_unknown_texture_field(self):
        t=self.h.entries[0][0];t.extra_state=1
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:del t.extra_state
    def test_sampling_mode_changed(self):
        t=self.h.entries[0][0];old=t._normalized_coords;t._normalized_coords=not old
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:t._normalized_coords=old
    def test_table_handle_changed(self):
        table=self.h.table;saved=wp.clone(table);old=table.numpy().copy();changed=old.copy()
        raw=np.frombuffer(changed['coarse_texture'][0].tobytes(),dtype=np.uint8).copy();raw[0]^=1
        changed['coarse_texture'][0]=np.void(raw.tobytes());table.assign(changed)
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:wp.copy(table,saved)
    def test_descriptor_metadata_changed(self):
        # Warp 1.19 packs address/filter modes into the descriptor's uint32 'metadata' word.
        table=self.h.table;saved=wp.clone(table);changed=table.numpy().copy()
        off=wp.Texture3D._wp_ctype_.metadata.offset
        raw=np.frombuffer(changed['coarse_texture'][0].tobytes(),dtype=np.uint8).copy();raw[off]^=1<<6
        changed['coarse_texture'][0]=np.void(raw.tobytes());table.assign(changed)
        try:
            with self.assertRaises(ValueError):self.h.check_live()
        finally:wp.copy(table,saved)

class VbdRefusal(unittest.TestCase):
    """A one-way scene (VBD soft side) refuses checkpoints with a typed error and builds no partial owner."""
    @classmethod
    def setUpClass(cls):cls.c=load_project((ROOT/'examples/soft-goods/panda-ring/source-28.json'))[0]
    def test_compile_with_checkpoints_refuses(self):
        with self.assertRaisesRegex(ValueError,'VBD particle and rigid checkpoints unsupported on Newton .*KG-PHY-009'):
            compile_scene(self.c,device=DEVICE,use_cuda_graph=GRAPH,cache=cache_root(),checkpoints=True)
    def test_snapshot_request_refuses_and_scene_keeps_running(self):
        e=compile_scene(self.c,device=DEVICE,use_cuda_graph=GRAPH,cache=cache_root())
        try:
            with self.assertRaisesRegex(ValueError,'unsupported on Newton .*KG-PHY-009'):e.scene_snapshots()
            self.assertIsNone(e._checkpoints)
            step=e.step_count;e.step(2);self.assertEqual(e.step_count,step+2)
            self.assertTrue(np.isfinite(e.state_0.particle_q.numpy()).all())
        finally:e.close()

if __name__=='__main__':unittest.main()
