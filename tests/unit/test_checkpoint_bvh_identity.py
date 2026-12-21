"""Portable BVH membership must not weaken immutable local mapping checks."""
import os
from types import SimpleNamespace
import unittest
import numpy as np
import warp as wp
from ars.base.sim.checkpoint.composer import _model_digest


class BvhIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device=os.environ.get('ARS_TEST_DEVICE','cpu')
        wp.config.enable_cuda=cls.device!='cpu'

    def model(self, values=(0,2,4), count=3, shape_count=6):
        return SimpleNamespace(shape_count=shape_count,bvh_shape_count_enabled=count,
            bvh_shape_enabled=wp.array(np.asarray(values,dtype=np.uint32),dtype=wp.uint32,device=self.device))

    def test_permuted_members_have_portable_identity_and_distinct_local_identity(self):
        left,right=self.model(),self.model((4,0,2))
        self.assertNotEqual(_model_digest(left),_model_digest(right))
        self.assertEqual(_model_digest(left,portable_bvh=True),_model_digest(right,portable_bvh=True))

    def test_membership_changes_remain_incompatible(self):
        self.assertNotEqual(_model_digest(self.model(),portable_bvh=True),_model_digest(self.model((0,2,5)),portable_bvh=True))

    def test_live_reordering_changes_local_digest(self):
        model=self.model();before=_model_digest(model)
        model.bvh_shape_enabled.assign(np.asarray([4,2,0],dtype=np.uint32))
        self.assertNotEqual(before,_model_digest(model))

    def test_duplicate_or_out_of_range_mapping_rejected(self):
        for values in ((0,0,2),(0,2,6)):
            for portable in (False,True):
                with self.assertRaisesRegex(ValueError,'BVH shape mapping'):
                    _model_digest(self.model(values),portable_bvh=portable)

    def test_invalid_initialized_count_rejected(self):
        for count in (-1,4):
            with self.assertRaisesRegex(ValueError,'BVH shape count'):_model_digest(self.model(count=count),portable_bvh=True)

    def test_only_initialized_prefix_is_portable_content(self):
        left,right=self.model((0,2,4,0xffffffff)),self.model((4,0,2,8))
        self.assertEqual(_model_digest(left,portable_bvh=True),_model_digest(right,portable_bvh=True))


if __name__=='__main__':unittest.main()
