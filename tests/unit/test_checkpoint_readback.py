"""Fresh array readback, bounded batching and failure completion contracts."""
import gc
import os
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from ars.base.sim import readback


class CheckpointReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        wp.config.enable_cuda = cls.device != 'cpu'

    def same(self, sources):
        expected = [value.numpy().copy() for value in sources]
        actual = list(readback.host_readbacks(sources))
        self.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected, strict=True):
            self.assertEqual((left.shape, left.dtype.str, left.tobytes()),
                             (right.shape, right.dtype.str, right.tobytes()))
        return actual

    def test_scalar_vector_matrix_and_empty(self):
        self.same([wp.array(np.arange(12,dtype=np.float32).reshape(3,4),device=self.device),
                   wp.array(np.arange(12,dtype=np.float32).reshape(4,3),dtype=wp.vec3,device=self.device),
                   wp.array(np.arange(18,dtype=np.float32).reshape(2,3,3),dtype=wp.mat33,device=self.device),
                   wp.array(np.arange(5,dtype=np.int32),dtype=wp.int32,device=self.device),
                   wp.empty(0,dtype=wp.float64,device=self.device)])

    def test_noncontiguous_view(self):
        source=wp.array(np.arange(48,dtype=np.float32).reshape(6,8),device=self.device)
        view=source[::2,::2]
        self.assertFalse(view.is_contiguous)
        self.same([view])

    def test_new_contents_are_not_cached(self):
        source=wp.zeros(16,dtype=wp.float32,device=self.device)
        self.same([source])
        source.fill_(7)
        actual=self.same([source])[0]
        np.testing.assert_array_equal(actual,np.full(16,7,dtype=np.float32))

    def test_batch_bound_and_large_field_fallback(self):
        sources=[wp.zeros(n,dtype=wp.float32,device=self.device) for n in (8,8,8,33,8)]
        sizes=[];original=readback._batch
        def tracked(values):
            sizes.append(sum(v.size*wp.types.type_size_in_bytes(v.dtype) for v in values))
            return original(values)
        with patch.object(readback,'_MAX_BATCH_BYTES',64),patch.object(readback,'_batch',tracked):
            self.same(sources)
        self.assertEqual(sizes,[64,32,32])

    def test_empty_input(self):
        self.assertEqual(list(readback.host_readbacks([])),[])

    def test_wrong_type_is_rejected(self):
        with self.assertRaisesRegex(TypeError,'Warp arrays'):
            list(readback.host_readbacks([np.zeros(2)]))

    def test_returned_storage_survives_collection(self):
        source=wp.array(np.arange(128,dtype=np.float32),device=self.device)
        values=self.same([source]);gc.collect()
        temporary=[wp.zeros(128,dtype=wp.float32,device='cpu',pinned=self.device!='cpu') for _ in range(8)]
        np.testing.assert_array_equal(values[0],np.arange(128,dtype=np.float32))
        self.assertEqual(len(temporary),8)

    def test_other_stream_writes_are_visible(self):
        if self.device=='cpu':self.skipTest('requires actual CUDA streams')
        source=wp.zeros(32,dtype=wp.float32,device=self.device)
        producer=wp.Stream(self.device);consumer=wp.Stream(self.device)
        with wp.ScopedStream(producer):source.fill_(13)
        with wp.ScopedStream(consumer):actual=list(readback.host_readbacks([source]))[0]
        np.testing.assert_array_equal(actual,np.full(32,13,dtype=np.float32))

    def test_copy_failure_waits_for_submitted_reads(self):
        if self.device=='cpu':self.skipTest('requires actual CUDA copies')
        sources=[wp.zeros(32,dtype=wp.float32,device=self.device) for _ in range(3)]
        copy=wp.copy;sync=wp.synchronize_device;calls=[]
        def failing(destination,source,*args,**kwargs):
            copy(destination,source,*args,**kwargs)
            calls.append(source)
            if len(calls)==2:raise RuntimeError('injected readback copy failure')
        with patch.object(wp,'copy',side_effect=failing),patch.object(wp,'synchronize_device',wraps=sync) as barrier:
            with self.assertRaisesRegex(RuntimeError,'injected readback copy failure'):
                list(readback.host_readbacks(sources))
            self.assertGreaterEqual(barrier.call_count,2)
        self.same(sources)


if __name__=='__main__':unittest.main()
