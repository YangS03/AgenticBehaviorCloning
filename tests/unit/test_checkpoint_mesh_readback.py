"""Fixed geometry remains content-addressed and fresh after batched reads."""
import os
from types import SimpleNamespace
import unittest

import numpy as np
import warp as wp
from ars.base.sim.checkpoint.composer import _model_digest


class MeshReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        wp.config.enable_cuda = cls.device != 'cpu'

    def model(self):
        sources, meshes = [], []
        for offset in (0., 2.):
            vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9]], dtype=np.float32) + offset
            indices = np.array([0, 1, 2], dtype=np.int32)
            meshes.append(wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=self.device),
                                  indices=wp.array(indices, device=self.device)))
            sources.append(SimpleNamespace(vertices=vertices, indices=indices, sdf=None))
        return SimpleNamespace(shape_count=4,
            shape_source_ptr=wp.array([meshes[0].id, 0, meshes[1].id, meshes[0].id], dtype=wp.uint64, device=self.device),
            shape_source=[sources[0], None, sources[1], sources[0]], _mesh_keep_alive=meshes)

    def test_independent_handles_same_geometry(self):
        left, right = self.model(), self.model()
        self.assertNotEqual(left._mesh_keep_alive[0].id, right._mesh_keep_alive[0].id)
        self.assertEqual(_model_digest(left), _model_digest(right))

    def test_zero_handle_has_no_geometry_consumer(self):
        model = self.model()
        before = _model_digest(model)
        model.shape_source[1] = object()
        self.assertEqual(_model_digest(model), before)

    def test_unused_actual_vertex_still_changes_complete_digest(self):
        model = self.model()
        before = _model_digest(model)
        mesh = model._mesh_keep_alive[1]
        points = mesh.points.numpy().copy()
        points[3, 0] += .25
        mesh.points.assign(points)
        self.assertNotEqual(_model_digest(model), before)

    def test_used_actual_vertex_must_match_source(self):
        model = self.model()
        mesh = model._mesh_keep_alive[0]
        points = mesh.points.numpy().copy()
        points[0, 0] += .25
        mesh.points.assign(points)
        with self.assertRaisesRegex(ValueError, 'source differs'):
            _model_digest(model)

    def test_unknown_handle_rejected(self):
        model = self.model()
        values = model.shape_source_ptr.numpy().copy()
        values[2] = 1
        model.shape_source_ptr.assign(values)
        with self.assertRaisesRegex(ValueError, 'does not resolve'):
            _model_digest(model)

    def test_missing_or_unsupported_source_rejected(self):
        for replacement in (None, SimpleNamespace(vertices=[], sdf=object())):
            model = self.model()
            model.shape_source[2] = replacement
            with self.assertRaisesRegex(ValueError, 'unadapted geometry'):
                _model_digest(model)


if __name__ == '__main__':
    unittest.main()
