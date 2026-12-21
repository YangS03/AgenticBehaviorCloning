"""Cloth drawn with thickness: shell topology, texture layout of the flattened rest surface, shell vertices."""
import unittest

import numpy as np

from ars.world.assets.shapes.shell import flat_layout


def strip(n=4, bend=True):
    """A 2 x n quad strip, bent into a quarter cylinder (developable) or flat."""
    s = np.linspace(0., .03, n+1)
    across = np.stack([.02*np.sin(s/.02), np.zeros_like(s), .02*(1-np.cos(s/.02))], 1) if bend else np.stack([s, 0*s, 0*s], 1)
    vertices = np.concatenate([across, across+[0., .01, 0.]])
    faces = [[i, i+1, n+2+i] for i in range(n)]+[[i, n+2+i, n+1+i] for i in range(n)]
    return vertices, np.array(faces)


def edges(faces):
    return np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)


class FlatLayout(unittest.TestCase):
    def test_bent_sheet_unfolds_with_its_edge_lengths(self):
        vertices, faces = strip()
        uv = flat_layout(vertices, faces)
        e = edges(faces)
        np.testing.assert_allclose(np.linalg.norm(np.diff(uv[e], axis=1)[:, 0], axis=1),
                                   np.linalg.norm(np.diff(vertices[e], axis=1)[:, 0], axis=1), atol=1e-12)

    def test_layout_keeps_winding(self):
        vertices, faces = strip(bend=False)
        uv = flat_layout(vertices, faces)
        a, b, c = (uv[faces[:, k]] for k in range(3))
        area = (b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]
        self.assertTrue((area > 0).all() or (area < 0).all())


class Shell(unittest.TestCase):
    def test_topology_and_offset(self):
        import warp as wp
        from ars.world.render.deformables.cloth_shell import ShellWriter, shell_topology
        vertices, faces = strip(bend=False)
        n = len(vertices)
        triangles = shell_topology(faces, n)
        boundary = 2*4+2  # quad strip outline edges
        self.assertEqual(len(triangles), 2*len(faces)+2*boundary)
        np.testing.assert_array_equal(triangles[len(faces):2*len(faces)], faces[:, ::-1]+n)
        q = wp.array(vertices, dtype=wp.vec3, device='cpu')
        out = wp.zeros(2*n, dtype=wp.vec3, device='cpu')
        ShellWriter([("towel", 0, n, faces, None)], {'towel': .002}, 'cpu').write(q, out)
        drawn = out.numpy()
        np.testing.assert_allclose(np.abs(drawn[:n, 2]-vertices[:, 2]), .002, atol=1e-7)
        np.testing.assert_allclose(drawn[:n]+drawn[n:], 2*vertices, atol=1e-7)  # +-half about the mid-surface



    def test_vertex_normals_are_unit_area_weighted_averages(self):
        import warp as wp
        from ars.world.render.deformables.cloth_shell import vertex_normals
        vertices, faces = strip(bend=True)
        q = wp.array(vertices, dtype=wp.vec3, device='cpu')
        normals = wp.zeros(len(vertices), dtype=wp.vec3, device='cpu')
        vertex_normals(q, wp.array(np.asarray(faces, dtype=np.int32), dtype=wp.int32, device='cpu'), normals)
        tri = vertices[faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        expected = np.zeros_like(vertices)
        np.add.at(expected, faces.reshape(-1), np.repeat(fn, 3, axis=0))
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(normals.numpy(), expected, atol=1e-5)

    def test_loop_subdivision_and_subdivided_shell_writer(self):
        import warp as wp
        from ars.world.render.deformables.cloth_shell import ShellWriter, loop_subdivision, subdivided_shell

        vertices, faces = strip(bend=True)
        uv = flat_layout(vertices, faces)
        n = len(vertices)
        ptr, col, wt, sub_faces, sub_uv = loop_subdivision(faces, n, uv)
        self.assertEqual(len(sub_faces), 4 * len(faces))
        n_sub = len(ptr) - 1
        self.assertEqual(sub_uv.shape, (n_sub, 2))
        # Sharp 90-degree corners of the rectangular strip stay pinned in the Loop stencil.
        for corner in (0, 4, 5, 9):
            self.assertEqual(col[ptr[corner]:ptr[corner + 1]].tolist(), [corner])
            np.testing.assert_allclose(wt[ptr[corner]:ptr[corner + 1]], [1.])

        _, _, mid_n, shell_tris, _ = subdivided_shell(faces, n, uv, subdivisions=1)
        self.assertEqual(mid_n, n_sub)
        self.assertEqual(int(shell_tris.max()), 2 * mid_n - 1)
        q = wp.array(vertices, dtype=wp.vec3, device='cpu')
        out = wp.zeros(2 * mid_n, dtype=wp.vec3, device='cpu')
        ShellWriter([('towel', 0, n, faces, None)], {'towel': (.002, uv)}, 'cpu', subdivisions=1).write(q, out)
        drawn = out.numpy()
        # Top and bottom surfaces remain offset by 2*half along the smooth subdivided mid-surface normal.
        sep = np.linalg.norm(drawn[:mid_n] - drawn[mid_n:], axis=1)
        np.testing.assert_allclose(sep, .004, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
