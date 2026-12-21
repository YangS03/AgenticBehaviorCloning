"""Crease-angle render normals (ars.world.assets.geometry.normals, render.scene.display_mesh, Nyx mesh export, importer vn)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from ars.world.assets.geometry.normals import crease_lean, crease_normals, derived_normals
from ars.world.render.scene import display_mesh


def lathe_cup():
    """Closed lathe solid with 90 degree profile corners, vertices shared as a vn-less OBJ loads them."""
    profile = np.array([[0., 0.], [.04, 0.], [.04, .1], [.035, .1], [.035, .01], [0., .01]])
    return trimesh.creation.revolve(profile, sections=48)


class Mesh:
    """Stand-in for newton.Mesh: what display_mesh reads (vertices, flat indices, normals, uvs)."""

    def __init__(self, vertices, faces, normals, uvs=None):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.indices = np.asarray(faces, dtype=np.int32).reshape(-1)
        self.normals = None if normals is None else np.asarray(normals, dtype=np.float32)
        self.uvs = None if uvs is None else np.asarray(uvs, dtype=np.float32)


def shape_of(mesh):
    return [mesh], SimpleNamespace(index=0, type='MESH', scale=[1., 1., 1.])  # (RenderScene.meshes, shape)


def lean_deg(vertices, faces, normals):
    v, f = np.asarray(vertices, np.float64), np.asarray(faces).reshape(-1, 3)
    fn = trimesh.triangles.normals(v[f])[0]
    n = np.asarray(normals, np.float64)[f]
    return np.degrees(np.arccos(np.clip(np.einsum('ij,ikj->ik', fn, n), -1, 1))).mean()


class CreaseNormals(unittest.TestCase):
    def test_box_splits_into_flat_faces(self):
        box = trimesh.creation.box(extents=(1., 2., 3.))
        source, faces, normals = crease_normals(box.vertices, box.faces)
        self.assertEqual(len(source), 24)
        np.testing.assert_allclose(np.abs(normals).max(axis=1), 1.)  # axis-aligned
        np.testing.assert_allclose(trimesh.triangles.normals(box.vertices[source][faces])[0], normals[faces[:, 0]], atol=1e-12)

    def test_lathe_rims_are_crisp_and_walls_smooth(self):
        cup = lathe_cup()
        self.assertGreater(lean_deg(cup.vertices, cup.faces, cup.vertex_normals), 15.)  # what the loader averages
        source, faces, normals = crease_normals(cup.vertices, cup.faces)
        self.assertLess(lean_deg(cup.vertices[source], faces, normals), 4.)
        vertical = np.abs(trimesh.triangles.normals(cup.vertices[source][faces])[0][:, 2]) < 1e-9
        self.assertLess(np.abs(normals[faces[vertical]][..., 2]).max(), 1e-9)  # walls: horizontal, rims split off
        self.assertEqual(len(np.unique(faces)), len(source))

    def test_smooth_meshes_keep_one_vertex_per_position(self):
        for mesh in (trimesh.creation.icosphere(3),
                     trimesh.creation.torus(major_radius=.045, minor_radius=.008, major_sections=48, minor_sections=12)):
            source, _, normals = crease_normals(mesh.vertices, mesh.faces)
            self.assertEqual(len(source), len(mesh.vertices))  # a 12-sided tube (30.06 degree faces) stays smooth
            np.testing.assert_allclose(normals, mesh.vertex_normals[source], atol=1e-6)

    def test_flat_angle_and_position_weld(self):
        box = trimesh.creation.box()
        self.assertEqual(len(crease_normals(box.vertices, box.faces, 0.)[0]), 24)
        sphere = trimesh.creation.icosphere(2)
        soup = sphere.copy()
        soup.unmerge_vertices()  # every corner its own vertex, as an STL or UV seams load
        source, faces, normals = crease_normals(soup.vertices, soup.faces)  # welded by position: smooth
        expected = crease_normals(sphere.vertices, sphere.faces)
        np.testing.assert_allclose(normals[faces], expected[2][expected[1]], atol=1e-12)
        source, faces, normals = crease_normals(soup.vertices, soup.faces, weld=False)  # by index: faceted
        self.assertLess(lean_deg(soup.vertices[source], faces, normals), 1e-6)

    def test_deterministic_and_keeps_given_normals_off_creases(self):
        cup = lathe_cup()
        first = crease_normals(cup.vertices, cup.faces, normals=cup.vertex_normals)
        second = crease_normals(cup.vertices.copy(), cup.faces.copy(), normals=cup.vertex_normals)
        for a, b in zip(first, second):
            self.assertEqual(a.tobytes(), b.tobytes())
        source, _, normals = first
        single = np.bincount(source, minlength=len(cup.vertices)) == 1
        kept = single[source]
        np.testing.assert_array_equal(normals[kept], cup.vertex_normals[source[kept]])


class DerivedNormals(unittest.TestCase):
    def test_loader_means_are_derived(self):
        cup = lathe_cup()
        self.assertEqual(derived_normals(cup.vertices, cup.faces, cup.vertex_normals), 'index')
        self.assertEqual(derived_normals(cup.vertices, cup.faces, None), 'index')
        self.assertTrue(crease_lean(cup.vertices, cup.faces, cup.vertex_normals))

    def test_position_smoothing_is_derived(self):
        cube = trimesh.creation.box()
        cube.unmerge_vertices()  # authored-flat corners, then averaged by position (Newton's glossy path)
        position = np.unique(cube.vertices, axis=0, return_inverse=True)[1].reshape(-1)
        sums = np.zeros((position.max() + 1, 3))
        np.add.at(sums, position, np.repeat(cube.face_normals, 3, axis=0))
        smooth = (sums / np.linalg.norm(sums, axis=1, keepdims=True))[position]
        self.assertEqual(derived_normals(cube.vertices, cube.faces, smooth), 'position')

    def test_authored_normals_are_not_derived(self):
        cup = lathe_cup()
        source, faces, normals = crease_normals(cup.vertices, cup.faces)
        tilt = normals + np.random.default_rng(0).normal(0., .05, normals.shape)  # custom normals
        self.assertIsNone(derived_normals(cup.vertices[source], faces, tilt))
        box = trimesh.creation.box()
        box.unmerge_vertices()
        self.assertFalse(crease_lean(box.vertices, box.faces, np.repeat(box.face_normals, 3, axis=0)))


class DisplayMesh(unittest.TestCase):
    def test_vn_less_mesh_gets_crease_copy_with_uv_map(self):
        cup = lathe_cup()
        uvs = np.random.default_rng(1).random((len(cup.vertices), 2))
        mesh = Mesh(cup.vertices, cup.faces, cup.vertex_normals, uvs)
        meshes, shape = shape_of(mesh)
        vertices, indices, normals, source = display_mesh(meshes, shape)
        self.assertIsNotNone(source)
        self.assertEqual(indices.ndim, 1)
        np.testing.assert_array_equal(vertices, mesh.vertices[source])
        self.assertLess(lean_deg(vertices, indices, normals), 4.)
        self.assertIs(display_mesh(meshes, shape)[0], vertices)  # cached per mesh
        self.assertEqual(len(mesh.vertices), len(cup.vertices))  # the physics mesh is untouched
        from ars.world.render.nyx.renderer import _shape_mesh
        v, i, n, uv = _shape_mesh(meshes, shape, {'projection': 'mesh'})
        self.assertEqual((len(v), len(n), len(uv)), (len(source),) * 3)
        np.testing.assert_allclose(uv, uvs[source].astype(np.float32))
        from ars.world.render.ovrtx.renderer import shape_geometry  # OVRTX draws the same render copy
        p, f, n2, uv2 = shape_geometry(meshes, shape, {})
        np.testing.assert_allclose(p, v)
        np.testing.assert_array_equal(f.reshape(-1), np.asarray(i).reshape(-1))
        np.testing.assert_allclose(n2, n)
        np.testing.assert_allclose(uv2, uv)

    def test_authored_and_crease_free_meshes_come_back_as_loaded(self):
        cup = lathe_cup()
        source, faces, normals = crease_normals(cup.vertices, cup.faces)
        tilt = normals + np.random.default_rng(2).normal(0., .05, normals.shape)
        sphere = trimesh.creation.icosphere(2)
        for vertices, faces_, n in ((cup.vertices[source], faces, tilt), (sphere.vertices, sphere.faces, sphere.vertex_normals)):
            mesh = Mesh(vertices, faces_, n)
            out = display_mesh(*shape_of(mesh))
            self.assertIsNone(out[3])
            self.assertEqual(out[0].tobytes(), mesh.vertices.tobytes())
            self.assertEqual(out[1].tobytes(), mesh.indices.astype(np.uint32).tobytes())
            self.assertEqual(out[2].tobytes(), mesh.normals.tobytes())  # authored normals bit for bit


class ImporterNormals(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, True)

    def test_mesh_without_normals_gets_crease_vn(self):
        from ars.world.assets.build.gltf_import import import_asset
        src = self.tmp / 'cup.stl'
        lathe_cup().export(src)
        report = import_asset(src, self.tmp / 'out', name='cup')
        self.assertEqual(report['materials'][0]['normals'], 'crease')
        lines = (self.tmp / 'out/cup/meshes/cup_0_default.obj').read_text().splitlines()
        v = np.array([[float(x) for x in l.split()[1:]] for l in lines if l.startswith('v ')])
        n = np.array([[float(x) for x in l.split()[1:]] for l in lines if l.startswith('vn ')])
        f = np.array([[int(c.split('//')[0]) - 1 for c in l.split()[1:]] for l in lines if l.startswith('f ')])
        self.assertEqual(len(v), len(n))
        self.assertTrue(all('//' in l for l in lines if l.startswith('f ')))
        self.assertLess(lean_deg(v, f, n), 4.)


if __name__ == '__main__':
    unittest.main()
