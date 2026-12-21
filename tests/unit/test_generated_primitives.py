"""Generated primitives (ars.world.assets.shapes.primitives, packed by ars.world.assets.build.pack.primitives): closed meshes, mass properties
against closed-form solids, convex pieces that cover the visual, and the packed MJCF (mass, inertia, visual twins)."""
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from ars.world.assets.build.pack import PackError, build
from ars.world.assets.shapes.primitives import SHAPES, ShapeError, shape

# One example per kind (metres), cup-, ring- and toy-sized.
PARAMS = {
    'cone': dict(radius=.04, height=.08),
    'frustum': dict(radius_bottom=.04, radius_top=.025, height=.07),
    'hemisphere': dict(radius=.04),
    'wedge': dict(half_extents=[.05, .03, .025]),
    'rounded_box': dict(half_extents=[.04, .03, .02], radius=.008),
    'prism': dict(sides=6, radius=.035, height=.06),
    'torus': dict(radius=.05, tube_radius=.015),
    'tube': dict(radius=.04, inner_radius=.034, height=.05),
    'cup': dict(radius=.04, height=.09, wall=.004, bottom=.006),
}
VOLUME_RTOL = .02    # tessellation: 48 facets around the axis, 24 around a torus tube, 4 per rounded edge
INERTIA_RTOL = .03   # of the largest principal moment


def _cylinder(m, ro, ri, h):
    """(Ixx, Izz) of a hollow cylinder about its centre."""
    return m * (3 * (ro * ro + ri * ri) + h * h) / 12, m * (ro * ro + ri * ri) / 2


def _revolution(rho, z0, z1, n=40):
    """Volume, centroid z and (Ixx, Izz) about the centroid of a solid disc stack of radius rho(z) on [z0, z1]
    (Gauss-Legendre, exact for polynomial rho**2 up to high degree)."""
    x, w = np.polynomial.legendre.leggauss(n)
    z = (z1 - z0) / 2 * x + (z1 + z0) / 2
    w = w * (z1 - z0) / 2
    r2 = rho(z) ** 2
    volume = float(np.sum(w * math.pi * r2))
    zc = float(np.sum(w * math.pi * r2 * z)) / volume
    izz = float(np.sum(w * math.pi * r2 * r2 / 2))
    ixx = float(np.sum(w * (math.pi * r2 * r2 / 4 + math.pi * r2 * (z - zc) ** 2)))
    return volume, zc, ixx, izz


def analytic(kind, p):
    """(volume, centroid [3], inertia tensor about the centroid per unit density [3x3]) of the exact solid."""
    if kind == 'cone':
        a, h = p['radius'], p['height']
        v = math.pi * a * a * h / 3
        return v, [0, 0, -h / 4], np.diag([v * (3 * a * a / 20 + 3 * h * h / 80)] * 2 + [v * .3 * a * a])
    if kind == 'frustum':
        rb, rt, h = p['radius_bottom'], p['radius_top'], p['height']
        v, zc, ixx, izz = _revolution(lambda z: rb + (rt - rb) * (z + h / 2) / h, -h / 2, h / 2)
        return v, [0, 0, zc], np.diag([ixx, ixx, izz])
    if kind == 'hemisphere':
        r = p['radius']
        v = 2 * math.pi * r ** 3 / 3
        return v, [0, 0, -r / 8], np.diag([v * 83 / 320 * r * r] * 2 + [v * .4 * r * r])
    if kind == 'wedge':
        hx, hy, hz = p['half_extents']
        corners = np.array([(-hx, -hz), (hx, -hz), (hx, hz)])
        centre = corners.mean(0)
        d = corners - centre
        v = 2 * hx * 2 * hz / 2 * 2 * hy
        sxx, szz, sxz, syy = (v / 12 * np.sum(d[:, 0] ** 2), v / 12 * np.sum(d[:, 1] ** 2),
                              v / 12 * np.sum(d[:, 0] * d[:, 1]), v * (2 * hy) ** 2 / 12)
        return v, [centre[0], 0, centre[1]], np.array([[syy + szz, 0, -sxz], [0, sxx + szz, 0], [-sxz, 0, sxx + syy]])
    if kind == 'rounded_box':  # exact volume; inertia by integration over a fine grid of the exact inside test
        h, r = np.array(p['half_extents']), p['radius']
        a, b, c = 2 * (h - r)
        v = a * b * c + 2 * r * (a * b + b * c + c * a) + math.pi * r * r * (a + b + c) + 4 * math.pi * r ** 3 / 3
        axes = [np.linspace(-e, e, 121)[:-1] + e / 120 for e in h]
        x, y, z = np.meshgrid(*axes, indexing='ij')
        q = np.stack([x, y, z], -1).reshape(-1, 3)
        q = q[np.linalg.norm(np.maximum(np.abs(q) - (h - r), 0), axis=1) <= r]
        cell = np.prod(2 * h / 120)
        second = cell * q.T @ q
        return v, [0, 0, 0], np.trace(second) * np.eye(3) - second
    if kind == 'prism':
        n, r, h = p['sides'], p['radius'], p['height']
        v = n / 2 * r * r * math.sin(2 * math.pi / n) * h
        izz = v * r * r / 6 * (1 + 2 * math.cos(math.pi / n) ** 2)
        return v, [0, 0, 0], np.diag([izz / 2 + v * h * h / 12] * 2 + [izz])
    if kind == 'torus':
        big, small = p['radius'], p['tube_radius']
        v = 2 * math.pi ** 2 * big * small * small
        return v, [0, 0, 0], np.diag([v * (big * big / 2 + 5 * small * small / 8)] * 2 + [v * (big * big + .75 * small * small)])
    if kind == 'tube':
        ro, ri, h = p['radius'], p['inner_radius'], p['height']
        v = math.pi * h * (ro * ro - ri * ri)
        ixx, izz = _cylinder(v, ro, ri, h)
        return v, [0, 0, 0], np.diag([ixx, ixx, izz])
    # cup: bottom disc + wall annulus, parallel axis to the common centroid
    ro, h, wall, b = p['radius'], p['height'], p['wall'], p['bottom']
    ri, hw = ro - wall, h - b
    parts = [(math.pi * ro * ro * b, -h / 2 + b / 2, *_cylinder(math.pi * ro * ro * b, ro, 0, b)),
             (math.pi * (ro * ro - ri * ri) * hw, h / 2 - hw / 2, *_cylinder(math.pi * (ro * ro - ri * ri) * hw, ro, ri, hw))]
    v = sum(m for m, *_ in parts)
    zc = sum(m * z for m, z, *_ in parts) / v
    ixx = sum(i + m * (z - zc) ** 2 for m, z, i, _ in parts)
    return v, [0, 0, zc], np.diag([ixx, ixx, sum(i for *_, i in parts)])


def inside_exact(kind, p, q, shrink=0.):
    """Points q [n, 3] strictly inside the exact non-convex solid shrunk by `shrink` metres."""
    r, z = np.hypot(q[:, 0], q[:, 1]), q[:, 2]
    if kind == 'torus':
        return np.hypot(r - p['radius'], z) < p['tube_radius'] - shrink
    if kind == 'tube':
        return (r > p['inner_radius'] + shrink) & (r < p['radius'] - shrink) & (np.abs(z) < p['height'] / 2 - shrink)
    ro, h, wall, b = p['radius'], p['height'], p['wall'], p['bottom']
    solid = (r < ro - shrink) & (np.abs(z) < h / 2 - shrink)
    return solid & ~((r < ro - wall + shrink) & (z > b - h / 2 - shrink))  # shrinking the solid grows the cavity


def in_pieces(pieces, q, tol=1e-9):
    hit = np.zeros(len(q), bool)
    for piece in pieces:
        normals, offsets = piece.face_normals, np.einsum('ij,ij->i', piece.face_normals, piece.triangles[:, 0])
        hit |= np.all(q @ normals.T <= offsets + tol, axis=1)
    return hit


def principal(tensor):
    return np.sort(np.linalg.eigvalsh(tensor))


class GeneratedShapes(unittest.TestCase):
    def test_every_kind_has_an_example(self):
        self.assertEqual(set(PARAMS), set(SHAPES))

    def test_closed_meshes_and_mass_properties(self):
        for kind, p in PARAMS.items():
            with self.subTest(kind):
                s = shape(kind, p)
                mesh = s.visual
                self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0)
                volume, centre, inertia = analytic(kind, p)
                self.assertAlmostEqual(mesh.volume / volume, 1, delta=VOLUME_RTOL)
                np.testing.assert_allclose(mesh.center_mass, centre, atol=1e-3 * max(mesh.extents))
                got = mesh.moment_inertia / mesh.volume * volume  # per unit density, scaled to the exact volume
                np.testing.assert_allclose(got, inertia, atol=INERTIA_RTOL * principal(inertia)[-1])
                np.testing.assert_allclose(mesh.bounds.mean(0), 0, atol=1e-9)  # the six-sided prism too

    def test_convex_shapes_are_one_piece(self):
        for kind, p in PARAMS.items():
            s = shape(kind, p)
            with self.subTest(kind):
                self.assertEqual(s.convex, SHAPES[kind][2])
                if s.convex:
                    self.assertEqual(len(s.pieces), 1)
                    self.assertAlmostEqual(s.visual.convex_hull.volume, s.visual.volume, delta=1e-9)

    def test_pieces_cover_the_solid_with_a_thin_inner_fill(self):
        rng = np.random.default_rng(0)
        for kind in ('torus', 'tube', 'cup'):
            p = PARAMS[kind]
            with self.subTest(kind):
                s = shape(kind, p)
                self.assertTrue(all(len(piece.faces) and piece.is_convex for piece in s.pieces))
                lo, hi = s.visual.bounds
                q = rng.uniform(lo, hi, (40000, 3))
                hit = in_pieces(s.pieces, q)
                # Inside the exact solid less the facet sag of the visual: every point is in a piece.
                sag = max(p.get('radius', 0), p.get('tube_radius', 0)) * (1 - math.cos(math.pi / 24))
                inner = inside_exact(kind, p, q, shrink=sag)
                self.assertTrue(hit[inner].all(), f'{np.count_nonzero(inner & ~hit)} points of the solid outside the pieces')
                # Outside the solid grown by the allowed inner fill: no piece reaches there.
                thickness = 2 * p['tube_radius'] if kind == 'torus' else p.get('wall', p['radius'] - p.get('inner_radius', 0))
                outer = ~inside_exact(kind, p, q, shrink=-.15 * thickness - 1e-4)
                self.assertFalse((hit & outer).any(), f'{np.count_nonzero(hit & outer)} piece points beyond the fill bound')
                ratio = sum(piece.volume for piece in s.pieces) / s.visual.volume
                self.assertTrue(1 <= ratio < 1.12, ratio)

    def test_piece_count_follows_the_wall(self):
        thin = shape('cup', dict(radius=.04, height=.09, wall=.002, bottom=.006))
        thick = shape('cup', dict(radius=.04, height=.09, wall=.012, bottom=.006))
        self.assertGreater(len(thin.pieces), len(thick.pieces))
        self.assertEqual(len(shape('torus', dict(PARAMS['torus'], pieces=12)).pieces), 12)

    def test_bad_parameters(self):
        for kind, p, message in (('torus', dict(radius=.02, tube_radius=.02), 'smaller than radius'),
                                 ('tube', dict(radius=.02, inner_radius=.03, height=.01), 'smaller than radius'),
                                 ('rounded_box', dict(half_extents=[.01, .02, .02], radius=.015), 'smallest half extent'),
                                 ('prism', dict(sides=2, radius=.02, height=.01), 'sides'),
                                 ('cone', dict(radius=-1, height=.1), 'positive length'),
                                 ('cone', dict(radius=.02, height=.1, sides=4), 'optional'),
                                 ('cup', dict(radius=.04, height=.05, wall=.004, bottom=.006, pieces=2), 'pieces')):
            with self.subTest(kind=kind, message=message), self.assertRaisesRegex(ShapeError, message):
                shape(kind, p)


class PackedGeneratedShapes(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def pack(self, name, geoms, **spec):
        out = self.work / name
        report = build(out, name, dict(kind='primitives', geoms=geoms, **spec))
        return out, report

    def test_mujoco_mass_and_inertia(self):
        import mujoco
        from ars.app.evaluation.assets.contract import check
        for kind, p in PARAMS.items():
            with self.subTest(kind):
                out, report = self.pack(kind, [dict(type=kind, **p)], density=800)
                result = check(out, report['entry'], pack=report['pack'], load=False)
                self.assertTrue(result['ok'], result['errors'])
                self.assertEqual(result['warnings'], [])
                model = mujoco.MjModel.from_xml_path(str(out / report['entry']))
                volume, centre, inertia = analytic(kind, p)
                self.assertAlmostEqual(model.body_mass[1] / (800 * volume), 1, delta=VOLUME_RTOL)
                np.testing.assert_allclose(model.body_ipos[1], centre, atol=2e-3 * max(shape(kind, p).visual.extents))
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, model.body_iquat[1])
                rotation = rotation.reshape(3, 3)
                got = rotation @ np.diag(model.body_inertia[1]) @ rotation.T
                np.testing.assert_allclose(got, 800 * inertia, atol=INERTIA_RTOL * 800 * principal(inertia)[-1])
                colliders = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
                self.assertEqual(len(colliders), len(shape(kind, p).pieces))
                self.assertEqual(report['collision']['shapes'], {f'{kind}_g0': len(colliders)})
                if SHAPES[kind][2]:
                    self.assertEqual(model.ngeom, 1)  # drawn and colliding

    def test_visual_twins_when_a_shape_is_not_convex(self):
        import mujoco
        from ars.app.evaluation.assets.contract import check
        out, report = self.pack('ring_on_plate', [
            dict(type='box', size=[.06, .06, .005], rgba=[.2, .3, .8, 1]),
            dict(type='cone', radius=.01, height=.02, pos=[.04, .04, .015]),
            dict(type='torus', radius=.03, tube_radius=.008, pos=[0, 0, .013], name='ring')])
        result = check(out, report['entry'], pack=report['pack'], load=True)
        self.assertTrue(result['ok'], result['errors'])
        root = ET.parse(out / report['entry']).getroot()
        geoms = {g.get('name'): g for g in root.iter('geom')}
        visual = {n for n, g in geoms.items() if g.get('contype') == '0'}
        self.assertEqual(visual, {'ring_on_plate_g0_vis', 'ring_on_plate_g1_vis', 'ring_vis'})
        self.assertTrue(all(g.get('group') == '3' for n, g in geoms.items() if n not in visual))
        self.assertTrue(all(g.get('group') == '1' and g.get('density') == '0' and g.get('rgba') for n, g in geoms.items() if n in visual))
        self.assertEqual(geoms['ring_on_plate_g0_vis'].get('size'), geoms['ring_on_plate_g0'].get('size'))
        model = mujoco.MjModel.from_xml_path(str(out / report['entry']))
        solids = [.12 * .12 * .01, analytic('cone', dict(radius=.01, height=.02))[0],
                  analytic('torus', dict(radius=.03, tube_radius=.008))[0]]
        self.assertAlmostEqual(model.body_mass[1] / (500 * sum(solids)), 1, delta=VOLUME_RTOL)
        self.assertEqual(report['collision']['visual_twins'], True)

    def test_builtin_primitives_keep_their_layout(self):
        out, report = self.pack('slab', [dict(type='box', size=[.1, .05, .01], quat=[0, 0, .7071068, .7071068], friction=[.8, .01, .001])])
        geom, = ET.parse(out / report['entry']).getroot().iter('geom')
        self.assertEqual(list(geom.attrib), ['name', 'type', 'size', 'pos', 'rgba', 'density', 'quat', 'friction'])
        self.assertNotIn('collision', report)
        self.assertFalse((out / 'slab' / 'meshes').exists())

    def test_spec_errors(self):
        for geoms, message in (([dict(type='torus', radius=.03)], 'required'),
                               ([dict(type='cone', radius=.02, height=.04, size=[1])], 'got'),
                               ([dict(type='blob', size=[1])], 'generated'),
                               ([dict(type='cup', radius=.04, height=.05, wall=.002, bottom=.004, pieces=32)] * 3, 'limit 64'),
                               ([dict(type='box', size=[.1, .1, .1], name='a_vis'), dict(type='tube', radius=.02, inner_radius=.01,
                                                                                         height=.02, name='a')], 'clashes')):
            with self.subTest(message), self.assertRaisesRegex(PackError, message):
                self.pack(f'bad{abs(hash(message)) % 1000}', geoms)


if __name__ == '__main__':
    unittest.main()
