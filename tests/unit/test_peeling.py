"""Cohesive failure and material-space edge sweeps without a simulation device."""
import unittest

import numpy as np

from ars.base.contracts.scene.cutting import Blade
from ars.base.contracts.scene.peeling import Peeling, Rind
from ars.world.physics.effects.uipc.rind import Bonds
from ars.world.physics.effects.common.cutting.peeling.atlas import Atlas
from ars.world.physics.effects.common.cutting.peeling.ribbons import Ribbons


class PeelMechanics(unittest.TestCase):
    def test_seeded_junctions_and_nail(self):
        def shell(seed):
            return Bonds(Rind('fruit', (0,0,0), .04, .08, roundness=1, seed=seed,
                              nails=(dict(body='tip', tip=(0,0,0)),)), ['tip'])
        b = shell(3)
        np.testing.assert_array_equal(b.rest, shell(3).rest)
        self.assertFalse(np.allclose(b.rest, shell(14).rest))
        a, c = b.cz.seam_pairs.T
        surface = b.display(b.rest)[b.n:]
        np.testing.assert_array_equal(surface[a], surface[c])
        normal = (b.rest[0]-b.centre)/.04
        q = np.array([[*(b.rest[0]-.0001*normal),0,0,0,1]])
        b.update(b.rest,q,np.zeros((1,6)))
        self.assertFalse(b.grips.any())
        q[0,:3] -= .001*normal
        b.update(b.rest,q,np.zeros((1,6)))
        self.assertTrue(b.grips[0,0])
        self.assertEqual(b.states()['fruit_punctures'],1)
        x = b.rest.copy()
        x[b.cells==0] += .03*normal
        b.update(x)
        b.update(b.rest)
        self.assertEqual(b.states()['fruit_pieces'],1)
        self.assertAlmostEqual(b.sizes()[0],b.area[b.cells==0].sum()/b.area.sum())
        b.reset()
        self.assertEqual(b.states()['fruit_removed'],0)

    def test_stem_pinch_bypasses_puncture(self):
        b = Bonds(Rind('fruit',(0,0,0),.017,.15,stem_height=.01,anisotropy=3.,
                       nails=(dict(body='tip', tip=(0,0,0), release_body='jaw'),)), ['tip','jaw'])
        q = np.array([[0,0,.16,0,0,0,1],[.01,0,.16,0,0,0,1]])
        b.update(b.rest,q,np.zeros((2,6)))
        self.assertTrue(b.grips[0,b.n-1])
        self.assertEqual(b.states()['fruit_punctures'],0)
        q[1,0] = .03
        b.update(b.rest,q,np.zeros((2,6)))
        self.assertFalse(b.grips.any())

    def test_fibre_field(self):
        b = Bonds(Rind('fruit',(0,0,0),.017,.15,anisotropy=3,fibre='field',
                       field=((0.,.2),(1.,-.2)),toughness_across=1300.))
        self.assertLess(b.cz.opening_scale.min(),1.01)
        self.assertGreater(b.cz.opening_scale.max(),3.)

    def test_thin_section_fracture_and_contact(self):
        from ars.world.physics.effects.common.cutting.peeling.contact import separate
        r = Ribbons(tensile_strength=2500.,toughness_across=1.,seed=3)
        r.resize(1, 128)
        r.active[0] = True
        r.used[0], r.length[0], r.stroke[0] = 60,.18,1
        r.x[0,:60,2] = np.arange(60)*.003
        r.half[0,:60,0] = .006
        r.gauge[0,:60] = .001
        r.gauge[0,42] = .00025
        for _ in range(10):
            r.fracture(.01,-9.81,np.zeros(3))
        self.assertEqual(r.used[:2].tolist(),[43,18])
        self.assertAlmostEqual(r.length.sum(),.18)
        r.stroke.fill(0)
        r.active.fill(False)
        r.x[1,:18] = r.x[0,:18]+[0,.0006,0]
        self.assertTrue(separate(r))
        self.assertGreaterEqual(r.x[1,4,1]-r.x[0,4,1],.001)

    def test_lift_retrace_and_knife_gouge(self):
        blade = Blade('blade', ((0,0,-.01),(0,0,.01)), (-.6,-.8,0), .0003)
        a = Atlas(Peeling('fruit','body',(.042,)*3,blade,tool='knife'))
        r = Ribbons()

        def stroke(start, stop, radius=.0412):
            for angle in np.arange(start, stop, .02):
                c, s = np.cos(angle), np.sin(angle)
                rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
                _, segment = a.sweep((np.array(blade.edge)+[radius,0,0]) @ rot, rot.T @ blade.feed)
                r.extrude(segment, np.zeros(3), rot, .00082, rot.T @ blade.feed)

        stroke(0, 1)
        stroke(1, 1.1, .05)
        before = r.length.copy()
        stroke(0, 1)
        np.testing.assert_array_equal(before, r.length)
        stroke(1, 2)
        self.assertEqual(np.count_nonzero(r.used), 2)
        stroke(2, 2.1, .039)
        self.assertEqual(a.flags[1], 1)
        self.assertFalse(r.stroke[0])

    def test_swept_band_and_strip_root(self):
        from ars.world.render.deformables.peeling import Peel
        import warp as wp
        blade = Blade('blade', ((0,0,-.01),(0,0,.01)), (-.6,-.8,0), .0003)
        spec = Peeling('fruit','body',(.042,)*3,blade)
        a, r = Atlas(spec), Ribbons()
        for angle in np.arange(-.45, .45, .0195):
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
            _, cut = a.sweep((np.array(blade.edge)+[.0412,0,0]) @ rot, rot.T @ blade.feed)
            r.extrude(cut, np.zeros(3), rot, .0008, rot.T @ blade.feed)
            r.step(.01, -9.81, -.1, np.zeros(3), rot, a.radii)
        peel = Peel(spec, r.x.shape[:2])
        pose = np.array([0.,0.,0.,0.,0.,np.sin(angle/2),np.cos(angle/2)])
        data = (pose, a.sweeps, a.count, r.used, r.stroke, r.side, r.gauge, r.active, r.roots, wp.array(r.vertices(), dtype=wp.vec3, device='cpu'))
        points = peel.geometry(data)
        x, y, z = peel.xyz.T
        band = np.abs(np.arctan2(y,x)) < .39
        self.assertTrue(peel.mask[band & (abs(z) < .0075)].all())
        self.assertFalse(peel.mask[abs(z) > .0085].any())
        n = len(x)*2
        m = np.prod(peel.shape[:-1])
        outer = points[n:n+m].reshape(peel.shape)[0, r.used[0]-1]
        inner = points[n+m:n+2*m].reshape(peel.shape)[0, r.used[0]-1]
        skin = points[len(x):n]
        distance = np.linalg.norm(outer[:, None]-skin, axis=2)
        self.assertLess(distance.min(1).max(), 1e-7)
        row = r.used[0]-4
        tip = points[n:n+m].reshape(peel.shape)[0, row, 8]
        pith = points[n+m:n+2*m].reshape(peel.shape)[0, row, 8]
        edge = r.vertices().reshape(*r.x.shape[:2], 2, 3)[0, row]
        tangent = r.x[0, row-1]-r.x[0, row+1]
        self.assertGreater((tip-pith) @ np.cross(tangent, edge[1]-edge[0]), 0)
        self.assertLess(abs(outer[:, 1]).max(), 1e-7)
        np.testing.assert_allclose(np.linalg.norm(outer-inner, axis=1), spec.thickness, atol=1e-7)
        a.count.fill(0)
        peel.paint(a.sweeps[:0])
        self.assertFalse(peel.mask.any())
