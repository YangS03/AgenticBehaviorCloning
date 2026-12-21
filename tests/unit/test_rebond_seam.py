import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.physics.cohesive import CohesiveZone
from ars.base.contracts.scene.rebond import RebondSeam
from ars.world.physics.effects.uipc.rebond_contact import ContactMates
from ars.world.physics.effects.uipc.rebond_seam import RebondState


class PatchTest(unittest.TestCase):
    def test_unloading_and_pressing_three_cycles(self):
        law = RebondSeam(peel_n=2., shear_n=8., break_m=.002, engage_m=.0004, tack_retention=.75)
        xy = np.array([[0.,0.,0.],[.04,0.,0.],[0.,.04,0.]])
        normals = np.tile([0.,0.,1.],(3,1))
        state = RebondState(law,zone=CohesiveZone(),host_local=xy,host_normals=normals,
                            areas=np.full(3,.0005),bonded_mask=np.ones(3,bool))
        mates = ContactMates.__new__(ContactMates)
        mates.surfaces = [SimpleNamespace(radius=0.,faces=np.array([[0,1,2]]))]
        mates.ground_id, mates.ground_z = 1, 0.
        anchor = xy.copy()
        for cycle in range(3):
            state.step(anchor+[0.,0.,.002],host_points=anchor)
            self.assertAlmostEqual(state.metrics()['bond_force_n'],2.*.75**cycle)
            state.step(anchor+[0.,0.,.0021],host_points=anchor)
            site = xy+[.1*(cycle+1),0.,.0001]
            for height,pressure,bonded in ((.001,3000.,False),(0.,1500.,False),(0.,3000.,True)):
                pos = site+[0.,0.,height]
                engage = mates.anchors(0,state,pos,anchor,normals,{1:normals*pressure*state.areas[:,None]})
                state.step(pos,host_points=anchor,engage=engage)
                self.assertEqual(state.metrics()['peeled_fraction'],0. if bonded else 1.)
            np.testing.assert_array_equal(state.weights,site)
            self.assertEqual(state.metrics()['rebond_cycles'],cycle+1)
