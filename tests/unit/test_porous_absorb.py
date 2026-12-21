import unittest

import numpy as np

from ars.world.physics.effects.common.scene_rules.porous_absorption.pores import Pores


class PoreVolumes(unittest.TestCase):
    def test_local_draining_curve(self):
        tet = np.array([[0,0,0],[.03,0,0],[0,.03,0],[0,0,.03]])
        nodes = np.vstack((tet, tet+.1))
        spacing = .003
        drops = np.array([(x,y,z) for x in range(8) for y in range(8) for z in range(8)
                          if x+y+z < 7], dtype=float)*spacing + .001
        pores = Pores(nodes, np.arange(8).reshape(2,4), 27000, len(drops), .75)
        active = np.ones(len(drops),bool)
        absorbed, _, _, _ = pores.exchange(nodes, nodes*0, drops, active, spacing)
        self.assertEqual(len(absorbed), len(drops))
        active[absorbed] = False
        for ratio in (.9,.75,.5):
            nodes[:4,2] = tet[:,2]*ratio
            _, released, x, _ = pores.exchange(nodes, nodes*0, drops, active, spacing)
            self.assertGreater(len(released), 0)
            target = len(drops)*27000*(ratio-.25)/.75
            self.assertLessEqual(abs(pores.stored_nl[0]-target),27000)
            self.assertEqual(pores.stored_nl[1],0)
            self.assertTrue(np.all(np.linalg.norm(x-tet.mean(0),axis=1)<.03))
            # Drained parcels are carried away before the next load increment.
            drops[released] = x+[0,0,-1]
            active[released] = True
