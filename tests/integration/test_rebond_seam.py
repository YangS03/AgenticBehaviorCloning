import os
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from _uipc_replay import REPLAYS, REPLAY_K, replay_bound, replay_spread

import test_film_peel as fixture
from test_film_peel import ROOT, _plate, available

coupon = runpy.run_path(str(ROOT / 'examples/soft-goods/rebond-seam/coupon.py'))


@unittest.skipUnless(available(), 'CUDA and pyuipc required')
class RebondTest(unittest.TestCase):
    setUpClass = classmethod(fixture.FilmPeelIntegrationTest.setUpClass.__func__)
    _compile = fixture.FilmPeelIntegrationTest._compile

    def checkpoint(self, exe, grip):
        state = grip.f.cohesive
        exe.scene_snapshots()
        ck = exe.capture_checkpoint()
        saved = state.state_arrays()
        exe.step(1)
        xyz = grip.f.positions().copy()
        metrics = state.metrics()
        # The restore is exact; the replayed step is compared with libuipc's replay noise of the same checkpoint
        # (_uipc_replay): film positions in metres, the bond force with a 1e-4 N floor.
        replays, forces = [], []
        for _ in range(REPLAYS):
            exe.restore_checkpoint(ck)
            for key, array in state.live_arrays():
                np.testing.assert_array_equal(array,saved[key])
            exe.step(1)
            replays.append(grip.f.positions().copy())
            forces.append(np.array([state.metrics()['bond_force_n']]))
        error, noise = replay_spread(xyz, replays)
        self.assertLessEqual(error, replay_bound(noise))
        error, noise = replay_spread(np.array([metrics['bond_force_n']]), forces)
        self.assertLessEqual(error, REPLAY_K * max(noise, 1e-4))

    def run_coupon(self, kind):
        hz = int(os.environ.get('REBOND_HZ',120))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            self.tmp = Path(temp)
            plate = _plate(self.tmp/'plate')
            hook = kind == 'velcro'
            landing = None if hook else _plate(self.tmp/'landing',name='landing',pos=(0,.09,.5))
            exe, u = self._compile(kind,coupon['scene'](plate,kind,hz,landing))
            runs = coupon['trial'](exe,u,kind,hz,lambda *args:None,self.checkpoint)
            means = []
            for cycle, run in enumerate(runs):
                rows = run['rows']
                mid = rows[(rows[:,1]>.2)&(rows[:,1]<.8)]
                f = mid[:,3]
                means.append(f.mean())
                print(kind,hz,cycle+1,'plateau N',round(f.mean(),4),'std',round(f.std(),4),
                      'turn deg',round(mid[:,4].max(),2),'skin gap um',np.round([run['gap'].min()*1e6,run['gap'].max()*1e6],2),
                      'min shear N',min((v for v,_ in run['hold']), default=0.),flush=True)
                self.assertEqual(rows[-1,1],1.)
                self.assertGreater(np.ptp(mid[:,2]),.025)
                self.assertLess(run['front_band'],.005)
                self.assertLess(f.std(),.25*f.mean())
                self.assertTrue(np.all(np.diff(rows[:,2])>=-1e-9))
                self.assertGreater(mid[:,4].max(),75. if hook else 145.)
                # Average the discrete row releases over four equal front-travel intervals.
                averages = [part[:,3].mean() for part in np.array_split(mid,4)]
                self.assertLess(np.ptp(averages),.35*f.mean())
                np.testing.assert_array_equal(run['cycles'],cycle+1)
                host_id = 0 if hook else (2 if cycle%2==0 else 1)
                np.testing.assert_array_equal(run['owner'],host_id)
                self.assertLess(run['anchor_error'],1e-4)
                self.assertGreaterEqual(run['gap'].min(),-1e-7)
                self.assertLess(run['gap'].max(),coupon['DHAT'])
                if hook:
                    self.assertTrue(all(v>=5. and peeled==0. for v,peeled in run['hold']))
            self.assertTrue(runs[1]['replayed'])
            if not hook:
                self.assertTrue(all(a>b for a,b in zip(means,means[1:])))
            exe.reset()
            self.assertEqual(u.extension('films').metrics('strip')['rebond_cycles'],0.)

    def test_tape(self):
        self.run_coupon('tape')

    def test_velcro(self):
        self.run_coupon('velcro')

    def test_first_press_onto_plain_shell(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            self.tmp = Path(temp)
            raw = coupon['scene'](_plate(self.tmp/'plate'),'tape',120)
            config = raw['cloth_uipc']
            strip = config['films'][0]
            strip.update(host_body='world', cells=[12,4], position=[0,0,.553])
            strip['rebond']['initially_bonded'] = False
            config['cloths'] = [dict(name='fabric',position=[-.045,-.025,.55],size=[.09,.05],cells=[18,10],
                                     thickness=.0003,sets=[dict(name='bed',axis=0,lower=0.,upper=.09)],
                                     fixed_sets=['bed'])]
            exe, u = self._compile('plain',raw)
            grip = coupon['CouponGrip'](u)
            grip.shear(0.)
            exe.step(1)
            state = grip.f.cohesive
            self.assertEqual(state.metrics()['peeled_fraction'],1.)
            grip.place(exe,np.array([0.,0.,-.00265]),120,lambda phase:None)
            self.assertEqual(state.metrics()['peeled_fraction'],0.)
            self.assertEqual(state.metrics()['rebond_cycles'],0.)
            for index in np.unique(state.owner[grip.adhesive]):
                self.assertIsNotNone(u.extension('films').runtime.network.surfaces[index].load)
