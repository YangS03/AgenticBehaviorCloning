"""The library collision refit (tools/asset_library/refit.py) where there is no fork (Windows): its CoACD run after a
first fit runs in a spawned child, so the decomposition it hands the fit loop must pickle."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/asset_library'))

MODEL = """<mujoco><asset><mesh name="vis" file="vis.obj"/><mesh name="col" file="col.obj"/></asset>
<worldbody><body name="cup">
<geom type="mesh" mesh="vis" group="0" contype="0" conaffinity="0"/>
<geom type="mesh" mesh="col" group="3"/>
</body></worldbody></mujoco>
"""


class RefitSpawn(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.temp, True)

    def test_refit_coacd_runs_in_a_spawned_child(self):
        """Regression: `lambda o: _coacd(...)` failed to pickle (PicklingError) once a first strategy had a fit."""
        import numpy as np
        import trimesh
        import refit
        from ars.world.assets.collision import convex, fidelity
        profile = np.array([[0, -0.045], [0.04, -0.045], [0.04, 0.045], [0.035, 0.045], [0.035, -0.039], [0, -0.039]])
        cup = trimesh.creation.revolve(profile, sections=32)
        asset = self.temp / 'catalogue' / 'cup' / 'asset'
        asset.mkdir(parents=True)
        (asset / 'vis.obj').write_text(convex.obj_text(cup), encoding='ascii')
        (asset / 'col.obj').write_text(convex.obj_text(cup.convex_hull), encoding='ascii')
        (asset / 'model.xml').write_text(MODEL, encoding='utf-8')
        records, real_fit = [], fidelity.fit

        def fit(*args, **kwargs):
            records.append(real_fit(*args, **kwargs)[1])
            raise ValueError('kept stored')  # the record keeps its pieces: only the fit is under test
        fork = getattr(os, 'fork', None)
        if fork is not None:
            del os.fork
        try:
            # A zero target: the first strategy's fit never suffices, so the CoACD run comes after it (in the child).
            with patch.object(fidelity, 'TARGET_MIN_M', 0.0), patch.object(fidelity, 'TARGET_DIAGONAL_FRACTION', 0.0), \
                    patch.object(fidelity, 'fit', side_effect=fit):
                result = refit.refit_record(dict(asset_id='cup', outputs=dict(mjcf=str(asset / 'model.xml'))),
                                            self.temp / 'out', 60., ('hulls', 'coacd'))
        finally:
            if fork is not None:
                os.fork = fork
        self.assertEqual(result['bodies']['cup']['kept'], 'stored')
        attempts = {a['strategy']: a for a in records[0]['attempts']}
        self.assertNotIn('error', attempts['coacd'], attempts['coacd'])
        self.assertGreaterEqual(attempts['coacd']['pieces'], 1)


if __name__ == '__main__':
    unittest.main()
