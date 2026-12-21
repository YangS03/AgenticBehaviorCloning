"""Native FBA cloth/tet/mixed scenes through actual CLI and owned workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess
from test_fba_native import scene


class FBANativeProductTests(unittest.TestCase):
    def test_native_matrix_cli_worker_and_reset(self):
        cloth=scene();tet=scene('soft');tet['fba']['stretching_model']='neohookean'
        mixed=scene('soft');mixed['fba']['stretching_model']='neohookean'
        mixed['cloths']=scene()['cloths'];mixed['cloths'][0]['position'][0]+=.5
        mixed['bodies']=[dict(name='box',position=[0,0,.1],half_extents=[.05,.05,.05],density=100,friction=.5)]
        for data in (cloth,tet,mixed):
            with self.subTest(soft=bool(data.get('softs')),body=bool(data.get('bodies'))):
                ctx=RunContext.create(task_id='fba-native-product',candidate_commit='a' * 40)
                path=ctx.temporary/'scene.json';path.write_text(json.dumps(data))
                device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
                result=subprocess.run([sys.executable,'-I','-B','-m','ars','run',str(path),'--steps','3','--device',device,
                    '--candidate',ctx.candidate_commit,'--eager','--checkpoints','--output-root',str(ctx.path.parents[2]),
                    '--cache-root',str(ctx.cache)],cwd=ctx.temporary,capture_output=True,text=True,timeout=300)
                (ctx.path/'cli.log').write_text(result.stdout+result.stderr,encoding='utf-8')
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                worker=WorkerProcess(Path(sys.executable),prepare_revision(path,ctx,0),ctx,device=device,index=0,
                                     use_cuda_graph=False,checkpoints=True,visual_publication=True)
                self.addCleanup(worker.close)
                first=worker.command('snapshot',generation=0)['data']
                cap=worker.command('checkpoint_capabilities',generation=0)['data']
                self.assertTrue(cap['complete'],cap)
                worker.command('step',generation=0,payload={'count':3})
                actual=worker.command('snapshot',generation=0)['data']
                self.assertEqual(actual['step'],3)
                self.assertTrue(np.isfinite(actual['particle_q']).all())
                worker.command('reset',generation=0)
                generation=worker.command('status',generation=0)['data']['generation']
                reset=worker.command('snapshot',generation=generation)['data']
                self.assertEqual(reset['particle_q'],first['particle_q'])
                self.assertEqual(worker.close()['status'],'CLOSED')
