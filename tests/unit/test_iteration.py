from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from ars.agent_workflows_verified.scene_tools.iteration import check_rest,load_iterations


class Iterations(unittest.TestCase):
    def test_failure_stdout_and_full_receipt(self):
        from ars.front.cli.main import main
        worker = Mock()
        worker.ready = {'session_id': 'session', 'run_id': 'worker'}
        snapshot = {'data': {'step': 0, 'particle_q': [[0., 0., 0.]] * 2000}}
        worker.close.return_value = {'status': 'CLOSED'}
        revision = {'index': 0, 'config_sha256': 'b' * 64}
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            root = Path(temp)
            script = root / 'iterations.json'
            script.write_text(json.dumps({'schema': 'ars.real2sim-iterations.v1',
                                          'revisions': [{'config': 'scene.json'}]}))
            args = ['real2sim', 'iterate', str(script), '--device', 'cpu', '--worker-python', sys.executable,
                    '--candidate', 'a' * 40, '--output-root', temp, '--cache-root', str(root / 'cache')]
            for flags in ([], ['--full-stdout']):
                worker.command.side_effect = [snapshot, RuntimeError('step failed'), snapshot]
                stdout = io.StringIO()
                with patch('ars.app.runtime.session.process.RevisionWorkers') as workers, redirect_stdout(stdout):
                    workers.return_value.start.return_value = revision, worker
                    self.assertEqual(main(args + flags), 1)
                output = json.loads(stdout.getvalue())
                run = Path(output['artifact_path'])
                legacy = {**json.loads((run / 'manifest.json').read_text()), 'artifact_path': str(run)}
                if flags:
                    self.assertEqual(output, legacy)
                    self.assertEqual(stdout.getvalue(), (run / 'receipt.json').read_text())
                else:
                    self.assertLess(len(stdout.getvalue().encode()), 8192)
                    self.assertEqual(output['iterations'][0]['error'], {'type': 'RuntimeError', 'message': 'step failed'})
                    self.assertEqual(json.loads(Path(output['receipt_path']).read_text()), legacy)
                    self.assertEqual(legacy['iterations'][0]['retained_state'], snapshot)

    def test_rest_units_threshold_missing_and_identity(self):
        state={'schema':'ars.rigid-state.v1','world_id':0,'generation':0,'step':0,'time_s':0.,'config_sha256':'b'*64,'body_names':['box'],'body_q':[[0,0,1,0,0,0,1]],'body_qd':[[0]*6]}
        after=copy.deepcopy(state);after['step']=1;after['body_q'][0][0]=.003;after['body_q'][0][1]=.004
        value=check_rest(state,after,objects=['box'],settle_mm=5.)
        self.assertEqual(value['drift_mm'],{'box':5.});self.assertTrue(value['passed'])
        self.assertFalse(check_rest(state,after,objects=['box'],settle_mm=4.999)['passed'])
        self.assertFalse(check_rest(state,after,objects=['absent'],settle_mm=5.)['passed'])
        self.assertEqual(value['full_gate'],'NOT_IMPLEMENTED')
        self.assertNotIn('warnings', value)
        self.assertEqual(value['checks'][3], {'name': 'rest', 'ok': True})
        after['generation']=1
        with self.assertRaises(ValueError):check_rest(state,after,objects=[],settle_mm=5.)

    def test_rest_checks_rigid_subset_of_particle_and_cloth_state(self):
        state = dict(schema='ars.particle-state.v4', world_id=0, generation=0, step=0, time_s=0.,
                     config_sha256='b' * 64, body_names=['jaw'], body_q=[[0, 0, 0, 0, 0, 0, 1]],
                     body_qd=[[0] * 6], particle_q=[[0, 1, 0]], particle_qd=[[0] * 3],
                     particle_spans=[dict(name='dose', start=0, end=1)], cloth_uipc={'cloths': {'tube': 3}})
        after = copy.deepcopy(state)
        after['particle_q'][0][2] = 1.
        result = check_rest(state, after, objects=[], settle_mm=2.)
        self.assertTrue(result['passed'])
        self.assertEqual(result['drift_mm'], {'jaw': 0.})
        self.assertEqual(result['warnings'], ['Rest check skipped particles, cloth_uipc state.'])
        after['body_q'][0][2] = .003
        self.assertFalse(check_rest(state, after, objects=[], settle_mm=2.)['passed'])
        for observation in (state, after):
            observation.update(body_names=[], body_q=[], body_qd=[])
        result = check_rest(state, after, objects=[], settle_mm=2.)
        self.assertTrue(result['passed'])
        self.assertEqual(result['checks'][3], {'name': 'rest', 'ok': None, 'status': 'SKIPPED'})
        self.assertIn('rest', result['not_checked'])

    def test_explicit_script_and_light_import(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            path=Path(temp)/'iterations.json'
            value={'schema':'ars.real2sim-iterations.v1','revisions':[{'config':'scene.json','steps':2}]}
            path.write_text(json.dumps(value));items=load_iterations(path)
            self.assertEqual(items[0]['config'],path.parent/'scene.json')
            for bad in ({'graph':'old'},{'config':'scene.json','steps':0},{'config':'scene.json','objects':['x','x']}):
                value['revisions']=[bad];path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):load_iterations(path)
        code='import ars.agent_workflows_verified.scene_tools.iteration,sys; assert not any(n.split(".")[0] in {"numpy","newton","warp","viser","gap"} for n in sys.modules)'
        result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_visual_acceptance_requires_measured_objects_and_explicit_threshold(self):
        from ars.agent_workflows_verified.scene_tools.iteration import visual_acceptance
        self.assertTrue(visual_acceptance({'measurement':'MEASURED','missing_objects':[],'score':.8},.8))
        self.assertFalse(visual_acceptance({'measurement':'MEASURED','missing_objects':[],'score':.79},.8))
        for status in ('UNMEASURED','PARTIAL'):
            self.assertFalse(visual_acceptance({'measurement':status,'missing_objects':[],'score':1.},0.))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            path=Path(temp)/'script.json'
            value={'schema':'ars.real2sim-iterations.v1','revisions':[{'config':'scene.json','reference':{'photo':'photo.png','camera':{},'keys':['box=red']}}]}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'removed with observe'):load_iterations(path)
            value['revisions'][0]['reference']['min_score']=.9;path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'removed with observe'):load_iterations(path)

    def test_explicit_penetration_threshold(self):
        from ars.base.contracts.protocol.commands import Command
        command={'schema':'ars.command.v1','request_id':'probe','generation':0,'name':'penetration','payload':{}}
        self.assertEqual(Command.from_dict(command).name,'penetration')
        with self.assertRaises(ValueError):Command.from_dict({**command,'payload':{'graph':'old'}})
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as temp:
            path=Path(temp)/'script.json'
            value={'schema':'ars.real2sim-iterations.v1','revisions':[{'config':'scene.json','penetration_mm':1.}]}
            path.write_text(json.dumps(value));self.assertEqual(load_iterations(path)[0]['penetration_mm'],1.)
            for threshold in (-1,None,True,'1'):
                value['revisions'][0]['penetration_mm']=threshold;path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):load_iterations(path)

    def test_camera_uses_unrounded_aspect(self):
        from ars.agent_workflows_verified.scene_tools.iteration import check_camera
        camera={'width':1000,'height':1000}
        self.assertTrue(check_camera(camera,{'width':1019,'height':1000})['ok'])
        self.assertFalse(check_camera(camera,{'width':1021,'height':1000})['ok'])
        self.assertEqual(check_camera(camera,{'width':1020,'height':1000})['ok'],abs(1020/1000-1)<=.02)
        self.assertTrue(check_camera({'width':80,'height':64},{'width':160,'height':128})['ok'])
