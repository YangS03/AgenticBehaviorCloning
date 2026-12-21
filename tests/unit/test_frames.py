import json
from pathlib import Path
import tempfile
import unittest
from ars.base.records.artifacts import RunContext
from ars.base.records.frames import write_frame,read_frame,read_record
from ars.app.runtime.session.commands import CommandService,CommandRecordingError


def state(step=0,generation=0):
    return dict(schema='ars.rigid-state.v1',world_id=0,generation=generation,step=step,time_s=step/50.,config_sha256='a'*64,body_names=['box'],body_q=[[0,0,1,0,0,0,1]],body_qd=[[0]*6])


class Frames(unittest.TestCase):
    def test_identity_content_and_cadence(self):
        with tempfile.TemporaryDirectory() as directory:
            context=RunContext.create(task_id='frame-test',candidate_commit='a'*40,root=Path(directory)/'data',cache=Path(directory)/'cache')
            refs=[write_frame(context,i,state(step)) for i,step in enumerate((0,2,3))]
            self.assertEqual(write_frame(context,0,state()),refs[0])
            with self.assertRaises(FileExistsError):write_frame(context,0,state(1))
            manifest=dict(schema='ars.record.v1',**context.identity(),status='COMPLETE',steps=3,every=2,frame_count=3,frames=refs)
            path=context.write('manifest.json',manifest);self.assertEqual(read_record(path),manifest)
            frame_path=context.path/refs[1]['file'];payload=json.loads(frame_path.read_text());payload['state']['body_q'][0][0]=4
            frame_path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):read_record(path)

    def test_frame_recording_retry_does_not_repeat_command(self):
        with tempfile.TemporaryDirectory() as directory:
            real=RunContext.create(task_id='retry-test',candidate_commit='a'*40,root=Path(directory)/'data',cache=Path(directory)/'cache')
            class Context:
                path=real.path
                failed=False
                def identity(self):return real.identity()
                def write(self,name,value):
                    if name.startswith('frame-') and not self.failed:
                        self.failed=True;raise OSError('injected frame storage failure')
                    return real.write(name,value)
            class Execution:
                generation=0;step_count=0
                def step(self,count):self.step_count+=count
                def snapshot(self):return state(self.step_count,self.generation)
            execution=Execution();context=Context();service=CommandService(execution,context)
            cmd=dict(schema='ars.command.v1',request_id='step',generation=0,name='step',payload={'count':1})
            with self.assertRaises(CommandRecordingError) as raised:service.execute(cmd)
            self.assertEqual(raised.exception.receipt['status'],'APPLIED')
            self.assertEqual(raised.exception.receipt['recording'],'INCOMPLETE')
            self.assertEqual(len(service.recording_failures),1)
            result=service.execute(cmd)
            self.assertEqual(service.recording_failures,[])
            self.assertEqual(execution.step_count,1);self.assertEqual(result['recording'],'COMPLETE')
            frame=read_frame(real.path/result['frame']['file'],result['frame'])
            self.assertEqual(frame['state']['step'],1);self.assertEqual(frame['request_id'],'step')
            self.assertEqual(len(list(real.path.glob('frame-*.json'))),1)
