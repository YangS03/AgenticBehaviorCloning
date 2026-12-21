import asyncio
import json
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ars.app.runtime.session.commands import CommandService, write_failure
from ars.base.records.artifacts import RunContext
from ars.world.physics.core.execution.execution import Execution


class FaultTests(unittest.TestCase):
    def test_pause_keeps_backend_exception_and_command(self):
        class Broken:
            generation=0
            step_count=13
            sim_time=.13
            config=SimpleNamespace(control_hz=100,solver_options=None)
            model=SimpleNamespace(device='cpu')
            _fault=None
            _unchecked=True
            _step_waits=False
            _exchange_plan=SimpleNamespace(block=1,boundaries=[()])
            _exchange_graph_mode=False
            _access=staticmethod(nullcontext)
            _before_control=staticmethod(lambda:None)
            step=Execution.step
            settle=Execution.settle
            _settle=Execution._settle
            fault=Execution.fault
            _record_fault=Execution._record_fault

            def _block(self,count,*,check_capacity):
                raise ArithmeticError('contact solve failed')

        with TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as tmp:
            context=RunContext.create(task_id='fault',candidate_commit='0'*40,root=Path(tmp),cache=Path(tmp)/'cache')
            service=CommandService(Broken(),context)
            command=dict(schema='ars.command.v1',request_id='advance',name='step',generation=0,payload={'count':1})
            result=service.execute(command)
            with patch('warp.synchronize_device',side_effect=RuntimeError('cleanup failed')):
                pause=service.execute(dict(command,request_id='cleanup',name='pause',payload={}))
            write_failure(context, RuntimeError('worker stopped'), fault=service.execution.fault, session_id='worker')
            write_failure(context, RuntimeError('cleanup stopped'))
            failure=json.loads((context.path/'failure.json').read_text())
            fault=result['fault']
            self.assertEqual((fault['type'],fault['message'],fault['step']),('ArithmeticError','contact solve failed',13))
            self.assertIn('raise ArithmeticError',fault['traceback'])
            self.assertEqual(fault['command'],command)
            receipts=[json.loads(path.read_text()) for path in context.path.glob('command-*.json')]
            self.assertEqual(next(r['fault'] for r in receipts if r['request_id']=='advance'),fault)
            self.assertEqual(pause['fault'],fault)
            self.assertEqual(failure['fault'],fault)

            from ars.front.editor.episode import Episode
            episode=Episode(None,pause=AsyncMock(side_effect=RuntimeError('worker disconnected')),broadcast=AsyncMock(),agents=None)
            episode.directory=context.path
            episode.id='fault'
            episode.worker_dir=context.path
            episode.sample=dict(generation=0,step=13,playback={'receipt_count':2})
            episode.revision=None
            episode.start_boundary=dict(generation=0,step=13,sequence=0)
            episode.watch=Mock()
            episode.watch.exchange.return_value=dict(status='READY',data=dict(sample=episode.sample,goal_evaluation={},base_tracks=[]))
            with patch('ars.base.records.episode_commands.export_episode',side_effect=OSError('journal unavailable')):
                asyncio.run(episode.finish('error','physics fault',None,{}))
            outcome=json.loads((context.path/'episode-fault-outcome.json').read_text())
            self.assertEqual((outcome['state'],outcome['reason'],outcome['fault']),('error',fault['error'],fault))
            self.assertIn('episode artifacts: OSError: journal unavailable',outcome['finalization_errors'])
