"""Paced batches preserve command semantics and expose display-only samples."""
from dataclasses import replace
import os
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop, step_pacing
from ars.world.scene.compiler import compile_scene

REPO=Path(__file__).resolve().parents[2]


class Clock:
    now=1000.
    def __call__(self):return self.now
    def sleep(self,seconds):self.now+=seconds


class Stream:
    def mark_dirty(self):pass
    def service(self):pass


class PacingTests(unittest.TestCase):
    def test_switch(self):
        self.assertFalse(step_pacing({}))
        self.assertFalse(step_pacing({'ARS_STEP_PACING':'off'}))
        self.assertTrue(step_pacing({'ARS_STEP_PACING':'playback'}))
        for value in ('', 'on', 'PLAYBACK'):
            with self.assertRaises(ValueError):step_pacing({'ARS_STEP_PACING':value})

    def batch(self,pacing,interrupt=None):
        temp=tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        context=RunContext.create(task_id='pacing',candidate_commit='0'*40,
            root=Path(temp.name)/'data',cache=Path(temp.name)/'cache')
        context=replace(context,run_id='0'*32)
        execution=compile_scene(load_project(REPO/'tests/fixtures/drop.json')[0],
            device='cpu',use_cuda_graph=False,cache=context.cache)
        self.addCleanup(execution.close)
        service=CommandService(execution,context,realtime=True,recording_policy='operations')
        self.addCleanup(service.close)
        service.history.session='session';service.history.segment='segment';service.speed=4.
        bus=SimBus();self.addCleanup(bus.close)
        controller=_Controller(service,bus,'session')
        connection=_Connection();controller.dispatch(connection,{'kind':'acquire'})
        samples=[];clock=Clock()
        loop=_OwnerLoop(bus,controller,service,Stream(),threading.Event(),pacing=pacing)
        publish=bus.publish
        def capture(state,**kwargs):
            publish(state,**kwargs);samples.append((clock.now,state['step']))
            if interrupt and state['step']>=20 and not controller.step_interrupt.is_set():
                response=controller.interrupt_step(dict(client_id=connection.id,request_id='batch',reason=interrupt))
                self.assertEqual(response['status'],'ACCEPTED')
        with patch('ars.app.runtime.session.worker.time.perf_counter',clock),patch('ars.app.runtime.session.worker.time.sleep',clock.sleep),patch.object(bus,'publish',capture):
            controller.published_at=clock.now
            command=dict(schema='ars.command.v1',request_id='batch',generation=0,name='step',payload={'count':200})
            receipt=controller.dispatch(connection,{'kind':'command','command':command})
        db=sqlite3.connect(service.journal.path)
        try:rows={name:db.execute('SELECT * FROM '+name).fetchall() for name in ('identity','requests','intervals')}
        finally:db.close()
        return execution.snapshot(),receipt,rows,service.history.snapshot(),samples,clock.now

    def test_identical_batch(self):
        off=self.batch(False);paced=self.batch(True)
        self.assertEqual(json.dumps(off[:4],sort_keys=True).encode(),json.dumps(paced[:4],sort_keys=True).encode())
        self.assertEqual(paced[0]['step'],200)
        self.assertEqual(paced[1]['status'],'APPLIED')

    def test_intermediate_samples(self):
        _,_,_,_,samples,finished=self.batch(True)
        intermediate=samples[:-1]
        self.assertGreater(len(intermediate),1)
        self.assertEqual([step for _,step in samples],sorted(set(step for _,step in samples)))
        for (a,_),(b,_) in zip(intermediate,intermediate[1:]):self.assertGreaterEqual(b-a,1/60-1e-9)
        self.assertAlmostEqual(finished-1000.,199/(50*4),places=6)

    def test_interrupt_at_step_boundary(self):
        for reason in ('pause','stop','agent interrupt'):
            with self.subTest(reason=reason):
                state,receipt,rows,_,samples,_=self.batch(True,reason)
                advanced=receipt['data']['steps_advanced']
                self.assertGreaterEqual(advanced,20);self.assertLess(advanced,200)
                self.assertEqual(advanced,state['step'])
                self.assertEqual(receipt['data']['reason'],reason)
                self.assertEqual(receipt['status'],'INTERRUPTED')
                self.assertEqual(samples[-1][1],advanced)
                self.assertEqual(len(rows['requests']),1)


if __name__=='__main__':unittest.main()
