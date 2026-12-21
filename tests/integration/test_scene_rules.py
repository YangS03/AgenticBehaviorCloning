import os
import math
import json
import sqlite3
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fixtures'))
import scene_rules as fx
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.world.physics.core.assembly import resolve


class SceneRulesIntegration(unittest.TestCase):
    def test_release_and_restore(self):
        ctx = RunContext.create(task_id='scene-rules', candidate_commit='0'*40)
        data = fx.build(ctx.temporary/'fixture')
        data['bodies'] = [dict(name='handle',position=[1,0,.1],half_extents=[.1,.1,.1])]
        config = SceneConfig.from_dict(data)
        e = compile_scene(config, device=os.environ.get('ARS_TEST_DEVICE','cpu'), use_cuda_graph=os.environ.get("ARS_TEST_GRAPH") == "1",
                          cache=ctx.cache, checkpoints=True)
        self.addCleanup(e.close)
        if os.environ.get('ARS_TEST_GRAPH') == '1':self.assertTrue(e.captured)
        lid = effect(e, 'scene_rules').bindings[0][2]
        service = CommandService(e, ctx, recording_policy='operations')
        self.addCleanup(service.close)
        sequence = 0
        def call(name, payload):
            nonlocal sequence
            sequence += 1
            result = service.execute(dict(schema='ars.command.v2', request_id=str(sequence), generation=e.generation,
                                          name=name,payload=payload))
            self.assertEqual(result['status'], 'APPLIED', result)
            return result
        action = dict(name='rigid_drag',payload=dict(body='handle',position=[1,0,.2],quaternion=[0,0,0,1]))
        call('interaction_begin',dict(transaction_id='turn',action=action))
        call('interaction_update',dict(transaction_id='turn',sequence=0,action=action))
        e.step(30)
        self.assertAlmostEqual(e.snapshot()['body_q'][lid][2], .35, delta=.002)
        self.assertEqual(e.snapshot()['rule_events'], [])
        forces = np.zeros(e.model.joint_dof_count, dtype=np.float32)
        joint = resolve(e.model.joint_label, 'vessel/twist')
        forces[int(e.model.joint_qd_start.numpy()[joint])+5] = .0002
        e.control.joint_f.assign(forces)
        previous = 0.
        for _ in range(2000):
            service.intervals.step()
            state = e.snapshot()
            if state['rule_events']:break
            self.assertAlmostEqual(state['body_q'][lid][2], .35, delta=.002)
            previous = effect(e, 'scene_rules').angles[0,1]
        self.assertLess(previous, 4*math.pi)
        self.assertGreaterEqual(effect(e, 'scene_rules').angles[0,1], 4*math.pi)
        self.assertEqual(e.snapshot()['rule_events'],[dict(rule_id='open',step=e.step_count)])
        with sqlite3.connect(service.journal.path) as db:
            finishes = [json.loads(row[0]) for row in db.execute('SELECT finish FROM intervals WHERE finish IS NOT NULL')]
        self.assertEqual(finishes[-1]['reason'], 'rule release')
        self.assertEqual(finishes[-1]['rule_events'], e.rule_events)
        fired = e.capture_checkpoint()
        receipt = call('step',dict(count=1))
        self.assertEqual(receipt['rule_events'], [dict(rule_id='open',step=fired.step)])
        call('interaction_end',dict(transaction_id='turn'))
        e.control.joint_f.zero_()
        e.step(35)
        self.assertLess(e.snapshot()['body_q'][lid][2], .25)
        call('undo',dict(expected_version=service.history.version))
        redo = service.execute(dict(schema='ars.command.v2',request_id='redo',generation=e.generation,
                                    name='redo',payload=dict(expected_version=service.history.version)))
        self.assertEqual(redo['status'],'REJECTED')
        self.assertEqual(e.snapshot()['rule_events'], [])
        e.step(30)
        self.assertAlmostEqual(e.snapshot()['body_q'][lid][2], .35, delta=.002)
        e.restore_checkpoint(fired)
        self.assertEqual(e.snapshot()['rule_events'],[dict(rule_id='open',step=fired.step)])
        e.control.joint_f.zero_()
        e.step(35)
        self.assertLess(e.snapshot()['body_q'][lid][2], .25)
