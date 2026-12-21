"""Real owner scheduling, measured IK bounds and solver contact guard on neutral geometry."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.bus import SimBus
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.robots.tcp import TcpSolver

ROOT=Path(__file__).resolve().parents[2]

class Stream:
    def mark_dirty(self):pass
    def service(self):pass

class GuardedMotion(unittest.TestCase):
    def fixture(self,servo=True,slide_xml=None,box=False,device='cpu',graph=False,**scene_options):
        spec=importlib.util.spec_from_file_location('motion_fixture',ROOT/'tests/fixtures/ex_s1_fixtures.py')
        fx=importlib.util.module_from_spec(spec);spec.loader.exec_module(fx)
        ctx=RunContext.create(task_id='guarded-motion',candidate_commit='0'*40,repository=ROOT)
        # One slide and a stationary opposing face; additive servo feedforward stays native.
        xml='''<mujoco model="neutral"><option gravity="0 0 0"/><worldbody><body name="base"><geom name="base_geom" type="sphere" size=".01" mass="2"/>
        <body name="slider" pos="0 0 .5"><joint name="j" type="slide" axis="1 0 0" range="-.2 .2" damping="2"/>
        <geom name="pad" type="sphere" size=".05" mass="1"/><site name="tool"/></body></body></worldbody>
        <actuator><general name="a" joint="j" gainprm="2000" biastype="affine" biasprm="1 -2000 -20" ctrlrange="-.2 .2"/></actuator>
        <keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>'''
        if slide_xml:xml=slide_xml
        semantics=dict(home='home',joint_groups={'arm':['j']},tcp={'site':'tool'},channels={'arm':{'actuators':['a'],'meaning':'joint position servo'}})
        if not servo:
            xml=xml.replace('<general name="a" joint="j" gainprm="2000" biastype="affine" biasprm="1 -2000 -20" ctrlrange="-.2 .2"/>','<motor name="a" joint="j" ctrlrange="-.2 .2"/>')
        with patch.dict(fx.MODELS,{'neutral_arm/arm.xml':xml}),patch.dict(fx.PACKS,{'neutral-arm':('neutral_arm/arm.xml',semantics)}):
            fixture=fx.build(ctx.temporary/'fixture')
        robot=fx.instance(fixture,'neutral-arm','arm')
        obstacle = dict(half_extents=[.025,.2,.2],position=[.105,0,.5])
        scene = dict(bodies=[dict(name='box',density=100,**obstacle)],gravity=0) if box else dict(
            statics=[dict(name='wall',kind='box',**obstacle)])
        scene.update(scene_options)
        cfg=SceneConfig.from_dict(fx.scene(model_robots=[robot],**scene))
        e=compile_scene(cfg,device=device,use_cuda_graph=graph,cache=ctx.cache);self.addCleanup(e.close)
        service=CommandService(e,ctx,realtime=True,recording_policy='operations');self.addCleanup(service.close)
        bus=SimBus();self.addCleanup(bus.close)
        controller=_Controller(service,bus,'test');connection=_Connection()
        controller.dispatch(connection,{'kind':'acquire'})
        loop=_OwnerLoop(bus,controller,service,Stream(),threading.Event(),pacing=False)
        return e,service,controller,connection,loop

    def command(self,c,connection,name,payload,rid='motion',generation=0):
        return c.dispatch(connection,dict(kind='command',command=dict(schema='ars.command.v1',request_id=rid,generation=generation,name=name,payload=payload)))

    def motion(self,c,connection,**kwargs):
        p=dict(instance='arm',tcp='default',targets={'j':.1},steps=100,max_step_delta={'j':.0011});p.update(kwargs)
        return self.command(c,connection,'robot_motion',p)

    def test_motion_from_measured_position_below_actuator_limit(self):
        e, _, controller, connection, _ = self.fixture()
        snapshot = e.snapshot
        def below_limit():
            state = snapshot()
            state['joint_q'] = list(state['joint_q'])
            state['joint_q'][e.model_bindings[0].coordinates['j']] = -.200002123
            return state
        with patch.object(e, 'snapshot', below_limit):
            result = self.command(controller, connection, 'robot_motion',
                                  dict(instance='arm', targets={'j': -.2}, steps=2, max_step_delta=.001))
        self.assertEqual(result['status'], 'APPLIED', result)

    def test_any_link_stops_on_first_threshold_substep(self):
        import mujoco
        import numpy as np
        e,_,c,conn,_=self.fixture()
        block=e._block
        samples=[]
        def trace(*args,**kwargs):
            block(*args,**kwargs)
            model,data=e.solver.mj_model,e.solver.mj_data
            force=0.
            for i in range(data.ncon):
                names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) for g in data.contact[i].geom]
                if any('wall' in n for n in names) and any('pad' in n for n in names):
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(model,data,i,wrench)
                    force+=np.linalg.norm(wrench[:3])
            samples.append(force)
        with patch.object(e,'_block',trace):
            result=self.motion(c,conn,stop_if=[dict(max_force_N=.5,against='wall')])
        self.assertEqual(result['status'],'STOPPED',result)
        hit=result['data']['stop']
        first=next(i for i,f in enumerate(samples,1) if f>=.5)
        self.assertEqual(first,hit['substep'])
        self.assertEqual(len(samples),hit['substep'])
        self.assertAlmostEqual(hit['value'],samples[-1])

    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE','cpu').startswith('cuda'), 'CUDA Graph requires CUDA')
    def test_cuda_graph_replays_guarded_substeps_like_eager(self):
        import numpy as np
        runs = {}
        for graph in (False, True):
            e,_,c,conn,_=self.fixture(device='cuda:0',graph=graph)
            before = e.steps_eager, e.steps_replayed
            result = self.motion(c,conn,stop_if=[dict(max_force_N=.5,against='wall')])
            runs[graph] = result, e.steps_eager-before[0], e.steps_replayed-before[1], e.state_0.joint_q.numpy().copy(), e
        (eager, eager_n, eager_r, eager_q, _), (graphed, graph_n, graph_r, graph_q, e) = runs[False], runs[True]
        self.assertEqual(graphed['status'], 'STOPPED', graphed)
        self.assertEqual(graphed['data']['stop'], eager['data']['stop'])
        self.assertEqual(graphed['data']['steps_advanced'], eager['data']['steps_advanced'])
        np.testing.assert_array_equal(graph_q, eager_q)
        self.assertEqual((eager_r, graph_n), (0, 0))
        self.assertEqual(graph_r, graphed['data']['steps_advanced'])
        self.assertEqual(len(e._substep_graphs), 2)
        # A stop on an odd substep flips the buffers the control-step graph is bound to: the next plain step recaptures it.
        e.step(1)
        self.assertTrue(e._graph is not None and np.isfinite(e.state_0.joint_q.numpy()).all(), e.capture_error)

    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE','cpu').startswith('cuda'), 'CUDA Graph requires CUDA')
    def test_staged_contact_readback_matches_direct_readback(self):
        """The monitor's one-wait pinned readback (captured per state buffer) returns the arrays the per-field
        readbacks return: same contact shapes, bit-identical force magnitudes."""
        import mujoco_warp
        import numpy as np
        import warp as wp
        from ars.world.physics.probes import contact_forces, motion_monitor
        e,_,c,conn,_=self.fixture(device='cuda:0',graph=True)
        read,sample=contact_forces.ContactSample.read,motion_monitor.MotionMonitor.sample
        checked,monitors=[],[]
        def direct(contacts,staged=False):
            got,error=read(contacts,staged=staged)
            self.assertTrue(staged)
            d=contacts.rigid.mjw_data
            n=int(d.nacon.numpy()[0])
            if error is None and n:
                ids=wp.array(np.arange(n,dtype=np.int32),device=e.model.device)
                out=wp.zeros(n,dtype=wp.spatial_vector,device=e.model.device)
                mujoco_warp.contact_force(contacts.rigid.mjw_model,d,ids,False,out)
                np.testing.assert_array_equal(got[0],contacts.mapping[d.contact.geom[:n].numpy()])
                np.testing.assert_array_equal(got[1],np.linalg.norm(out.numpy()[:,:3].astype(float),axis=1))
                checked.append(n)
            return got,error
        def keep(monitor,*args):
            monitors.append(monitor)
            return sample(monitor,*args)
        with patch.object(contact_forces.ContactSample,'read',direct),patch.object(motion_monitor.MotionMonitor,'sample',keep):
            result=self.motion(c,conn,stop_if=[dict(max_force_N=.5,against='wall')])
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertTrue(checked)
        graphs=monitors[-1].staging['graphs']
        self.assertTrue(graphs and all(not isinstance(g,str) for g in graphs.values()),graphs)

    def test_pushed_box_displacement_and_observed_state(self):
        import asyncio
        from unittest.mock import Mock, AsyncMock
        from ars.front.agent_terminal.tools.core import ArsTools
        e,_,c,conn,_=self.fixture(box=True)
        result=self.command(c,conn,'tcp_target',dict(instance='arm',position=[.12,0,.5],quaternion=[0,0,0,1],
                steps=200,stop_if=[dict(entity='box',displacement_m=.008)],observe=['box']))
        self.assertEqual(result['status'],'STOPPED',result)
        data=result['data']
        self.assertEqual(data['stop']['index'],0)
        self.assertGreaterEqual(data['stop']['value'],.008)
        self.assertGreater(data['observed']['box']['pose'][0],.112)
        bridge=Mock()
        bridge.state=AsyncMock(return_value=e.snapshot())
        bridge.articulation=AsyncMock(return_value={'entities':[]})
        bridge.manifest.return_value={}
        bridge.control=AsyncMock(return_value=True)
        bridge.scene_key.return_value=[]
        reading=asyncio.run(ArsTools(bridge,None).ars_state('box'))
        self.assertEqual(data['observed']['box'],reading['free_bodies']['box'])
        self.assertTrue(any(0<r['first_contact_substep']<=data['stop']['substep'] and r['peak_force_N']>0
                            for r in data['contact_summary']['pairs']))

    def test_shape_pair_guard_with_coupled_cloth(self):
        cloth=json.loads((ROOT/'tests/fixtures/cloth.json').read_text())['cloths'][0]
        cloth.update(tri_kd=0.,edge_kd=0.,position=[1.,1.,.5])
        e,_,c,conn,_=self.fixture(cloths=[cloth],substeps=4,fba=dict(contact_stiffness=1000.),
                                  fba_coupling=dict(direction='two_way'))
        e.step()
        shapes=list(e.model.shape_label)
        pair=[next(i for i,n in enumerate(shapes) if n.endswith('/pad')),next(i for i,n in enumerate(shapes) if 'wall' in n)]
        result=self.motion(c,conn,stop_if=dict(shape_pair=pair,max_force_N=.5))
        self.assertEqual(result['status'],'STOPPED',result)
        data=result['data']
        self.assertGreater(data['steps_advanced'],0)
        self.assertGreaterEqual(data['contact']['sum_force_norm_N'],.5)
        self.assertEqual(data['contact']['step'],e.step_count)

    def test_yaw_of_y_up_body(self):
        from ars.world.physics.probes.motion_monitor import MotionMonitor
        from ars.base.contracts.world_frame import compose_pose
        import math
        q=[math.sqrt(.5),0.,0.,math.sqrt(.5)]
        e,*_=self.fixture(bodies=[dict(name='box',half_extents=[.02]*3,position=[1.,1.,.5],quaternion=q)])
        m=MotionMonitor(e,dict(instance='arm',stop_if=[dict(entity='box',tilt_rad=.001)]))
        with e.read_state() as state:
            poses=state.body_q.numpy()
            i=m.bodies['box']
            poses[i,3:]=compose_pose([0,0,0,0,0,math.sqrt(.5),math.sqrt(.5)],[0,0,0,*q])[3:]
            state.body_q.assign(poses)
            self.assertFalse(m.sample(state,1))
            poses[i,3:]=compose_pose([0,0,0,math.sin(.1),0,0,math.cos(.1)],[0,0,0,*poses[i,3:]])[3:]
            state.body_q.assign(poses)
            self.assertTrue(m.sample(state,2))
            self.assertAlmostEqual(m.hit['value'],.2,places=5)

    def test_interpolation_and_measured_seed_bound(self):
        e,s,c,connection,_=self.fixture()
        solver=TcpSolver(e,'arm');q=[.08]
        fk=solver.local.read_kinematics('robot_fk',{'q':q})
        got=solver.local.read_kinematics('robot_ik',dict(seed=q,target_pose_in_base=fk['pose'],max_joint_delta={'j':.01}))
        self.assertFalse(got['delta_satisfied']);self.assertAlmostEqual(got['diagnostics']['measured_q']['j'],0)
        self.assertGreater(abs(got['diagnostics']['joint_delta']['j']),.07)
        self.assertEqual(got['diagnostics']['units'],{'j':'m'})
        live=solver.local.read_kinematics('robot_ik',dict(seed=None,target_pose_in_base=fk['pose']))
        self.assertEqual(live['diagnostics']['seed_source'],'measured')
        rejected=self.command(c,connection,'tcp_target',dict(instance='arm',position=fk['pose'][:3],quaternion=fk['pose'][3:],ik={'max_joint_delta':{'j':.01}}),'ik-bound')
        self.assertEqual(rejected['status'],'REJECTED',rejected)
        self.assertEqual(e.step_count,0)
        targets=[];write=e.robots.set_actuator_controls
        def record(*a,**kw):targets.append(a[1]['a']);return write(*a,**kw)
        with patch.object(e.robots,'set_actuator_controls',record):result=self.motion(c,connection)
        self.assertEqual(result['status'],'APPLIED',result)
        self.assertEqual(result['data']['steps_advanced'],100)
        self.assertAlmostEqual(targets[-1],.1)
        self.assertTrue(all(abs(b-a)<=.0011 for a,b in zip([0]+targets,targets)))
        self.assertEqual(result['data']['final_target'],{'j':.1})

    def test_too_few_steps_end_short_and_say_so(self):
        e,s,c,connection,_=self.fixture()
        shapes=list(e.model.shape_label)
        pair=[next(i for i,n in enumerate(shapes) if n.endswith('/pad')),next(i for i,n in enumerate(shapes) if 'wall' in n)]
        from ars.front.agent_terminal.tools.core import ArsTools
        write=e.robots.set_actuator_controls
        for rid,extra in (('legacy',{}),('settle',dict(settle=True)),
                          ('guarded',dict(settle=True,stop_if=dict(shape_pair=pair,max_force_N=1e6)))):
            with self.subTest(rid):
                targets=[]
                def record(*a,**kw):targets.append(a[1]['a']);return write(*a,**kw)
                with patch.object(e.robots,'set_actuator_controls',record):
                    result=self.command(c,connection,'robot_motion',
                                        dict(instance='arm',tcp='default',targets={'j':.1},steps=10,max_step_delta={'j':.0011},**extra),rid)
                self.assertEqual(result['status'],'APPLIED',result)
                self.assertTrue(result['data']['completed'])
                self.assertEqual(result['data']['reached'],{'j':False})
                self.assertEqual(ArsTools.motion_receipt(result)['data']['reached'],{'j':False})
                self.assertEqual(len(targets),10)
                self.assertTrue(all(abs(b-a)<=.0011+1e-12 for a,b in zip(targets,targets[1:])))
                self.assertLess(targets[-1],.1)
                if rid=='legacy':self.assertAlmostEqual(targets[-1],result['data']['initial_q']['j']+.011)
                if rid=='guarded':self.assertNotIn('joint_motion',s._tcp_goals.get('arm') or {})

    def test_real_contact_stop_and_invalid_initial_sample(self):
        e,s,c,connection,_=self.fixture()
        shapes=list(e.model.shape_label)
        pair=[next(i for i,n in enumerate(shapes) if n.endswith('/pad')),next(i for i,n in enumerate(shapes) if 'wall' in n)]
        result=self.motion(c,connection,stop_if=dict(shape_pair=pair,max_force_N=.5))
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertEqual(result['data']['targets_written'],0)
        e.step(1)
        p=dict(instance='arm',tcp='default',targets={'j':.1},steps=100,max_step_delta={'j':.0011},stop_if=dict(shape_pair=pair,max_force_N=.5))
        result=self.command(c,connection,'robot_motion',p,'contact')
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertEqual(result['data']['reason'],'contact force threshold')
        self.assertGreater(result['data']['steps_advanced'],0)
        self.assertLess(result['data']['steps_advanced'],100)
        self.assertEqual(result['data']['steps_advanced'],result['data']['targets_written'])
        from ars.front.agent_terminal.tools.core import ArsTools
        reference=ArsTools.motion_receipt(result)['receipt']
        self.assertEqual(reference['identity'],s.context.identity())
        stored=self.command(c,connection,reference['query'],{'request_id':reference['request_id']},'lookup')
        self.assertEqual(stored['data'],result)
        path=s.context.path/('command-'+hashlib.sha256(reference['request_id'].encode()).hexdigest()+'.json')
        self.assertEqual(json.loads(path.read_text()),result)
        with e.read_state() as state:sample=read_contact_forces(e,state)
        self.assertTrue(sample['sample_valid']);self.assertTrue(sample['contacts'])

    def test_interrupt_lease_generation_and_partial_fault(self):
        for mode in ('interrupt','lease','fault'):
            with self.subTest(mode=mode):
                e,s,c,connection,loop=self.fixture()
                def stop():
                    if e.step_count==3:
                        if mode=='interrupt':c.interrupt_step(dict(client_id=connection.id,request_id='motion',reason='agent interrupt'))
                        elif mode=='lease':connection.alive.clear()
                        else:raise RuntimeError('fixture failure')
                loop.stream.service=stop
                result=self.motion(c,connection)
                self.assertEqual(result['status'],'INTERRUPTED' if mode=='interrupt' else 'STOPPED',result)
                self.assertEqual(result['data']['steps_advanced'],3)
                self.assertEqual(result['data']['targets_written'],3)
        e,s,c,connection,_=self.fixture()
        outsider=_Connection()
        self.assertEqual(self.motion(c,outsider)['status'],'REJECTED')
        p=dict(instance='arm',tcp='default',targets={'j':.1},steps=100,max_step_delta={'j':.0011})
        self.assertEqual(self.command(c,connection,'robot_motion',p,generation=1)['status'],'REJECTED')
        self.assertEqual(e.step_count,0)

    def test_trial_verdict_stops_motion_at_its_slice(self):
        e,s,c,connection,loop=self.fixture()
        def observe(state):
            if state['step']>=2:trial.verdict=dict(state='succeeded')
        trial=c.trial=SimpleNamespace(slice_steps=2,verdict=None,events=[],observe=observe)
        result=self.motion(c,connection)
        self.assertEqual(result['status'],'INTERRUPTED',result)
        self.assertEqual(result['data']['steps_advanced'],2)

    def test_invalid_feedback_stops_partial_execution(self):
        e,s,c,connection,_=self.fixture();e.step(1)
        shapes=list(e.model.shape_label)
        pair=[next(i for i,n in enumerate(shapes) if n.endswith('/pad')),next(i for i,n in enumerate(shapes) if 'wall' in n)]
        def invalid(execution,state,**kwargs):
            sample=read_contact_forces(execution,state,**kwargs)
            if execution.step_count>=4:sample.update(complete=False,truncated=True)
            return sample
        with patch('ars.world.physics.probes.contact_forces.read_contact_forces',invalid):
            result=self.motion(c,connection,stop_if=dict(shape_pair=pair,max_force_N=1000))
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertEqual(result['data']['steps_advanced'],3)
        self.assertEqual(result['data']['targets_written'],3)
        self.assertIn('incomplete sample',result['data']['reason'])

    def test_joint_effort_limit_from_actuator_forcerange(self):
        def slide(forcerange):
            return ('''<mujoco model="neutral"><option gravity="0 0 0"/><worldbody><body name="base"><geom name="base_geom" type="sphere" size=".01" mass="2"/>
        <body name="slider" pos="0 0 .5"><joint name="j" type="slide" axis="1 0 0" range="-.2 .2" damping="2"/>
        <geom name="pad" type="sphere" size=".05" mass="1"/><site name="tool"/></body></body></worldbody>
        <actuator><general name="a" joint="j" gainprm="2000" biastype="affine" biasprm="1 -2000 -20" ctrlrange="-.2 .2" '''
                    + forcerange + '''/></actuator><keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>''')
        e,_,c,conn,_=self.fixture(slide_xml=slide('forcerange="-30 30"'))
        result=self.motion(c,conn,stop_if=[dict(joint='j',effort_fraction=.5)])
        self.assertEqual(result['status'],'STOPPED',result)
        self.assertEqual(result['data']['reason'],'effort_fraction')
        self.assertGreaterEqual(result['data']['stop']['value'],.5)
        self.assertLess(result['data']['stop']['value'],1.)
        e,_,c,conn,_=self.fixture(slide_xml=slide(''))
        result=self.motion(c,conn,stop_if=[dict(joint='j',effort_fraction=.5)])
        self.assertNotIn(result['status'],('STOPPED','COMPLETED'),result)
        self.assertIn('joint has no declared effort limit',json.dumps(result))

    def test_nonposition_servo_is_rejected(self):
        e,s,c,connection,_=self.fixture(servo=False)
        result=self.motion(c,connection)
        self.assertEqual(result['status'],'REJECTED',result)
        self.assertEqual(e.step_count,0)

    def test_nonfinite_final_read_preserves_durable_partial_facts(self):
        from ars.world.robots.ik.local import LocalKinematics
        e,s,c,connection,_=self.fixture()
        measured=LocalKinematics.measured_joints;calls=[]
        def invalid_final(local):
            calls.append(True)
            return measured(local) if len(calls)==1 else {'j':float('nan')}
        with patch.object(LocalKinematics,'measured_joints',invalid_final):
            result=self.motion(c,connection,steps=8,max_step_delta={'j':.04})
        self.assertEqual(result['status'],'STOPPED',result)
        data=result['data'];self.assertFalse(data['completed'])
        self.assertEqual(data['steps_advanced'],8);self.assertEqual(data['targets_written'],8)
        self.assertAlmostEqual(data['final_target']['j'],.1);self.assertIsNone(data['final_q'])
        self.assertIsNone(data['tracking_error']);self.assertIn('nonfinite',data['final_q_reason'])
        path=s.context.path/('command-'+hashlib.sha256(result['request_id'].encode()).hexdigest()+'.json')
        def invalid(value):raise AssertionError('nonfinite JSON constant '+value)
        self.assertEqual(json.loads(path.read_text(),parse_constant=invalid),result)

if __name__=='__main__':unittest.main()
