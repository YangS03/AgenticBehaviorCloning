import json, os, unittest
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, descriptors
from ars.world.robots.manager import RobotManager
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

from test_physics_tabletop_acceptance import Tabletop

repo=Path(__file__).resolve().parents[2]
fixtures=Path(__file__).with_name('fixtures')/'hf_desk_arms_grasp.json'

class Rig(Tabletop):
    def __init__(self,name,device):
        ctx=RunContext.create(task_id='hf-desk-grasp',candidate_commit='0'*40)
        pack=next((repo/'content/robots').rglob(f'{name}/manifest.json')).parent; manifest=pack/'manifest.json'
        source=pack
        prepared=RobotManager(source,ctx.cache).prepare(manifest)
        pm=mujoco.MjModel.from_xml_path(str(prepared.xml)); pd=mujoco.MjData(pm)
        mujoco.mj_resetDataKeyframe(pm,pd,pm.key(prepared.ir.semantics['home']).id)
        joints=prepared.ir.semantics['joint_groups']['arm']; count=len(joints)
        fixture=json.loads(fixtures.read_text())[name]
        initial=dict(zip(joints,fixture['q']))
        self.x=fixture['x']; self.table=fixture['table']; self.quaternion=fixture['quaternion']
        self.surface=fixture['surface']; self.object_xyz=fixture['object_xyz']; self.pad_local=np.array(fixture['pad_local']); self.trace=[]; self.phase='initial'
        obj=ctx.temporary/'object'; (obj/'cylinder').mkdir(parents=True)
        xml=obj/'cylinder/model.xml'
        xml.write_text(f'<mujoco model="neutral_object"><worldbody><body name="cylinder" pos="{self.object_xyz[0]} {self.object_xyz[1]} {self.object_xyz[2]}"><freejoint name="cylinder_root"/><geom name="can" type="cylinder" size=".033 .06" mass=".35" friction=".5 .005 .0001"/></body></worldbody></mujoco>')
        (obj/'semantics.json').write_text('{}')
        (obj/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',files={'cylinder/model.xml':digest(xml)})))
        om=obj/'manifest.json'; om.write_text(json.dumps(dict(schema_version=2,id='grasp-can',source='local_robot',entry='cylinder/model.xml',semantics='semantics.json',semantics_sha256=digest(obj/'semantics.json'))))
        scene=dict(schema_version=1,solver='mujoco',control_hz=100,substeps=4,solver_iterations=100,contact_gap=0,bodies=[],ground_height=-1,
            robots=[dict(name='arm',pack=str(manifest),source_root=str(source),position=[0,0,0],initial_joints=initial)],
            objects=[dict(name='object',pack=str(om),pack_sha256=digest(om),source_root=str(obj),position=[0,0,0])],
            statics=[dict(name='table',kind='box',half_extents=[.065,.065,.025],position=[self.object_xyz[0],self.object_xyz[1],self.surface-.025],friction=.5)])
        path=ctx.temporary/'scene.json'; path.write_text(json.dumps(scene))
        self.e=compile_scene(load_project(path)[0],device=device,use_cuda_graph=False,cache=ctx.cache)
        self.svc=CommandService(self.e,ctx); self.seq=0; self.mujoco=mujoco; self.m=self.e.solver.mj_model
        self.cuda=not self.e.solver.use_mujoco_cpu; self.md=mujoco.MjData(self.m) if self.cuda else None
        self.overflow=dict(events=0,nacon_max=0,nefc_max=0)
        self.desc=descriptors(self.e)[0]; self.kin=TcpSolver(self.e,'arm'); self.pen=0.; self.pen_pair=''; self.finite=True; self.motion=[]
        self.body=next(i for i in range(self.m.nbody) if self.m.body(i).name.endswith('cylinder'))
        self.grip_name=self.desc['channels']['gripper']['actuators'][0]
        self.maximum=.05
        self.grip_command=float(pd.ctrl[-1]); self.fingers=[i for i in range(self.m.nbody) if self.m.body(i).name.endswith(('_gripper_link1','_gripper_link2'))]
        self.finger_q=[self.m.jnt_qposadr[self.m.body_jntadr[b]] for b in self.fingers]; self.coupling_error=0.
        self.bounds=dict(zip(prepared.ir.semantics['channels']['arm']['actuators'],pm.actuator_ctrlrange[:count]))
    def settle(self,steps):
        for _ in range(steps):
            self.e.step(1); d=self.data(); self.finite &= bool(np.isfinite(d.qpos).all()); self.coupling_error=max(self.coupling_error,abs(float(d.qpos[self.finger_q].sum())))
            for b1,b2,dist,g1,g2,index in self.contacts(d):
                if -dist>self.pen:
                    self.pen=-dist; self.pen_pair=self.m.geom(g1).name+'|'+self.m.geom(g2).name
    def pad(self):
        d=self.data(); return np.mean([d.xpos[b]+d.xmat[b].reshape(3,3)@self.pad_local for b in self.fingers],axis=0)
    def grip(self,value):
        for v in np.linspace(self.grip_command,value,101)[1:]:
            self.call('actuators',dict(instance='arm',values={self.grip_name:float(v)})); self.settle(1)
        self.grip_command=value; self.settle(100)
    def move(self,z):
        solved=self.kin.local.read_kinematics('robot_ik',dict(seed=None,target_pose_in_base=[self.x,0,z+self.table,*self.quaternion]))
        self.motion.append(solved)
        if not solved['within_tolerance']: raise AssertionError('IK approach failed: '+json.dumps(solved))
        targets=solved['joints']
        home=self.kin.local.measured_joints(); acts=self.desc['channels']['arm']['actuators']
        for t in np.linspace(0,1,151)[1:]:
            values={a:float(np.clip((1-t)*home[j]+t*targets[j],*self.bounds[a])) for a,j in zip(acts,home)}
            self.call('actuators',dict(instance='arm',values=values)); self.settle(1)
            if round(t*150)%10==0: self.trace.append(dict(phase=self.phase,command_tcp_z=z+self.table,actual_tcp=self.tcp().tolist(),pad=self.pad().tolist(),object=self.data().xpos[self.body].tolist()))
        self.settle(100)
    def close(self): self.svc.close(); self.e.close()

def run(name,device):
    s=Rig(name,device)
    try:
        s.grip(s.maximum); start=s.data().xpos[s.body].copy()
        s.move(.22); s.move(.10); s.grip(0.)
        coupled=abs(float(s.data().qpos[s.finger_q].sum()))
        phases=dict(closed_tcp=s.tcp().tolist(),closed_object=s.data().xpos[s.body].tolist())
        phases['closed_pad']=s.pad().tolist(); s.phase='lift'; s.move(.20)
        lifted=s.data().xpos[s.body].copy()
        phases.update(lift_tcp=s.tcp().tolist(),lifted_object=lifted.tolist(),lift_pad=s.pad().tolist(),command_lift_tcp_z=.33)
        phases['lift_relative_change_m']=float(np.linalg.norm((lifted-s.pad())-(np.array(phases['closed_object'])-phases['closed_pad'])))
        def relative():
            tcp=s.kin.local.read_kinematics('robot_fk',dict(q=list(s.kin.local.measured_joints().values())))['pose']
            return Rotation.from_quat(tcp[3:]).inv().apply(s.data().xpos[s.body]-s.pad())
        held=relative(); slip=0.; forces=[]
        for _ in range(200):
            s.settle(1); slip=max(slip,float(np.linalg.norm(relative()-held)))
            d=s.data(); coupled=max(coupled,abs(float(d.qpos[s.finger_q].sum()))); force=0.; f6=np.zeros(6)
            for b1,b2,dist,g1,g2,i in s.contacts(d):
                if s.body in (b1,b2) and b1!=0 and b2!=0:
                    mujoco.mj_contactForce(s.m,d,i,f6); force+=abs(float(f6[0]))
            forces.append(force)
        s.phase='place'; s.move(.10); s.grip(s.maximum); s.phase='retreat'; s.move(.22)
        result=dict(device=device,loaded_coupling_error_m=coupled,coupling_peak_m=s.coupling_error,lift_m=float(lifted[2]-start[2]),hold_slip_m=slip,place_error_m=float(np.linalg.norm(s.data().xpos[s.body]-start)),penetration_m=s.pen,penetration_pair=s.pen_pair,contact_force_N=[min(forces),max(forces)],finite=s.finite,overflow=s.overflow,fault=s.e.fault,motions=s.motion,phases=phases,trace=s.trace)
        result['pass']=bool(.095<=result['lift_m']<=.105 and slip<=.005 and result['place_error_m']<=.01 and s.pen<=.003 and s.finite and s.overflow['events']==0 and s.e.fault is None)
        return result
    finally: s.close()

class HfDeskArmsGrasp(unittest.TestCase):
    def test_contact_grasp(self):
        for name in ('agilex-piper-x','agilex-nero'):
            with self.subTest(name=name):
                row=run(name,os.environ.get('ARS_TEST_DEVICE','cpu'))
                print('HF_DESK_GRASP '+json.dumps(dict(name=name,**row)),flush=True)
                self.assertTrue(np.isfinite([r['pad'] for r in row['trace']]).all())
                self.assertGreaterEqual(row['lift_m'],.095)
                self.assertLessEqual(row['lift_m'],.105)
                self.assertLessEqual(row['hold_slip_m'],.005)
                self.assertLessEqual(row['place_error_m'],.01)
                self.assertLessEqual(row['penetration_m'],.003)
                self.assertLess(row['loaded_coupling_error_m'],.0001)
                self.assertTrue(row['finite'])
                self.assertEqual(row['overflow']['events'],0)
                self.assertIsNone(row['fault'])


if __name__ == '__main__': unittest.main()
