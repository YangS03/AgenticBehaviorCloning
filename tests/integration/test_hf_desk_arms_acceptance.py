"""Fixed-base HF desk-arm pack acceptance on the ARS CPU and CUDA owners."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import TcpSolver
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('agilex-piper-x', 'agilex-nero', 'arx-l5', 'galaxea-a1-fixed-gripper')
DEVICE = os.environ.get('ARS_TEST_DEVICE','cpu')


def measure(name, folder):
    print('HF_MEASURE '+name,flush=True)
    pack = next((ROOT/'content/robots').rglob(f'{name}/manifest.json')).parent
    manifest = pack/'manifest.json'
    source = ROOT/'third_party/mujoco_menagerie' if name == 'arx-l5' else pack
    prepared = RobotManager(source, folder/'cache').prepare(manifest)
    m = mujoco.MjModel.from_xml_path(str(prepared.xml)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(prepared.ir.semantics['home']).id)
    mujoco.mj_forward(m, d)
    start, rotation = d.xpos.copy(), d.xquat.copy()
    contacts = [dict(a=m.geom(c.geom1).name, b=m.geom(c.geom2).name, distance_m=float(c.dist)) for c in d.contact if c.dist < 0]
    for _ in range(1000): mujoco.mj_step(m, d)
    result = dict(home_contacts=contacts, hold_m=float(np.linalg.norm(d.xpos-start,axis=1).max()),
                  hold_deg=float(np.degrees(2*np.arccos(np.clip(abs(np.sum(rotation*d.xquat,axis=1)),0,1))).max()),
                  finite=bool(np.isfinite(d.qpos).all()), joint_limits=m.jnt_range.tolist(), actuator_limits=m.actuator_ctrlrange.tolist())
    result['effort_limits'] = m.actuator_forcerange.tolist()
    result['gripper'] = []
    result['mass_kg'] = float(m.body_mass.sum())
    result['inertias'] = [dict(body=m.body(i).name,mass=float(m.body_mass[i]),com=m.body_ipos[i].tolist(),principal=m.body_inertia[i].tolist(),positive=bool(np.all(m.body_inertia[i]>0)),triangle=bool(2*m.body_inertia[i].max()<=m.body_inertia[i].sum()+1e-12)) for i in range(1,m.nbody) if m.body_mass[i]>0]
    if name != 'galaxea-a1-fixed-gripper':
        actuator = m.actuator(prepared.ir.semantics['channels']['gripper']['actuators'][0]).id
        for command in np.linspace(*m.actuator_ctrlrange[actuator],9):
            d.ctrl[actuator] = command
            for _ in range(500): mujoco.mj_step(m, d)
            result['gripper'].append(dict(command=float(command), opening_m=float(d.qpos[-2]-d.qpos[-1]), coupling_error_m=float(d.qpos[-2]+d.qpos[-1])))
    scene = folder/(name+'.json')
    scene.write_text(json.dumps(dict(schema_version=1,solver='mujoco',control_hz=100,substeps=2,solver_iterations=100,bodies=[],ground_height=-10,
        robots=[dict(name='arm',pack=str(manifest),source_root=str(source),position=[0,0,0])])) )
    e = compile_scene(load_project(scene)[0],device=DEVICE,use_cuda_graph=False,cache=folder/'cache')
    try:
        with e.read_state() as state: initial = state.body_q.numpy().copy()
        e.step(200)
        with e.read_state() as state: final = state.body_q.numpy().copy()
        result['ars_hold_m'] = float(np.linalg.norm(final[:,:3]-initial[:,:3],axis=1).max())
        result['ars_hold_deg'] = float(np.degrees(2*np.arccos(np.clip(abs(np.sum(final[:,3:]*initial[:,3:],axis=1)),0,1))).max())
        result['device'] = DEVICE
        result['fault'] = e.fault
        result['ars_gripper'] = []
        if name != 'galaxea-a1-fixed-gripper':
            ctx=RunContext.create(task_id='hf-desk-sweep',candidate_commit='0'*40,root=folder/'runs',cache=folder/'cache')
            svc=CommandService(e,ctx)
            native=prepared.ir.semantics['channels']['gripper']['actuators'][0]
            for seq,command in enumerate(np.linspace(*m.actuator_ctrlrange[actuator],9)):
                reply=svc.execute(dict(schema='ars.command.v1',request_id='sweep-'+str(seq),generation=e.generation,name='actuators',payload=dict(instance='arm',values={native:float(command)})))
                if reply['status']!='APPLIED': raise AssertionError(reply)
                e.step(200)
                if e.solver.use_mujoco_cpu: md=e.solver.mj_data
                else:
                    import mujoco_warp
                    md=mujoco.MjData(e.solver.mj_model)
                    mujoco_warp.get_data_into(md,e.solver.mj_model,e.solver.mjw_data)
                result['ars_gripper'].append(dict(command=float(command),opening_m=float(md.qpos[-2]-md.qpos[-1]),coupling_error_m=float(md.qpos[-2]+md.qpos[-1])))
            svc.close()
        local = TcpSolver(e,'arm').local; home = local.measured_joints(); result['ik'] = []
        for offset in (.02,-.02,.04):
            q = list(home.values()); q[0] += offset
            target = local.read_kinematics('robot_fk',dict(q=q))['pose']
            result['ik'].append(local.read_kinematics('robot_ik',dict(seed=None,target_pose_in_base=target)))
    finally: e.close()
    result['source_bytes'] = sum(p.stat().st_size for p in pack.rglob('*') if p.is_file())
    return result


class HfDeskArmsAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.metrics = {name: measure(name,Path(cls.folder.name)) for name in NAMES}
        print('HF_DESK_ARMS '+json.dumps(cls.metrics),flush=True)

    def test_hold_and_initial_collision(self):
        for name, row in self.metrics.items():
            with self.subTest(name=name):
                self.assertTrue(row['finite']); self.assertIsNone(row['fault'])
                self.assertFalse(row['home_contacts'])
                if name != 'galaxea-a1-fixed-gripper':
                    self.assertLess(row['hold_m'],.001); self.assertLess(row['hold_deg'],.5)
                    self.assertLess(row['ars_hold_m'],.001)
                    self.assertLess(row['ars_hold_deg'],.5)

    # Uncalibrated hold exceeds 1 mm; see docs/known-gaps/a1-uncalibrated-controller-hold.md (KG-ROB-008).
    @unittest.expectedFailure
    def test_a1_uncalibrated_controller_hold(self):
        self.assertLess(self.metrics['galaxea-a1-fixed-gripper']['ars_hold_m'],.001)

    def test_reachable_ik(self):
        for name, row in self.metrics.items():
            for solved in row['ik']:
                with self.subTest(name=name):
                    self.assertTrue(solved['within_tolerance'])
                    self.assertTrue(solved['diagnostics']['collision_free'])

    def test_gripper_sweep(self):
        for name in NAMES[:3]:
            with self.subTest(name=name):
                for curve in (self.metrics[name]['gripper'],self.metrics[name]['ars_gripper']):
                    self.assertLess(abs(curve[0]['opening_m']),.002)
                    self.assertLess(abs(curve[-1]['opening_m']-(.088 if name=='arx-l5' else .1)),.002)
                    self.assertTrue(np.all(np.diff([r['opening_m'] for r in curve])>=-.0001))
                    self.assertLess(max(abs(r['coupling_error_m']) for r in curve),.0001)

    def test_upstream_bytes(self):
        for name in NAMES:
            if name == 'arx-l5': continue
            pack = next((ROOT/'content/robots').rglob(f'{name}/manifest.json')).parent
            for row in json.loads((pack/'provenance.json').read_text())['upstream_files']:
                if 'local' not in row:
                    self.assertTrue(row['url'].endswith('/' + row['commit'] + '/' + row['path']), row)
                    self.assertRegex(row['sha256'], r'^[0-9a-f]{64}$')
                    continue
                self.assertEqual(hashlib.sha256((pack/row['local']).read_bytes()).hexdigest(),row['sha256'])

    def test_inertias_and_actuator_limits(self):
        for name,row in self.metrics.items():
            with self.subTest(name=name):
                self.assertTrue(all(r['positive'] and r['triangle'] for r in row['inertias']))
                count=7 if name=='agilex-nero' else 6
                np.testing.assert_allclose(row['joint_limits'][:count],row['actuator_limits'][:count],atol=1e-8)
                self.assertTrue(all(lo<0<hi for lo,hi in row['effort_limits']))


if __name__ == '__main__': unittest.main()
