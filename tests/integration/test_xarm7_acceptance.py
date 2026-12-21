"""xArm7 single-arm and two-instance physical acceptance."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.assets.sources import digest
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]


def run(root):
    pack = ROOT/'content/robots/arms/ufactory-xarm7'
    source = ROOT/'third_party/mujoco_menagerie'
    manifest = pack/'manifest.json'
    prepared = RobotManager(source, root/'cache').prepare(manifest)
    native = mujoco.MjModel.from_xml_path(str(prepared.xml))
    reference = mujoco.MjData(native)
    mujoco.mj_resetDataKeyframe(native, reference, native.key('home').id)
    mujoco.mj_forward(native, reference)
    tcp = reference.site('link_tcp').xpos.copy()
    quat = Rotation.from_matrix(reference.site('link_tcp').xmat.reshape(3, 3)).as_quat()
    ranges = np.degrees(native.jnt_range[:7])
    expected = [[-360, 360], [-118, 120], [-360, 360], [-11, 225], [-360, 360], [-97, 180], [-360, 360]]
    metrics = dict(joint_limit_error_deg=float(abs(ranges-expected).max()),
                   actuator_joint_limit_error_rad=float(abs(native.actuator_ctrlrange[:7]-native.jnt_range[:7]).max()))

    def scene(name, instances, grasp=False):
        robots = [dict(name=n, pack=str(manifest), source_root=str(source), position=p) for n, p in instances]
        config = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2,
                      solver_iterations=100, contact_gap=0, bodies=[], ground_height=-1, robots=robots)
        if grasp:
            obj = root/'object'; (obj/'cylinder').mkdir(parents=True)
            # Cylinder centred on link_tcp: its top (gripper-base z 122 mm) clears the real palm (base_link mesh to 103.1 mm)
            # and inner knuckles, so only the finger pads (z 124.8-161.8 mm) hold it; +25 mm overlapped the palm by 6 mm.
            center = [float(tcp[0]), float(tcp[1]), float(tcp[2])]
            xml = obj/'cylinder/model.xml'
            xml.write_text('<mujoco model="neutral_object"><worldbody><body name="cylinder" pos="'+ ' '.join(map(str,center)) +'">'
                           '<freejoint name="cylinder_root"/><geom name="can" type="cylinder" size=".025 .05" mass=".15" friction=".5 .005 .0001"/>'
                           '</body></worldbody></mujoco>')
            (obj/'semantics.json').write_text('{}')
            (obj/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files={'cylinder/model.xml':digest(xml)})))
            object_manifest = obj/'manifest.json'
            object_manifest.write_text(json.dumps(dict(schema_version=2, id='xarm-test-cylinder', source='local_robot', entry='cylinder/model.xml',
                semantics='semantics.json', semantics_sha256=digest(obj/'semantics.json'))))
            config['objects'] = [dict(name='object', pack=str(object_manifest), pack_sha256=digest(object_manifest), source_root=str(obj), position=[0,0,0])]
            config['statics'] = [dict(name='table', kind='box', half_extents=[.2,.2,.025], position=[center[0],center[1],center[2]-.075], friction=.5)]
        path = root/(name+'.json'); path.write_text(json.dumps(config))
        return compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=root/'cache')

    def label(model, kind, ending):
        count = model.ngeom if kind == 'geom' else model.nbody
        return next(i for i in range(count) if getattr(model, kind)(i).name.find(ending) >= 0)

    def contacts(e):
        return [float(c.dist) for c in e.solver.mj_data.contact if c.dist < 0]

    e = scene('single', [('arm',[0,0,0])])
    try:
        m, d = e.solver.mj_model, e.solver.mj_data
        initial, rotations = d.xpos.copy(), d.xquat.copy()
        metrics['initial_penetration_m'] = max([0]+[-v for v in contacts(e)])
        e.step(200)
        metrics['rest'] = dict(displacement_m=float(np.linalg.norm(d.xpos-initial,axis=1).max()),
            rotation_deg=float(np.degrees(2*np.arccos(np.clip(abs(np.sum(d.xquat*rotations,axis=1)),0,1))).max()))
        a,b = [label(m,'geom',n) for n in ('left_finger_pad_2','right_finger_pad_2')]
        curve=[]
        for ctrl in np.linspace(0,255,9):
            e.robots.set_actuator_controls('arm', {'gripper':float(ctrl)}); e.step(200)
            delta=d.geom_xpos[b]-d.geom_xpos[a]; axis=delta/np.linalg.norm(delta)
            support=sum(float(abs(d.geom_xmat[g].reshape(3,3).T@axis)@m.geom_size[g]) for g in (a,b))
            curve.append([float(ctrl),float(np.linalg.norm(delta)-support)*1000])
        metrics['curve_ctrl_gap_mm']=curve
        e.robots.set_actuator_controls('arm', {'gripper':0.}); e.step(200)
        solver=TcpSolver(e,'arm')
        metrics['ik']=[]
        for delta in ([.02,0,0],[0,.02,.02],[-.02,-.02,.04]):
            result=solver.local.read_kinematics('robot_ik',dict(seed=None,target_pose_in_base=[*(tcp+delta),*quat]))
            metrics['ik'].append(dict(**result['residual'],within_tolerance=result['within_tolerance'],collision_free=result['diagnostics']['collision_free']))
        metrics['finite']=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        metrics['fault']=e.fault
    finally: e.close()

    print('REST_SWEEP_IK '+json.dumps(metrics),flush=True)
    e=scene('grasp',[('arm',[0,0,0])],grasp=True)
    try:
        m,d=e.solver.mj_model,e.solver.mj_data; obj=label(m,'body','cylinder')
        e.step(100); start=d.xpos[obj].copy()
        e.robots.set_actuator_controls('arm',{'gripper':255.}); e.step(200)
        solver=TcpSolver(e,'arm')
        max_delta=0.; penetration=0.
        def move(position):
            nonlocal max_delta,penetration
            result=solver.solve([*position,*quat],budget_s=None)
            before={name:float(d.ctrl[i]) for i,name in enumerate(['act1','act2','act3','act4','act5','act6','act7'])}
            for alpha in np.linspace(0,1,150):
                values={name:before[name]+float(alpha)*(value-before[name]) for name,value in result['inputs'].items()}
                max_delta=max(max_delta,max(abs(result['inputs'][name]-before[name])/149 for name in before))
                e.robots.set_actuator_controls('arm',values); e.step(1)
                penetration=max(penetration,max([0]+[-v for v in contacts(e)]))
            e.step(100)
            return dict(position_error_m=result['position_error_m'],orientation_error_rad=result['orientation_error_rad'],collision_free=result['collision_free'])
        lift=move(tcp+[0,0,.1]); lifted=d.xpos[obj].copy()
        desc=descriptors(e)[0]
        def relative():
            tcp_pose=np.asarray(pose(e,desc)); return Rotation.from_quat(tcp_pose[3:]).inv().apply(d.xpos[obj]-tcp_pose[:3])
        held=relative(); slip=0.
        for _ in range(200):
            e.step(1); slip=max(slip,float(np.linalg.norm(relative()-held)))
        lower=move(tcp)
        e.robots.set_actuator_controls('arm',{'gripper':0.}); e.step(200)
        metrics['grasp']=dict(lift_m=float(lifted[2]-start[2]),hold_slip_m=slip,place_error_m=float(np.linalg.norm(d.xpos[obj]-start)),
            penetration_m=penetration,max_step_delta_rad=max_delta,lift_ik=lift,lower_ik=lower,fault=e.fault)
    finally: e.close()

    e=scene('bimanual',[('left',[0,.2,-.12]),('right',[0,-.2,-.12])])
    try:
        d=e.solver.mj_data; initial=d.xpos.copy()
        metrics['bimanual']=dict(initial_penetration_m=max([0]+[-v for v in contacts(e)]))
        e.step(200)
        metrics['bimanual'].update(displacement_m=float(np.linalg.norm(d.xpos-initial,axis=1).max()),fault=e.fault)
    finally: e.close()
    return metrics


class XArm7Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.metrics=run(Path(cls.directory.name))
        line=json.dumps(cls.metrics,sort_keys=True)
        print('XARM7_ACCEPTANCE '+line,flush=True)
        if os.environ.get('ARS_PHYSICS_ACCEPTANCE_OUT'):
            Path(os.environ['ARS_PHYSICS_ACCEPTANCE_OUT']).write_text(line+'\n')

    def test_limits_health_and_rest(self):
        r=self.metrics
        self.assertLess(r['joint_limit_error_deg'],.03)
        self.assertEqual(r['actuator_joint_limit_error_rad'],0.)
        self.assertEqual(r['initial_penetration_m'],0.)
        self.assertTrue(r['finite']); self.assertIsNone(r['fault'])
        self.assertLess(r['rest']['displacement_m'],.001)
        self.assertLess(r['rest']['rotation_deg'],.5)
        self.assertEqual(r['bimanual']['initial_penetration_m'],0.)
        self.assertLess(r['bimanual']['displacement_m'],.001)
        self.assertIsNone(r['bimanual']['fault'])

    def test_gripper_sweep(self):
        curve=np.array(self.metrics['curve_ctrl_gap_mm'])
        self.assertLessEqual(abs(curve[0,1]-84),2.)
        self.assertLessEqual(abs(curve[-1,1]),2.)
        self.assertTrue(np.all(np.diff(curve[:,1])<=.1))

    def test_reachable_tcp(self):
        for row in self.metrics['ik']:
            self.assertLess(row['position_error_m'],.001)
            self.assertLess(row['orientation_error_rad'],.01)
            self.assertTrue(row['collision_free']); self.assertTrue(row['within_tolerance'])

    def test_grasp_hold_place(self):
        row=self.metrics['grasp']
        self.assertIsNone(row['fault'])
        self.assertLess(abs(row['lift_m']-.1),.005)
        self.assertLess(row['hold_slip_m'],.005)
        self.assertLess(row['place_error_m'],.01)
        self.assertLessEqual(row['penetration_m'],.003)
        self.assertLessEqual(row['max_step_delta_rad'],.02)


if __name__=='__main__': unittest.main()
