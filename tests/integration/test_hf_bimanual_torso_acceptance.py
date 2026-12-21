"""Fixed arm pack loading, rest, Reachy coupling and grasp acceptance."""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation
from ars.world.assets.sources import digest
from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import TcpSolver, pose
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.bus import SimBus
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('rethink-baxter-left', 'rethink-baxter-right', 'dobot-nova2',
         'pollen-reachy2-left', 'pollen-reachy2-right', 'elite-cs66')
SERVO_ARMS = ('rethink-baxter-left', 'rethink-baxter-right', 'dobot-nova2', 'elite-cs66')
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def scene(pack, position=(0, 0, 0), quaternion=(0, 0, 0, 1)):
    manifest = pack/'manifest.json'
    # Light coupled finger links require a 1 ms step; 2.5/5 ms failed convergence.
    return dict(schema_version=1, solver='mujoco', control_hz=100, substeps=10,
                solver_iterations=100, contact_gap=0, bodies=[], ground_height=-10,
                robots=[dict(name='arm', pack=str(manifest),
                             source_root=str(pack), position=list(position), quaternion=list(quaternion))])


def compile_config(config, folder, device='cpu'):
    path = folder/'scene.json'
    path.write_text(json.dumps(config))
    return compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=folder.parent/'hf-bimanual-cache')


def refresh(execution, data):
    if not execution.solver.use_mujoco_cpu:
        import mujoco_warp
        mujoco_warp.get_data_into(data, execution.solver.mj_model, execution.solver.mjw_data)


def penetration(data):
    return max([0.] + [-float(c.dist) for c in data.contact])


def vendor_limits(name, model):
    if name.startswith('rethink'):
        names = [name.split('-')[-1]+'_'+n for n in ('s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2')]
    elif name == 'dobot-nova2':
        names = ['joint'+str(i) for i in range(1, 7)]
    elif name == 'elite-cs66':
        names = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
    else:
        names = [('l' if name.endswith('left') else 'r')+'_'+n for n in
                 ('shoulder_pitch', 'shoulder_roll', 'elbow_yaw', 'elbow_pitch', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
    if name in ('dobot-nova2', 'elite-cs66'):
        limits = np.deg2rad([360,180,156,360,360,360] if name=='dobot-nova2' else [360]*6)
        force = [100]*6 if name=='dobot-nova2' else [150]*3+[28]*3
        return dict(joint_or_position_range_error_rad=max(float(np.max(np.abs(model.joint(j).range-[-v,v]))) for j,v in zip(names,limits)),
                    effort_range_error_Nm=max(float(np.max(np.abs(model.actuator(j+'_motor').forcerange-[-f,f]))) for j,f in zip(names,force)))
    rows = json.loads((ROOT/'tests/fixtures/bimanual-vendor-limits.json').read_bytes())
    joints = rows['reachy2' if name.startswith('pollen') else 'baxter']['joints']
    errors = []
    effort_errors = []
    for j in names:
        expected = joints[j]['range']
        if name.startswith('pollen'):
            actual = model.actuator(j).ctrlrange
        else:
            actual = model.joint(j).range
            # The hardware specifications page of the maker; its URDF gives 100 N*m for s1.
            effort = 15 if '_w' in j else 50
            effort_errors.append(float(np.max(np.abs(model.actuator(j+'_motor').forcerange-[-effort, effort]))))
        errors.append(float(np.max(np.abs(actual-expected))))
    return dict(joint_or_position_range_error_rad=max(errors), effort_range_error_Nm=max(effort_errors, default=0.))


def run_pack(name, folder, device='cpu'):
    pack = next((ROOT/'content/robots').rglob(f'{name}/manifest.json')).parent
    prepared = RobotManager(pack, folder/'cache').prepare(pack/'manifest.json')
    native = mujoco.MjModel.from_xml_path(str(prepared.xml))
    data = mujoco.MjData(native)
    mujoco.mj_resetDataKeyframe(native, data, 0); mujoco.mj_forward(native, data)
    result = dict(pack=name, manifest_sha256=digest(pack/'manifest.json'), limits=vendor_limits(name, native),
                  native_home_penetration_m=penetration(data))
    result['home_contacts'] = [dict(geoms=[native.geom(int(g)).name for g in c.geom], distance_m=float(c.dist)) for c in data.contact if c.dist<0]
    result['mass_kg'] = float(native.body_mass.sum())
    result['inertia_min_kg_m2'] = float(native.body_inertia[native.body_mass>0].min())
    before = data.xpos.copy()
    for _ in range(1000): mujoco.mj_step(native, data)
    result['native_hold_m'] = float(np.linalg.norm(data.xpos-before, axis=1).max())
    execution = compile_config(scene(pack), folder, device)
    try:
        model = execution.solver.mj_model
        data = execution.solver.mj_data if execution.solver.use_mujoco_cpu else mujoco.MjData(model)
        refresh(execution, data)
        initial, rotation = data.xpos.copy(), data.xquat.copy()
        result['owner_home_penetration_m'] = penetration(data)
        execution.step(200)
        refresh(execution, data)
        result['owner_hold_m'] = float(np.linalg.norm(data.xpos-initial, axis=1).max())
        result['owner_hold_deg'] = float(np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(data.xquat*rotation, axis=1)), 0, 1))).max())
        result['fault'] = execution.fault
        result['finite'] = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        if name.startswith('rethink'):
            prefix=name.split('-')[-1][0]
            joints=[next(i for i in range(model.njnt) if model.joint(i).name.endswith(prefix+'_gripper_'+s+'_finger_joint')) for s in ('l','r')]
            result['gripper_curve_m']=[]
            for value in (0., .0104165, .020833):
                execution.robots.set_actuator_controls('arm', {'gripper':value});execution.step(200);refresh(execution,data)
                q=[float(data.qpos[model.jnt_qposadr[j]]) for j in joints]
                result['gripper_curve_m'].append(dict(command=value,q=q,stroke=q[0]-q[1],mimic_error=abs(q[0]+q[1]),penetration_m=penetration(data)))
            result['gripper']='official side-specific electric gripper; dataset finger configuration unknown'
        solver = TcpSolver(execution, 'arm')
        home = list(solver.local.measured_joints().values())
        result['ik'] = []
        for index, offset in ((0, .04), (1, -.04), (3, .04)):
            q = home.copy(); q[index] += offset
            target = solver.local.read_kinematics('robot_fk', dict(q=q))['pose']
            result['ik'].append(solver.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=target)))
        if name in SERVO_ARMS:
            result['tracking'] = []
            actuators = solver.description['actuators']
            qadr = [model.jnt_qposadr[next(i for i in range(model.njnt) if model.joint(i).name.endswith(j))] for j in solver.local.problem.joints]
            for index in range(len(home)):
                command = np.asarray(home).copy(); command[index] += .1
                execution.robots.set_actuator_controls('arm', dict(zip(actuators, map(float, command))))
                samples=[]; forces=[]
                for _ in range(200):
                    execution.step(1); refresh(execution,data)
                    samples.append(data.qpos[qadr].copy()); forces.append(data.actuator_force.copy())
                samples=np.asarray(samples)
                result['tracking'].append(dict(joint=index, settled_error_rad=float(np.max(np.abs(samples[-1]-command))),
                    overshoot_rad=max(0.,float(samples[:,index].max()-command[index])), peak_servo_torque_Nm=float(np.max(np.abs(forces)))))
                execution.robots.set_actuator_controls('arm',dict(zip(actuators,home))); execution.step(200)
            return result
        s = 'l' if name.endswith('left') else 'r'
        actuator = s+'_hand_finger'
        geoms = [next(i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.endswith(n) and model.geom_contype[i])
                 for n in (s+'_hand_distal_link', s+'_hand_distal_mimic_link')]
        def gap():
            a, b = geoms
            delta = data.geom_xpos[b]-data.geom_xpos[a]; axis = delta/np.linalg.norm(delta)
            surfaces=[]
            for g in geoms:
                mesh=int(model.geom_dataid[g]);adr=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
                vertices=model.mesh_vert[adr:adr+count]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                surfaces.append(vertices@axis)
            return float(surfaces[1].min()-surfaces[0].max())
        curve = []; max_pen = 0.
        for value in np.linspace(0, 2.27, 9):
            execution.robots.set_actuator_controls('arm', {actuator:float(value)})
            for _ in range(200):
                execution.step(1); refresh(execution, data); max_pen = max(max_pen, penetration(data))
            curve.append([float(value), gap()])
        result['gripper_curve_rad_m'] = curve
        result['sweep_penetration_m'] = max_pen
        result['finite'] &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        result['shape_names'] = list(execution.model.shape_label)
    finally: execution.close()
    return result


def grasp(name, folder, device='cpu'):
    pack = next((ROOT/'content/robots').rglob(f'{name}/manifest.json')).parent
    prepared = RobotManager(pack, folder/'cache').prepare(pack/'manifest.json')
    model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0); mujoco.mj_forward(model, data)
    site = data.site('grasp_tcp')
    rotation = Rotation.from_matrix(site.xmat.reshape(3,3)).inv()
    # Measure both physical distal pad bounding-box centers in the TCP frame.
    centers=[]
    for side in ('_hand_distal_link','_hand_distal_mimic_link'):
        g=next(i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.endswith(side) and model.geom_contype[i])
        mesh=int(model.geom_dataid[g]); adr=int(model.mesh_vertadr[mesh]); count=int(model.mesh_vertnum[mesh])
        vertices=model.mesh_vert[adr:adr+count]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        local=rotation.apply(vertices-site.xpos)
        centers.append((local.min(axis=0)+local.max(axis=0))/2)
    pad_center=np.mean(centers,axis=0)
    point = rotation.apply(site.xpos)+pad_center+[0,0,1]
    config = scene(pack, (0,0,1), rotation.as_quat())
    obj = folder/'object'; (obj/'cylinder').mkdir(parents=True)
    xml = obj/'cylinder/model.xml'
    xml.write_text('<mujoco model="neutral_object"><worldbody><body name="cylinder"><freejoint name="root"/>'
                   '<geom name="can" type="cylinder" size=".033 .06" mass=".35" friction=".5 .005 .0001"/>'
                   '</body></worldbody></mujoco>')
    (obj/'semantics.json').write_text('{}')
    (obj/'provenance.json').write_text(json.dumps(dict(files={'cylinder/model.xml':digest(xml)})))
    om = obj/'manifest.json'
    om.write_text(json.dumps(dict(schema_version=2, id='test-cylinder', source='local_robot',
                  entry='cylinder/model.xml', semantics='semantics.json', semantics_sha256=digest(obj/'semantics.json'))))
    config['objects'] = [dict(name='object', pack=str(om), pack_sha256=digest(om), source_root=str(obj), position=point.tolist())]
    config['statics'] = [dict(name='support', kind='box', half_extents=[.06,.06,.01],
                            position=(point-[0,0,.07]).tolist(), friction=.5)]
    execution = compile_config(config, folder, device)
    svc = CommandService(execution, RunContext.create(task_id='hf-bimanual-grasp', candidate_commit='0'*40), realtime=True, recording_policy='operations')
    bus = SimBus(); controller = _Controller(svc, bus, 'validation'); connection = _Connection()
    controller.dispatch(connection, {'kind':'acquire'})
    try:
        solver = TcpSolver(execution, 'arm'); model = execution.solver.mj_model
        data = execution.solver.mj_data if execution.solver.use_mujoco_cpu else mujoco.MjData(model)
        refresh(execution, data)
        body = next(i for i in range(model.nbody) if model.body(i).name.endswith('cylinder'))
        s = 'l' if name.endswith('left') else 'r'; act = s+'_hand_finger'
        pen = 0.; finite = True; contact_peak = 0.; wrench = np.zeros(6)
        finger_force = 0.; finger_peak = 0.
        lifting=False; lift_relative=[]; lift_finger_relative=[]; phase='opening'; phase_peaks={}
        def relative():
            tcp=pose(execution,solver.description)
            return Rotation.from_quat(tcp[3:]).inv().apply(data.xpos[body]-tcp[:3])
        pad_geoms=[next(i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.endswith(s+suffix) and model.geom_contype[i])
                   for suffix in ('_hand_distal_link','_hand_distal_mimic_link')]
        pad_origins=[]
        for g in pad_geoms:
            mesh=int(model.geom_dataid[g]); adr=int(model.mesh_vertadr[mesh]); count=int(model.mesh_vertnum[mesh])
            vertices=model.mesh_vert[adr:adr+count]
            pad_origins.append((vertices.min(axis=0)+vertices.max(axis=0))/2)
        def finger_relative():
            center=np.mean([origin@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for g,origin in zip(pad_geoms,pad_origins)],axis=0)
            return Rotation.from_quat(pose(execution,solver.description)[3:]).inv().apply(data.xpos[body]-center)
        def observe():
            nonlocal pen, finite, contact_peak, finger_force, finger_peak
            refresh(execution, data); pen=max(pen,penetration(data))
            finite &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
            if lifting: lift_relative.append(relative().tolist()); lift_finger_relative.append(finger_relative().tolist())
            force=0.; finger_force=0.
            for index,c in enumerate(data.contact):
                if body in model.geom_bodyid[c.geom]:
                    mujoco.mj_contactForce(model,data,index,wrench);force+=abs(float(wrench[0]))
                    if any('_physical' in model.geom(int(g)).name for g in c.geom):finger_force+=abs(float(wrench[0]))
            contact_peak=max(contact_peak,force)
            finger_peak=max(finger_peak,finger_force); phase_peaks[phase]=max(phase_peaks.get(phase,0.),finger_force)
        class Stream:
            def mark_dirty(self): pass
            def service(self): observe()
        loop = _OwnerLoop(bus, controller, svc, Stream(), threading.Event(), pacing=False)
        shapes = execution.model.shape_label
        flags = execution.model.shape_flags.numpy()
        palm_shape = next(i for i, name in enumerate(shapes)
                          if name.rpartition('/')[0].endswith('/' + s + '_hand_palm_link')
                          and flags[i] & newton.ShapeFlags.COLLIDE_SHAPES)
        pair = [palm_shape, next(i for i,n in enumerate(shapes) if n.endswith('/can'))]
        motions=[]
        def move(q):
            targets=dict(zip(solver.local.problem.joints,map(float,q)))
            result=controller.dispatch(connection,dict(kind='command',command=dict(schema='ars.command.v1',
                request_id='move-'+str(len(motions)),generation=execution.generation,name='robot_motion',
                payload=dict(instance='arm',tcp='default',targets=targets,steps=150,
                             max_step_delta={j:.02 for j in targets},stop_if=dict(shape_pair=pair,max_force_N=20.)))))
            motions.append(result)
            observe()
            return result['status']=='APPLIED'
        def step(count):
            for _ in range(count):
                execution.step(1); observe()
        def grip(value):
            joint=next(i for i in range(model.njnt) if model.joint(i).name.endswith(act))
            initial=float(np.clip(data.qpos[model.jnt_qposadr[joint]],0,2.27))
            # 0.5 rad/s is below the official URDF 10 rad/s motor limit.
            for command in np.linspace(initial,value,max(2,int(abs(value-initial)/.005)+1)):
                execution.robots.set_actuator_controls('arm',{act:float(command)});step(1)
            step(200)
        grip(2.27)
        start = data.xpos[body].copy()
        phase='closing';grip(0.);settled_finger_force=finger_force
        home = list(solver.local.measured_joints().values())
        target = solver.local.read_kinematics('robot_fk',dict(q=home))['pose']
        world_delta_in_base = rotation.inv().apply([0,0,.1])
        target[:3] = (np.asarray(target[:3])+world_delta_in_base).tolist()
        solved=solver.local.read_kinematics('robot_ik',dict(seed=None,target_pose_in_base=target))
        tcp_start_z=float(pose(execution,solver.description)[2]); lift_relative.append(relative().tolist()); lift_finger_relative.append(finger_relative().tolist()); lifting=True; phase='lifting'
        if not move(solved['q']):
            return dict(blocked='protected lift stopped',motions=motions,finite=finite,fault=execution.fault,ik=solved,penetration_m=pen,object_contact_peak_N=contact_peak)
        step(100);lifted=data.xpos[body].copy(); lifting=False
        actual_tcp_z=float(pose(execution,solver.description)[2])
        phase='holding';held=relative();slip=0.
        for _ in range(200):step(1);slip=max(slip,float(np.linalg.norm(relative()-held)))
        phase='placing'
        if not move(home):
            return dict(blocked='protected return stopped',motions=motions,finite=finite,fault=execution.fault,ik=solved,penetration_m=pen,object_contact_peak_N=contact_peak)
        step(100);phase='releasing';grip(2.27)
        return dict(lift_m=float(lifted[2]-start[2]),hold_slip_m=slip,place_error_m=float(np.linalg.norm(data.xpos[body]-start)),
                    penetration_m=pen,finite=finite,fault=execution.fault,ik=solved,motions=motions,object_contact_peak_N=contact_peak,
                    settled_finger_force_N=settled_finger_force,finger_contact_peak_N=finger_peak,
                    phase_finger_force_peaks_N=phase_peaks,pad_center_in_tcp_m=pad_center.tolist(),
                    lift_finger_relative_drift_m=float(np.linalg.norm(np.asarray(lift_finger_relative)-lift_finger_relative[0],axis=1).max()),commanded_tcp_z_m=tcp_start_z+.1,actual_tcp_z_m=actual_tcp_z,
                    lift_relative_drift_m=float(np.linalg.norm(np.asarray(lift_relative)-lift_relative[0],axis=1).max()))
    finally:svc.close();bus.close();execution.close()


class BimanualTorsoAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics={}
        for name in NAMES:
            folder=Path(tempfile.mkdtemp(prefix='hf-bimanual-'))
            result=run_pack(name,folder,DEVICE)
            print('HF_BIMANUAL_PREGRASP '+json.dumps(result),flush=True)
            if name.startswith('pollen'):result['grasp']=grasp(name,folder,DEVICE)
            cls.metrics[name]=result
            print('HF_BIMANUAL '+json.dumps(result),flush=True)

    def test_ranges_and_hold(self):
        for name,r in self.metrics.items():
            with self.subTest(pack=name):
                self.assertLessEqual(r['limits']['joint_or_position_range_error_rad'],1e-6)
                self.assertLessEqual(r['limits']['effort_range_error_Nm'],1e-6)
                self.assertLessEqual(r['owner_home_penetration_m'],1e-6)
                self.assertLess(r['owner_hold_m'],.001)
                self.assertLess(r['owner_hold_deg'],.5)
                self.assertTrue(r['finite']);self.assertIsNone(r['fault'])

    def test_cobot_servo_and_ik(self):
        for name,r in self.metrics.items():
            if name not in SERVO_ARMS:continue
            with self.subTest(pack=name):
                for solved in r['ik']:
                    self.assertTrue(solved['within_tolerance'])
                    self.assertTrue(solved['diagnostics']['collision_free'])
                for sample in r['tracking']:
                    self.assertLess(sample['settled_error_rad'],.001)
                    self.assertLess(sample['overshoot_rad'],.01)

    def test_reachy_ik_and_gripper(self):
        for name,r in self.metrics.items():
            if not name.startswith('pollen'):continue
            with self.subTest(pack=name):
                for solved in r['ik']:
                    self.assertTrue(solved['within_tolerance'])
                    self.assertTrue(solved['diagnostics']['collision_free'])
                curve=np.asarray(r['gripper_curve_rad_m'])[:,1]
                self.assertLessEqual(abs(curve[0]),.002)
                self.assertLessEqual(abs(curve[-1]-.1),.002)
                self.assertTrue(np.all(np.diff(curve)>=-.0001))

    def test_baxter_gripper(self):
        for name,r in self.metrics.items():
            if not name.startswith('rethink'):continue
            with self.subTest(pack=name):
                curve=r['gripper_curve_m']
                self.assertLessEqual(abs(curve[-1]['stroke']-.041666),.002)
                for sample in curve:self.assertLessEqual(sample['mimic_error'],.001)

    def test_reachy_grasp(self):
        for name,r in self.metrics.items():
            if 'grasp' not in r:continue
            with self.subTest(pack=name):
                g=r['grasp'];self.assertTrue(g['finite']);self.assertIsNone(g['fault'])
                self.assertFalse(g.get('blocked'),g.get('motions'))
                self.assertTrue(g['ik']['within_tolerance'])
                self.assertGreaterEqual(g['lift_m'],.095);self.assertLessEqual(g['lift_m'],.105)
                self.assertLessEqual(g['hold_slip_m'],.005);self.assertLessEqual(g['place_error_m'],.01)
                self.assertLessEqual(g['penetration_m'],.003)
                self.assertLessEqual(g['settled_finger_force_N'],50.)


if __name__=='__main__':unittest.main()
