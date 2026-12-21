"""Measurements for the cloth acceptance table; no acceptance thresholds are written here."""
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.assets.sources import digest
from ars.base.sim.health import Thresholds
from ars.world.physics.probes.cloth.observation import contact_rows
from ars.world.physics.probes.cloth.resolution import cloth_pad_report
from ars.world.physics.probes.inspection import body_geometry, geometry_extent
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[3]


def table(root, *, tilt=False, half=(.4,.4,.025), friction=.5):
    source = root/'table'; source.mkdir(parents=True)
    joint = '<joint name="tilt" axis="0 1 0" pos="0 0 -.025" damping="1"/>' if tilt else ''
    xml = source/'model.xml'
    xml.write_text('<mujoco model="cloth_table"><worldbody><body name="table" pos="0 0 .75">'+joint+
                   '<geom name="top" type="box" size="'+' '.join(map(str,half))+'" pos="0 0 -.025" mass="50" friction="'+str(friction)+' .005 .0001"/>'
                   '</body></worldbody></mujoco>')
    semantics = root/'semantics.json'; semantics.write_text('{}')
    (root/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',files={'table/model.xml':digest(xml)})))
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2,id='cloth-table',source='local_robot',entry='table/model.xml',
                                        semantics='semantics.json',semantics_sha256=digest(semantics))))
    return dict(name='table',pack=str(manifest),pack_sha256=digest(manifest),source_root=str(root),position=[0,0,0])


def cloth(position, size, cells):
    return dict(name='towel',position=position,size=size,cells=cells,areal_density=.3,particle_radius=.004,
                tri_ke=25.,tri_ka=50.,tri_kd=0.,edge_ke=7.5e-6,edge_kd=0.)


def scene(objects, cloths, *, hz=60, iterations=5, mu=.5, linear=10, regularization=.01):
    return dict(schema_version=1,bodies=[],objects=objects,cloths=cloths,solver='mujoco',control_hz=hz,
                substeps=4,solver_iterations=100,ground_height=-1,
                soft_contact=dict(ke=1000.,kd=10.,friction=mu),
                fba=dict(contact_stiffness=100.,memory_budget_bytes=8<<30,rayleigh_alpha=4.,nsn_linear_iterations=linear,
                         contact_regularization=regularization,particle_enable_self_contact=True,particle_self_contact_margin=.008,
                         particle_topological_contact_filter_threshold=1,particle_rest_shape_contact_exclusion_radius=.008),
                fba_coupling=dict(direction='two_way',soft_iterations=iterations))


def compile_at(root, raw, device, cache):
    root.mkdir(parents=True,exist_ok=True)
    path = root/'scene.json'; path.write_text(json.dumps(raw))
    return compile_scene(load_project(path)[0],device=device,use_cuda_graph=False,cache=cache)


class Samples:
    def __init__(self, execution):
        self.e = execution
        q = execution.model.particle_q.numpy(); faces = execution.model.tri_indices.numpy()
        self.edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        self.lengths = np.linalg.norm(q[self.edges[:,0]]-q[self.edges[:,1]],axis=1)
        self.values = dict(penetration_m=0.,stretch=0.,finite=True)

    def read(self):
        q = self.e.state_0.particle_q.numpy(); v = self.e.state_0.particle_qd.numpy()
        contacts, penetration, _ = contact_rows(self.e,0,len(q),q)
        m = self.values
        m['finite'] &= bool(np.isfinite(q).all() and np.isfinite(v).all() and all(np.isfinite(c['Fz_N']) for c in contacts))
        m['penetration_m'] = max(m['penetration_m'],penetration)
        m['stretch'] = max(m['stretch'],float((np.linalg.norm(q[self.edges[:,0]]-q[self.edges[:,1]],axis=1)/self.lengths-1).max()))
        return q,v,contacts


def rest(device, root, cache):
    raw = scene([table(root/'table')],[cloth([-.1,-.1,.754],[.2,.2],[40,40])],hz=30,iterations=1)
    e = compile_at(root,raw,device,cache)
    try:
        for _ in range(30):e.step()
        initial = e.state_0.particle_q.numpy().copy(); samples = Samples(e)
        m = samples.values; m.update(drift_m=0.,speed_m_s=0.,bounce_events=0)
        for step in range(60):
            e.step(); q,v,contacts = samples.read()
            m['drift_m'] = max(m['drift_m'],float(np.linalg.norm(q-initial,axis=1).max()))
            m['speed_m_s'] = max(m['speed_m_s'],float(np.linalg.norm(v,axis=1).max()))
            if not contacts or float(v[:,2].max())>Thresholds().bounce_up_mps:m['bounce_events']+=1
            if step%20==0:print('CLOTH_REST',step,json.dumps(m),flush=True)
        return m
    finally:e.close()


def slide(device, root, cache):
    readings = []
    for mu in (.25,1.):
        directory = root/str(mu)
        raw = scene([table(directory/'table',tilt=True)],[cloth([-.03,-.03,.754],[.06,.06],[12,12])],
                    mu=mu,linear=50,regularization=0.)
        e = compile_at(directory,raw,device,cache)
        try:
            for _ in range(60):e.step()
            samples = Samples(e); previous = e.state_0.particle_q.numpy()[:,:2].mean(0); sliding = 0
            for step in range(600):
                theta = (step+1)*.0015
                e.drag_body(str(e.model.body_label[0]),[float(.025*np.sin(theta)),0,float(.725+.025*np.cos(theta))],
                            [0.,float(np.sin(theta/2)),0.,float(np.cos(theta/2))])
                e.step(); q,_,_ = samples.read()
                frame = e.state_0.body_q.numpy()[0]; rotation = Rotation.from_quat(frame[3:])
                local = rotation.inv().apply(q-frame[:3])[:,:2].mean(0)
                speed = float(np.linalg.norm(local-previous)*60); previous = local
                # Sustained macroscopic sliding, rather than accumulated pre-slip compliance.
                sliding = sliding+1 if speed>.02 else 0
                if sliding>=3:break
            angle = float(rotation.as_rotvec()[1]); effective_mu = float(e.solver.soft._contact_mu_d.numpy()[0])
            readings.append(dict(samples.values,angle_rad=angle,slip_speed_m_s=speed,sliding=sliding>=3,
                                 tangent_error=abs(math.tan(angle)-math.sqrt(mu*.5)),mu_error=abs(effective_mu-math.sqrt(mu*.5))))
            print('CLOTH_SLIDE',mu,json.dumps(readings[-1]),flush=True)
        finally:e.close()
    return dict(tangent_error=max(r['tangent_error'] for r in readings),mu_error=max(r['mu_error'] for r in readings),
                finite=all(r['finite'] for r in readings),sliding=all(r['sliding'] for r in readings),readings=readings)


def panda_scene(root, cache):
    manifest = ROOT/'content/robots/assemblies/franka-panda-robotiq-2f85/manifest.json'
    robot = dict(name='arm',pack=str(manifest),source_root=str(manifest.parent))
    raw = dict(schema_version=1,bodies=[],solver='mujoco',robots=[robot],control_hz=60,substeps=4,solver_iterations=100,ground_height=-1)
    e = compile_at(root/'arm',raw,'cpu',cache)
    try:
        quaternion = pose(e,descriptors(e)[0])[3:]; ik = TcpSolver(e,'arm')
        solved = ik.solve([.41,-.04,.32,*quaternion]); problem = ik.local.problem
        robot['initial_joints'] = {j:float(solved['inputs'][a]) for j,a in zip(problem.joints,problem.actuators)}
    finally:e.close()
    support = table(root/'table',half=(.3,.25,.025),friction=.1); support['position']=[.55,0,-.55]
    raw = scene([support],[cloth([.39,-.06,.204],[.06,.06],[12,12])]); raw.update(robots=[robot],substeps=8)
    return raw,quaternion


def carriage(root):
    source=ROOT/'content/robots/grippers/robotiq-2f85/robotiq-2f85/model.xml'
    tree=ET.parse(source);model=tree.getroot();directory=root/'carriage';directory.mkdir(parents=True)
    for mesh in model.findall('asset/mesh'):
        original=(source.parent/mesh.attrib['file']).resolve();target=directory/original.name;shutil.copyfile(original,target);mesh.set('file',original.name)
    world=model.find('worldbody');base=world.find('body');world.remove(base)
    stage=ET.SubElement(world,'body',name='carriage',pos='.41 -.04 .4');base.set('quat','0 1 0 0');ET.SubElement(stage,'inertial',pos='0 0 0',mass='.1',diaginertia='.001 .001 .001')
    for axis,vector in [('x','1 0 0'),('z','0 0 1')]:
        if axis=='z':stage=ET.SubElement(stage,'body',name='carriage_z')
        ET.SubElement(stage,'joint',name='cart_'+axis,type='slide',axis=vector,range='-1 1',damping='0')
        ET.SubElement(model.find('actuator'),'position',name='cart_'+axis,joint='cart_'+axis,kp='10000',kv='200',ctrlrange='-1 1',forcerange='-1000 1000')
    stage.append(base)
    xml=directory/'model.xml';tree.write(xml,encoding='unicode')
    semantics=root/'semantics.json';semantics.write_text(json.dumps(dict(home='default')))
    (root/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',files={p.relative_to(root).as_posix():digest(p) for p in directory.iterdir()})))
    manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(schema_version=2,id='cloth-carriage',source='local_robot',entry='carriage/model.xml',semantics='semantics.json',semantics_sha256=digest(semantics))))
    return dict(name='arm',pack=str(manifest),source_root=str(root))

def drag(device, root, cache, *, weak=None):
    robot = carriage(root/'rig')
    support = table(root/'table',half=(.3,.25,.025),friction=.1); support['position']=[.55,0,-.55]
    raw = scene([support],[cloth([.39,-.06,.204],[.06,.06],[12,12])]); raw.update(robots=[robot],substeps=8)
    e = compile_at(root,raw,device,cache)
    try:
        def move(x,z):
            e.robots.set_actuator_controls('arm',dict(cart_x=x,cart_z=z,fingers_actuator=255.))
            e.step()
        for _ in range(60):move(0.,0.)
        labels = list(e.model.body_label)
        pads = [i for i,label in enumerate(labels) if label.endswith('/left_pad') or label.endswith('/right_pad')]
        geometry = body_geometry(e,pads)
        bottom = min(-geometry_extent(geometry[i],e.state_0.body_q.numpy()[i],[0,0,-1]) for i in pads)
        press = .2075-bottom
        if weak == 'unloaded_pads':press += .020
        for height in np.linspace(0.,press,60):move(0.,float(height))
        for _ in range(30):move(0.,press)
        initial = e.state_0.particle_q.numpy().copy(); samples = Samples(e)
        result = samples.values; result.update(arm_force_N=0.,follow_m=0.)
        for step,x in enumerate(np.linspace(0.,.2,241)):
            move(float(x),press); q,_,contacts = samples.read()
            result['arm_force_N'] = max(result['arm_force_N'],sum(abs(c['Fz_N']) for c in contacts if c['body'].startswith('arm/')))
            result['follow_m'] = float((q-initial).mean(0)[0])
            if step%60==0:print('CLOTH_DRAG',step,json.dumps(result),flush=True)
        result['follow_error_m'] = abs(result['follow_m']-.2)
        return result
    finally:e.close()


def graded_sheet(root, size, coarse, fine, half):
    """Flat square mesh centred on the origin, spacing `fine` within `half` of the middle and `coarse` elsewhere,
    triangles alternating their diagonals. Returns the cloth `surface` entry."""
    lo, hi = size/2-half, size/2+half
    u = np.unique(np.round(np.concatenate([np.linspace(0,lo,int(np.ceil(lo/coarse))+1),np.linspace(lo,hi,int(np.ceil(2*half/fine))+1),
                                           np.linspace(hi,size,int(np.ceil((size-hi)/coarse))+1)]),9))-size/2
    n = len(u); faces = []
    for i in range(n-1):
        for j in range(n-1):
            a = i*n+j
            faces += [[a,a+n,a+n+1],[a,a+n+1,a+1]] if (i+j)%2 else [[a,a+n,a+1],[a+n,a+n+1,a+1]]
    root.mkdir(parents=True,exist_ok=True); path = root/'sheet.npz'
    np.savez_compressed(path,vertices=np.array([[x,y,0.] for x in u for y in u]),faces=np.array(faces))
    return dict(root=str(root),path=path.name,sha256=digest(path),license='generated')


def landing(device, root, cache):
    """A terry towel dropped 3 cm flat onto the table beside the parked carriage gripper. The robot puts every
    cloth contact on FBA's partitioned lite path, as in a grasp scene before the fingers touch the cloth; the
    graded mesh gives the contacts unequal loads."""
    support = table(root/'table',half=(.3,.25,.025)); support['position']=[.55,0,-.55]
    top, drop, radius = .2, .03, .0016
    towel = dict(name='towel',position=[.55,0,top+radius+drop],surface=graded_sheet(root/'sheet',.1,.005,.0035,.02),
                 areal_density=.45,particle_radius=radius,tri_ke=158.,tri_ka=135.,tri_kd=0.,edge_ke=3e-6,edge_kd=0.,
                 zero_rest_angle=True)
    raw = scene([support],[towel]); raw.update(robots=[carriage(root/'rig')])
    raw['fba'].update(contact_stiffness=1000.,rayleigh_alpha=1.,particle_self_contact_margin=2*radius,
                      particle_rest_shape_contact_exclusion_radius=0.,nsn_linear_iterations=None)
    e = compile_at(root,raw,device,cache)
    try:
        samples = Samples(e); heights = []; speeds = []
        for step in range(90):
            e.robots.set_actuator_controls('arm',dict(cart_x=0.,cart_z=0.,fingers_actuator=0.)); e.step()
            q,v,_ = samples.read(); heights.append(q[:,2].copy()); speeds.append(float(np.linalg.norm(v,axis=1).max()))
        z, speed, dt = np.array(heights,dtype=np.float64), np.array(speeds), 1/60
        landed = np.flatnonzero(z.min(1)<top+radius+5e-4)
        first = int(landed[0]) if len(landed) else len(z)-1
        after = z[first:]
        # Rebound: the largest rise of a particle above its own lowest height since the cloth first touched.
        rebound = float((after-np.minimum.accumulate(after,axis=0)).max())
        moving = np.flatnonzero(speed[first:]>.02)
        result = samples.values
        result.update(landed=bool(len(landed)),rebound_m=rebound,
                      settle_s=float((moving[-1]+1)*dt) if len(moving) else 0.,
                      final_speed_m_s=float(speed[-30:].max()))
        print('CLOTH_LANDING',json.dumps(result),flush=True)
        return result
    finally:e.close()
