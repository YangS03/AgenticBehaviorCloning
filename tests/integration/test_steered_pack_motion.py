"""Vendor chassis acceptance on a level floor at the pack's native timestep."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from ars.base.contracts.robots.parts import validate_part
from ars.world.robots.drives.live import Drive
from ars.world.robots.drives.mecanum import EquivalentRollers
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.validation import validate_semantics

PACKS = Path(__file__).resolve().parents[2]/'content/robots/mobile_bases'
EXPECTED = {'agilex-hunter-2': (65.,150.), 'agilex-hunter-se': (42.,50.), 'robotnik-rb-car': (800.,227.),
            'clearpath-ridgeback': (135.,100.), 'agilex-ranger-mini-3': (75.,120.),
            'agilex-ranger-mini-2': (64.5,80.), 'agilex-ranger': (100.,150.),
            'agilex-ranger-air': (50.,80.), 'agilex-ranger-delta': (45.,80.),
            'clearpath-dingo-o': (17.5,25.), 'clearpath-husky-a300-mecanum': (80.,100.),
            'neobotix-mpo-500': (105.,80.), 'robotnik-rb-vogui': (165.,150.),
            'robotnik-rb-vogui-xl': (250.,200.), 'robotnik-rb-fiqus': (450.,1000.),
            'robotnik-rb-kairos-plus-base': (115.,100.), 'robotnik-summit-xl-steel': (100.,120.),
            'husarion-panther-mecanum': (52.6,120.), 'agilex-scout-mini-mecanum': (26.,20.), 'kuka-youbot-base': (20.,20.), 'pal-tiago-omni-base': (48.,150.), 'kuka-kmp-200': (397.,198.),
            'rainbow-rby1m-base': (85.,150.), 'galaxea-r1': (62.245,33.755),
            'galaxea-r1-lite': (57.9903,22.36), 'galaxea-r1-pro': (76.8641,36.2011),
            'robotis-ffw-sg2': (47.3154,42.6846), 'agibot-g2-base': (93.6286,91.3714)}
EXPECTED['neobotix-mpo-700'] = (142.,400.)
PLANAR = {'franka-tmr-v02': (130.,125.), 'willow-pr2-base': (133.416208,36.248046),
          'pollen-reachy2-zuuu': (25.,80.), 'softbank-pepper-base': (16.52396688567164,12.33889999999995),
          'lekiwi-base': (1.7,.33), 'bambot-base': (1.3760530637474273,.66)}


def load(pack):
    manifest=json.loads((pack/'manifest.json').read_bytes())
    semantics=json.loads((pack/'semantics.json').read_bytes())
    part=validate_part(json.loads((pack/'part.json').read_bytes()))
    entry=pack/manifest['entry']
    validate_semantics(parse(entry,{},semantics))
    spec=mujoco.MjSpec.from_file(str(entry))
    spec.modelfiledir=str(entry.parent)
    spec.worldbody.add_geom(name='floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[5,5,.01],rgba=[.58,.56,.54,1])
    spec.worldbody.add_light(pos=[0,-1,3],dir=[0,0,-1])
    model=spec.compile()
    binding=SimpleNamespace(semantics=semantics,support={**part,'timestep_s':model.opt.timestep},kinematic_xml=str(entry),
        coordinates={model.joint(i).name:int(model.jnt_qposadr[i]) for i in range(model.njnt)},
        dofs={model.joint(i).name:int(model.jnt_dofadr[i]) for i in range(model.njnt)})
    return model,part,Drive(binding)


def motion(model,drive,frame=None,frame_period=.05):
    data=mujoco.MjData(model)
    rollers=EquivalentRollers(model,drive.spin,drive.rollers) if drive.rollers else None
    dt=model.opt.timestep
    ctrl_steps=round(.02/dt)
    mujoco.mj_resetDataKeyframe(model,data,model.key('home').id)
    mujoco.mj_step(model,data,nstep=round(.5/dt))
    turn=[.2,0.,min(.1,.2/drive.limits['min_turning_radius_m'])] if drive.kind=='ackermann' else [0.,0.,.4]
    segments=[('straight',[.2,0.,0.]),('turn',turn)]
    if drive.holonomic:segments.append(('strafe',[0.,.2,0.]))
    segments.append(('stop',[0.,0.,0.]))
    body=model.body('chassis').id
    velocity=np.zeros(6)
    ids=[i for i in range(model.ngeom) if model.geom(i).name.startswith('contact')]
    wrench=np.zeros(6)
    for label,target in segments:
        twists=[]
        minimum=np.full(len(ids),np.inf)
        for n in range(round(2/dt)):
            if n%ctrl_steps==0:
                mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,body,velocity,1)
                for actuator,value in drive.controls(target,data.qpos,data.qvel,velocity[2],ctrl_steps*dt).items():
                    data.ctrl[model.actuator(actuator).id]=value
            if rollers:
                rollers.update(model,data)
            mujoco.mj_step(model,data)
            loads=np.zeros(len(ids))
            for j,c in enumerate(data.contact):
                g=int(c.geom2) if c.geom1==model.geom('floor').id else int(c.geom1)
                if model.geom('floor').id in c.geom and g in ids:
                    mujoco.mj_contactForce(model,data,j,wrench)
                    loads[ids.index(g)]+=wrench[0]
            minimum=np.minimum(minimum,loads)
            if n>=round(1/dt):
                mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_XBODY,body,velocity,1)
                twists.append(velocity[[3,4,2]].copy())
            if frame and n%round(frame_period/dt)==0:frame(data)
        yield dict(segment=label,command=target,achieved=np.mean(twists,axis=0).tolist(),min_load_N=minimum.tolist())


def planar_motion(model,part,frame=None,frame_period=.05):
    from ars.world.robots.drives.dynamic_planar import effort

    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    inertia=np.empty((model.nv,model.nv))
    mujoco.mj_fullM(model,data,inertia)
    limits={k:v['value'] for k,v in (part['properties']|part['base']['actuator_limits']).items()}
    dt=model.opt.timestep
    for label,target in [('straight',[.2,0,0]),('turn',[0,0,.4]),('strafe',[0,.2,0]),('stop',[0,0,0])]:
        velocities=[]
        for i in range(round(2/dt)):
            data.ctrl[:]=effort(target,data.qvel,data.qpos[2],dt,inertia[0,0],inertia[2,2],limits,holonomic=True)
            mujoco.mj_step(model,data)
            if i>=round(1/dt):
                c,s=np.cos(data.qpos[2]),np.sin(data.qpos[2])
                x,y,w=data.qvel
                velocities.append([c*x+s*y,-s*x+c*y,w])
            if frame and i%round(frame_period/dt)==0:frame(data)
        yield dict(segment=label,command=target,achieved=np.mean(velocities,axis=0).tolist())


class ChassisPacks(unittest.TestCase):

    def test_rear_cargo_deck_contact_face(self):
        from ars.world.robots.parts.ports import face_diameter

        pack=PACKS/'robotnik-rb-car'
        model,part,_=load(pack)
        manifest=json.loads((pack/'manifest.json').read_bytes())
        ir=parse(pack/manifest['entry'],{},json.loads((pack/'semantics.json').read_bytes()))
        top=next(port for port in part['ports'] if port['id']=='top_plate')
        diameter,_=face_diameter(ir,top,{'standards':{}},model)
        self.assertGreater(diameter,0)

    def test_offset_module_encoders(self):
        model, _, drive = load(PACKS/'neobotix-mpo-700')
        data = mujoco.MjData(model)
        twist = np.array([.16, .05, .4])
        vx = twist[0] - twist[2] * drive.steer_centres[:, 1]
        vy = twist[1] + twist[2] * drive.steer_centres[:, 0]
        headings = np.arctan2(vy, vx)
        for i, name in enumerate(drive.steer_joint):
            data.qpos[model.joint(name).qposadr[0]] = headings[i]
            data.qvel[model.joint(name).dofadr[0]] = .1 * (i + 1)
        mujoco.mj_forward(model, data)
        expected = []
        for i, name in enumerate(drive.spin):
            hub = data.xanchor[model.joint(name).id, :2]
            pivot = drive.steer_centres[i]
            delta = hub - pivot
            velocity = twist[:2] + twist[2] * np.array([-hub[1], hub[0]])
            velocity += .1 * (i + 1) * np.array([-delta[1], delta[0]])
            direction = np.array([np.cos(headings[i]), np.sin(headings[i])])
            rate = velocity @ direction / drive.radii[i] * drive.sign[i]
            data.qvel[model.joint(name).dofadr[0]] = rate
            expected.append(rate)
        controls = drive.controls(twist, data.qpos, data.qvel, twist[2], .02)
        np.testing.assert_allclose([controls[n] for n in drive.motor], expected)
        np.testing.assert_allclose(drive.odometry(data.qpos, data.qvel, twist[2]), twist)

    def test_planar_omnidirectional_packs(self):
        from test_mobile_pack_motion import compiled_pack

        for slug,(mass,payload) in PLANAR.items():
            with self.subTest(pack=slug):
                model,part=compiled_pack(PACKS/slug)
                props=part['properties']
                self.assertAlmostEqual(model.body_subtreemass[model.body('chassis').id],mass)
                self.assertEqual(props['payload_kg']['value'],payload)
                self.assertIn('top_plate',{p['id'] for p in part['ports']})
                top=next(port for port in part['ports'] if port['id']=='top_plate')
                self.assertGreater(model.body(top['frame']['body']).geomnum[0],0)
                self.assertGreaterEqual(len(props['support_polygon_m']['value']),3)
                for key in ('max_speed_m_s','max_accel_m_s2','max_yaw_rad_s','max_yaw_accel_rad_s2','traction_mu'):
                    self.assertGreater(props[key]['value'],0)
                    self.assertTrue(props[key]['source'])
                for row in planar_motion(model,part):
                    np.testing.assert_allclose(row['achieved'],row['command'],rtol=.05,atol=.002,err_msg=row['segment'])

    def test_bunker_belts(self):
        from test_mobile_pack_motion import compiled_pack, segments

        model,part=compiled_pack(PACKS/'agilex-bunker')
        props=part['properties']
        self.assertAlmostEqual(model.body('chassis').mass[0],150.)
        self.assertEqual(props['mass_kg']['value'],150.)
        self.assertEqual(props['payload_kg']['value'],70.)
        ports={'top_plate','rail_left','rail_right'}
        self.assertEqual({port['id'] for port in part['ports']},ports)
        self.assertEqual({z['id'] for z in part['exposes']['mount_zones']},ports)
        polygon=np.asarray(props['support_polygon_m']['value'])
        com=model.body('chassis').ipos[:2]
        self.assertTrue(np.all((polygon.min(axis=0)<com)&(com<polygon.max(axis=0))))
        for key in ('max_speed_m_s','max_accel_m_s2','max_yaw_rad_s','max_yaw_accel_rad_s2','traction_mu'):
            self.assertGreater(props[key]['value'],0)
            self.assertTrue(props[key]['source'])
        for label,command,achieved in segments(model,part):
            np.testing.assert_allclose(achieved,command,rtol=.05,atol=.002,err_msg=label)

    def test_ratings_mounts_and_motion(self):
        for slug,(mass,payload) in EXPECTED.items():
            with self.subTest(pack=slug):
                pack=PACKS/slug
                model,part,drive=load(pack)
                # Newton binds a published drive joint by its individual name.
                self.assertLessEqual(int(model.body_jntnum.max()),1)
                props=part['properties']
                self.assertAlmostEqual(model.body_mass.sum(),mass)
                self.assertEqual(props['mass_kg']['value'],mass)
                self.assertEqual(props['payload_kg']['value'],payload)
                ids={p['id'] for p in part['ports'] if p['direction']=='provides'}
                self.assertIn('top_plate',ids)
                zones=part['exposes']['mount_zones']
                self.assertTrue(ids.issubset({p['id'] for p in zones}))
                for zone in zones:
                    self.assertEqual(len(zone['position']),3)
                    self.assertGreater(model.body(zone['body']).id,0)
                poly=np.asarray(props['support_polygon_m']['value'])
                self.assertGreater(abs(poly[:,0]@np.roll(poly[:,1],1)-poly[:,1]@np.roll(poly[:,0],1)),0.)
                for field in ('max_speed_m_s','max_yaw_rad_s','max_accel_m_s2','max_yaw_accel_rad_s2','traction_mu'):
                    self.assertGreater(props[field]['value'],0)
                    self.assertTrue(props[field]['source'])
                for row in motion(model,drive):
                    np.testing.assert_allclose(row['achieved'],row['command'],rtol=.05,atol=.002,err_msg=slug+' '+row['segment'])
                    self.assertGreater(min(row['min_load_N']),0.,row)
