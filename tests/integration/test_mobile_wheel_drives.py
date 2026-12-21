"""Flat-ground chassis drive benches. Units: metres, kilograms, seconds, radians."""
import json
import math
import unittest
import statistics
import time
from pathlib import Path
import xml.etree.ElementTree as ET

from contextlib import ExitStack
import mujoco as mj
import numpy as np
from ars.world.robots.drives import ackermann, differential, skid, swerve

OUT = Path.cwd().parent
DT = .0005

def corners(x, y):
    return [(x,y),(x,-y),(-x,y),(-x,-y)]

# Wheel centres/radii: Tracer v1 xacro and wheel DAE, Jackal J100 URDF,
# Ranger Air steering URDF and front-left wheel DAE, Hunter 2 axle and wheel CAD.
models = [
    ("tracer", differential, 30., [.66,.516,.1635], [(0,.17),(0,-.17),*corners(.3791/2,.17)], [.0605]*2+[.03724]*4),
    ("jackal", skid, 17., [.508,.430,.250], corners(.131,.187795), [.098]*4),
    ("ranger-air", swerve, 16.4, [.50,.43,.25], corners(.194,.169), [.0605]*4),
    ("hunter", ackermann, 65., [.98,.745,.38], [(.65151,.292),(.65151,-.292),(0,.2925),(0,-.2925)], [.164]*4),
]

def build(drive,mass,dims,centres,radii):
    n=len(centres)
    root=ET.Element("mujoco")
    ET.SubElement(root,"compiler",angle="radian")
    ET.SubElement(root,"option",timestep=str(DT),integrator="implicitfast",cone="elliptic")
    world=ET.SubElement(root,"worldbody")
    ET.SubElement(world,"geom",name="floor",type="plane",size="4 4 .02",rgba=".48 .48 .48 1")
    ET.SubElement(world,"light",pos="0 -1 3",dir="0 0 -1")
    chassis=ET.SubElement(world,"body",name="chassis")
    ET.SubElement(chassis,"freejoint")
    cx=np.mean(np.array(centres)[:,0])
    ET.SubElement(chassis,"geom",type="box",pos=f"{cx} 0 {dims[2]/2}",size=" ".join(str(x/2) for x in dims),
                  mass=str(mass*.9),contype="0",conaffinity="0",rgba=".25 .42 .61 1")
    acts=ET.SubElement(root,"actuator")
    for i,((x,y),r) in enumerate(zip(centres,radii)):
        spring=mass*9.81/(n*.05*r)
        k=ET.SubElement(chassis,"body",pos=f"{x} {y} {r}")
        ET.SubElement(k,"joint",name=f"susp{i}",type="slide",axis="0 0 1",stiffness=str(spring),damping=str(2*math.sqrt(spring*mass/n)))
        m=.1*mass/n
        def inertial(body,frac):
            ET.SubElement(body,"inertial",pos="0 0 0",mass=str(m*frac),diaginertia=" ".join([str(.4*m*frac*r*r)]*3))
        passive=drive is differential and i>=2
        steer=(drive is swerve or (drive is ackermann and i<2))
        inertial(k,.25 if passive or steer else .5)
        if steer or passive:
            k=ET.SubElement(k,"body")
            ET.SubElement(k,"joint",name=f"steer{i}",axis="0 0 1")
            inertial(k,.25)
            if steer:
                ET.SubElement(acts,"position",name=f"turn{i}",joint=f"steer{i}",kp=str(mass*9.81*r/n),dampratio="1")
        wheel=ET.SubElement(k,"body",pos="-.0218084 0 0" if passive else "0 0 0")
        ET.SubElement(wheel,"joint",name=f"wheel{i}",axis="0 1 0")
        ET.SubElement(wheel,"geom",name=f"contact{i}",type="sphere",size=str(r),mass=str(m*.5),rgba=".12 .12 .12 1")
        if not passive and not (drive is ackermann and i<2):
            bound=mass*9.81*r/n
            ET.SubElement(acts,"velocity",name=f"motor{i}",joint=f"wheel{i}",kv=str(mass*r*r/(n*.02)),forcerange=f"{-bound} {bound}")
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

def run(name,drive,mass,dims,centres,radii,*,record=False):
    model=build(drive,mass,dims,centres,radii)
    centres,radii=np.array(centres),np.array(radii)
    targets=[("forward",[.2,0,0]),("arc",[.2,0,.1]) if drive is ackermann else ("yaw",[0,0,.4])]
    if drive is skid:targets+=[("reverse yaw",[0,0,-.24]),("arc",[.2,0,.1])]
    if drive is swerve: targets+= [("strafe",[0,.2,0]),("diagonal",[.2,.2,0])]
    results=[]
    n=len(centres)
    active=list(range(2)) if drive is differential else list(range(n))
    steer=list(range(n)) if drive is swerve else list(range(2)) if drive is ackermann else []
    power=[2,3] if drive is ackermann else active
    ids=[model.actuator(f"motor{i}").id for i in power]
    steer_ids=[model.actuator(f"turn{i}").id for i in steer]
    steer_q=[model.joint(f"steer{i}").qposadr[0] for i in steer]
    wheel_qd=[model.joint(f"wheel{i}").dofadr[0] for i in range(n)]
    wheels={model.geom(f"contact{i}").id:i for i in range(n)}
    camera=mj.MjvCamera(); camera.azimuth=120;camera.elevation=-24;camera.distance=max(dims)*2.8
    camera.lookat[:]=[.16,0,.13]
    with ExitStack() as stack:
        if record:
            import av
            video=stack.enter_context(av.open(str(OUT/(name+"-wheel.mp4")),"w"))
            renderer=stack.enter_context(mj.Renderer(model,240,320))
            stream=video.add_stream("libx264",rate=25)
            stream.width,stream.height,stream.pix_fmt=320,240,"yuv420p"
        for label,target in targets:
            d=mj.MjData(model)
            mj.mj_step(model,d,nstep=round(.5/DT))
            startpos=d.qpos[:2].copy()
            correction=0.
            samples=[];enc=[];costs=[];min_load=np.full(n,np.inf)
            for j in range(round(2/DT)):
                if j%round(.01/DT)==0:
                    angles=np.zeros(n)
                    if steer:angles[steer]=d.qpos[steer_q]
                    if drive is swerve:
                        desired,rates=drive.commands(target,centres,radii,angles)
                        rates=drive.rolling_rates(rates,desired,angles)
                    elif drive is ackermann:
                        desired,rates=drive.commands(target,centres,radii,1.6)
                    elif drive is skid:
                        gyro=np.empty(6)
                        mj.mj_objectVelocity(model,d,mj.mjtObj.mjOBJ_XBODY,model.body("chassis").id,gyro,1)
                        rates,correction=drive.feedback_commands(target,gyro[2],correction,.01,.02,centres[:,1],radii,2.)
                    else:
                        rates=drive.commands(target,centres[:,1],radii)
                    if steer:d.ctrl[steer_ids]=desired[steer]
                    d.ctrl[ids]=rates[power]
                before=time.perf_counter_ns()
                mj.mj_step(model,d)
                costs.append((time.perf_counter_ns()-before)/1000)
                normal=np.zeros(n);force=np.empty(6)
                for ci,c in enumerate(d.contact):
                    mj.mj_contactForce(model,d,ci,force)
                    for gid in c.geom:
                        if gid in wheels:normal[wheels[gid]]+=force[0]
                min_load=np.minimum(min_load,normal)
                if record and (j+1)%round(.04/DT)==0:
                    renderer.update_scene(d,camera=camera)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(renderer.render(),format="rgb24")):video.mux(packet)
                if j*DT>=1 and (j+1)%round(.01/DT)==0:
                    vec=np.empty(6)
                    mj.mj_objectVelocity(model,d,mj.mjtObj.mjOBJ_XBODY,model.body("chassis").id,vec,1)
                    samples.append([vec[3],vec[4],vec[2]])
                    rates=d.qvel[wheel_qd]
                    if steer:
                        angles[steer]=d.qpos[steer_q]
                        enc.append(drive.odometry(rates,angles,centres,radii))
                    elif drive is skid:enc.append(drive.odometry(rates,centres[:,1],radii,gyro_yaw=vec[2]))
                    else:enc.append(drive.odometry(rates[active],centres[active,1],radii[active]))
            vx,vy,w=target
            yaw=np.arctan2(d.xmat[1,3],d.xmat[1,0])
            ideal=np.array([(vx*np.sin(2*w)-vy*(1-np.cos(2*w)))/w,(vx*(1-np.cos(2*w))+vy*np.sin(2*w))/w]) if w else 2*np.array([vx,vy])
            results.append(dict(segment=label,target=target,achieved=np.mean(samples,0).tolist(),odometry=np.mean(enc,0).tolist(),
                                drift_xy_m=(d.qpos[:2]-startpos-ideal).tolist(),drift_yaw_rad=float(yaw-2*w),
                                min_load_N=min_load.tolist(),median_step_us=statistics.median(costs)))
        if record:
            for packet in stream.encode():video.mux(packet)
    return results

class RepresentativeWheelDrives(unittest.TestCase):
    def test_twist_odometry_and_normal_load(self):
        for name,*geometry in models:
            for row in run(name,*geometry):
                with self.subTest(chassis=name,segment=row["segment"]):
                    self.assertGreater(min(row["min_load_N"]),0.)
                    np.testing.assert_allclose(row["achieved"],row["target"],atol=.005)
                    np.testing.assert_allclose(row["odometry"],row["achieved"],atol=.005)


if __name__=="__main__":
    result={name:run(name,*geometry,record=True) for name,*geometry in models}
    (OUT/"chassis-wheel-benches.json").write_text(json.dumps(result,indent=2))
    for name,rows in result.items():
        print(name,[(r["segment"],np.round(r["achieved"],4),round(min(r["min_load_N"]),2)) for r in rows])
