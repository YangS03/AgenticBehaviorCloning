"""Prescribe two kinematic pad poses. The solver supplies all cubie impulses."""
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.layer_clutch import FACES, LETTERS

CENTER = np.array([0., 0., .09])


def place_pads(ex, poses, velocities, names=('pad0','pad1')):
    bodies = [ex.model.body_label.index(name) for name in names]
    children = list(ex.model.joint_child.numpy())
    joints = [children.index(body) for body in bodies]
    coords = ex.model.joint_q_start.numpy()[joints,None] + np.arange(7)
    dofs = ex.model.joint_qd_start.numpy()[joints,None] + np.arange(6)
    for name,indices,values in (('body_q',bodies,poses), ('joint_q',coords,poses),
                                ('body_qd',bodies,velocities), ('joint_qd',dofs,velocities)):
        host = getattr(ex.state_0,name).numpy()
        host[indices] = values
        getattr(ex.state_0,name).assign(host)


def pads(ex, face, angle, sense, parked=False):
    normal, right, down = np.array(FACES[LETTERS.index(face)])
    rot = Rotation.from_rotvec(sense * angle * normal)
    arm = rot.apply(.020*right+sense*.031*down)
    center = CENTER + .019*normal
    if parked:center = center + .3
    poses = [np.r_[center + sign*arm, rot.as_quat()] for sign in (1,-1)]
    angular = np.zeros(3) if parked else sense*3*normal
    velocities = [np.r_[np.cross(angular,sign*arm),angular] for sign in (1,-1)]
    if 'core' in ex.model.body_label:
        body = ex.model.body_label.index('core')
        pose = ex.state_0.body_q.numpy()[body]
        twist = ex.state_0.body_qd.numpy()[body]
        frame = Rotation.from_quat(pose[3:])
        for i,(p,v) in enumerate(zip(poses,velocities)):
            offset = frame.apply(p[:3]-CENTER)
            poses[i] = np.r_[pose[:3]+offset,(frame*Rotation.from_quat(p[3:])).as_quat()]
            velocities[i] = np.r_[twist[:3]+np.cross(twist[3:],offset)+frame.apply(v[:3]),
                                  twist[3:]+frame.apply(v[3:])]
    place_pads(ex, poses, velocities)


def push(ex, face, sense=-1, observe=None):
    for i in range(round(1.55*ex.config.control_hz/3)):
        pads(ex,face,3*i/ex.config.control_hz,sense)
        ex.step()
        if observe:observe(i)
    pads(ex,face,0,sense,parked=True)
    ex.step(round(.4*ex.config.control_hz))
