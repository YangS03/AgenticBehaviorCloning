"""Compliant six-axis wrench applied only to the core; joint poses remain solver outputs."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

API_VERSION = 1


def step(ctx):
    pose = np.array(ctx.pose('core'))
    previous = np.array([ctx.state[k] for k in 'xyzabcd'])
    for key,value in zip('xyzabcd',pose):ctx.state[key] = value
    rotation = Rotation.from_quat(pose[3:])
    previous_rotation = Rotation.from_quat(previous[3:])
    omega = (rotation*previous_rotation.inv()).as_rotvec()/ctx.dt
    velocity = (pose[:3]-previous[:3])/ctx.dt
    phase = 2*ctx.time
    target = np.array([.014*math.sin(phase),0,.09+.012*(1-math.cos(phase))])
    target_v = np.array([.028*math.cos(phase),0,.024*math.sin(phase)])
    direction = np.array([.6,0,.8])
    target_rotation = Rotation.from_rotvec(.55*math.sin(phase)*direction)
    force = 18*(target-pose[:3])+1.7*(target_v-velocity)
    force[2] += ctx.params['weight']
    torque = .18*(target_rotation*rotation.inv()).as_rotvec()+.005*(1.1*math.cos(phase)*direction-omega)
    ctx.apply_force('core',force,torque=torque)
