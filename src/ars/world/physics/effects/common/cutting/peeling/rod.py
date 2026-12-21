"""Growing discrete rod. Local axes are tangent, width and skin normal."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import solve

from ars.world.physics.core.builders.rope import transported_frames
from ars.world.physics.effects.common.cutting.peeling.atlas import unit


def frames(base, angles):
    result = np.empty((len(angles), 3, 3))
    for i, delta in enumerate(Rotation.from_rotvec(angles).as_matrix()):
        base = result[i] = base @ delta
    return result


def advance(x, v, strain, guide, width, curvature, thickness, dt, gravity, floor, centre, rotation, radii, length):
    # All views run from the cutting edge towards the free tip.
    ds = length/(len(x)-1)
    t = guide
    b = unit(width-t*(t @ width))
    base = np.stack([t, b, np.cross(t,b)], 1)
    target = x[1:] + .78*dt*v[1:]
    target[:, 2] += gravity*dt*dt
    goal = curvature*ds
    # The bevel turns the first few rows out. Beyond it the shaving curls back.
    goal[:4, 1] *= -1
    goal[:4, 0] = 0.
    goal[0] = 0.
    # Cross section EI/(mass per length), implicit inertia and joint damping.
    stiffness = 7.e6*thickness**2/(12*900)*np.array([.55,1.,18.])*dt**2/ds**2
    last = strain.copy()
    count = len(strain)
    lower = np.tri(count)
    for _ in range(4):
        triad = frames(base, strain)
        x[1:] = x[0]+np.cumsum(ds*triad[:, :, 0], 0)
        # A joint rotation moves each downstream node about that joint.
        arm = (x[1:,None]-x[None,:-1])*lower[...,None]
        jac = np.cross(triad[None].transpose(0,1,3,2),arm[:,:,None]).transpose(0,3,1,2).reshape(3*count,-1)
        rhs = jac.T @ (target-x[1:]).ravel()
        rhs += (stiffness*(goal-strain+.2*(last-strain))).ravel()
        lhs = jac.T @ jac
        lhs.flat[::len(lhs)+1] += np.tile(1.2*stiffness,count)
        update = solve(lhs, rhs, assume_a='pos').reshape(-1,3)
        strain += .8*update
    x[1:] = x[0]+np.cumsum(ds*frames(base, strain)[:, :, 0], 0)
    local = (x[1:]-centre) @ rotation
    before = x[1:].copy()
    x[1:] = centre+(local/np.clip(np.linalg.norm(local/(radii+.5*thickness), axis=1, keepdims=True),1.e-9,1.)) @ rotation.T
    correction = x[1:]-before
    x[1:,2] = np.maximum(x[1:,2], floor+.5*thickness)
    return correction


def sections(x, width, strain):
    tangent = unit(np.diff(x,axis=0))
    normal = transported_frames(x)
    across = np.cross(tangent,normal)
    angle = np.arctan2(width @ across[0],width @ normal[0])+np.cumsum(strain[:,0])
    side = normal*np.cos(angle[:,None])+across*np.sin(angle[:,None])
    return np.vstack([side[0], unit(side[1:]+side[:-1]), side[-1]])
