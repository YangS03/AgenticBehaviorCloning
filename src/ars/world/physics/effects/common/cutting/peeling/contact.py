"""Contact between non-neighbouring ribbon panels, including separated pieces."""
import numpy as np
from scipy.spatial import cKDTree

from ars.world.physics.effects.common.cutting.peeling.atlas import unit
from ars.world.physics.effects.common.cutting.peeling.rod import sections


def separate(r):
    blocks = []
    for i,n in enumerate(r.used):
        if n < 2:
            continue
        x = r.x[i,:n]
        side = sections(x[::-1],r.half[i,n-1],r.strain[i,n-2::-1])[::-1]
        width = np.linalg.norm(r.half[i,:n],axis=1)
        d = np.diff(x,axis=0)
        t = unit(d)
        normal = unit(np.cross(t,side[1:]+side[:-1]))
        axes = np.stack([t,np.cross(normal,t),normal],axis=1)
        half = np.stack([.5*np.linalg.norm(d,axis=1),.5*(width[1:]+width[:-1]),
                         .5*r.gauge[i,1:n]],axis=1)
        blocks.append(((x[:-1]+x[1:])*.5,axes,half,np.arange(n-1)+i*len(r.x[0])))
    if not blocks:
        return
    centres,axes,half,ids = (np.concatenate(v) for v in zip(*blocks))
    extent = np.einsum('ni,nij->nj',half,abs(axes))
    pairs = cKDTree(centres).query_pairs(2*np.linalg.norm(half,axis=1).max(),output_type='ndarray')
    a,b = pairs.T
    near = (abs(ids[a]-ids[b])>1)&(abs(centres[a]-centres[b])<=extent[a]+extent[b]).all(1)
    a,b = a[near],b[near]
    if not len(a):
        return
    cross = np.cross(axes[a,:,None],axes[b,None,:]).reshape(len(a),9,3)
    tests = np.concatenate([axes[a],axes[b],unit(cross)],axis=1)
    project = lambda i: (abs(tests @ axes[i].transpose(0,2,1))*half[i,None]).sum(2)
    d = np.einsum('nij,nj->ni',tests,centres[a]-centres[b])
    depth = project(a)+project(b)-abs(d)
    depth[np.linalg.norm(tests,axis=2)<.99] = np.inf
    j = depth.argmin(1)
    row = np.arange(len(a))
    if not (depth[row,j]>1e-7).any():
        return False
    push = tests[row,j]*((np.where(d[row,j]>=0,1.,-1.)*depth[row,j].clip(min=0))[:,None])
    ends = ids[:,None]+[0,1]
    fixed = r.active
    free = (ends[:,1] != (ends[:,0]//r.x.shape[1])*r.x.shape[1]+r.used[ends[:,0]//r.x.shape[1]]-1) | ~fixed[ends[:,0]//r.x.shape[1]]
    for i,k in ((a,b),(b,a)):
        weight = free[i]/np.maximum(1,free[i].astype(int)+free[k])
        np.add.at(r.x.reshape(-1,3),ends[i],(1 if i is a else -1)*weight[:,None,None]*push[:,None])
    return True
