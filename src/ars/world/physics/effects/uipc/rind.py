"""IPC shell cells bonded to a fixed substrate and to neighbouring cells."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from ars.base.contracts.physics.cohesive import CohesiveSeam, CohesiveZone, DETACHED_DAMAGE
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.physics.effects.uipc.rind_mesh import network, unit
from ars.world.physics.effects.uipc.cohesive import CohesiveState

HALF = .0002
DENSITY = 1.1


class Bonds:
    def __init__(self, spec, labels=()):
        self.spec = s = spec
        self.xyz, self.cells, self.faces, pairs, lengths, scale = network(s)
        self.n = n = self.cells.max()+1
        self.rest = self.xyz+.19*(self.xyz[self.cells]-self.xyz)
        self.centre = s.position+np.array([0.,0.,s.height/2])
        self.hull = ConvexHull(self.xyz[:n]).equations
        host = self.xyz[:n].copy()
        host[-1,2] -= s.stem_height
        self.core = self.centre+(host-self.centre)*(1-s.core_inset[0]/s.radius)
        self.core[:,2] = self.centre[2]+(host[:,2]-self.centre[2])*(1-2*s.core_inset[1]/s.height)
        self.flesh = ConvexHull(self.core)
        a,b,c = self.rest[self.faces].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        self.area = np.bincount(self.faces.ravel(), np.linalg.norm(normal,axis=1).repeat(3)/6)
        self.normals = self.normal(self.rest)
        height = self.rest[:,2]-s.position[2]
        zone = CohesiveZone(s.adhesion, s.strength, 1.)
        seam = CohesiveSeam(s.toughness_along, s.tensile_strength, 2*HALF)
        gap = np.linalg.norm(self.rest[pairs[:,0]]-self.rest[pairs[:,1]],axis=1)
        self.cz = CohesiveState(zone,self.rest,self.normals,self.area,height<=s.height,height<s.height*s.collar,
                                seam,pairs,lengths,gap,scale)
        self.tips = [(resolve(labels,t.body),resolve(labels,t.release_body) if t.release_body else None)
                     for t in s.nails]
        self.grips = np.zeros((len(self.tips),len(self.rest)),bool)
        self.offsets = np.zeros((*self.grips.shape,3))
        self.events = np.zeros((len(self.tips),2),int)
        self.previous = self.rest.copy()
        self.update(self.rest)

    def normal(self,x):
        a,b,c = x[self.faces].transpose(1,0,2)
        v = np.zeros_like(x)
        np.add.at(v,self.faces.ravel(),np.cross(b-a,c-a).repeat(3,axis=0))
        return unit(v)

    def checkpoint_arrays(self):
        values = self.cz.live_arrays()+[('grips',self.grips),('offsets',self.offsets),('events',self.events),('previous',self.previous)]
        return [('cloth_uipc.rind.'+k,v) for k,v in values]

    def reset(self):
        self.cz.reset()
        self.grips.fill(False)
        self.offsets.fill(0)
        self.events.fill(0)
        self.previous[:] = self.rest

    def update(self,x,q=None,wrench=None):
        aim,k,_,_ = self.cz.step(x)
        # Advect the implicit seam targets with common motion of each junction.
        # Fixed targets at the previous positions would damp the whole moving sheet.
        a,b = self.cz.seam_pairs[self.cz.seam_damage<DETACHED_DAMAGE].T
        delta = x-self.previous
        drift = np.zeros_like(x)
        np.add.at(drift,a,delta[b])
        np.add.at(drift,b,delta[a])
        count = np.bincount(np.r_[a,b],minlength=len(x))
        moving = (count>0) & (self.cz.damage>=DETACHED_DAMAGE)
        aim[moving] += .47*(delta[moving]+drift[moving]/count[moving,None])
        self.previous[:] = x
        if q is not None:
            for i, nail in enumerate(self.spec.nails):
                self.press(i,nail,x,q,wrench,aim,k)
        self.aim = aim
        self.rate = k/(DENSITY*self.area)

    def press(self,i,nail,x,q,wrench,aim,k):
        body,release = self.tips[i]
        rot = np.asarray(rotation_matrix(q[body,3:]))
        tip = q[body,:3]+rot@nail.tip
        active = self.grips[i]
        if release is not None and np.linalg.norm(q[body,:3]-q[release,:3])>nail.release_gap:
            active.fill(False)
            return
        planes = self.flesh.equations
        if (planes[:,:3]@tip+planes[:,3]).max()<0:
            self.events[i,1] = 1
        if not active.any():
            plane = self.hull[np.argmax(self.hull[:,:3]@tip+self.hull[:,3])]
            load = max(0.,-1000*(plane[:3]@tip+plane[3]))
            distances = np.linalg.norm(x-tip,axis=1)
            if distances.min()>nail.radius:
                return
            wrench[body,:3] += load*plane[:3]
            free_tab = release is not None and not self.cz.bonded_mask[distances.argmin()]
            if not free_tab and load<self.spec.puncture_force:
                return
            taken = self.cells[self.grips.any(0)]
            nearby = np.unique(self.cells[distances<nail.radius])
            active[:] = np.isin(self.cells, np.setdiff1d(nearby,taken)) & (distances<nail.radius)
            if not active.any():
                return
            self.offsets[i,active] = (x[active]-tip)@rot
            if not free_tab:
                self.events[i,0] += 1
                # A nail opens the nearest junction. The subsequent front follows CZM loads.
                pairs = self.cz.seam_pairs
                j = np.argmin(distances[pairs].mean(1))
                self.cz.seam_damage[j] = 1.
                self.cz.damage[pairs[j]] = 1.
        target = tip+self.offsets[i,active]@rot.T
        spring = 2200/active.sum()
        force = spring*(x[active]-target)
        wrench[body,:3] += force.sum(0)
        wrench[body,3:] += np.cross(x[active]-q[body,:3],force).sum(0)
        aim[active] = (k[active,None]*aim[active]+spring*target)/(k[active,None]+spring)
        k[active] += spring

    def groups(self,vertices):
        pairs = self.cz.seam_pairs[self.cz.seam_damage<DETACHED_DAMAGE]
        n = len(self.rest) if vertices else self.n
        a,b = (pairs if vertices else self.cells[pairs]).T
        return connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)),directed=False)[1]

    def sizes(self):
        group = self.groups(False)[self.cells]
        area = self.area*self.cz.detachable_mask
        lifted = np.bincount(group,area*(self.cz.damage>=DETACHED_DAMAGE))
        total = np.bincount(group,area)
        return np.sort(lifted[(total>0)&(lifted>=.95*total)])/area.sum()

    def states(self):
        sizes = self.sizes()
        data = dict(removed=self.cz.metrics()['peeled_fraction'],pieces=len(sizes),
                    largest=float(sizes[-1]) if len(sizes) else 0.,smallest=float(sizes[0]) if len(sizes) else 0.,
                    median=float(np.median(sizes)) if len(sizes) else 0.,
                    gouges=int(self.events[:,1].sum()),punctures=int(self.events[:,0].sum()))
        return {self.spec.name+'_'+k:v for k,v in data.items()}

    def display(self,x):
        index = self.groups(True)
        count = np.bincount(index)
        p = np.zeros((len(count),3))
        np.add.at(p,index,x)
        p = (p/count[:,None])[index]
        normal = np.zeros_like(p)
        np.add.at(normal,index,self.normal(p))
        h = HALF*unit(normal[index])
        return np.vstack([self.core,p+h,p-h,p+h,p-h])

    def surfaces(self):
        faces = self.flesh.simplices.copy()
        a,b,c = self.core[faces].transpose(1,0,2)
        rev = (np.cross(b-a,c-a)*(a-self.centre)).sum(1)<0
        faces[rev] = faces[rev,::-1]
        m,n = len(self.core),len(self.rest)
        u,v = self.faces[:,1:].T
        walls = np.vstack([np.stack([v,u,u+n],1),np.stack([v,u+n,v+n],1)])
        skin = np.vstack([self.faces,self.faces[:,::-1]+n,walls+2*n])
        return ((self.spec.name,0,m,faces,self.spec.flesh_color),(self.spec.name+'_skin',m,m+4*n,skin,self.spec.color))
