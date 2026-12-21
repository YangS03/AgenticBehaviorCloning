"""End-gripped peel and displacement-controlled pressing of 25 mm coupons."""
import numpy as np
from scipy.spatial.transform import Rotation

WIDTH, LENGTH = .025, .060
PLATE_Z = .515
TAPE_HALF = .000023
DHAT = .0001


def scene(plate, kind, hz, landing=None):
    hook = kind == 'velcro'
    area = WIDTH * LENGTH
    # 3M 371: 43.8 N/100 mm at 180 degrees. G = (1 - cos(theta)) P/b.
    # SJ3572: 2.2 lbf/in at 90 degrees, 7.6 and 15.2 N/cm² in tension and lap shear.
    gc = 2.2 * 4.44822 / .0254 if hook else 2 * 438.
    opening = 2*gc/76000. if hook else .003
    tensile = 2*gc/opening
    law = dict(peel_n=tensile*area, shear_n=(152000. if hook else tensile)*area,
               break_m=opening, engage_m=DHAT, tack_retention=1. if hook else .75,
               onset_ratio=.25, engage_pressure_pa=2000.)
    lining = dict(name='lining', host_body='plate/plate', position=[0, 0, PLATE_Z+.00025],
                  size=[.10, .065], cells=[25, 10], clearance=0., thickness=.0002,
                  adhesion_gc=10000., adhesion_sigma_max=1e6)
    z = (lining['position'][2]+lining['thickness'] if hook else PLATE_Z) + TAPE_HALF + DHAT*.3
    strip = dict(name='strip',host_body='lining' if hook else 'plate/plate',position=[0,0,z],
                 size=[LENGTH, WIDTH],cells=[160,4],clearance=0.,thickness=TAPE_HALF,
                 stretch_stiffness=65000.,areal_density=.05,bending=3e-6,
                 tab=dict(side='-x',width=WIDTH,length=.015,lift_angle_deg=80.),
                 color=[.88,.42,.10],back_color=[.62,.26,.055],double_sided=True,rebond=law)
    plates = [plate] + ([landing] if landing else [])
    return dict(schema_version=1,objects=plates,bodies=[],gravity=0.,solver='mujoco',control_hz=hz,substeps=2,
                cloth_uipc=dict(films=([lining] if hook else [])+[strip],max_dt=1/hz,d_hat=DHAT,ground=False,
                                colliders=[dict(body=p['name']+'/'+p['name'],friction=.1) for p in plates]))


class CouponGrip:
    def __init__(self, u):
        self.f = u.extension('films').runtime.film_by_name['strip']
        self.rest = self.f.positions().copy()
        self.tip = self.rest[:,2] > self.rest[:,2].max()-1e-6
        self.adhesive = self.f.cohesive.detachable_mask
        self.target = self.rest.copy()
        self.k = np.zeros(len(self.rest))
        self.prepare = u.extension('films').runtime.before_substep
        u.extension('films').runtime.before_substep = self.apply
        self.landing = np.zeros(3)

    def apply(self,*args):
        self.prepare(*args)
        f = self.f
        active = self.k > 0
        grip = self.k[active]*f.h**2/f.nodal_mass[active]
        old = f.strength[active]
        f.aim[active] = (old[:,None]*f.aim[active]+grip[:,None]*self.target[active])/(old+grip)[:,None]
        f.strength[active] += grip
        f.is_constrained[active] = 1

    def pull(self, travel, hook):
        self.k[:] = 0.
        self.k[self.tip] = 1e6 / self.tip.sum()
        self.target[:] = self.rest + self.landing
        self.target[self.tip] += ([travel,0,travel] if hook else [travel,0,-.011*min(travel/.018,1.)])

    def reaction(self):
        return (self.k[:,None]*(self.target-self.f.positions())).sum(axis=0)

    def shear(self, dx):
        self.k[:] = 1e6*self.f.cohesive.areas/self.f.cohesive.areas.sum()
        self.target[:] = self.rest + self.landing + [dx,0,0]

    def place(self, exe, offset, hz, observe):
        # Rotate the detached backing in air, then press its adhesive face onto the new location.
        start = self.f.positions().copy()
        centre = start.mean(axis=0)
        flat = self.rest-self.rest.mean(axis=0)
        warped = start-centre
        orient, _ = Rotation.align_vectors(warped, flat)
        residual = orient.inv().apply(warped)-flat
        self.k[:] = 1e6*self.f.cohesive.areas/self.f.cohesive.areas.sum()
        dest = self.rest.mean(axis=0)+offset
        for t in np.linspace(0.,1.,hz//2+1):
            rotation = Rotation.from_rotvec((1.-t)*orient.as_rotvec())
            self.target[:] = rotation.apply(flat+(1.-t)*residual)+(1.-t)*centre+t*dest
            self.target[:,2] += np.sin(np.pi*t)*LENGTH + .003*t
            exe.step(1)
            observe('transfer')
        for z in np.linspace(.003,-.00015,hz//4):
            self.target[:] = self.rest+offset+[0,0,z]
            exe.step(1)
            observe('press')
        for _ in range(4):
            exe.step(1)
            observe('press')
        self.landing = np.asarray(offset)


def trial(exe, cloth, kind, hz, observe, checkpoint=None):
    grip = CouponGrip(cloth)
    state = grip.f.cohesive
    hook = kind == 'velcro'
    cycles = []
    for cycle in range(2 if hook else 3):
        hold = []
        if hook:
            for dx in np.r_[np.linspace(0., .0008, hz//4), np.full(hz//8,.0008), np.linspace(.0008,0.,hz//4)]:
                grip.shear(dx)
                exe.step(1)
                if dx == .0008:
                    hold.append((state.metrics()['shear_force_n'],state.metrics()['peeled_fraction']))
        length = .11 if hook else .15
        speed = .0152  # 3x the data sheet's 304 mm/min crosshead rate
        rows = []
        front_band = 0.
        restored = False
        for x in np.arange(0.,length,speed/hz):
            grip.pull(x,hook)
            exe.step(1)
            fraction = state.metrics()['peeled_fraction']
            xyz = grip.f.positions()
            detached = grip.adhesive & (state.damage == 1.)
            front = grip.rest[detached,0].max()+LENGTH/2 if np.any(detached) else 0.
            attached = grip.adhesive & ~detached
            if np.any(detached) and np.any(attached):
                front_band = max(front_band, grip.rest[detached,0].max()-grip.rest[attached,0].min())
            # The central material line turns from the adhered bed into the end grip.
            centre = np.flatnonzero(grip.adhesive & np.isclose(grip.rest[:,1],0.))
            centre = centre[np.argsort(grip.rest[centre,0])]
            edges = np.diff(xyz[centre],axis=0)
            turn = np.degrees(np.arccos(np.clip(edges[:,0]/np.linalg.norm(edges,axis=1),-1.,1.))).max()
            rows.append((x,fraction,front,grip.reaction()[2 if hook else 0],turn))
            observe(cycle,'peel',grip,rows[-1])
            if checkpoint and cycle == 1 and not restored and .4 < fraction < .6:
                checkpoint(exe,grip)
                restored = True
            if fraction >= .9999:
                break
        offset = np.array([0.,(.012 if hook else .09) if cycle%2==0 else 0.,0.])
        grip.place(exe,offset,hz,lambda phase: observe(cycle,phase,grip,rows[-1]))
        xyz = grip.f.positions()[grip.adhesive]
        if hook:
            surf = cloth.extension('films').runtime.network.surfaces[0]
            _,_,height,_ = surf.project(xyz)
            gap = height - surf.radius - TAPE_HALF
        else:
            gap = xyz[:,2] - PLATE_Z - TAPE_HALF
        anchor_error = 0.
        for host in np.unique(state.owner[grip.adhesive]):
            sites = grip.adhesive & (state.owner == host)
            surf = cloth.extension('films').runtime.network.surfaces[host]
            anchors, _ = surf.frame(state.faces[sites],state.weights[sites],state.height[sites])
            delta = anchors[:,:2] - (grip.rest[sites]+offset)[:,:2]
            anchor_error = max(anchor_error,np.linalg.norm(delta,axis=1).max())
        cycles.append(dict(anchor_error=anchor_error,rows=np.asarray(rows), gap=gap, cycles=state.cycles[grip.adhesive].copy(),
                           owner=state.owner[grip.adhesive].copy(),hold=hold,replayed=restored,front_band=front_band))
    return cycles
