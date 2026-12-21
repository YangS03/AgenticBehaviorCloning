"""Feed flexible rods through the cutting edge."""
import numpy as np

from ars.world.physics.effects.common.cutting.peeling.atlas import unit
from ars.world.physics.effects.common.cutting.peeling.rod import advance, sections

from ars.base.contracts.physics.cohesive import CohesiveSeam, DETACHED_DAMAGE
from ars.base.sim.cohesive import bilinear_damage
from ars.world.physics.effects.common.cutting.peeling.contact import separate

PITCH = .003


class Ribbons:
    def __init__(self, thickness=.001, tensile_strength=65000., toughness_across=130., seed=0):
        self.law = CohesiveSeam(toughness_across, tensile_strength, thickness)
        self.seed = seed
        self.thickness = thickness
        self.breaks = np.zeros(1, dtype=int)
        self.last_velocity = np.zeros(3)
        self.stroke = np.zeros(1)
        # Live fronts: strip index (-1 while pending), unspooled length, edge, start point.
        self.fronts = np.zeros((0, 11))
        self.resize(0, 128)

    panels = ('x', 'half', 'velocity', 'strain', 'curvature', 'quality', 'gauge', 'opening')
    pieces = ('side', 'length', 'guide', 'used', 'active', 'roots')

    def resize(self, count, rows):
        for key in self.panels+self.pieces:
            shape = (count, rows) if key in self.panels else (count,)
            if key in ('x', 'half', 'velocity', 'strain', 'curvature', 'guide'):
                shape += (3,)
            if key == 'roots':
                shape += (2, 3)
            if key == 'quality':
                value = np.random.default_rng(self.seed).uniform(.82, 1., shape)
            else:
                value = np.zeros(shape, dtype={'used': 'i', 'active': bool}.get(key, float))
            if hasattr(self, key):
                old = getattr(self, key)
                common = tuple(slice(0, min(a,b)) for a,b in zip(old.shape, shape))
                value[common] = old[common]
            setattr(self, key, value)

    def extrude(self, cut, centre, rotation, travel, feed, depth=None):
        if cut is None:
            self.fronts = np.zeros((0, 11))
            self.active.fill(False)
        elif cut:
            for spans, normal, advance, distance in cut:
                self.active.fill(False)
                fronts = np.zeros((len(spans), 11))
                unmatched = set(range(len(self.fronts)))
                for row, edge in zip(fronts, spans):
                    axis = unit(edge[1]-edge[0])
                    previous = self.fronts[:,2:8].reshape(-1,2,3)
                    offsets = (previous-edge[0]) @ axis
                    overlap = np.minimum(offsets.max(1), np.linalg.norm(edge[1]-edge[0]))-offsets.min(1).clip(min=0)
                    match = max(unmatched, key=overlap.__getitem__, default=None)
                    tip = centre+rotation @ edge.mean(0)
                    if match is not None and overlap[match] > 0:
                        row[:] = self.fronts[match]
                        unmatched.remove(match)
                    else:
                        row[0] = -1
                        row[8:] = tip-distance*(rotation @ advance)
                    row[2:8] = edge.ravel()
                    row[1] += distance
                    self.append(row, tip, rotation, normal, advance, distance, feed,
                                self.thickness if depth is None else depth)
                self.fronts = fronts
        self.stroke[0] = self.active.any()

    def append(self, row, tip, rotation, normal, advance, distance, feed, gauge):
        i = int(row[0])
        edge = row[2:8].reshape(2,3)
        width = rotation @ (edge[1]-edge[0])*.5
        if i < 0:
            if row[1] < PITCH:
                return
            i = len(self.used)
            self.resize(i+1, self.x.shape[1])
            row[0] = i
            self.used[i] = 1
            self.length[i] = row[1]-distance
            self.x[i,0] = row[8:]
            self.gauge[i,0] = gauge
            self.half[i,0] = width
        self.active[i] = True
        self.roots[i] = edge
        attack = -normal @ feed
        self.guide[i] = rotation @ unit(1.55*attack*normal-advance)
        self.side[i] = np.sign(normal @ np.cross(edge[1]-edge[0], advance))
        self.length[i] += distance
        j = self.used[i]-1
        if row[1] >= PITCH:
            if j+1 == self.x.shape[1]:
                self.resize(len(self.used), 2*self.x.shape[1])
            k = .24*attack/gauge
            twist = 1.4*np.linalg.norm(width)*k*k/np.pi
            self.curvature[i,j] = self.side[i]*np.array([-twist, k, 0.])
            row[1] -= PITCH
            self.used[i] += 1
            j += 1
        self.gauge[i,j] = gauge
        self.x[i,j] = tip
        self.half[i,j] = width

    def fracture(self, dt, gravity, velocity):
        acceleration = (velocity-self.last_velocity)/dt
        self.last_velocity[:] = velocity
        for i in np.flatnonzero(self.active):
            self.split(i, dt, gravity, acceleration)

    def split(self, i, dt, gravity, acceleration):
        n = self.used[i]
        if n < 6:
            return
        # The section carries the free length below it, including the inertial load of blade motion.
        area = 2*np.linalg.norm(self.half[i,:n],axis=1)*self.gauge[i,:n]
        ds = self.length[i]/(n-1)
        mass = np.cumsum(900*area*ds)
        tension = mass*np.linalg.norm(acceleration-[0,0,gravity])
        peak = self.law.sigma_max*self.quality[i,:n]*area
        gap = self.opening[i,:n]
        damage = bilinear_damage(gap,self.law.delta_0,self.law.delta_f)
        gap += dt**2*np.maximum(tension-peak*(1-damage),0)/mass
        j = 2+np.argmax(gap[2:-2])
        if bilinear_damage(gap[j:j+1],self.law.delta_0,self.law.delta_f)[0] < DETACHED_DAMAGE:
            return
        tail = len(self.used)
        self.resize(tail+1, self.x.shape[1])
        self.breaks[0] += 1
        for key in self.panels:
            field = getattr(self, key)
            field[tail,:n-j] = field[i,j:n]
        for key in ('side','guide','active','roots'):
            field = getattr(self, key)
            field[tail] = field[i]
        self.active[i] = False
        self.fronts[self.fronts[:,0] == i,0] = tail
        self.half[i,j] = sections(self.x[i,:n][::-1],self.half[i,n-1],self.strain[i,n-2::-1])[n-1-j]*np.linalg.norm(self.half[i,j])
        self.used[[i,tail]] = j+1,n-j
        self.length[[i,tail]] = j*ds,(n-1-j)*ds

    def step(self, dt, gravity, floor, centre, rotation, radii, velocity=None):
        if velocity is not None:
            self.fracture(dt,gravity,velocity)
        reaction = np.zeros(3)
        count = np.count_nonzero(self.used)
        for i in range(count):
            n = self.used[i]
            if n < 2:
                continue
            x = self.x[i, :n][::-1]
            v = self.velocity[i, :n][::-1]
            old = x.copy()
            if not self.active[i]:
                v[0, 2] += gravity*dt
                x[0] += dt*v[0]
                x[0, 2] = max(floor+self.thickness/2, x[0, 2])
                self.guide[i] = unit(old[1]-old[0])
            joints = slice(n-2, None, -1)
            impulse = advance(x, v, self.strain[i, joints], self.guide[i], self.half[i, n-1],
                    self.curvature[i, joints], self.thickness, dt, gravity, floor,
                    centre, rotation, radii, self.length[i])
            mass = 900*2*np.linalg.norm(self.half[i,:n],axis=1)*self.gauge[i,:n]*self.length[i]/(n-1)
            reaction -= mass[-2::-1] @ impulse/dt**2
            v[:] = (x-old)/dt
        before = self.x[:count].copy()
        for _ in range(3):
            if not separate(self):
                break
        self.velocity[:count] += (self.x[:count]-before)/dt
        return reaction

    def vertices(self):
        out = np.zeros((*self.x.shape[:2], 2, 3))
        for i, n in enumerate(self.used):
            if n < 2:
                continue
            x = self.x[i, :n]
            side = sections(x[::-1], self.half[i, n-1], self.strain[i, n-2::-1])[::-1]
            half = np.linalg.norm(self.half[i, :n], axis=1, keepdims=True)*side
            out[i, :n, 0], out[i, :n, 1] = x-half, x+half
            out[i, n:] = out[i, n-1]
        return out.reshape(-1, 3)
