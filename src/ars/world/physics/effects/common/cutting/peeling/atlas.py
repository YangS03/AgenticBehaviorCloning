"""Material-space triangle atlas. A stroke consumes fresh cells only."""
import numpy as np
from scipy.spatial import cKDTree


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ellipsoid(radii, nu=192, nv=96):
    a = np.arange(nu)*2*np.pi/nu
    b = np.linspace(-np.pi/2, np.pi/2, nv+1)[:, None]
    x = np.stack([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.broadcast_to(np.sin(b), (nv+1, nu))], -1)
    i = np.arange(nu*nv).reshape(nv, nu)
    j = np.roll(i, -1, axis=1)
    faces = np.concatenate([np.stack([i,j,i+nu], -1)[1:], np.stack([j,j+nu,i+nu], -1)[:-1]])
    return x.reshape(-1, 3)*radii, faces.reshape(-1, 3).astype('i')


RESOLUTION = .0004


def fresh_intervals(edge, planes):
    """Subtract the union of earlier radial sweep quads from a finite chord."""
    if not len(planes):
        return [(0., 1.)]
    base = planes @ edge[0]
    slope = planes @ (edge[1]-edge[0])
    t = -base / np.where(slope == 0, 1., slope)
    lo = np.where(slope > 0, t, 0.).max(1).clip(min=0)
    hi = np.where(slope < 0, t, 1.).min(1).clip(max=1)
    inside = (lo < hi) & ((slope != 0) | (base >= 0)).all(1)
    result, start = [], 0.
    eps = RESOLUTION/np.linalg.norm(edge[1]-edge[0])
    for a, b in sorted(zip(lo[inside], hi[inside])):
        if a-start >= eps:
            result.append((start, a))
        start = max(b, start)
    if 1-start >= eps:
        result.append((start, 1.))
    return result


class Atlas:
    def __init__(self, spec):
        self.spec = spec
        self.radii = np.array(spec.radii)
        self.points, self.faces = ellipsoid(self.radii)
        triangles = self.points[self.faces]
        self.centres = triangles.mean(1)
        a, b, c = triangles.transpose(1, 0, 2)
        self.area = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
        self.tree = cKDTree(self.centres)
        self.depth = np.zeros(len(self.faces))
        self.sweeps = np.zeros((len(self.faces), 2, 2, 3))
        self.count = np.zeros(1, dtype=int)
        self.previous = np.zeros((2, 3))
        self.flags = np.zeros(3, dtype='i')  # in contact, gouge episodes, currently gouging

    def contact_edge(self, edge):
        # Intersect the finite cutting edge with the outer ellipsoid.
        o, d = edge[0]/self.radii, (edge[1]-edge[0])/self.radii
        t = -(o @ d)/(d @ d)
        half = np.sqrt(max(0., 1-(o+t*d) @ (o+t*d))/(d @ d))
        return edge[0] + np.outer(np.clip([t-half, t+half], 0, 1), edge[1]-edge[0])

    def sweep(self, edge, feed):
        """Return resistance on the blade and the freshly cut segment in the fruit frame."""
        s = self.spec
        # Closest point in ellipsoid coordinates, clamped to the finite blade.
        o, d = edge[0]/self.radii, (edge[1]-edge[0])/self.radii
        self.contact = edge[0]+np.clip(-(o @ d)/(d @ d), 0., 1.)*(edge[1]-edge[0])
        mid = self.contact
        normal = unit(mid / self.radii**2)
        along = unit(edge[1]-edge[0])
        advance = unit(np.cross(normal, along))
        if advance @ feed < 0:
            advance *= -1
        travel = (edge.mean(0) - self.previous.mean(0)) @ advance
        intrusion = (mid / max(np.linalg.norm(mid/self.radii), 1e-9) - mid) @ normal
        alpha = -normal @ feed
        contact = intrusion > 0 and alpha > .08 and advance @ feed > .4 and abs(along @ normal) < .3
        started = self.flags[0]
        self.flags[0] = contact
        load = 3200 * max(intrusion, 0.)
        depth = intrusion * (.6 + 2.5*alpha)
        if s.tool == 'peeler' and alpha < .67:
            depth = min(depth, 1.35*s.thickness)
        gouge = contact and (depth > s.max_depth or alpha >= .67 or intrusion > s.max_depth)
        self.flags[1] += int(gouge and not self.flags[2])
        self.flags[2] = gouge
        force = load*normal if contact else np.zeros(3)
        if not contact or gouge or not started or travel <= 0 or depth < s.thickness:
            self.previous[:] = edge
            return force, None
        if travel < RESOLUTION:
            return force, ()
        old = self.previous.copy()
        self.previous[:] = edge
        width = np.linalg.norm(edge[1]-edge[0])
        mid = edge.mean(0)
        delta = mid-old.mean(0)
        if np.linalg.norm(delta) > min(self.radii)*.25:
            return force, None
        ids = np.asarray(self.tree.query_ball_point(mid, width/2+np.linalg.norm(delta)+depth), dtype=int)
        v = self.centres[ids]-mid
        # Successive sweeps share the same boundary plane even as the fruit rotates.
        previous_axis = unit(np.cross(old.mean(0)/self.radii**2, old[1]-old[0]))
        start = (v+delta) @ previous_axis * np.sign(previous_axis @ advance)
        end = -(v @ advance)
        t = end / np.maximum(start+end, 1e-12)
        across = v + t[:, None]*delta
        span = across @ along
        first, last = self.contact_edge(old), self.contact_edge(edge)
        lo, hi = (last-mid) @ along
        begin = (first-old.mean(0)) @ along
        swept = ((end >= 0) & (start > 0) & (span >= lo+t*(begin[0]-lo)) & (span <= hi+t*(begin[1]-hi)))
        # Retain the leading plane until the sweep reaches a cell centre.
        if not swept.any():
            self.previous[:] = old
            return force, ()
        hit = swept & (self.depth[ids] == 0)
        cells = ids[hit]
        self.depth[cells] = depth
        self.cut_depth = depth
        fresh = min(width, self.area[cells].sum()/travel)
        drag = min(load*2, s.resistance*fresh)
        # Slice the sweep in the feed direction so even a gap inside one step disconnects the rod.
        prior = self.sweeps[:self.count[0]]
        corners = prior.reshape(-1, 4, 3)[:, [0,1,3,2]]
        planes = np.cross(corners, np.roll(corners, -1, axis=1))
        planes *= np.sign((planes*corners.mean(1)[:,None]).sum(2, keepdims=True))
        steps = int(np.ceil(travel/RESOLUTION))
        slices = []
        for j in range(steps):
            sample = first+(last-first)*((j+.5)/steps)
            front = first+(last-first)*((j+1)/steps)
            spans = [front[0]+np.outer(interval, front[1]-front[0])
                     for interval in fresh_intervals(sample, planes)]
            slices.append((spans, normal, advance, travel/steps))
        if not len(cells):
            # A narrow fresh margin can fall between atlas samples. Accumulate
            # until it reaches a centre, but release immediately over bare skin.
            if all(spans for spans, *_ in slices):
                self.previous[:] = old
                return force, ()
            return force, None
        self.sweeps[self.count[0]] = first, last
        self.count[0] += 1
        return force - drag*advance, slices
