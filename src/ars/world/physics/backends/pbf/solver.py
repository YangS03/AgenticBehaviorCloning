"""Position Based Fluids (Macklin & Müller, 2013), unilateral constraints and XSPH."""
from itertools import product
import math

import newton
import numpy as np
import warp as wp

from ...core.particles.geometry import Shapes, PLANE, distance_within, pbf_collision_radius
from ...core.particles.measures import ACTIVE, Measures

# Two-way: contacts a particle keeps per substep with distinct bodies (a drop between two fingers touches two); a
# third body's contact in the same substep is not returned (counted in `dropped`).
SLOTS = wp.constant(2)
# Colliders are tested in blocks of this many consecutive ones, whose shared bounds skip far objects in one test.
BLOCK = wp.constant(8)
# Neighbour candidates kept per particle for one substep, how many particles may leave their place before all lists
# are found again instead of the lists around them, and how far (in kernel radii) a particle may move in its place.
NEIGHBOURS = wp.constant(80)
MOVED = wp.constant(64)
DRIFT = .05


@wp.func
def poly6(r2: float, h: float):
    d = wp.max(0., h*h-r2)
    # Factor out h before cubing to retain precision at millimetre scales.
    return (315./(64.*wp.pi*h*h*h))*wp.pow(d/(h*h),3.)


@wp.func
def spiky(r: wp.vec3, h: float):
    length = wp.length(r)
    if length >= h or length < 1.e-9:
        return wp.vec3(0.)
    return (-45./(wp.pi*wp.pow(h,4.)) * wp.pow(1.-length/h,2.)/length)*r


def rest_density(s, h, mass):
    extent = math.ceil(h/s)
    radii = (s*s*sum(i*i for i in point) for point in product(range(-extent,extent+1),repeat=3))
    return mass*315/(64*math.pi*h**3)*sum((1-r2/h**2)**3 for r2 in radii if r2<h*h)


@wp.struct
class Fluid:
    flags: wp.array(dtype=int)
    spacing: wp.array(dtype=float)
    mass: wp.array(dtype=float)
    rest: wp.array(dtype=float)
    h_ratio: float
    eps: float
    xsph: wp.array(dtype=float)
    friction: wp.array(dtype=float)
    wall: float


@wp.func
def active(f: Fluid, i: int):
    return f.spacing[i] > 0. and (f.flags[i] & ACTIVE) != 0


@wp.func
def limited(d: wp.vec3, limit: float):
    return d * wp.min(1., limit/wp.max(wp.length(d),1.e-12))


@wp.kernel
def predict(f: Fluid, x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
            g: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    if active(f,i):
        p[i] = x[i]+limited((v[i]+g[0]*dt)*dt,.5*(f.wall+f.spacing[i]))
    else:
        # Park inactive or non-PBF particles outside the hash grid so they cannot perturb fluid neighbours.
        p[i] = wp.vec3(1.e6,1.e6,1.e6)


@wp.struct
class Near:
    """Neighbour candidates of one substep, by grid slot and in grid order. They reproduce the grid query exactly:
    same neighbours, same order, so the same float sums. A list holds every particle whose place is within reach of its
    own particle's place. A particle that drifts off gets a new place, and the lists in reach of it are found again.
    `full` != 0 (a list overflowed) falls back to the query for the rest of the substep."""
    grid: wp.uint64
    cell: float
    drift: float
    built: wp.array(dtype=wp.vec3)  # positions the grid holds
    place: wp.array(dtype=wp.vec3)
    count: wp.array(dtype=int)
    ids: wp.array2d(dtype=int)
    moved: wp.array(dtype=int)
    moves: wp.array(dtype=int)
    full: wp.array(dtype=int)


@wp.func
def cell_of(x: wp.vec3, cell: float):
    inv = 1./cell
    return wp.vec3i(int(wp.floor(x[0]*inv)),int(wp.floor(x[1]*inv)),int(wp.floor(x[2]*inv)))


@wp.func
def queried(near: Near, j: int, lower: wp.vec3i, upper: wp.vec3i):
    """Whether the grid query over these cells returns j, which the grid holds at its position when built."""
    c = cell_of(near.built[j],near.cell)
    return (c[0] >= lower[0] and c[1] >= lower[1] and c[2] >= lower[2]
            and c[0] <= upper[0] and c[1] <= upper[1] and c[2] <= upper[2])


@wp.kernel
def find_near(near: Near, f: Fluid):
    slot = wp.tid()
    moves = near.moves[0]
    if moves == 0 or near.full[0] != 0:
        return
    i = wp.hash_grid_point_id(near.grid,slot)
    if not active(f,i):
        near.count[slot] = 0
        return
    # The slack covers float rounding of the distances.
    reach = f.spacing[i]*f.h_ratio+2.*near.drift+1.e-6
    place = near.place[i]
    if moves <= MOVED:
        touched = bool(False)
        for k in range(moves):
            r = place-near.place[near.moved[k]]
            touched = touched or wp.dot(r,r) <= reach*reach
        if not touched:
            return
    n = int(0)
    for j in wp.hash_grid_query(near.grid,place,reach):
        if active(f,j):
            r = place-near.place[j]
            if wp.dot(r,r) <= reach*reach:
                if n < NEIGHBOURS:
                    near.ids[n,slot] = j
                n += 1
    if n > NEIGHBOURS:
        near.full[0] = 1
    near.count[slot] = wp.min(n,NEIGHBOURS)


@wp.kernel
def check_drift(near: Near, f: Fluid, p: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    # Not <=, so a non-finite position counts as drift.
    if active(f,i) and not (wp.length(p[i]-near.place[i]) <= near.drift):
        near.place[i] = p[i]
        k = wp.atomic_add(near.moves,0,1)
        if k < MOVED:
            near.moved[k] = i


@wp.struct
class Density:
    rho: float
    gradient: wp.vec3
    squared: float


@wp.func
def add_density(s: Density, f: Fluid, i: int, j: int, r: wp.vec3, h: float):
    s.rho += f.mass[j]*poly6(wp.dot(r,r),h)
    gj = (f.mass[j]/f.rest[i])*spiky(r,h)
    s.gradient += gj
    s.squared += wp.dot(gj,gj)
    return s


@wp.kernel
def lambdas(near: Near, f: Fluid, p: wp.array(dtype=wp.vec3), lam: wp.array(dtype=float), rho: wp.array(dtype=float)):
    slot = wp.tid()
    i = wp.hash_grid_point_id(near.grid,slot)
    if not active(f,i):
        return
    h = f.spacing[i]*f.h_ratio
    pi = p[i]
    s = Density()
    if near.full[0] == 0:
        lower = cell_of(pi-wp.vec3(h),near.cell)
        upper = cell_of(pi+wp.vec3(h),near.cell)
        for k in range(near.count[slot]):
            j = near.ids[k,slot]
            r = pi-p[j]
            if wp.dot(r,r) <= 1.0001*h*h and queried(near,j,lower,upper):
                s = add_density(s,f,i,j,r,h)
    else:
        for j in wp.hash_grid_query(near.grid,pi,h):
            if active(f,j):
                s = add_density(s,f,i,j,pi-p[j],h)
    rho[i] = s.rho
    lam[i] = -wp.max(s.rho/f.rest[i]-1.,0.)/(s.squared+wp.dot(s.gradient,s.gradient)+f.eps)


@wp.func
def add_delta(d: wp.vec3, f: Fluid, i: int, j: int, r: wp.vec3, h: float, scale: float):
    d += scale*(f.mass[j]/f.rest[i])*spiky(r,h)
    # Missing neighbours at walls let centres collapse together and rebound under pressure.
    dist = wp.length(r)
    gap = .5*wp.min(f.spacing[i],f.spacing[j])-dist
    if gap > 0. and dist > 0.:
        d += (f.mass[j]/(f.mass[i]+f.mass[j])*gap/dist)*r
    return d


@wp.kernel
def deltas(near: Near, f: Fluid, p: wp.array(dtype=wp.vec3), lam: wp.array(dtype=float), dp: wp.array(dtype=wp.vec3)):
    slot = wp.tid()
    i = wp.hash_grid_point_id(near.grid,slot)
    if not active(f,i):
        return
    h = f.spacing[i]*f.h_ratio
    pi = p[i]
    d = wp.vec3(0.)
    if near.full[0] == 0:
        lower = cell_of(pi-wp.vec3(h),near.cell)
        upper = cell_of(pi+wp.vec3(h),near.cell)
        for k in range(near.count[slot]):
            j = near.ids[k,slot]
            r = pi-p[j]
            if wp.dot(r,r) <= 1.0001*h*h and queried(near,j,lower,upper):
                d = add_delta(d,f,i,j,r,h,lam[i]+lam[j])
    else:
        for j in wp.hash_grid_query(near.grid,pi,h):
            if active(f,j):
                d = add_delta(d,f,i,j,pi-p[j],h,lam[i]+lam[j])
    dp[i] = d


@wp.kernel
def collider_poses(ids: wp.array(dtype=int), shapes: Shapes, poses: wp.array(dtype=wp.transform),
                   world: wp.array(dtype=wp.transform), lower: wp.array(dtype=wp.vec3), upper: wp.array(dtype=wp.vec3),
                   prev: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.vec3), advancing: bool):
    k = wp.tid()
    s = ids[k]
    pose = shapes.local[s]
    b = shapes.body[s]
    if b >= 0:
        pose = poses[b]*pose
    old = pose
    motion[k] = wp.vec3(0.)
    if advancing and b >= 0:
        old = world[k]
        old_body = old*wp.transform_inverse(shapes.local[s])
        q0 = wp.transform_get_rotation(old_body)
        q1 = wp.transform_get_rotation(poses[b])
        chord = wp.min(wp.length(q1-q0),wp.length(q1+q0))
        angle = 4.*wp.asin(wp.min(.5*chord,1.))
        reach = (wp.length(wp.transform_get_translation(shapes.local[s]))
                 + wp.length(wp.max(wp.abs(shapes.lower[s]),wp.abs(shapes.upper[s]))))
        shift = wp.length(wp.transform_get_translation(poses[b])-wp.transform_get_translation(old_body))
        motion[k] = wp.vec3(shift,angle,shift+angle*reach)
    prev[k] = old
    world[k] = pose
    center = wp.transform_point(pose,.5*(shapes.lower[s]+shapes.upper[s]))
    extent = .5*(shapes.upper[s]-shapes.lower[s])
    size = wp.vec3(0.)
    for a in range(3):
        axis = wp.vec3(0.)
        axis[a] = extent[a]
        size += wp.abs(wp.transform_vector(pose,axis))
    lower[k] = center-size
    upper[k] = center+size


@wp.kernel
def block_bounds(ids: wp.array(dtype=int), shapes: Shapes, lower: wp.array(dtype=wp.vec3), upper: wp.array(dtype=wp.vec3),
                 motion: wp.array(dtype=wp.vec3), block_lower: wp.array(dtype=wp.vec3), block_upper: wp.array(dtype=wp.vec3)):
    """Bounds of every collider of a block over its whole motion; the slack covers float rounding of the exact tests."""
    b = wp.tid()
    lo = wp.vec3(1.e30)
    hi = wp.vec3(-1.e30)
    for k in range(b*BLOCK,wp.min((b+1)*BLOCK,ids.shape[0])):
        if shapes.kind[ids[k]] == PLANE:
            lo = wp.vec3(-1.e30)
            hi = wp.vec3(1.e30)
            break
        reach = motion[k][2]+1.e-5+1.e-6*wp.max(wp.max(wp.abs(lower[k])),wp.max(wp.abs(upper[k])))
        lo = wp.min(lo,lower[k]-wp.vec3(reach))
        hi = wp.max(hi,upper[k]+wp.vec3(reach))
    block_lower[b] = lo
    block_upper[b] = hi


@wp.func
def outside(y: wp.vec3, lower: wp.vec3, upper: wp.vec3, pad: float):
    return wp.min(y-lower) < -pad or wp.min(upper-y) < -pad


@wp.struct
class Contacts:
    """Two-way: per particle and substep, the impulse its collider corrections gave up to SLOTS bodies (the wrench feed
    on the body, about its centre of mass). on == 0 for one-way scenes (the arrays are then placeholders)."""
    on: int
    dt: float
    body_q: wp.array(dtype=wp.transform)
    com: wp.array(dtype=wp.vec3)
    body: wp.array(dtype=int)
    linear: wp.array(dtype=wp.vec3)
    angular: wp.array(dtype=wp.vec3)
    dropped: wp.array(dtype=int)


@wp.func
def record(c: Contacts, i: int, b: int, linear: wp.vec3, angular: wp.vec3):
    kept = int(0)
    for s in range(SLOTS):
        k = i*SLOTS+s
        if kept == 0 and (c.body[k] == b or c.body[k] == -1):
            c.body[k] = b
            c.linear[k] = c.linear[k]+linear
            c.angular[k] = c.angular[k]+angular
            kept = 1
    if kept == 0:
        wp.atomic_add(c.dropped,0,1)


@wp.kernel
def clear_contacts(c: Contacts):
    k = wp.tid()
    c.body[k] = -1
    c.linear[k] = wp.vec3(0.)
    c.angular[k] = wp.vec3(0.)


@wp.func
def interpolate_pose(a: wp.transform, b: wp.transform, u: float):
    return wp.transform(wp.lerp(wp.transform_get_translation(a),wp.transform_get_translation(b),u),
                        wp.quat_slerp(wp.transform_get_rotation(a),wp.transform_get_rotation(b),u))


@wp.kernel
def collide(f: Fluid, x: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), dp: wp.array(dtype=wp.vec3),
            ids: wp.array(dtype=int), shapes: Shapes, world: wp.array(dtype=wp.transform),
            prev: wp.array(dtype=wp.transform), lower: wp.array(dtype=wp.vec3), upper: wp.array(dtype=wp.vec3),
            motion: wp.array(dtype=wp.vec3), block_lower: wp.array(dtype=wp.vec3), block_upper: wp.array(dtype=wp.vec3),
            first: bool, c: Contacts):
    i = wp.tid()
    if not active(f,i):
        return
    radius = pbf_collision_radius(i, f.spacing[i])
    cap = .5*f.wall + radius
    # Sweep the moving boundary once. Later density corrections start from the resolved contact.
    start_point = p[i]
    displacement = limited(dp[i],cap)
    if first:
        start_point = x[i]
        displacement = limited(p[i]+dp[i]-start_point,cap)
    length = wp.length(displacement)
    steps = int(1)
    if first or length > radius:
        end = start_point+displacement
        for b in range(block_lower.shape[0]):
            if outside(end,block_lower[b],block_upper[b],length+radius):
                continue
            for k in range(b*BLOCK,wp.min((b+1)*BLOCK,ids.shape[0])):
                s = ids[k]
                bound = length
                if first:
                    bound += motion[k][2]
                    if shapes.kind[s] == PLANE and shapes.body[s] >= 0:
                        # A rotating infinite plane's speed is local to the particle.
                        origin = wp.transform_get_translation(c.body_q[shapes.body[s]])
                        shift = motion[k][0]
                        bound = length+shift+motion[k][1]*(wp.length(end-origin)+length+shift+radius)
                if bound > radius:
                    pad = bound+radius
                    if shapes.kind[s] == PLANE or (wp.min(end-lower[k]) >= -pad and wp.min(upper[k]-end) >= -pad):
                        steps = wp.max(steps,int(wp.ceil(bound/radius)))

    advance = displacement/float(steps)
    y = start_point
    for j in range(steps):
        start = y
        y += advance
        for b in range(block_lower.shape[0]):
            if outside(y,block_lower[b],block_upper[b],radius):
                continue
            for k in range(b*BLOCK,wp.min((b+1)*BLOCK,ids.shape[0])):
                s = ids[k]
                pad = radius
                if first and steps > 1:
                    pad += motion[k][2]
                if shapes.kind[s] != PLANE and (wp.min(y-lower[k]) < -pad or wp.min(upper[k]-y) < -pad):
                    continue
                t = world[k]
                old = t
                if first:
                    old = prev[k]
                    if steps > 1 and (motion[k][0] > 0. or motion[k][1] > 0.):
                        inv_local = wp.transform_inverse(shapes.local[s])
                        a = prev[k]*inv_local
                        b_pose = c.body_q[shapes.body[s]]
                        t = interpolate_pose(a,b_pose,float(j+1)/float(steps))*shapes.local[s]
                        old = interpolate_pose(a,b_pose,float(j)/float(steps))*shapes.local[s]
                local = wp.transform_point(wp.transform_inverse(t),y)
                d,n = distance_within(shapes.kind[s],shapes.scale[s],shapes.mesh[s],local,wp.max(2.0*cap,0.012))
                if d < radius:
                    normal = wp.transform_vector(t,n)
                    relative = wp.transform_point(old,local)-start
                    delta = (radius-d)*normal - f.friction[i]*(relative-normal*wp.dot(relative,normal))
                    y += delta
                    body = shapes.body[s]
                    if c.on != 0 and body >= 0:
                        impulse = -(f.mass[i]/c.dt)*delta
                        record(c,i,body,impulse,wp.cross(y-wp.transform_point(c.body_q[body],c.com[body]),impulse))
    p[i] = y


@wp.kernel
def finish(near: Near, f: Fluid, x: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
           rho: wp.array(dtype=float), dt: float, vn: wp.array(dtype=wp.vec3)):
    slot = wp.tid()
    i = wp.hash_grid_point_id(near.grid,slot)
    if not active(f,i):
        return
    h = f.spacing[i]*f.h_ratio
    pi = p[i]
    vi = (pi-x[i])/dt
    acc = wp.vec3(0.)
    if near.full[0] == 0:
        lower = cell_of(pi-wp.vec3(h),near.cell)
        upper = cell_of(pi+wp.vec3(h),near.cell)
        for k in range(near.count[slot]):
            j = near.ids[k,slot]
            r = pi-p[j]
            if i != j and wp.dot(r,r) <= 1.0001*h*h and queried(near,j,lower,upper):
                acc += ((p[j]-x[j])/dt-vi)*(f.mass[j]/wp.max(rho[j],1.e-6))*poly6(wp.dot(r,r),h)
    else:
        for j in wp.hash_grid_query(near.grid,pi,h):
            if active(f,j) and i != j:
                r = pi-p[j]
                acc += ((p[j]-x[j])/dt-vi)*(f.mass[j]/wp.max(rho[j],1.e-6))*poly6(wp.dot(r,r),h)
    vn[i] = vi+f.xsph[i]*acc


@wp.kernel
def commit(f: Fluid, x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
           vn: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if f.spacing[i] <= 0.:
        return
    if active(f,i):
        out[i] = p[i]
        vel[i] = vn[i]
    else:
        out[i] = x[i]
        vel[i] = v[i]


class SolverPBF(newton.solvers.SolverBase):
    # Per particle and substep, fitted to two RTX 3060 Laptop runs (the slowest supported GPU, so the estimate is
    # conservative): static tank 12,288 particles x 4 substeps x 6 shapes = 26.34 ms/frame; cup pour 9,600 x 16 x 11 =
    # 86.25. cost = NEIGHBOUR_MS * (iterations + 2) + COLLIDER_MS * shapes * iterations; the rigid step is folded in.
    NEIGHBOUR_MS = 5.05e-5
    COLLIDER_MS = 6.4e-7

    @staticmethod
    def particle_attributes(builder, kind):
        """Per-particle Newton custom attributes of the material (PBF keeps its parameters in the solver)."""
        return None

    @staticmethod
    def contact_length(kind, spacing):
        return spacing

    @classmethod
    def cost_ms(cls, specs, substeps, shapes):
        """Estimated ms per control step for specs [(kind, spacing, count)] over `substeps` particle substeps."""
        return sum(n*substeps*(cls.NEIGHBOUR_MS*(k.params['iterations']+2)+cls.COLLIDER_MS*shapes*k.params['iterations'])
                   for k,_,n in specs)

    def __init__(self, model, spans, entities, cavities, shapes, indices, min_wall_m, feed=None):
        super().__init__(model)
        from ...core.particles.seeding import recipe
        n, device = model.particle_count, model.device
        spacing, rest = np.zeros(n), np.ones(n)
        self.spans = tuple(spans)
        xsph, friction = np.zeros(n), np.zeros(n)
        self.liquid_properties = {}
        for entity, (start,end) in zip(entities,self.spans,strict=True):
            kind,s,_ = recipe(entity)
            self.liquid_properties[entity.name] = (float(np.float32(s)), kind.density)
            xsph[start:end] = kind.params['xsph']
            friction[start:end] = kind.params['friction']
            spacing[start:end] = s
            rest[start:end] = rest_density(s,s*kind.params['h_ratio'],kind.density*s**3)
        self.iterations = max(recipe(entity)[0].params['iterations'] for entity in entities)
        f = self.fluid = Fluid()
        f.flags,f.mass = model.particle_flags,model.particle_mass
        f.spacing,f.rest = (wp.array(a,dtype=float,device=device) for a in (spacing,rest))
        f.xsph, f.friction = (wp.array(a, dtype=float, device=device) for a in (xsph, friction))
        f.h_ratio, f.eps = kind.params['h_ratio'], kind.params['eps']
        f.wall = min_wall_m
        self.h = spacing.max()*f.h_ratio
        self.shell = None
        self.shell_collider = None
        self.grid = wp.HashGrid(128,128,128,device=device)
        self.grid.reserve(n)
        near = self.near = Near()
        near.grid,near.cell,near.drift = self.grid.id,self.h,DRIFT*spacing[spacing > 0].min(initial=self.h)*f.h_ratio
        near.built,near.place = (wp.zeros(n,dtype=wp.vec3,device=device) for _ in range(2))
        near.count = wp.zeros(n,dtype=int,device=device)
        near.moves,near.full = (wp.zeros(1,dtype=int,device=device) for _ in range(2))
        near.moved = wp.zeros(int(MOVED),dtype=int,device=device)
        near.ids = wp.zeros((int(NEIGHBOURS),n),dtype=int,device=device)
        self.p,self.dp,self.vn = (wp.zeros(n,dtype=wp.vec3,device=device) for _ in range(3))
        self.lam,self.rho = (wp.zeros(n,dtype=float,device=device) for _ in range(2))
        self.ids,self.shapes = wp.array(indices,dtype=int,device=device),shapes
        self.body_q_sub = wp.clone(model.body_q) if model.body_count else None
        self.world,self.previous = (wp.empty(len(indices),dtype=wp.transform,device=device) for _ in range(2))
        self.motion = wp.zeros(len(indices),dtype=wp.vec3,device=device)
        self.lower,self.upper = (wp.empty(len(indices),dtype=wp.vec3,device=device) for _ in range(2))
        blocks = -(-len(indices)//int(BLOCK))
        self.block_lower,self.block_upper = (wp.empty(blocks,dtype=wp.vec3,device=device) for _ in range(2))
        named_spans = [(entity.name,start,end) for entity,(start,end) in zip(entities,self.spans)]
        self.measures = Measures(model,cavities,named_spans,f.spacing,entities)
        self.feed = feed
        c = self.contacts = Contacts()
        rows = n*int(SLOTS) if feed is not None else 1
        c.on = int(feed is not None)
        c.dt = 1.
        c.body_q, c.com = self.body_q_sub, model.body_com
        c.body = wp.full(rows,-1,dtype=int,device=device)
        c.linear,c.angular = (wp.zeros(rows,dtype=wp.vec3,device=device) for _ in range(2))
        c.dropped = wp.zeros(1,dtype=int,device=device)
        self.reset(model)

    def before_replay(self, state):
        # Warp 1.19 captures an H2D copy from a static HashGrid descriptor. ParticleSurface.build
        # and other grids overwrite that host slot between launches (native/hashgrid.cpp); building here
        # restores it, so a captured graph stays valid across renders. Sort buffers are private to each capture.
        self.grid.build(state.particle_q, self.h)

    def checkpoint_arrays(self):
        """{name: wp.array} of every value one step carries into the next (besides the Newton State and model)."""
        arrays = {'world':self.world,'lower':self.lower,'upper':self.upper,'rho':self.rho,
                  'contacts_dropped':self.contacts.dropped}
        if self.body_q_sub is not None:
            arrays['body_q_sub'] = self.body_q_sub
        arrays.update({f'measures.{k}':v for k,v in self.measures.checkpoint_arrays().items()})
        if self.shell is not None:
            arrays["shell_velocity"] = self.shell.previous_velocity
            arrays["shell_impulse"] = self.shell.impulse
        return arrays

    def density_ratio_max(self):
        flags = self.model.particle_flags.numpy()
        active = (flags & int(newton.ParticleFlags.ACTIVE) != 0) & (self.fluid.spacing.numpy() > 0)
        return float(np.max(self.rho.numpy()[active]/self.fluid.rest.numpy()[active], initial=0.))

    def poses(self, advancing=False):
        if len(self.ids):
            wp.launch(collider_poses,len(self.ids),[self.ids,self.shapes,self.body_q_sub,self.world,self.lower,self.upper,
                      self.previous,self.motion,advancing],
                      device=self.model.device)
            wp.launch(block_bounds,len(self.block_lower),[self.ids,self.shapes,self.lower,self.upper,self.motion,
                      self.block_lower,self.block_upper],device=self.model.device)

    def reset(self,state):
        if self.body_q_sub is not None and state.body_q is not None:
            wp.copy(self.body_q_sub,state.body_q)
        self.poses()
        if self.shell is not None:
            self.shell.impulse.zero_()
        self.rho.zero_()
        self.contacts.dropped.zero_()
        self.measures.reset(state.particle_q,state.body_q)

    def step(self,state_in,state_out,control,contacts,dt):
        n, f = self.model.particle_count, self.fluid
        x,v = state_in.particle_q,state_in.particle_qd
        def launch(kernel, args):
            wp.launch(kernel,n,args,device=self.model.device)
        self.poses(advancing=True)
        c = self.contacts
        if self.feed is not None:
            c.dt = dt
            wp.launch(clear_contacts,c.body.shape[0],[c],device=self.model.device)
        launch(predict,[f,x,v,self.p,self.model.gravity,dt])
        self.grid.build(self.p,self.h)
        near = self.near
        wp.copy(near.built,self.p)
        wp.copy(near.place,self.p)
        near.full.zero_()
        near.moves.fill_(int(MOVED)+1)
        launch(find_near,[near,f])
        def update_near():
            near.moves.zero_()
            launch(check_drift,[near,f,self.p])
            launch(find_near,[near,f])
        for iteration in range(self.iterations):
            launch(lambdas,[near,f,self.p,self.lam,self.rho])
            launch(deltas,[near,f,self.p,self.lam,self.dp])
            launch(collide,[f,x,self.p,self.dp,self.ids,self.shapes,self.world,self.previous,self.lower,self.upper,
                            self.motion,self.block_lower,self.block_upper,iteration == 0,c])
            update_near()
        if self.shell is not None:
            self.shell.advance(f,x,self.p,dt)
        if self.shell_collider is not None:
            self.shell_collider.advance_pbf(f,x,self.p,dt)
        if self.shell is not None or self.shell_collider is not None:
            update_near()
        launch(finish,[near,f,x,self.p,self.rho,dt,self.vn])
        launch(commit,[f,x,v,self.p,self.vn,state_out.particle_q,state_out.particle_qd])
        if self.feed is not None:
            self.feed.add(c.body,c.linear,c.angular)
        self.measures.update(state_out.particle_q,self.body_q_sub,v,state_out.particle_qd,dt)
        if self.shell is not None and self.shell.index == self.shell.substeps:
            self.shell.measure(state_out.particle_q)
