"""Swept sphere contact with piecewise linear membranes (libuipc shells). Impulses in N s, positions in metres.

Two modes share the same swept moving-triangle geometry:
- ``LiquidShell`` (two-way, pairing ``PARTICLES_UIPC``): explicitly opted in via ``cloth_uipc.liquid_shell``. PBF
  liquid particles sweep against the named fixed-topology cloth and return barycentric nodal impulses to libuipc.
- ``ShellCollider`` (one-way, ``cloth_uipc`` -> ``particles``): active for all other ``cloth_uipc`` triangle surfaces
  (cloths, bags, cargo, films, substrates, rinds) when particles and ``cloth_uipc`` coexist. Uses global + per-mesh
  world AABBs for O(1) early-out when separated, and exact swept moving-triangle projection on both PBF and MPM
  particles whenever a particle contacts a surface (never silent pass-through).
"""
import numpy as np
import warp as wp
from newton._src.geometry.kernels import triangle_closest_point

from ars.base.contracts.physics.coupling import PARTICLES_UIPC

# Integer sums keep concurrent contributions independent of CUDA scheduling.
SCALE = wp.constant(1.e10)


@wp.func
def sweep(x: wp.vec3, y: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3,
          da: wp.vec3, db: wp.vec3, dc: wp.vec3, radius: float):
    # Work in the particle frame. A separating plane gives a lower bound on time to contact
    # even when the closest feature changes or the triangle rotates.
    t = float(0.)
    delta = wp.vec3()
    weights = wp.vec3()
    for it in range(24):
        p = wp.lerp(x, y, t)
        q, w, feature = triangle_closest_point(a+t*da, b+t*db, c+t*dc, p)
        d = wp.length(p-q)
        n = wp.normalize(p-q)
        closing = wp.dot(n, y-x)
        rate = wp.max(wp.dot(n, da), wp.max(wp.dot(n, db), wp.dot(n, dc))) - closing
        if d <= radius+1.e-7 or it == 23:
            end = q+(1.-t)*(w[0]*da+w[1]*db+w[2]*dc)
            delta = n*wp.max(0., radius-wp.dot(n, y-end))
            weights = w
            break
        if rate <= 0. or d-radius > (1.-t)*rate:
            break
        t += (d-radius)/rate
    return delta, weights


@wp.func
def transfer(impulse: wp.array2d(dtype=wp.int64), f: wp.vec3i, bary: wp.vec3, reaction: wp.vec3):
    for k in range(3):
        for axis in range(3):
            wp.atomic_add(impulse, f[k], axis, wp.int64(wp.round(SCALE*bary[k]*reaction[axis])))


@wp.func
def inside(p: wp.vec3, start: wp.array(dtype=wp.vec3), end: wp.array(dtype=wp.vec3),
           faces: wp.array(dtype=wp.vec3i), t: float):
    # Half winding closes an open mouth for measurement only.
    angle = float(0.)
    for j in range(faces.shape[0]):
        f = faces[j]
        a = wp.normalize(wp.lerp(start[f[0]],end[f[0]],t)-p)
        b = wp.normalize(wp.lerp(start[f[1]],end[f[1]],t)-p)
        c = wp.normalize(wp.lerp(start[f[2]],end[f[2]],t)-p)
        angle += wp.atan2(wp.dot(a,wp.cross(b,c)), 1.+wp.dot(a,b)+wp.dot(b,c)+wp.dot(c,a))
    return wp.abs(angle) > wp.pi


@wp.kernel
def project(x: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
            spacing: wp.array(dtype=float), flags: wp.array(dtype=int), dt: float,
            start: wp.array(dtype=wp.vec3), end: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
            lo: float, hi: float, orientation: float, impulse: wp.array2d(dtype=wp.int64)):
    i = wp.tid()
    if (flags[i] & int(1)) == int(0) or spacing[i] <= 0.:
        return
    y = p[i]
    r = .5*spacing[i]
    for j in range(faces.shape[0]):
        f = faces[j]
        a, b, c = start[f[0]], start[f[1]], start[f[2]]
        u, v, w = end[f[0]], end[f[1]], end[f[2]]
        low = wp.min(wp.min(a,b),wp.min(c,wp.min(u,wp.min(v,w))))
        high = wp.max(wp.max(a,b),wp.max(c,wp.max(u,wp.max(v,w))))
        if wp.max(low-wp.max(x[i],y)) > r or wp.max(wp.min(x[i],y)-high) > r:
            continue
        delta, bary = sweep(x[i], y, wp.lerp(a,u,lo), wp.lerp(b,v,lo), wp.lerp(c,w,lo),
                            (hi-lo)*(u-a), (hi-lo)*(v-b), (hi-lo)*(w-c), r)
        if wp.length_sq(delta) > 0.:
            y += delta
            transfer(impulse, f, bary, (-mass[i]/dt)*delta)
    # In a narrow fold a later contact can push the centre through an earlier face.
    # Preserve the starting side of a closed mesh, reducing clearance if a full radius cannot fit.
    if orientation != 0.:
        initial = inside(x[i], start, end, faces, lo)
        if inside(y, start, end, faces, hi) != initial:
            nearest = float(1.e30)
            face = wp.vec3i()
            normal = wp.vec3()
            anchor = wp.vec3()
            weights = wp.vec3()
            for j in range(faces.shape[0]):
                tri = faces[j]
                ta = wp.lerp(start[tri[0]],end[tri[0]],hi)
                tb = wp.lerp(start[tri[1]],end[tri[1]],hi)
                tc = wp.lerp(start[tri[2]],end[tri[2]],hi)
                q, wq, feature = triangle_closest_point(ta,tb,tc,y)
                if wp.length_sq(y-q) < nearest:
                    nearest = wp.length_sq(y-q)
                    face = tri
                    normal = orientation*wp.normalize(wp.cross(tb-ta,tc-ta))
                    weights = wp.lerp(wq,wp.vec3(1./3.),.05)
                    anchor = weights[0]*ta+weights[1]*tb+weights[2]*tc
            if initial:
                normal = -normal
            gap = r
            for attempt in range(10):
                target = anchor+gap*normal
                if inside(target, start, end, faces, hi) == initial:
                    transfer(impulse, face, weights, (-mass[i]/dt)*(target-y))
                    y = target
                    break
                gap *= .5
    p[i] = y


@wp.kernel
def project_one_way(x: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                    spacing: wp.array(dtype=float), flags: wp.array(dtype=int),
                    start: wp.array(dtype=wp.vec3), end: wp.array(dtype=wp.vec3),
                    faces: wp.array(dtype=wp.vec3i), aabb_min: wp.array(dtype=wp.vec3),
                    aabb_max: wp.array(dtype=wp.vec3), mesh_ranges: wp.array2d(dtype=int),
                    global_aabb: wp.array(dtype=wp.vec3), lo: float, hi: float):
    i = wp.tid()
    if (flags[i] & int(1)) == int(0) or spacing[i] <= 0.:
        return
    xi = x[i]
    y = p[i]
    r = .5*spacing[i]
    if wp.max(global_aabb[0]-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-global_aabb[1]) > r:
        return
    for m in range(mesh_ranges.shape[0]):
        if wp.max(aabb_min[m]-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-aabb_max[m]) > r:
            continue
        f_lo = mesh_ranges[m, 0]
        f_hi = mesh_ranges[m, 1]
        for j in range(f_lo, f_hi):
            f = faces[j]
            a, b, c = start[f[0]], start[f[1]], start[f[2]]
            u, v, w = end[f[0]], end[f[1]], end[f[2]]
            low = wp.min(wp.min(a,b),wp.min(c,wp.min(u,wp.min(v,w))))
            high = wp.max(wp.max(a,b),wp.max(c,wp.max(u,wp.max(v,w))))
            if wp.max(low-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-high) > r:
                continue
            delta, _ = sweep(xi, y, wp.lerp(a,u,lo), wp.lerp(b,v,lo), wp.lerp(c,w,lo),
                             (hi-lo)*(u-a), (hi-lo)*(v-b), (hi-lo)*(w-c), r)
            if wp.length_sq(delta) > 0.:
                y += delta
    p[i] = y


@wp.kernel
def project_mpm_one_way(x_prev: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3),
                        qd: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                        flags: wp.array(dtype=int), dt_cloth: float,
                        start: wp.array(dtype=wp.vec3), end: wp.array(dtype=wp.vec3),
                        faces: wp.array(dtype=wp.vec3i), aabb_min: wp.array(dtype=wp.vec3),
                        aabb_max: wp.array(dtype=wp.vec3), mesh_ranges: wp.array2d(dtype=int),
                        global_aabb: wp.array(dtype=wp.vec3), lo: float, hi: float, friction: float):
    i = wp.tid()
    if (flags[i] & int(1)) == int(0):
        return
    xi = x_prev[i]
    y = q[i]
    vel = qd[i]
    r = radius[i]
    if r <= 0.:
        return
    if wp.max(global_aabb[0]-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-global_aabb[1]) > r:
        return
    for m in range(mesh_ranges.shape[0]):
        if wp.max(aabb_min[m]-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-aabb_max[m]) > r:
            continue
        f_lo = mesh_ranges[m, 0]
        f_hi = mesh_ranges[m, 1]
        for j in range(f_lo, f_hi):
            f = faces[j]
            a, b, c = start[f[0]], start[f[1]], start[f[2]]
            u, v, w = end[f[0]], end[f[1]], end[f[2]]
            low = wp.min(wp.min(a,b),wp.min(c,wp.min(u,wp.min(v,w))))
            high = wp.max(wp.max(a,b),wp.max(c,wp.max(u,wp.max(v,w))))
            if wp.max(low-wp.max(xi,y)) > r or wp.max(wp.min(xi,y)-high) > r:
                continue
            delta, bary = sweep(xi, y, wp.lerp(a,u,lo), wp.lerp(b,v,lo), wp.lerp(c,w,lo),
                                (hi-lo)*(u-a), (hi-lo)*(v-b), (hi-lo)*(w-c), r)
            d2 = wp.length_sq(delta)
            if d2 > 0.:
                y += delta
                n = delta / wp.sqrt(d2)
                v_surf = (bary[0]*(u-a) + bary[1]*(v-b) + bary[2]*(w-c)) / dt_cloth
                v_rel = vel - v_surf
                vn = wp.dot(v_rel, n)
                if vn < 0.:
                    vt = v_rel - vn * n
                    vt_mag = wp.length(vt)
                    if vt_mag > 1.e-12:
                        vt = vt * wp.max(0., 1. - friction * (-vn) / vt_mag)
                    vel = v_surf + vt
    q[i] = y
    qd[i] = vel


def particle_stages(coupler):
    stages = getattr(coupler.pbf, 'stages', None)
    if stages is not None:
        return [(name, stage, inner) for name, stage, inner in stages]
    name = 'pbf' if hasattr(coupler.pbf, 'fluid') else 'mpm'
    return [(name, coupler.pbf, coupler.inner_substeps)]


class LiquidShell:
    pairing = PARTICLES_UIPC

    @classmethod
    def bind(cls, execution, fabric, steps, shell_name=None):
        solver = execution.solver
        stages = particle_stages(solver)
        pbf_stage, pbf_inner = next((s, inner) for name, s, inner in stages if name == 'pbf')
        total = pbf_inner * execution.config.substeps
        shell = cls(execution.model, fabric, steps, total, pbf_stage.measures, pbf_stage.fluid.spacing)
        shell.measures.shell_name = shell_name or execution.config.cloth_uipc.liquid_shell
        shell.reset(fabric.x, execution.model.particle_q)
        # Static render spans follow the seeded fill even after the bag moves or pours.
        from newton import ParticleFlags
        active = (execution.model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0
        inside_shell = shell.measures.region.numpy() == len(shell.measures.cavities)
        outside = active & ~inside_shell
        shell.fill_names = frozenset(name for name, start, end in shell.measures.spans
                                     if active[start:end].any() and not outside[start:end].any())
        # An initially empty shell can later contact any liquid.
        liquids = pbf_stage.liquid_properties
        spacings, densities = zip(*(liquids[name] for name in shell.fill_names or liquids))
        shell.spacing, shell.density = max(spacings), max(densities)
        pbf_stage.shell = shell
        return shell

    def __init__(self, model, fabric, steps, substeps, measures, spacing_arr=None):
        self.measures = measures
        self.spacing_arr = spacing_arr
        self.density = 1000.
        self.impulse = wp.zeros((len(fabric.x), 3), dtype=wp.int64, device=model.device)
        self.previous_velocity = wp.zeros((len(fabric.x), 3), dtype=wp.float64, device=model.device)
        self.orientation = 0.
        if not fabric.boundary.any():
            a,b,c = fabric.x[fabric.faces].transpose(1,0,2)
            self.orientation = float(np.sign(np.sum(a*np.cross(b,c))))
        self.faces = wp.array(fabric.faces, dtype=wp.vec3i, device=model.device)
        self.path = [wp.empty(len(fabric.x), dtype=wp.vec3, device=model.device) for _ in range(steps+1)]
        self.substeps = substeps
        self.force = np.zeros_like(fabric.x)

    def reset(self, positions, x):
        self.previous_velocity.zero_()
        self.path[-1].assign(positions.astype(np.float32))
        self.measure(x)

    def measure(self, x):
        measures = self.measures
        if self.spacing_arr is not None:
            wp.launch(classify_masked, len(x), [x, self.spacing_arr, self.path[-1], self.faces, measures.region,
                      len(measures.cavities)], device=x.device)
        else:
            wp.launch(classify, len(x), [x, self.path[-1], self.faces, measures.region, len(measures.cavities)],
                      device=x.device)

    def begin(self, positions, hz):
        self.force[:] = self.impulse.numpy()*(hz/SCALE)
        self.impulse.zero_()
        self.path[0].assign(positions.astype(np.float32))
        self.index = 0

    def advance(self, fluid, x, p, dt):
        steps = len(self.path)-1
        j, offset = divmod((self.index%self.substeps)*steps, self.substeps)
        lo, hi = offset/self.substeps, (offset+steps)/self.substeps
        wp.launch(project, len(x), [x, p, fluid.mass, fluid.spacing, fluid.flags, dt, self.path[j],
                  self.path[j+1], self.faces, lo, hi, self.orientation, self.impulse], device=x.device)
        self.index = self.index%self.substeps+1


class ShellColliderStage:
    """Per-particle-stage cursor sharing one ShellCollider's moving triangle buffers."""

    def __init__(self, collider, substeps):
        self.collider = collider
        self.substeps = substeps
        self.index = 0

    def _window(self):
        c = self.collider
        steps = len(c.path) - 1
        j, offset = divmod((self.index % self.substeps) * steps, self.substeps)
        lo, hi = offset / self.substeps, (offset + steps) / self.substeps
        self.index = self.index % self.substeps + 1
        return j, lo, hi

    def advance_pbf(self, fluid, x, p, dt):
        c = self.collider
        j, lo, hi = self._window()
        wp.launch(project_one_way, len(x), [x, p, fluid.spacing, fluid.flags, c.path[j], c.path[j+1],
                  c.faces, c.aabb_min, c.aabb_max, c.mesh_ranges, c.global_aabb, lo, hi], device=x.device)

    def advance_mpm(self, x_prev, q, qd, radius, flags, dt):
        c = self.collider
        j, lo, hi = self._window()
        dt_cloth = dt / (hi - lo)
        wp.launch(project_mpm_one_way, len(q), [x_prev, q, qd, radius, flags, dt_cloth, c.path[j], c.path[j+1],
                  c.faces, c.aabb_min, c.aabb_max, c.mesh_ranges, c.global_aabb, lo, hi, c.friction],
                  device=q.device)


class ShellCollider:
    """One-way moving triangle-mesh collider from cloth_uipc surfaces onto PBF and MPM particles."""

    @classmethod
    def bind(cls, execution, uipc, steps):
        verts, faces, mesh_ranges, vert_ranges = uipc._collider_topology()
        if len(faces) == 0:
            return None
        collider = cls(execution.model.device, verts, faces, mesh_ranges, vert_ranges, steps,
                       friction=float(uipc.config.cloth_friction))
        for _, stage, inner in particle_stages(execution.solver):
            view = ShellColliderStage(collider, inner * execution.config.substeps)
            stage.shell_collider = view
            stage.measures.support.cloth = collider
            collider.stages.append(view)
        return collider

    def __init__(self, device, verts, faces, mesh_ranges, vert_ranges, steps, friction=0.5):
        self.device = device
        self.steps = steps
        self.friction = float(friction)
        self.stages = []
        self.path_observers = []
        self.global_aabb = wp.empty(2, dtype=wp.vec3, device=device)
        self._allocate(verts, faces, mesh_ranges, vert_ranges)

    def _allocate(self, verts, faces, mesh_ranges, vert_ranges):
        v = np.asarray(verts, dtype=np.float32)
        self.vert_ranges = list(vert_ranges)
        self.faces = wp.array(np.asarray(faces, dtype=np.int32), dtype=wp.vec3i, device=self.device)
        self.mesh_ranges = wp.array(np.asarray(mesh_ranges, dtype=np.int32), dtype=int, device=self.device)
        self.aabb_min = wp.empty(len(vert_ranges), dtype=wp.vec3, device=self.device)
        self.aabb_max = wp.empty(len(vert_ranges), dtype=wp.vec3, device=self.device)
        self.path = [wp.empty(len(v), dtype=wp.vec3, device=self.device) for _ in range(self.steps + 1)]
        self._host_path = [v.copy() for _ in range(self.steps + 1)]
        self.reset(v)

    def rebuild(self, verts, faces, mesh_ranges, vert_ranges):
        self._allocate(verts, faces, mesh_ranges, vert_ranges)

    def _upload_aabbs(self):
        m = len(self.vert_ranges)
        lo = np.empty((m, 3), dtype=np.float32)
        hi = np.empty((m, 3), dtype=np.float32)
        for idx, (a, b) in enumerate(self.vert_ranges):
            mn = self._host_path[0][a:b].min(axis=0)
            mx = self._host_path[0][a:b].max(axis=0)
            for k in range(1, self.steps + 1):
                mn = np.minimum(mn, self._host_path[k][a:b].min(axis=0))
                mx = np.maximum(mx, self._host_path[k][a:b].max(axis=0))
            lo[idx] = mn
            hi[idx] = mx
        self.aabb_min.assign(lo)
        self.aabb_max.assign(hi)
        self.global_aabb.assign(np.vstack([lo.min(axis=0), hi.max(axis=0)]))

    def reset(self, verts):
        v = np.asarray(verts, dtype=np.float32)
        for k in range(self.steps + 1):
            self._host_path[k][:] = v
            self.path[k].assign(v)
        self._upload_aabbs()
        for stage in self.stages:
            stage.index = 0

    def begin(self, verts):
        v = np.asarray(verts, dtype=np.float32)
        self._host_path[0][:] = v
        self.path[0].assign(v)

    def record(self, j, verts):
        v = np.asarray(verts, dtype=np.float32)
        self._host_path[j][:] = v
        self.path[j].assign(v)

    def finish(self):
        for observe in self.path_observers:
            observe(self._host_path)
        self._upload_aabbs()
        for stage in self.stages:
            stage.index = 0


@wp.kernel
def classify(x: wp.array(dtype=wp.vec3), vertices: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
             region: wp.array(dtype=int), slot: int):
    i = wp.tid()
    if inside(x[i], vertices, vertices, faces, 0.):
        region[i] = slot


@wp.kernel
def classify_masked(x: wp.array(dtype=wp.vec3), spacing: wp.array(dtype=float),
                    vertices: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
                    region: wp.array(dtype=int), slot: int):
    i = wp.tid()
    if spacing[i] <= 0.:
        return
    if inside(x[i], vertices, vertices, faces, 0.):
        region[i] = slot
