"""Closed triangle boundary and particle impulse exchange in world coordinates."""
import numpy as np
import warp as wp

from ars.base.contracts.scene.cloth_uipc import ClothUipcConfig, UipcCloth, UipcCollider

# Membrane stiffness (N/m), areal density (kg/m²), bending stiffness (N m), colour.
SKINS = dict(canvas=(3800., .52, .0002, (.12,.39,.53)), nylon=(2300., .24, .00005, (.18,.35,.64)),
             cotton=(1600., .32, .00008, (.61,.24,.14)), jute=(4000., .56, .0003, (.62,.43,.22)),
             film=(800., .12, .000004, (.28,.65,.47)), latex=(550., .56, .00001, (.82,.27,.12)))


def closed_mesh(fill, cells):
    from scipy.spatial import ConvexHull
    u = np.linspace(-1., 1., cells+1)
    cube = np.stack(np.meshgrid(u,u,u), -1).reshape(-1, 3)
    cube = cube[np.max(abs(cube), axis=1) == 1]
    sphere = cube/np.linalg.norm(cube, axis=1)[:, None]
    faces = ConvexHull(sphere).simplices.copy()
    a, b, c = sphere[faces].transpose(1,0,2)
    inward = (np.cross(b-a,c-a)*a).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    radii = np.array(fill.size)/2
    surface = cube/np.linalg.norm(cube, ord=fill.power, axis=1)[:, None]
    return surface*radii + [0,0,radii[2]] + fill.position, faces


def filled_boundary(execution):
    import newton
    entity, = execution.config.particles
    fill = entity.fill
    k, rho, bend, color = SKINS[fill.shell]
    cloth = UipcCloth(entity.name, fill.position, size=fill.size[:2], cells=(fill.cells, fill.cells), stretch_stiffness=k,
                      shear_young=k*180, areal_density=rho, bending=bend, color=entity.color or color)
    model = execution.model
    flags = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)
    bodies = sorted(set(model.shape_body.numpy()[(flags != 0) & (model.shape_type.numpy() != int(newton.GeoType.PLANE))]))
    colliders = tuple(UipcCollider(model.body_label[i] if i >= 0 else 'world', friction=fill.fabric) for i in bodies)
    config = ClothUipcConfig((cloth,), colliders, proxy_stiffness=fill.proxy_stiffness, cloth_friction=.35)
    vertices, faces = closed_mesh(fill, fill.cells)
    boundary = Boundary(vertices, faces, model, fill.fabric, fill.load_relaxation, rho)
    execution.solver.bind_boundary(boundary)
    return config, boundary


@wp.kernel
def scatter(mesh: wp.uint64, ids: wp.array(dtype=int), impulses: wp.array(dtype=wp.vec3),
            points: wp.array(dtype=wp.vec3), scale: float, load: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if ids[i] >= 0:
        hit = wp.mesh_query_point_no_sign(mesh, points[i], 100.)
        j = scale*impulses[i]
        wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face), hit.u*j)
        wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face+1), hit.v*j)
        wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face+2), (1.-hit.u-hit.v)*j)


@wp.kernel
def measure(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            masses: wp.array(dtype=float), radii: wp.array(dtype=float), load: wp.array(dtype=wp.vec3),
            stats: wp.array(dtype=float), projected: int):
    i = wp.tid()
    hit = wp.mesh_query_point_sign_winding_number(mesh, q[i], 100.)
    if hit.sign > 0.:
        d = wp.length(q[i]-wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v))
        wp.atomic_max(stats, 0, d)
        if projected:
            # At a tight crease Newton's local normal can project across the opposing face.
            # Move to the inside of the closest triangle and return the closing impulse.
            normal = wp.mesh_eval_face_normal(mesh, hit.face)
            wall = wp.mesh_eval_velocity(mesh, hit.face, hit.u, hit.v)
            dv = normal*wp.max(0., wp.dot(v[i]-wall, normal))
            v[i] -= dv
            impulse = masses[i]*dv
            wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face), hit.u*impulse)
            wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face+1), hit.v*impulse)
            wp.atomic_add(load, wp.mesh_get_index(mesh, 3*hit.face+2), (1.-hit.u-hit.v)*impulse)
            surface = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            centre = wp.mesh_eval_position(mesh, hit.face, 1./3., 1./3.)
            offset = .5*radii[i]
            for k in range(6):
                q[i] = wp.lerp(surface, centre, .05)-offset*normal
                if wp.mesh_query_point_sign_winding_number(mesh, q[i], 100.).sign < 0.:
                    return
                offset *= .25
            wp.atomic_add(stats, 1, 1.)


def deformation_drag(x, velocity, mass, dt):
    """Dissipate fabric vibration without resisting translation or rotation."""
    r = x - (mass*x).sum(0)/mass.sum()
    moment = (r*mass).T @ r
    spin = np.linalg.solve(np.eye(3)*moment.trace()-moment, np.cross(r, mass*velocity).sum(0))
    relative = velocity - (mass*velocity).sum(0)/mass.sum() - np.cross(spin, r)
    return -mass*relative/(.05+dt)


class Boundary:
    def __init__(self, vertices, faces, model, friction, relaxation, density):
        self.geometry = vertices, faces
        self.model, self.friction = model, friction
        self.relaxation = relaxation
        a, b, c = vertices[faces].transpose(1, 0, 2)
        share = density*np.linalg.norm(np.cross(b-a, c-a), axis=1)/6
        self.mass = np.bincount(faces.ravel(), np.repeat(share, 3))[:, None]
        self.drag = np.zeros_like(vertices)
        self.force = np.zeros_like(vertices)
        self.stats = np.zeros(2, np.float32)
        device = model.device
        self.points = wp.array(vertices, dtype=wp.vec3, device=device)
        self.speed = wp.zeros_like(self.points)
        self.inner = wp.Mesh(self.points, wp.array(faces[:,::-1].flatten(), dtype=int, device=device), self.speed)
        self.mesh = wp.Mesh(self.points, wp.array(faces.flatten(), dtype=int, device=device), self.speed,
                            support_winding_number=True)
        self.load = wp.zeros_like(self.points)
        self.metrics = wp.zeros(2, device=device)

    def advance(self, previous, positions, dt):
        velocity = (positions-previous)/dt
        self.drag[:] = deformation_drag(positions, velocity, self.mass, dt)
        self.speed.assign(velocity.astype(np.float32))
        self.points.assign(positions.astype(np.float32))
        self.inner.refit()
        self.mesh.refit()
        self.metrics.zero_()
        self.load.zero_()

    def accumulate(self, ids, impulses, positions, scale):
        wp.launch(scatter, ids.shape[0], [self.inner.id, ids, impulses, positions, scale, self.load],
                  device=self.model.device)

    def check_centres(self, q, v, projected):
        m = self.model
        wp.launch(measure, len(q), [self.mesh.id, q, v, m.particle_mass, m.particle_radius,
                                    self.load, self.metrics, projected], device=m.device)

    def exchange(self, dt):
        # Relax the staggered load over successive steps to damp feedback on light fabric.
        self.force[:] = (1-self.relaxation)*self.force + self.relaxation*self.load.numpy()/dt
        self.stats[:] = self.metrics.numpy()

    def readout(self, positions):
        # Height lost by the lowest edge relative to the central underside.
        x = positions[:, 0]
        middle = abs(x - np.mean(x)) < .1*np.ptp(x)
        return dict(drape=float(positions[middle, 2].min()-positions[:, 2].min()),
                    penetration=float(self.stats[0]), leaks=int(self.stats[1]))
