"""Screen-space transmission for Nyx's colour-only bridge."""
import numpy as np
import warp as wp

BOUNCES = 4  # internal reflections followed inside one body


@wp.struct
class Layer:
    mesh: wp.uint64
    normals: wp.array(dtype=wp.vec3)
    local: wp.transform
    weight: float
    ior: float
    tint: wp.vec3
    distance: float
    roughness: float


@wp.struct
class Film:
    eye: wp.vec3
    basis: wp.mat33
    focal: float
    near: float
    background: wp.array3d(dtype=wp.uint8)
    image: wp.array3d(dtype=wp.uint8)


@wp.func
def bend(ray: wp.vec3, n: wp.vec3, eta: float):
    cos = wp.clamp(-wp.dot(ray, n), 0., 1.)
    disc = 1. - eta*eta*(1. - cos*cos)
    if disc < 0.:
        return ray + 2.*cos*n, 1.
    f0 = wp.pow((1.-eta)/(1.+eta), 2.)
    return eta*ray + (eta*cos-wp.sqrt(disc))*n, f0 + (1.-f0)*wp.pow(1.-cos, 5.)


@wp.func
def normal(layer: Layer, face: int, u: float, v: float, flat: wp.vec3, ray: wp.vec3):
    n = flat
    if layer.normals.shape[0] > 0:
        a = layer.normals[wp.mesh_get_index(layer.mesh, 3*face)]
        b = layer.normals[wp.mesh_get_index(layer.mesh, 3*face+1)]
        c = layer.normals[wp.mesh_get_index(layer.mesh, 3*face+2)]
        n = wp.normalize(u*a + v*b + (1.-u-v)*c)
    return -n if wp.dot(n, ray) > 0. else n


@wp.kernel
def _transmit(layers: wp.array(dtype=Layer), films: wp.array(dtype=Film), transparent: int):
    i, y, x = wp.tid()
    film = films[i]
    bg, image = film.background, film.image
    h, w = bg.shape[0], bg.shape[1]
    if x >= w or y >= h:
        return
    ray = wp.normalize(film.basis*wp.vec3(float(x)+.5-.5*float(w), float(y)+.5-.5*float(h), film.focal))
    start = film.eye + film.near*ray
    # Find the first interface before tracing opaque depth, then march in primary-ray order.
    limit = float(1.e5)
    cursor = float(0.)
    offset = wp.vec3(0.)
    gain = wp.vec3(1.)
    blur = float(0.)
    for step in range(8):
        nearest = limit
        index = int(-1)
        for j in range(transparent):
            l = layers[j]
            o = wp.transform_point(l.local, start+cursor*ray)
            d = wp.transform_vector(l.local, ray)
            q = wp.mesh_query_ray(l.mesh, o, d, nearest-cursor)
            if q.result:
                nearest = cursor+q.t
                index = j
        if index < 0:
            if step == 0:
                return
            break
        if step == 0:
            for j in range(transparent, layers.shape[0]):
                l = layers[j]
                q = wp.mesh_query_ray(l.mesh, wp.transform_point(l.local, start), wp.transform_vector(l.local, ray), limit)
                if q.result:
                    limit = q.t
            if limit <= nearest:
                return
        layer = layers[index]
        origin = wp.transform_point(layer.local, start+cursor*ray)
        direction = wp.transform_vector(layer.local, ray)
        hit = wp.mesh_query_ray(layer.mesh, origin, direction, limit-cursor)
        n = normal(layer, hit.face, hit.u, hit.v, hit.normal, direction)
        inside, f = bend(direction, n, 1./layer.ior)
        p = origin+hit.t*direction
        # Pair faces on the primary ray so an oblique exit cannot skip the next wall.
        exit_ray = wp.mesh_query_ray(layer.mesh, p+.00001*direction, direction, limit-nearest)
        back = wp.mesh_query_ray(layer.mesh, p+.00001*inside, inside, limit-nearest)
        thickness = float(0.)
        cursor = nearest+.00002
        if exit_ray.result:
            cursor += exit_ray.t
        if back.result:
            # Follow total internal reflection until the ray leaves. The body loses light only to its tint, so what an
            # exit reflects back inside, and a ray still inside after the last bounce, count as leaving there.
            thickness = back.t
            travel = back.t*inside
            direct = wp.vec3(inside)
            m = normal(layer, back.face, back.u, back.v, back.normal, inside)
            for bounce in range(BOUNCES):
                turned, exit_f = bend(direct, m, layer.ior)
                if exit_f < 1.:
                    break
                direct = turned
                wall = wp.mesh_query_ray(layer.mesh, p+travel+.00001*direct, direct, limit-nearest)
                if not wall.result:
                    break
                travel += wall.t*direct
                thickness += wall.t
                m = normal(layer, wall.face, wall.u, wall.v, wall.normal, direct)
            world = wp.transform_vector(wp.transform_inverse(layer.local), travel)
            scale = film.focal/(film.near+nearest+thickness)
            offset += (world-thickness*ray)*scale
            blur += layer.roughness*layer.roughness*thickness*scale
        for c in range(3):
            gain[c] *= (1.-f)*layer.weight*wp.pow(layer.tint[c], thickness/layer.distance)
        if cursor >= limit:
            break
    shift = wp.transpose(film.basis)*offset
    u = x+int(wp.round(shift[0]))
    v = y+int(wp.round(shift[1]))
    radius = wp.min(8, int(wp.round(blur)))
    for c in range(3):
        light = float(0.)
        for a in range(-1, 2):
            for b in range(-1, 2):
                t = float(bg[wp.clamp(v+a*radius, 0, h-1), wp.clamp(u+b*radius, 0, w-1), c])
                light += t*t/9.
        r = float(image[y,x,c])
        image[y,x,c] = wp.uint8(wp.min(255., wp.sqrt(gain[c]*light + (1.-gain[c])*r*r)))


def visible(bounds, cameras, films):
    lo, hi = bounds
    corners = np.where(np.indices((2, 2, 2)).reshape(3, -1).T, hi, lo)
    for camera, (w, h, focal, near) in zip(cameras, films):
        x, y, z = ((corners-camera[:3, 3]) @ camera[:3, :3]).T
        if (z >= near).any() and all((a*focal <= z*size*.5).any() for a, size in
                                      ((x, w), (-x, w), (y, h), (-y, h))):
            return True
    return False


class Composite:
    def __init__(self, meshes, shapes, lights, surfaces, device):
        self.meshes, self.shapes, self.lights = meshes, shapes, lights
        self.rigid = len(shapes)+len(lights)
        self.spans = {}
        v = t = 0
        for i, (_, count, tris, _, _) in enumerate(surfaces):
            self.spans[self.rigid+i] = (v, count, t, tris.size)
            v += count
            t += tris.size
        self.device = device
        self.geometry = {}
        self.bvh, self.normals = {}, {}
        self.key = None

    def rigid_mesh(self, slot):
        from .renderer import _shape_mesh
        from ars.base.contracts.render.appearance import area_light_mesh
        if slot not in self.geometry:
            if slot < len(self.shapes):
                points, faces, normals, _ = _shape_mesh(self.meshes, self.shapes[slot], None)
            else:
                points, faces, _, _ = area_light_mesh(self.lights[slot-len(self.shapes)])
                normals = None
            points = np.asarray(points).reshape(-1, 3)
            self.geometry[slot] = (points, np.asarray(faces).flatten(), normals, (points.min(0), points.max(0)))
        return self.geometry[slot]

    def dynamic_mesh(self, slot, points, indices):
        old = self.bvh.get(slot)
        torch_points, torch_indices = wp.to_torch(points), wp.to_torch(indices)
        if old is None or len(points) != len(old.points) or not torch_indices.equal(wp.to_torch(old.indices)):
            self.bvh[slot] = wp.Mesh(wp.clone(points), wp.clone(indices))
            return True
        if not torch_points.equal(wp.to_torch(old.points)):
            wp.copy(old.points, points)
            old.refit()
            return True
        return False

    def render(self, session, cameras, counts):
        poses = np.column_stack((session.pos.numpy(), session.rot.numpy()))
        films = session.key[0]
        spans = {k: (v, *counts.get(k, (n, m)), t) for k, (v, n, t, m) in self.spans.items()}
        active = []
        for slot in session.optics:
            if session.hidden and slot in session.hidden:
                continue
            if slot in spans:
                v, n, m, _ = spans[slot]
                if not m:
                    continue
                points = wp.to_torch(session.vertices[v:v+n])
                bounds = (points.amin(0).cpu().numpy(), points.amax(0).cpu().numpy())
            else:
                lo, hi = self.rigid_mesh(slot)[3]
                p = poses[slot]
                rot = np.array(wp.quat_to_matrix(wp.quat(*p[4:], p[3]))).reshape(3, 3)
                center = p[:3]+rot@((lo+hi)*.5)
                ext = np.abs(rot)@((hi-lo)*.5)
                bounds = (center-ext, center+ext)
            if visible(bounds, cameras, films):
                active.append(slot)
        if not active:
            return session.draw()
        opaque = [k for k in range(len(poses)+len(spans)) if k not in session.optics]
        key = (cameras.tobytes(), session.bands, poses[[k for k in opaque if k < self.rigid]].tobytes(),
               tuple(k for k in opaque if k in spans and spans[k][2]),
               tuple(albedo.upload_version for albedo in session.albedos if albedo.slot in opaque))
        dirty = key != self.key
        layers = []
        for slot in active+opaque:
            layer = Layer()
            layer.local = wp.transform_identity()
            if slot in spans:
                v, n, m, t = spans[slot]
                if not m:
                    continue
                indices = session.indices[t:t+m]
                if v:
                    indices = wp.from_torch(wp.to_torch(indices) - int(v))
                changed = self.dynamic_mesh(slot, session.vertices[v:v+n], indices)
                dirty |= changed and slot in opaque
                if slot in counts and slot in active:
                    layer.normals = session.surface_normals[v:v+n]
            else:
                if slot not in self.bvh:
                    points, indices, normals, _ = self.rigid_mesh(slot)
                    self.bvh[slot] = wp.Mesh(wp.array(points, dtype=wp.vec3, device=self.device),
                                             wp.array(indices, dtype=wp.int32, device=self.device))
                    if normals is not None:
                        self.normals[slot] = wp.array(normals, dtype=wp.vec3, device=self.device)
                layer.normals = self.normals.get(slot)
                p = poses[slot]
                layer.local = wp.transform_inverse(wp.transform(wp.vec3(*p[:3]), wp.quat(*p[4:], p[3])))
            layer.mesh = self.bvh[slot].id
            if slot in active:
                mat = session.optics[slot]
                layer.weight, layer.ior, layer.roughness = mat['transmission'], mat['ior'], mat['roughness']
                layer.tint = wp.vec3(*mat.get('attenuation_color', (1., 1., 1.)))
                layer.distance = mat.get('attenuation_distance', 1.)
            layers.append(layer)
        if dirty:
            for slot in active:
                if slot < self.rigid:
                    session.views['RigidGeomPos'][0, slot] = -1000.
                else:
                    v, n, _, _ = spans[slot]
                    session.vertices[v:v+n].zero_()
            wp.synchronize_device(self.device)
            self.background = [im.clone() for im in session.draw()]
            session.importer.synchronize()
            session.renderer.update()
            for slot in active:
                if slot < self.rigid:
                    session.pos[slot:slot+1].assign(poses[slot:slot+1, :3].copy())
                else:
                    v, n, _, _ = spans[slot]
                    wp.copy(session.vertices, self.bvh[slot].points, dest_offset=v, count=n)
            self.key = key
            wp.synchronize_device(self.device)
        images = session.draw()
        batch = []
        for cam, spec, bg, image in zip(cameras, films, self.background, images):
            film = Film()
            film.eye = wp.vec3(*cam[:3, 3])
            film.basis = wp.mat33(*cam[:3, :3].flatten())
            film.focal, film.near = spec[2:]
            film.background, film.image = wp.from_torch(bg), wp.from_torch(image)
            batch.append(film)
        wp.launch(_transmit, (len(batch), max(f[1] for f in films), max(f[0] for f in films)),
                  inputs=[wp.array(layers, dtype=Layer, device=self.device),
                          wp.array(batch, dtype=Film, device=self.device), len(active)], device=self.device)
        wp.synchronize_device(self.device)
        return images
