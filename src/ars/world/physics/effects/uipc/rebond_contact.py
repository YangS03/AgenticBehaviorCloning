"""Rematch released adhesive sites using pair-resolved libuipc normal contact gradients."""
import numpy as np


class Surface:
    def __init__(self, slots, faces, radius, vertices, *, film=None, body=None, load=None):
        self.slots, self.faces, self.radius = slots, faces, radius
        self.vertices = vertices
        self.film, self.body, self.load = film, body, load

    def project(self, positions, vertices=None):
        import trimesh

        mesh = trimesh.Trimesh(self.vertices() if vertices is None else vertices, self.faces, process=False)
        points, distance, face = mesh.nearest.on_surface(positions)
        weights = trimesh.triangles.points_to_barycentric(mesh.triangles[face], positions)
        normal = mesh.face_normals[face]
        signed = ((positions - points) * normal).sum(axis=1)
        return self.faces[face], weights, signed, distance

    def frame(self, faces, weights, height):
        tri = self.vertices()[faces]
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        normal = cross / np.linalg.norm(cross, axis=1)[:, None]
        points = (weights[:, :, None] * tri).sum(axis=1) + height[:, None] * normal
        return points, np.where(height < 0., -1., 1.)[:, None] * normal

    def react(self, faces, weights, height, f, stiffness):
        # Apply the transpose of the offset triangle-anchor Jacobian, including its moment.
        vertices = self.vertices()
        load = np.zeros_like(vertices)
        k = np.zeros(len(vertices))
        tri = vertices[faces]
        e1, e2 = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        cross = np.cross(e1, e2)
        area = np.linalg.norm(cross, axis=1)
        n = cross / area[:, None]
        moment = (height/area)[:, None]*(f - (f*n).sum(axis=1)[:, None]*n)
        b, c = np.cross(e2, moment), np.cross(moment, e1)
        for ids, w, couple, edge in zip(faces.T, weights.T, (-b-c, b, c), (e2-e1, e2, e1)):
            np.add.at(load, ids, w[:, None]*f + couple)
            np.add.at(k, ids, (np.abs(w) + np.abs(height)*np.linalg.norm(edge, axis=1)/area)*stiffness)
        if self.load is not None:
            self.load += load
        else:
            shell = self.film
            active = k > 0
            add = k[active]*shell.h**2 / shell.nodal_mass[active]
            old = shell.strength[active]
            aim = vertices[active] + load[active]/k[active,None]
            shell.aim[active] = (old[:,None]*shell.aim[active]+add[:,None]*aim)/(old+add)[:,None]
            shell.strength[active] += add
            shell.is_constrained[active] = 1


class ShellAnchors:
    """The authored initial attachment to a deforming film."""
    def __init__(self, host, mesh, sites):
        self.surface = Surface(host.slots, mesh.faces, 0., host.positions, film=host)
        self.faces, self.weights, self.height, _ = self.surface.project(sites, mesh.vertices)

    def frame(self):
        return self.surface.frame(self.faces, self.weights, self.height)

    def react(self, force, stiffness):
        self.surface.react(self.faces, self.weights, self.height, force, stiffness)


class ContactMates:
    def __init__(self, world, films, proxies, cloths, ground_z, h):
        from scipy.spatial import ConvexHull
        from uipc.core import ContactSystemFeature

        self.h, self.ground_z = h, ground_z
        self.feature = world.features().find(ContactSystemFeature)
        self.surfaces = [Surface(f.slots, f.faces, f.spec.resolved()['thickness'], f.positions, film=f) for f in films]
        for p in proxies:
            def vertices(p=p):
                transform = p.slot.geometry().transforms().view()[0].reshape(4, 4)
                return p.vertices @ transform[:3, :3].T + transform[:3, 3]
            self.surfaces.append(Surface([p.slot], ConvexHull(p.vertices).simplices, 0., vertices, body=p.body))
        for slot, faces, radius, load in cloths:
            self.surfaces.append(Surface([slot], faces, radius,
                lambda s=slot: s.geometry().positions().view().reshape(-1, 3), load=load))
        self.ground_id = len(self.surfaces)
        ranges = []
        for i, surface in enumerate(self.surfaces):
            local = 0
            for slot in surface.slots:
                geo = slot.geometry()
                start = int(geo.meta().find('global_vertex_offset').view().item())
                n = geo.vertices().size()
                ranges.append((start, n, i, local))
                local += n
        self.owner = np.full(max(a+n for a,n,_,_ in ranges), -1, dtype=int)
        self.local = np.zeros_like(self.owner)
        for a,n,i,offset in ranges:
            self.owner[a:a+n] = i
            self.local[a:a+n] = np.arange(n) + offset

    def contacts(self, tapes):
        """Per host, sum compressive force vectors at the tape vertices in each IPC stencil."""
        from uipc.geometry import Geometry

        result = {i: {} for i in tapes}
        for name in self.feature.contact_primitive_types():
            if not name.endswith('+N'):
                continue
            size = {'EE':4, 'PT':4, 'PE':3, 'PP':2, 'PH':1}[name.split('+')[0]]
            g = Geometry()
            self.feature.contact_gradient(name, g)
            attrs = g.instances()
            if attrs.size() == 0:
                continue
            idx = attrs.find('i').view().reshape(-1, size)
            forces = -attrs.find('grad').view().reshape(-1, size, 3) / self.h**2
            owner = np.where(idx < self.owner.size, self.owner[idx.clip(0, self.owner.size-1)], -1)
            for i in tapes:
                rows, cols = np.where(owner == i)
                if not len(rows):
                    continue
                other = np.where(owner[rows] != i, owner[rows], -1).max(axis=1)
                if size == 1:
                    other.fill(self.ground_id)
                for host in np.unique(other[other >= 0]):
                    hit = other == host
                    dest = result[i].setdefault(host, np.zeros((self.surfaces[i].film.count, 3)))
                    np.add.at(dest, self.local[idx[rows[hit], cols[hit]]], forces[rows[hit], cols[hit]])
        return result

    def anchors(self, i, state, pos, anchors, normals, contacts):
        engage = np.zeros(len(pos), dtype=bool)
        if contacts:
            faces = self.surfaces[i].faces
            tri = pos[faces]
            face_normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
            outward = np.zeros_like(pos)
            for col in faces.T:
                np.add.at(outward, col, face_normal)
            outward /= np.linalg.norm(outward, axis=1)[:,None]
        for host, forces in contacts.items():
            pressure = (forces*outward).sum(axis=1) / state.areas
            ix = np.flatnonzero(state.detachable_mask & (state.damage == 1.) & ~engage &
                                (pressure >= state.law.engage_pressure_pa))
            if not len(ix):
                continue
            radius = self.surfaces[i].radius
            if host == self.ground_id:
                dist = pos[ix, 2] - self.ground_z
                take = dist - radius <= state.law.engage_m
                ix = ix[take]
                state.weights[ix] = pos[ix]
            else:
                surf = self.surfaces[host]
                faces, weights, height, dist = surf.project(pos[ix])
                take = dist - radius - surf.radius <= state.law.engage_m
                ix = ix[take]
                state.faces[ix], state.weights[ix], state.height[ix] = faces[take], weights[take], height[take]
            state.owner[ix] = host
            engage[ix] = True
        for host in np.unique(state.owner[state.owner >= 0]):
            ix = state.owner == host
            if host == self.ground_id:
                anchors[ix], normals[ix] = state.weights[ix], (0., 0., 1.)
            else:
                anchors[ix], normals[ix] = self.surfaces[host].frame(state.faces[ix], state.weights[ix], state.height[ix])
        return engage

    def react(self, state, force, stiffness, anchors, wrench, centres):
        for host in np.unique(state.owner[(state.owner >= 0) & (stiffness > 0)]):
            if host == self.ground_id:
                continue
            surf = self.surfaces[host]
            ix = (state.owner == host) & (stiffness > 0)
            f = force[ix]
            if surf.body is not None:
                if surf.body >= 0:
                    wrench[surf.body, :3] += f.sum(axis=0)
                    wrench[surf.body, 3:] += np.cross(anchors[ix]-centres[surf.body], f).sum(axis=0)
                continue
            surf.react(state.faces[ix], state.weights[ix], state.height[ix], f, stiffness[ix])
