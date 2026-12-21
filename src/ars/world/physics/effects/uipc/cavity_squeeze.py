"""Displaced cavity volume drives a finite reservoir at the shell opening."""
import numpy as np
import warp as wp


class Cavity:
    def __init__(self, faces):
        self.faces = faces
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
        self.rim = edges[first[counts == 1]]
        successor = dict(self.rim)
        visited = set()
        if successor:
            i = next(iter(successor))
            while i not in visited:
                visited.add(i)
                i = successor[i]
        if not visited or len(visited) != len(self.rim):
            raise ValueError('squeeze shell requires one boundary loop')

    def sample(self, vertices):
        # Put the tetrahedra's common apex at the rim centroid. The virtual lid fan contributes zero.
        v = np.asarray(vertices, dtype=np.float64)
        center = v[self.rim[:, 0]].mean(axis=0)
        local = v - center
        a, b, c = local[self.faces].transpose(1, 0, 2)
        six_volume = np.einsum('ij,ij->', a, np.cross(b, c))
        u, w = local[self.rim].transpose(1, 0, 2)
        normal = -np.sign(six_volume) * np.cross(u, w).sum(axis=0)
        return abs(six_volume) / 6., center, normal / np.linalg.norm(normal)


def bind(entities, stages, cloth):
    emitters = {name: reservoir for _, stage, _ in stages
                for name, reservoir in stage.measures.emitters.items()}
    liquid = cloth.extension('liquid')   # the water-bag shell is not among the meshes the particles collide with
    skipped = liquid.index if liquid is not None else None
    names = [name for i, name in enumerate(cloth.cloth_names) if i != skipped]
    for entity in entities:
        spec = entity.fill.emitter
        if spec and spec.squeeze_shell:
            index = names.index(spec.squeeze_shell)
            fabric = cloth.fabrics[cloth.cloth_names.index(spec.squeeze_shell)]
            cavity = Cavity(fabric.faces)
            start, end = cloth.shell_collider.vert_ranges[index]
            drive = Drive(cavity, slice(start, end), emitters[entity.name], cloth.control_dt, spec.capped)
            cloth.shell_collider.path_observers.append(drive)


class Drive:
    def __init__(self, cavity, span, reservoir, dt, capped):
        self.cavity, self.span, self.reservoir = cavity, span, reservoir
        self.dt, self.capped = dt, capped

    def __call__(self, path):
        previous = self.cavity.sample(path[0][self.span])[0]
        displaced = 0.
        for vertices in path[1:]:
            volume, center, normal = self.cavity.sample(vertices[self.span])
            displaced += max(0., previous - volume)
            previous = volume
        axis = wp.vec3(*normal)
        rotation = wp.quat_between_vectors(wp.vec3(0., 0., -1.), axis)
        self.reservoir.flow.fill_(0. if self.capped else displaced * 1.e6 / self.dt)
        self.reservoir.nozzle.fill_(wp.transform(wp.vec3(*center), rotation))
