"""Nyx dynamic surface for the bath's fixed particle pool."""
import numpy as np
import warp as wp


@wp.kernel
def _vertices(q: wp.array(dtype=wp.vec3), offsets: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = q[i // 6] + offsets[i % 6]


class Drops:
    def __init__(self, liquid, lifecycle, device):
        count = lifecycle.n_particles
        axes = np.vstack((np.eye(3), -np.eye(3))) * (.48 * lifecycle.entity_spacings[0])
        self.offsets = wp.array(axes, dtype=wp.vec3, device=device)
        self.vertices = wp.empty(6*count, dtype=wp.vec3, device=device)
        tris = np.array([[0,1,2],[1,3,2],[3,4,2],[4,0,2],[1,0,5],[3,1,5],[4,3,5],[0,4,5]])
        faces = (tris + 6*np.arange(count)[:,None,None]).reshape(-1,3).astype(np.int32)
        row = (liquid.name, 0, 6*count, faces, liquid.color or lifecycle.entity_kinds[0].color)
        self.mesh = dict(vertices=self.vertices, surfaces=(row,))

    def update(self, state):
        wp.launch(_vertices, len(self.vertices), [state.particle_q, self.offsets, self.vertices],
                  device=self.vertices.device)
