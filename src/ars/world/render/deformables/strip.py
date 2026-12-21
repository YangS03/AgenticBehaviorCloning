"""Linear blend skinning from live or replayed rigid poses."""
import warp as wp


@wp.kernel
def _skin(poses: wp.array(dtype=wp.transform), offsets: wp.array(dtype=int), bodies: wp.array(dtype=int),
          points: wp.array(dtype=wp.vec3), weights: wp.array(dtype=float), vertices: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = wp.vec3(0.0)
    for k in range(offsets[i], offsets[i+1]):
        p += weights[k] * wp.transform_point(poses[bodies[k]], points[k])
    vertices[i] = p


class SkinWriter:
    def __init__(self, offsets, bodies, points, weights, device):
        self.offsets = wp.array(offsets, dtype=int, device=device)
        self.bodies = wp.array(bodies, dtype=int, device=device)
        self.points = wp.array(points, dtype=wp.vec3, device=device)
        self.weights = wp.array(weights, dtype=float, device=device)

    def write(self, poses, vertices):
        wp.launch(_skin, dim=len(vertices), inputs=[poses, self.offsets, self.bodies, self.points, self.weights],
                  outputs=[vertices], device=vertices.device)
