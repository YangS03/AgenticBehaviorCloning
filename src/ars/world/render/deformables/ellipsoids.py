"""Fixed-size ellipsoids instanced at particle positions in the dynamic splat mesh."""
import numpy as np
import warp as wp

from ars.world.assets.geometry.tessellate import tessellate


def has_axes(splat):
    return len(splat) > 7 and splat[7] is not None


@wp.kernel
def vertices(q: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), start: int, active: int,
             local_points: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.quat), out: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    slot = k // local_points.shape[0]
    p = q[start+slot]
    if flags[start+slot] & active != 0:
        p += wp.quat_rotate(rotations[slot], local_points[k % local_points.shape[0]])
    out[k] = p


def grain(axes, segments=10):
    """One closed ellipsoid with a single vertex per pole and no zero-area triangle: Nyx derives smooth normals
    from the triangles, and a zero-area one gives its vertices no valid normal (they shade black)."""
    points, faces = tessellate('ELLIPSOID', axes, segments=segments)
    top, bottom = segments-1, len(points)-segments  # each pole row repeats one point
    faces = np.clip(faces.astype(np.int32), top, bottom)-top
    closed = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    return points[top:bottom+1], faces[closed]


class Ellipsoids:
    def __init__(self, splat, device):
        from scipy.spatial.transform import Rotation
        name, self.start, end, _, color = splat[:5]
        count = end-self.start
        points, faces = grain(splat[7])
        triangles = (faces + len(points)*np.arange(count, dtype=np.int32)[:, None, None]).reshape(-1, 3)
        self.local_points = wp.array(points, dtype=wp.vec3, device=device)
        self.rotations = wp.array(Rotation.random(count, random_state=self.start).as_quat(), dtype=wp.quat, device=device)
        size = count*len(points)
        self.row = name, size, triangles.astype(np.int32), np.zeros((size, 2)), color

    def write(self, positions, flags, active, out):
        wp.launch(vertices, len(out), [positions, flags, self.start, active,
                  self.local_points, self.rotations, out], device=out.device)
