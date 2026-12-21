"""Interpolating centrelines and rotation-minimising frames for dynamic rod surfaces."""
import numpy as np
import warp as wp

STEPS = 12
SIDES = 24
CAP = 5


@wp.kernel
def joints(q: wp.array(dtype=wp.transform), start: int, lengths: wp.array(dtype=float), nodes: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = lengths.shape[0]
    a, b = wp.max(0, i-1), wp.min(i, n-1)
    p = wp.transform_point(q[start+a], wp.vec3(0., 0., .5*lengths[a]))
    r = wp.transform_point(q[start+b], wp.vec3(0., 0., -.5*lengths[b]))
    nodes[i] = wp.where(i == 0, r, wp.where(i == n, p, .5*(p+r)))


@wp.func
def support(delta: wp.vec3, radius: float):
    # A local cubic correction x(1-x)^2 peaks at 4/27. Limit excursions inside a hem.
    return wp.min(.5, 2.*radius/wp.max(wp.length(delta), radius))


@wp.kernel
def curve(nodes: wp.array(dtype=wp.vec3), loop: bool, radius: float, points: wp.array(dtype=wp.vec3), axes: wp.array(dtype=wp.vec3)):
    j = wp.tid()
    n = nodes.shape[0]
    i = wp.min(j//STEPS, n-2+int(loop))
    a = nodes[wp.where(loop, (i+n-1)%n, wp.max(0, i-1))]
    b, c = nodes[i], nodes[(i+1)%n]
    d = nodes[wp.where(loop, (i+2)%n, wp.min(i+2, n-1))]
    # Cubic Hermite, chord-length Catmull-Rom tangents.
    length = wp.length(c-b)
    u = (c-a)*(length/(length+wp.length(b-a)))
    v = (d-b)*(length/(length+wp.length(d-c)))
    t = float(j-i*STEPS)/float(STEPS)
    edge = c-b
    # Full Hermite excursions are bounded by t(1-t) times the larger correction.
    if loop and wp.max(wp.length(u-edge), wp.length(v-edge)) > 2.*radius:
        # Join the node tangents to a straight middle. Sample densely where the tangent turns.
        left, right = support(u-edge, radius), support(v-edge, radius)
        if t < .5:
            t = left*(t+2.*t*t)
        elif t > .5:
            t = 1.-right*((1.-t)+2.*(1.-t)*(1.-t))
        x = wp.min(t/left, 1.)
        y = wp.min((1.-t)/right, 1.)
        points[j] = b+t*edge+t*(1.-x)*(1.-x)*(u-edge)-(1.-t)*(1.-y)*(1.-y)*(v-edge)
        axes[j] = wp.normalize(edge+(1.-x)*(1.-3.*x)*(u-edge)+(1.-y)*(1.-3.*y)*(v-edge))
    else:
        h = 3.*(c-b)-2.*u-v
        k = 2.*(b-c)+u+v
        points[j] = b+t*(u+t*(h+t*k))
        axes[j] = wp.normalize(u+t*(2.*h+3.*t*k))


@wp.func
def transport(u: wp.vec3, a: wp.vec3, b: wp.vec3):
    bisector = wp.normalize(a+b)
    return wp.normalize(u-2.*wp.dot(u, bisector)*bisector)


@wp.kernel
def frames(axes: wp.array(dtype=wp.vec3), loop: bool, normals: wp.array(dtype=wp.vec3), twist: wp.array(dtype=float)):
    n = axes.shape[0]
    a = axes[0]
    seed = wp.where(wp.abs(a[2]) < .9, wp.vec3(0., 0., 1.), wp.vec3(1., 0., 0.))
    normals[0] = wp.normalize(wp.cross(a, seed))
    for j in range(1, n):
        normals[j] = transport(normals[j-1], axes[j-1], axes[j])
    if loop:
        end = transport(normals[n-1], axes[n-1], a)
        twist[0] = wp.atan2(wp.dot(wp.cross(end, normals[0]), a), wp.dot(end, normals[0]))/float(n)


@wp.kernel
def sweep(points: wp.array(dtype=wp.vec3), axes: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
          twist: wp.array(dtype=float), radius: float, vertices: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    n = points.shape[0]
    pad = wp.where(vertices.shape[0] > n*SIDES, CAP, 0)
    ring = k//SIDES-pad
    if ring >= n+pad:
        i = (k%SIDES)*(n-1)
        vertices[k] = points[i]+float(2*(k%SIDES)-1)*radius*axes[i]
    else:
        i = wp.clamp(ring, 0, n-1)
        t = 2.*wp.pi*float(k%SIDES)/float(SIDES)+float(i)*twist[0]
        u = normals[i]
        latitude = .5*wp.pi*float(ring-i)/float(CAP+1)
        radial = wp.cos(t)*u+wp.sin(t)*wp.cross(axes[i], u)
        vertices[k] = points[i]+radius*(wp.cos(latitude)*radial+wp.sin(latitude)*axes[i])


def triangles(count, loop):
    rings = np.arange(count*SIDES, dtype=np.int32).reshape(count, SIDES)
    a = rings if loop else rings[:-1]
    b = np.roll(a, -1, axis=1)
    c, d = (a+SIDES)%rings.size, (b+SIDES)%rings.size
    faces = [np.stack(row, axis=-1).reshape(-1, 3) for row in ((a, b, c), (c, b, d))]
    if not loop:
        for i, ring in enumerate((rings[0, ::-1], rings[-1])):
            faces.append(np.column_stack((ring, np.roll(ring, -1), np.full_like(ring, rings.size+i))))
    return np.concatenate(faces)


class Strand:
    def __init__(self, spec, device):
        name, self.source, self.start, self.end, self.radius, color, lengths = spec
        self.loop = self.source == 'effect'
        count = self.end-self.start
        if self.source == 'body':
            self.lengths = wp.array(lengths, dtype=float, device=device)
            self.nodes = wp.empty(count+1, dtype=wp.vec3, device=device)
            count += 1
        rings = count*STEPS if self.loop else (count-1)*STEPS+1
        self.frame = [wp.empty(rings, dtype=wp.vec3, device=device) for _ in range(3)]
        self.twist = wp.zeros(1, dtype=float, device=device)
        if not self.loop:
            rings += 2*CAP
        size = rings*SIDES+(0 if self.loop else 2)
        self.row = name, size, triangles(rings, self.loop), np.zeros((size, 2)), color

    def write(self, body_q, particle_q, effect, vertices):
        """Tube vertices from capsule joints (``body_q``), particles (``particle_q``) or an IPC centreline (``effect``)."""
        device = vertices.device
        if self.source == 'body':
            nodes = self.nodes
            wp.launch(joints, len(nodes), [body_q, self.start, self.lengths, nodes], device=device)
        else:
            nodes = (effect if self.loop else particle_q)[self.start:self.end]
        points, axes, normals = self.frame
        wp.launch(curve, len(points), [nodes, self.loop, self.radius, points, axes], device=device)
        wp.launch(frames, 1, [axes, self.loop, normals, self.twist], device=device)
        wp.launch(sweep, len(vertices), [points, axes, normals, self.twist, self.radius, vertices], device=device)
