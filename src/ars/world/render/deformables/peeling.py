"""Cut a textured skin in fruit coordinates and carry its two faces over the blade."""
import numpy as np
from scipy.spatial import cKDTree

from ars.base.contracts.world_frame import rotation_matrix


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def sheet(rows, cols, count=1):
    i = np.arange(count*rows*cols).reshape(count, rows, cols)[:, :-1, :-1]
    return (i.reshape(-1, 1, 1)+np.array([[0, 1, cols], [1, cols+1, cols]])).reshape(-1, 3).astype('i')


def grain(path, flesh, spec):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(spec.seed)
    noise = rng.standard_normal((512, 1024))

    def field(scale):
        x = gaussian_filter(noise, scale, mode='wrap')
        return x/x.std()

    if flesh:
        # A periodic cellular pattern with pale cell walls.
        seeds = rng.random((spec.cell_count, 2))*noise.shape
        tree = cKDTree(seeds, boxsize=noise.shape)
        d = tree.query(np.indices(noise.shape).reshape(2, -1).T, k=2)[0]
        walls = np.exp(-4*(d[:, 1]-d[:, 0])).reshape(noise.shape)
        value = .961 + .014*noise + .018*field(5) + .035*walls
        rgb = np.repeat(value[..., None], 3, axis=2)
    else:
        value = .81 + .04*noise + .045*field((14, 3)) + .055*field(25)
        dots = gaussian_filter((noise > 3).astype(float), .65, mode='wrap')
        rgb = np.repeat((value + dots)[..., None], 3, axis=2)
    rgb = 1+spec.grain*(rgb-1)
    Image.fromarray((rgb.clip(0, 1)*255).astype('uint8')).save(path)


class Peel:
    def __init__(self, spec, shape):
        self.spec, self.radii = spec, np.array(spec.radii)
        v, u = np.mgrid[0:1:193j, 0:1:385j]
        uv = np.stack([u, v], -1).reshape(-1, 2)
        a, b = 2*np.pi*u, np.pi*(v-.5)
        self.xyz = np.stack([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)], -1).reshape(-1, 3)*self.radii
        self.xyz[384::385] = self.xyz[::385]
        self.tree = cKDTree(self.xyz)
        self.grid = u.shape
        self.mask = np.zeros(len(uv), bool)
        self.coverage = np.zeros(len(uv))
        self.history = np.empty((0, 2, 2, 3))
        n, rows = shape
        self.shape = n, rows, 17, 3
        t, w = np.mgrid[0:1:complex(rows), 0:1:17j]
        strip_uv = np.tile(np.stack([t*4, w*.11], -1).reshape(-1, 2), (n, 1))
        strip = sheet(rows, 17, n)
        faces = sheet(*u.shape)
        name, pith = spec.name, spec.flesh_color
        self.rows = [(name, len(uv), faces, uv, pith),
                     (name+'_skin', len(uv), faces, uv, spec.color),
                     (name+'_strip', len(strip_uv), strip, strip_uv, spec.color),
                     (name+'_pith', len(strip_uv), strip[:, ::-1], strip_uv, pith)]
        edge = np.arange(n*rows*17).reshape(n, rows, 17)[:, :, [0,-1]]
        self.edge = edge.transpose(0, 2, 1).ravel()
        self.rows.append((name+'_rim', 2*len(self.edge), sheet(rows, 2, 2*n), np.zeros((2*len(self.edge), 2)), pith))

        if n == 0:
            self.rows = self.rows[:2]

    def optics(self, name):
        flesh = name in (self.spec.name, self.spec.name+'_pith', self.spec.name+'_rim')
        return dict(transmission=self.spec.transmission if flesh else 0., ior=self.spec.ior)

    def material(self, name, material, folder):
        for i, row in enumerate(self.rows):
            if row[0] == name:
                flesh = i in (0, 3, 4)
                spec = self.spec
                path = folder/f'{spec.name}-{spec.seed}-{spec.cell_count}-{spec.grain}-{flesh}.png'
                if not path.exists():
                    grain(path, flesh, spec)
                return dict(material, roughness=spec.flesh_roughness if flesh else spec.skin_roughness, base_color_texture={'path': str(path)},
                            **(self.optics(name) if i < 2 else {}))
        return material

    def paint(self, path):
        if not np.array_equal(self.history, path[:len(self.history)]):
            self.mask.fill(False)
            self.coverage.fill(0.)
            self.history = self.history[:0]
        for segment in path[len(self.history):]:
            # Radial projection of the swept quadrilateral avoids longitude seams.
            centre = segment.mean((0, 1))
            ids = np.array(self.tree.query_ball_point(centre, np.linalg.norm(segment-centre, axis=2).max()
                                                       + 2*self.spec.max_depth), dtype=int)
            p = self.xyz[ids]
            corners = segment.reshape(4, 3)[[0,1,3,2]]
            planes = unit(np.cross(corners, np.roll(corners, -1, axis=0)))
            planes *= np.sign(planes @ centre)[:, None]
            distance = p @ planes.T
            variation = np.sin(p @ [640, 1070, 410])+.5*np.sin(p @ [3500, -1800, 3070])
            distance[:, 1::2] += self.spec.edge_noise*variation[:, None]
            band = (distance[:,::2] >= -1e-10).all(1)
            margin = distance[band,1::2].min(1)
            pitch = np.pi*self.radii.max()/(self.grid[0]-1)
            alpha = np.clip(.5+margin/pitch, 0., 1.)
            self.coverage[ids[band]] = np.maximum(self.coverage[ids[band]], alpha)
            self.mask[ids[band][margin >= -1e-10]] = True
        self.history = path.copy()

    def geometry(self, cut):
        pose, sweeps, count, used, stroke, side, gauge, active, roots, vertices = cut
        self.paint(sweeps[:count[0]])
        rot = np.asarray(rotation_matrix(pose[3:]))
        h = self.spec.thickness
        # Filter the union on the periodic grid. Overlap never moves a vertex sideways.
        from scipy.ndimage import gaussian_filter
        coverage = gaussian_filter(self.coverage.reshape(self.grid)[:,:-1], .72, mode=('nearest','wrap'))
        coverage = np.column_stack([coverage, coverage[:,0]]).reshape(-1,1)
        skin = self.xyz*(1-2*h*coverage/self.radii)
        flesh = self.xyz*(1-h/self.radii)
        surface = np.zeros(self.shape)
        inside = np.zeros_like(surface)
        strips = vertices.numpy().reshape(*self.shape[:2], 2, 3)
        for i, n in enumerate(used):
            if n < 2:
                continue
            left, right = strips[i, :n].transpose(1, 0, 2)
            mid = left[:, None] + np.linspace(0, 1, 17)[None, :, None]*(right-left)[:, None]
            normal = side[i]*unit(np.cross((right-left)[:, None], np.gradient(mid, axis=0)))
            offset = .5*gauge[i,:n,None,None]*normal
            outer, inner = mid+offset, mid-offset
            if active[i]:
                self.join(skin, outer, inner, pose[:3], rot, roots[i], gauge[i,n-1])
            for buf, face in ((surface, outer), (inside, inner)):
                buf[i, :n] = face
                buf[i, n:] = face[-1]
        top, bottom = surface.reshape(-1, 3), inside.reshape(-1, 3)
        rim = np.stack([top[self.edge], bottom[self.edge]], 1).reshape(-1, 3)
        return np.vstack([pose[:3]+flesh @ rot.T, pose[:3]+skin @ rot.T, top, bottom, rim]).astype('f')

    def join(self, skin, outer, inner, centre, rot, end, gauge):
        start = self.history[-1,0]
        axis = unit(end[1]-end[0])
        plane = unit(np.cross(end[0], end[1]))
        lift = plane*np.sign(plane @ (start-end).mean(0))
        radius = np.linalg.norm(end[1]-end[0])/2
        ids = np.array(self.tree.query_ball_point(end.mean(0), radius+2*self.spec.max_depth), dtype=int)
        p = self.xyz[ids]
        along = (p-end.mean(0)) @ axis
        d = p @ lift
        # Snap both lips of the cut to the blade plane.
        pitch = np.pi*self.radii.max()/192
        near = ids[(abs(along) <= radius+.5*pitch) & (abs(d) < pitch)]
        edge = np.linspace(*end, 17)
        root = edge/np.linalg.norm(edge/self.radii, axis=1, keepdims=True)
        index = np.linalg.norm(self.xyz[near, None]-root, axis=2).argmin(1)
        skin[near] = root[index]*(1-self.mask[near, None]*self.spec.thickness/self.radii)
        # Round the exit over the blade bevel into the transported strip.
        up = unit(root/self.radii**2)
        for face, base in ((outer, root), (inner, root*(1-gauge/self.radii))):
            m = min(len(face), 5)
            t = np.linspace(0, 1, m)[:, None, None]
            arc = np.linalg.norm(np.diff(face[-m:][::-1,8], axis=0), axis=1)
            guide = base + np.r_[0.,arc.cumsum()][:,None,None]*(lift+np.tan(self.spec.bevel_angle)*up)
            blend = t*t*(3-2*t)
            face[-m:][::-1] = (1-blend)*(centre+guide @ rot.T)+blend*face[-m:][::-1]
