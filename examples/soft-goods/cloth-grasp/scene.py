"""Crumpled towel on a table, picked at a wrinkle crest by Z1+Dex1 and lifted until it hangs (two-way FBA)."""
import hashlib
from pathlib import Path

import numpy as np

TABLE_TOP = .09
CENTER = (.30, 0.)  # towel centre on the table
DROP = .03  # the crumpled towel is released this far above the table and falls onto it

# Fabric presets from published measurements; the conversion is in README.md.
TERRY = dict(areal_density=.45, tri_ke=158., tri_ka=135., edge_ke=3e-6)  # cotton terry towel
COTTON = dict(areal_density=.175, tri_ke=158., tri_ka=135., edge_ke=1e-5)  # thin plain-woven cotton
DAMPING = 1.  # fba.rayleigh_alpha [1/s]: about the air drag of a towel moving at 0.5 m/s


def graded(length, coarse, fine, center, half):
    """Coordinates on [0, length]: spacing `fine` within center +- half, `coarse` elsewhere."""
    lo, hi = max(center-half, 0.), min(center+half, length)
    parts = [np.linspace(0., lo, max(int(np.ceil(lo/coarse)), 1)+1),
             np.linspace(lo, hi, int(np.ceil((hi-lo)/fine))+1),
             np.linspace(hi, length, max(int(np.ceil((length-hi)/coarse)), 1)+1)]
    return np.unique(np.concatenate(parts).round(9))


def wrinkle_profile(size, amplitudes=(.04, .012, .006), wavelengths=(.12, .05, .03)):
    """Height profile z(y) of the crumpled towel: waves whose crests meet at y = 0, the highest wrinkle."""
    def z(y):
        return sum(a*np.cos(2*np.pi*y/w) for a, w in zip(amplitudes, wavelengths))

    def slope(y):
        return sum(-a*2*np.pi/w*np.sin(2*np.pi*y/w) for a, w in zip(amplitudes, wavelengths))
    return z, slope


def crumpled_towel(size=.25, coarse=.005, fine=.0035, refine=.02, **waves):
    """Square towel bent into wrinkles along x without stretching: the rest lengths are those of the flat towel.

    Material coordinate v along y is mapped to the wrinkled curve by arc length, so every edge keeps its flat
    length; with ``zero_rest_angle`` the rest shape is flat and the towel relaxes as it falls. Spacing is `fine`
    within `refine` of the towel centre in both directions (where the crest is pinched), `coarse` elsewhere;
    triangles alternate their diagonals."""
    z, slope = wrinkle_profile(size, **waves)
    x = graded(size, coarse, fine, size/2, refine)-size/2
    v = graded(size, coarse, fine, size/2, refine)-size/2
    ys = np.linspace(-size, size, 16001)
    s = np.concatenate([[0.], np.cumsum(np.sqrt(1+slope(ys[1:])**2)*np.diff(ys))])
    s -= np.interp(0., ys, s)  # arc length measured from the crest
    y = np.interp(v, s, ys)
    vertices = np.array([[xi, yj, z(yj)] for xi in x for yj in y])
    vertices[:, 2] -= vertices[:, 2].min()
    n, faces = len(y), []
    for i in range(len(x)-1):
        for j in range(n-1):
            a = i*n+j
            faces += [[a, a+n, a+n+1], [a, a+n+1, a+1]] if (i+j) % 2 else [[a, a+n, a+1], [a+n, a+n+1, a+1]]
    return vertices, np.array(faces)


def scene(pack, out, *, radius=.0016, fabric=TERRY, fba=None, **mesh):
    """Scene dict for the robot pack `pack`; writes the towel mesh (`crumpled_towel(**mesh)`) into `out`. `fba`
    overrides solver settings."""
    pack, out = Path(pack), Path(out)
    vertices, faces = crumpled_towel(**mesh)
    path = out/'towel.npz'
    np.savez_compressed(path, vertices=vertices, faces=faces)

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    towel = dict(name='towel', position=[*CENTER, TABLE_TOP+radius+DROP],
                 surface=dict(root=str(out), path='towel.npz', sha256=sha(path), license='generated'),
                 particle_radius=radius, tri_kd=0., edge_kd=0., zero_rest_angle=True, **fabric)
    return dict(schema_version=1, bodies=[], solver='mujoco', control_hz=60, substeps=4, solver_iterations=100,
                ground_height=-.4,
                robots=[dict(name='arm', pack=str(pack/'manifest.json'),
                             source_root=str(pack))],
                statics=[dict(name='table', kind='box', position=[.345, .04, TABLE_TOP-.03], half_extents=[.20, .24, .03])],
                cloths=[towel], soft_contact=dict(ke=1000., kd=10., friction=.5),
                fba=dict(contact_stiffness=1000., memory_budget_bytes=8 << 30, contact_capacity=1 << 16, rayleigh_alpha=DAMPING,
                         particle_enable_self_contact=True, particle_self_contact_margin=2*radius,
                         particle_topological_contact_filter_threshold=1, **(fba or {})),
                fba_coupling=dict(direction='two_way', soft_iterations=5))
