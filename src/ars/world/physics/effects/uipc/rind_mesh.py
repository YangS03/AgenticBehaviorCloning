"""Seeded dual cells of a closed triangulation. Distances in metres."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def unit(x):
    return x/np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def angle(s, z):
    if s.fibre == 'field':
        u, a = np.asarray(s.field).T
        return np.interp(z/s.height, u, a)
    return np.zeros_like(z)


def seeds(s):
    rng = np.random.default_rng(s.seed)
    if s.roundness == 1 and s.anisotropy == 1:
        n = round(4*np.pi*(s.radius/s.cell_size)**2)
        i = np.arange(n)
        z = 1-2*(i+.5)/n
        r = np.sqrt(1-z*z)
        a = i*np.pi*(3-np.sqrt(5))
        v = np.stack([r*np.cos(a), r*np.sin(a), z], 1)
        v = unit(v+rng.uniform(-.14,.14,v.shape)*s.cell_size/s.radius)
        v = Rotation.random(random_state=rng).apply(v)
        return v*[s.radius,s.radius,s.height/2]+[0,0,s.height/2], ConvexHull(v).simplices

    # Triangulate in a stretched chart, then advect the sites along the fibre field.
    cols = max(6, round(2*np.pi*s.radius/s.cell_size))
    rows = max(3, round(s.height/(s.cell_size*s.anisotropy)))
    j, i = np.mgrid[:rows,:cols]
    t = ((j+.5+rng.uniform(-.12,.12,j.shape))/rows).ravel()
    a = (i+.18*(j%2)+rng.uniform(-.21,.21,i.shape)).ravel()*2*np.pi/cols
    z = t*s.height
    b = np.pi*(t-.5)
    directions = np.stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)],1)
    triangles = ConvexHull(np.vstack([directions,[0,0,-1],[0,0,1]])).simplices
    samples = np.linspace(0,s.height,128)
    turns = np.cumsum(np.tan(angle(s,samples)))*samples[1]/s.radius
    a += np.interp(z,samples,turns)
    r = s.radius*((1-s.roundness)*(1-.28*(2*t-1)**6)+s.roundness*np.cos(b))
    z = (1-s.roundness)*z+s.roundness*s.height*(1+np.sin(b))/2
    points = np.stack([r*np.cos(a),r*np.sin(a),z],1)
    return np.vstack([points,[0,0,0],[0,0,s.height+s.stem_height]]), triangles


def network(s):
    sites, triangles = seeds(s)
    corners = sites[triangles].mean(1)
    if s.roundness == 1:
        c = np.array([0,0,s.height/2])
        radii = [s.radius,s.radius,s.height/2]
        corners = c+unit((corners-c)/radii)*radii
    # One copy of each junction per incident cell. Each dual edge gives two springs.
    n = len(sites)
    cells = np.r_[np.arange(n), triangles.ravel()]
    xyz = np.vstack([sites, corners.repeat(3, axis=0)])
    links, faces, pairs = {}, [], []
    for j, tri in enumerate(triangles):
        for k, a in enumerate(tri):
            b = tri[(k+1)%3]
            key = tuple(sorted((a,b)))
            side = {a:n+3*j+k,b:n+3*j+(k+1)%3}
            if key in links:
                other = links.pop(key)
                faces.extend([[a,other[a],side[a]], [b,side[b],other[b]]])
                pairs.extend([[side[a],side[b]],[other[a],other[b]]])
            else:
                links[key] = side
    faces, pairs = np.array(faces,'i'), np.array(pairs,'i')
    mid = np.array([0.,0.,s.height/2])
    a,b,c = xyz[faces].transpose(1,0,2)
    reverse = ((a-mid)*np.cross(b-a,c-a)).sum(1)<0
    faces[reverse] = faces[reverse,::-1]
    delta = xyz[pairs[::2,0]]-xyz[pairs[1::2,0]]
    p = xyz[pairs[::2,0]]
    radial = unit(p*[1,1,0])
    tangent = np.cross([0,0,1],radial)
    meridian = unit(np.cross(unit(p-mid),tangent)) if s.roundness and s.fibre != "axis" else np.broadcast_to([0,0,1],p.shape)
    theta = angle(s,p[:,2])[:,None]
    fibre = np.cos(theta)*meridian+np.sin(theta)*tangent
    across = 1-np.sum(unit(delta)*fibre,1)**2
    scale = 1+(s.toughness_across/s.toughness_along-1)*across**2
    return xyz+s.position, cells, faces, pairs, np.linalg.norm(delta,axis=1).repeat(2)/2, scale.repeat(2)
