"""Deterministic volume fills on a spacing lattice."""
import math
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation
from .registry import material
from .materials import beanbag


def park_positions(n, h):
    side = max(1, math.ceil(math.sqrt(n)))
    i = np.arange(n)
    return np.column_stack((4*h*(i % side), 4*h*(i // side), np.full(n, -50.)))


def recipe(entity):
    kind = material(entity.material)
    spacing = entity.spacing_m or kind.spacing_m
    count = round(entity.fill.volume_ml*1e-6/spacing**3)
    if kind.name == "filled_shell":
        count = len(beanbag.points(entity.fill, spacing))
        if count:
            kind = beanbag.material_for(entity.fill, count, spacing)
    if not count:
        raise ValueError(f'fill {entity.fill.volume_ml} mL rounds to zero particles; lower spacing_m')
    if entity.fill.exact_volume:
        spacing = (entity.fill.volume_ml*1e-6/count)**(1/3)
    if entity.iterations is not None:
        kind = replace(kind, params={**kind.params, 'iterations': entity.iterations})
    return kind, spacing, count


def liquid_spacings(particles):
    """{liquid particle entity name: seeded spacing (m)} of scene `particles` rows."""
    from ars.base.contracts.scene.particles import parse_particles
    return {entity.name: recipe(entity)[1] for entity in parse_particles({'particles': particles})['particles']
            if material(entity.material).phase == 'liquid'}


def lattice(lo, hi, spacing):
    dims = np.floor((hi-lo)/spacing + 1.e-5).astype(int)
    return lo + (np.indices(tuple(dims)).reshape(3,-1).T+.5)*spacing


def candidates(entity, cavity, s, count, inset):
    if cavity is None:
        lo, hi = np.asarray(entity.fill.region)
        dims = np.floor((hi-lo)/s+1.e-5).astype(int)
        capacity = math.prod(map(int,dims))
        if capacity < count:
            raise ValueError(f'fill {entity.fill.volume_ml} mL exceeds region capacity')
        for start in range(0,capacity,count):
            ids = np.arange(start,min(start+count,capacity))
            yield lo + s*(np.column_stack((ids//dims[1]%dims[0], ids%dims[1], ids//(dims[0]*dims[1])))+.5)
        return
    coords = np.array(np.nonzero(cavity.grid == 1)).T
    lo = cavity.origin + coords.min(0)*cavity.r
    hi = cavity.origin + (coords.max(0)+1)*cavity.r
    # Leave room for the contact margin without losing the whole bottom layer.
    lo = lo+inset
    if cavity.sign < 0:
        lo[cavity.up] = hi[cavity.up]-inset-s*math.floor((hi[cavity.up]-lo[cavity.up])/s)
    points = lattice(lo,hi,s)
    # Keep centres a radius from adjacent solid even for nonrectangular interiors.
    valid = np.ones(len(points), dtype=bool)
    for offset in [np.zeros(3), *(a*(s/2-1.e-8) for a in np.vstack([np.eye(3),-np.eye(3)]))]:
        cells = np.floor((points+offset-cavity.origin)/cavity.r).astype(int)
        valid &= cavity.grid[tuple(cells.T)] == 1
    points = points[valid]
    if len(points) < count:
        raise ValueError(f'fill {entity.fill.volume_ml} mL exceeds container {cavity.name} cavity {cavity.cavity_ml:g} mL')
    a,b = [i for i in range(3) if i != cavity.up]
    order = np.lexsort((points[:,b],points[:,a],cavity.sign*points[:,cavity.up]))
    rotation = Rotation.from_quat(cavity.pose[3:])
    for start in range(0,len(order),count):
        yield rotation.apply(points[order[start:start+count]]) + cavity.pose[:3]


def seed(entity, cavity=None):
    if entity.material == "filled_shell":
        return beanbag.points(entity.fill, entity.spacing_m or beanbag.BEANBAG.spacing_m)
    _,s,count = recipe(entity)
    return next(candidates(entity,cavity,s,count,0.))


def seed_clear(entity, cavity, shapes, ids, poses):
    import warp as wp
    from .geometry import seed_clearance

    kind,s,count = recipe(entity)
    device = poses.device
    # PBF jitters contact radii up to 110% of the nominal particle radius.
    radius = .5*s*(1.1 if kind.solver == 'pbf' else 1.)
    result = np.empty((count,3))
    filled = dropped = 0
    inset = radius-.5*s+1.e-6 if kind.solver == 'pbf' else 0.
    for points in candidates(entity,cavity,s,count,inset):
        blocked = wp.zeros(len(points),dtype=bool,device=device)
        wp.launch(seed_clearance,len(points),[wp.array(points,dtype=wp.vec3,device=device),radius,
                  shapes,ids,poses,blocked],device=device)
        free = np.flatnonzero(~blocked.numpy())[:count-filled]
        result[filled:filled+len(free)] = points[free]
        filled += len(free)
        if filled == count:
            return result, int(dropped+free[-1]+1-len(free))
        dropped += len(points)-len(free)
    raise ValueError(f'{entity.name}: fill {entity.fill.volume_ml} mL requires {count} particles, only {filled} fit '
                     f'after rigid collider clearance ({radius:g} m, dropped {dropped} candidates)')
