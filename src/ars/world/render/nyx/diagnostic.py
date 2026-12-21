"""Advisory Nyx fast-integrator estimates at a single rendered pose."""
import math

import numpy as np

from ars.base.contracts.render.appearance import area_light_mesh, quaternion_matrix
from .lights import area_light_spots, hidden_panel_samples
from .materials import WHITE_NIT

INDIRECT_CHANNEL_LIMIT = 64.
CLOSE_M = .01
RAY_EPS = 1.e-6


def directions(axis=None, cone=180., count=256):
    # Equal solid angles, including narrow spots where filtering a sphere could miss the beam.
    i = np.arange(count)
    z = 1. - (i + .5) / count * (1. - math.cos(math.radians(cone)))
    phi = i * 2.39996323
    radius = np.sqrt(1. - z*z)
    rays = np.column_stack((radius*np.cos(phi), radius*np.sin(phi), z))
    if axis is None:
        return rays
    axis = np.asarray(axis) / np.linalg.norm(axis)
    u = np.cross(axis, (1., 0., 0.) if abs(axis[0]) < .9 else (0., 1., 0.))
    u /= np.linalg.norm(u)
    return np.vstack((axis, rays @ np.array([u, np.cross(axis, u), axis])))


def nearest(trace, origins, rays, reach, ignore=()):
    nearest_hit = None
    for p in origins:
        for direction in rays:
            near = RAY_EPS
            while near < reach:
                hit = trace(p, direction, near, reach)
                if hit is None:
                    break
                distance, name = hit
                if name not in ignore:
                    if nearest_hit is None or distance < nearest_hit[0]:
                        nearest_hit = distance, name, np.asarray(p) + np.asarray(direction) * distance
                    break
                near = max(near, distance) + max(RAY_EPS, distance*1.e-5)
    return nearest_hit


def hidden_panel(light, samples, trace):
    """Evaluate the backend's spot array at its nearest sampled receiver, assuming white diffuse."""
    spots = area_light_spots(light, samples=samples)
    if not spots:
        return None, 0.
    origins = np.unique([s['position'] for s in spots], axis=0)
    axis = np.asarray(spots[0]['direction'])
    rays = directions(axis, spots[0]['outer_deg'], max(1, 256 // len(origins)))
    hit = nearest(trace, origins, rays, spots[0]['range'])
    if hit is None:
        return None, None
    nit = 0.
    for spot in spots:
        delta = hit[2] - spot['position']
        distance = max(RAY_EPS, np.linalg.norm(delta))
        cosine = np.dot(delta, axis) / distance
        inner, outer = (math.cos(math.radians(spot[k])) for k in ('inner_deg', 'outer_deg'))
        falloff = np.clip((cosine - outer) / (inner - outer), 0., 1.)**2
        nit += spot['intensity_cd'] * falloff / (math.pi * distance**2)
    return hit, nit


def contains(vertices, faces, point):
    """Inside a closed triangle surface by its signed solid angle (either winding)."""
    a, b, c = (vertices[faces] - point).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.sum(a * np.cross(b, c), axis=1)
    denominator = (la*lb*lc + lc*np.sum(a*b, axis=1) + la*np.sum(b*c, axis=1)
                   + lb*np.sum(c*a, axis=1))
    return abs(np.arctan2(numerator, denominator).sum()) > math.pi


def diagnostic(trace, lights, emissions, exposure, solids=()):
    bounds = [(name, vs.min(axis=0), vs.max(axis=0), vs, faces) for name, vs, faces in solids]

    def enclosed(points, ignore=None):
        return [name for name, lo, hi, vs, faces in bounds if name != ignore
                and any(np.all((lo < p) & (p < hi)) and contains(vs, faces, p) for p in points)]

    gain = 2.**exposure / WHITE_NIT
    rows = []

    def add(source, kind, rgb, hit, inside=()):
        rgb = None if rgb is None else (np.asarray(rgb) * gain).tolist()
        flags = []
        if rgb is not None and max(rgb) > INDIRECT_CHANNEL_LIMIT:
            flags.append('over_range')
        if inside:
            flags.append('embedded')
        if hit and hit[0] < CLOSE_M:
            flags.append('close')
        rows.append(dict(source=source, type=kind, peak_rgb=rgb, flags=flags,
                         distance_m=hit[0] if hit else None, receiver=hit[1] if hit else None,
                         embedded_in=list(inside)))

    hidden = sum(light['type'] == 'area' and not light.get('camera_visible', True) and light['intensity_lm'] > 0.
                 for _, light in lights)
    panel_index = 0
    for name, light in lights:
        kind, color = light['type'], np.asarray(light['color'])
        hit, inside = None, ()
        if kind == 'directional':
            nit = light['intensity_lux'] / math.pi
        else:
            point = np.asarray(light['position'])
            if kind == 'area':
                verts, _, _, luminance = area_light_mesh(light)
                axis = -np.asarray(quaternion_matrix(light['quaternion']))[:, 2]
                origins = [(point + v)*.5 for v in np.asarray(verts)[::max(1, (len(verts)-1)//4)]]
                inside = enclosed(origins)
                if light.get('camera_visible', True):
                    ignore = (f'area_light_{panel_index}', f'area_light_back_{panel_index}')
                    panel_index += 1
                    hit = nearest(trace, origins, directions(axis, 90.), 1000., ignore)
                    nit = luminance
                else:
                    hit, nit = hidden_panel(light, hidden_panel_samples(max(1, hidden)), trace)
            else:
                inside = enclosed([point])
                rays = directions()
                if kind == 'spot':
                    axis = np.asarray(light['direction']) / np.linalg.norm(light['direction'])
                    core = rays[rays @ axis >= math.cos(math.radians(light['inner_deg']))]
                    rays = core if len(core) else [axis]
                hit = nearest(trace, [point], rays, light['range'])
                nit = light['intensity_cd'] / (math.pi*max(RAY_EPS, hit[0])**2) if hit else None
        add(name, kind, color * nit if nit is not None else None, hit, inside)

    for label, rgb, origins in emissions:
        hit = nearest(trace, origins, directions(), 1000., (label,))
        add(label, 'emissive_mesh', rgb, hit, enclosed(origins, label))
    return dict(exposure_ev=exposure, per_channel_limit=INDIRECT_CHANNEL_LIMIT, lights=rows)
