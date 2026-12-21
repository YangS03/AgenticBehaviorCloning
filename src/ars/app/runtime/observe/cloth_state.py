"""Cloth geometry readings and host Goal values from one owner-held state."""
import numpy as np
from ars.base.tasks.particle_goals import particle_points, particle_value
from ars.base.tasks.definition import Goal
from ars.world.physics.probes.cloth.intersection import cloth_hull_intersections
from ars.world.physics.probes.cloth.observation import contact_measurement, rest_geometry


def projected_area(points, triangles, cell):
    """Union raster at cell-centres in world XY; cell is reported with the reading."""
    xy = points[:,:2]
    origin = xy.min(axis=0)
    occupied = set()
    for face in triangles:
        a,b,c = xy[face]
        lo = np.floor((np.minimum(np.minimum(a,b),c)-origin)/cell).astype(int)
        hi = np.ceil((np.maximum(np.maximum(a,b),c)-origin)/cell).astype(int)
        ix,iy = np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
        index = np.column_stack((ix.ravel(),iy.ravel()))
        p = origin+(index+.5)*cell
        cross = lambda u,v: u[...,0]*v[...,1]-u[...,1]*v[...,0]
        sign = cross(b-a,c-a)
        if abs(sign)<1e-16:continue
        inside = (cross(b-a,p-a)*sign>=0)&(cross(c-b,p-b)*sign>=0)&(cross(a-c,p-c)*sign>=0)
        occupied.update(map(tuple,index[inside]))
    return len(occupied)*cell*cell


def cloth_state(execution, name, sets, leaves):
    from ars.base.contracts.physics.effects import effect
    uipc = effect(execution, 'cloth_uipc')
    uipc_cloths = getattr(getattr(execution.config, 'cloth_uipc', None), 'cloths', ()) or ()
    cloth = next((c for c in execution.config.cloths if c.name==name), None)
    is_uipc = False
    if cloth is None:
        cloth = next((c for c in uipc_cloths if c.name==name), None)
        is_uipc = cloth is not None
    films = getattr(uipc, 'films', None) if uipc is not None else None
    if cloth is None and films is not None and name in {*films.film_by_name, *(s.name for s in films.softs)}:
        # Adhered film or soft substrate: geometry plus the film's peel state (no cloth coverage/stretch readout).
        snapshot = execution.snapshot()
        points = uipc.cloth_positions(name)
        out = dict(centroid=points.mean(axis=0).tolist(),
                   bbox=dict(min=points.min(axis=0).tolist(), max=points.max(axis=0).tolist()),
                   height=dict(min=float(points[:,2].min()), mean=float(points[:,2].mean()), max=float(points[:,2].max())),
                   step=snapshot['step'], time_s=snapshot['time_s'], solver=dict(backend='uipc'))
        if name in snapshot.get('film_state', {}):
            out['film_state'] = snapshot['film_state'][name]
        return out
    if cloth is None:raise ValueError(f'unknown cloth: {name}')
    snapshot = execution.snapshot()
    psnap = snapshot
    if is_uipc and not any(s['name'] == name for s in snapshot.get('particle_spans', ())):
        psnap = {**snapshot, **uipc.snapshot_particles()}
    span = next(s for s in psnap['particle_spans'] if s['name']==name)
    start,end = span['start'],span['end']
    all_points = np.asarray(psnap['particle_q'],dtype=np.float64)
    points = all_points[start:end]
    if is_uipc:
        faces, rest = uipc.rest_geometry(name)
        contacts = uipc.contact_rows()
        penetration, count, excess = 0., len(contacts), 0.
        solver_info = dict(backend='uipc', tolerance=uipc.config.tolerance, contact_rows=count)
    else:
        faces, rest = rest_geometry(execution,start,end)
        contacts, penetration, count, excess = contact_measurement(execution,start,end,all_points)
        solver_info = dict(backend='fba', contact_rows=count)
    edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    lengths = lambda q: np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)
    stretch = float(np.maximum(0.,lengths(points)/lengths(rest)-1).max())
    cell = min(.005, min(cloth.size[i]/cloth.cells[i] for i in range(2))/2) if getattr(cloth, "cells", None) else .0025
    solver_info['coverage_cell_m'] = cell
    rest_area = np.linalg.norm(np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),axis=1).sum()/2
    from ars.base.tasks.definition import SHEET_KINDS
    from ars.base.tasks.measures import measure
    values = []
    for raw in leaves:
        goal = Goal.parse(raw)
        if goal.kind in SHEET_KINDS and is_uipc:
            goal.bind(execution.config)
            values.append(dict(value=measure(goal, snapshot, {})))
        elif goal.kind in {'particle_set_axis','particle_set_distance'}:
            goal.bind(execution.config)
            values.append(dict(value=particle_value(goal,psnap)))
        else:
            raise ValueError('cloth state leaves support particle_set_axis, particle_set_distance, and (for cloth_uipc) sheet leaves')
    selected = {selection:np.asarray(particle_points(psnap,name+'/'+selection)).mean(axis=0).tolist() for selection in sets}
    out = dict(centroid=points.mean(axis=0).tolist(),bbox=dict(min=points.min(axis=0).tolist(),max=points.max(axis=0).tolist()),
               coverage=projected_area(points,faces,cell)/rest_area, max_stretch=stretch,
               height=dict(min=float(points[:,2].min()),mean=float(points[:,2].mean()),max=float(points[:,2].max())),
               particle_surface_excess_m=excess,
               cloth_faces_penetrating_rigid_hulls=cloth_hull_intersections(execution,all_points,faces+start,np.asarray(snapshot['body_q'])),
               sets=selected,contacts=contacts,leaves=values,particle_penetration_m=penetration,
               step=snapshot['step'],time_s=snapshot['time_s'],solver=solver_info)
    sheet = (snapshot.get('cloth_uipc') or {}).get('sheets', {}).get(name) if is_uipc else None
    if sheet is not None:
        for k in ('creases', 'layer_count', 'layer_count_max', 'flatness_m', 'panel_flatness_m',
                  'plane_rms_m', 'outline_extents_m', 'outline_rectangularity'):
            if k in sheet:
                out[k] = sheet[k]
    return out
