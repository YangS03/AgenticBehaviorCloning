"""Locate bidirectional COL-02 witnesses and estimate affected surface area per feature."""
import json
import re

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh

from ars.agent_workflows_verified.checks.model import (
    geom_world_mesh, is_collision, is_visual, sample_geoms)
from ars.agent_workflows_verified.checks.mj import _exposed_samples


FEATURES = ('hidden interior face','interior face exposed when opened','thin panel or shell',
            'handle or knob','woven or perforated surface','small detail','other')


def exterior(points, pitch):
    origin = points.min(axis=0)-5*pitch
    cells = np.floor((points-origin)/pitch).astype(int)
    shape = cells.max(axis=0)+6
    occupied = np.zeros(shape,dtype=bool)
    occupied[tuple(cells.T)] = True
    occupied = ndimage.binary_closing(occupied)
    air = ~ndimage.binary_fill_holes(occupied)
    def reachable(x):
        ijk = np.floor((x-origin)/pitch).astype(int).clip(0,shape-1)
        return air[tuple(ijk.T)]
    return reachable


def visual_samples(model, data, geoms):
    pts, normals, labels, area = [], [], [], []
    for g in geoms:
        mesh = trimesh.Trimesh(*geom_world_mesh(model,data,g),process=False)
        count = max(8,int(np.ceil(mesh.area/.002**2)))
        p, face = trimesh.sample.sample_surface(mesh,count,seed=g)
        merged=mesh.copy()
        merged.merge_vertices()
        groups=trimesh.graph.connected_components(merged.face_adjacency,nodes=np.arange(len(mesh.faces)))
        feature=np.full(len(mesh.faces),6,np.uint8)
        for faces in groups:
            v=merged.vertices[np.unique(merged.faces[faces])]
            if len(v)<3:continue
            axes=np.linalg.svd((v-v.mean(axis=0)).T@(v-v.mean(axis=0)))[0]
            size=np.sort(np.ptp(v@axes,axis=0))
            if size[-1]<=.012:feature[faces]=5
            elif size[0]<=min(.035,.22*size[1]):feature[faces]=2
        pts.append(p);normals.append(mesh.face_normals[face]);labels.append(feature[face])
        area.append(np.full(count,mesh.area/count))
    return tuple(np.concatenate(seq) for seq in (pts,normals,labels,area))


def perforated(points):
    """Tag the strips beside resolved openings in the six half-body projections."""
    low=points.min(axis=0);span=np.ptp(points,axis=0)
    pitch=max(.002,span.max()/250)
    cells=((points-low)/pitch).astype(int)+2
    result=np.zeros(len(points),bool)
    for axis in range(3):
        axes=[i for i in range(3) if i!=axis]
        for half in (points[:,axis]<low[axis]+span[axis]/2,points[:,axis]>=low[axis]+span[axis]/2):
            uv=cells[half][:,axes]
            if not len(uv):continue
            field=np.zeros(cells[:,axes].max(axis=0)+3,bool)
            field[tuple(uv.T)]=True
            field=ndimage.binary_closing(field)
            holes,_=ndimage.label(ndimage.binary_fill_holes(field)&~field)
            counts=np.bincount(holes.ravel())
            good=np.flatnonzero((counts>=4)&(counts<field.size*.04))
            good=good[good!=0]
            if len(good)<2:continue
            radius=max(2,np.sqrt(np.median(counts[good])))
            near=ndimage.distance_transform_edt(~np.isin(holes,good))<=radius
            result[half]|=near[tuple(uv.T)]
    return result


def analyse(folder, asset_name='', previous=None):
    source=json.loads((folder/'processing.json').read_text())
    m=mujoco.MjModel.from_xml_path(str(folder/'asset/model.xml'))
    closed=mujoco.MjData(m);mujoco.mj_kinematics(m,closed)
    opened=mujoco.MjData(m)
    for j in range(m.njnt):
        if m.jnt_limited[j]:
            adr=m.jnt_qposadr[j]
            limits=m.jnt_range[j]
            opened.qpos[adr]=limits[np.argmax(abs(limits-closed.qpos[adr]))]
    mujoco.mj_kinematics(m,opened)
    groups={}
    for b in range(1,m.nbody):
        name=m.body(b).name
        geo=np.flatnonzero(m.geom_bodyid==b)
        vs=[g for g in geo if is_visual(m,g)]
        if vs:groups[name]=(b,visual_samples(m,closed,vs),[g for g in geo if is_collision(m,g)])
    def moved(x,b):
        return (x-closed.xpos[b])@closed.xmat[b].reshape(3,3)@opened.xmat[b].reshape(3,3).T+opened.xpos[b]
    furniture=any(re.search('drawer|door',p['path'],re.I) for p in source['parts'].values())
    if furniture:
        points=np.concatenate([v[0] for b,v,cs in groups.values()])
        pitch=max(.004,np.ptp(points,axis=0).max()/220)
        closed_air=exterior(points,pitch)
        open_air=exterior(np.concatenate([moved(v[0],b) for b,v,cs in groups.values()]),pitch)
        del points
    areas=np.zeros(len(FEATURES))
    worst=None
    max_visible=0.
    original_points={}
    for name,(b,(pv,norm,labels,weights),cs) in groups.items():
        path=source['parts'][name]['path'].lower()
        if re.search('handle|knob',path):labels[:]=3
        elif 'basket' in asset_name.lower():labels[perforated(pv)]=4
        if furniture:
            probe=pv+norm*(2*pitch)
            enclosed=~closed_air(probe)
            labels[enclosed]=np.where(open_air(moved(probe[enclosed],b)),1,0)
        pc=_exposed_samples(m,closed,cs,cs,.00001)
        # Retrieve weights for the exact surviving collision samples.
        raw,_,owners=sample_geoms(m,closed,sorted(cs),.002)
        by_geom=np.zeros(m.ngeom)
        for g in cs:
            by_geom[g]=trimesh.Trimesh(*geom_world_mesh(m,closed,g),process=False).area/(owners==g).sum()
        # Exposure filtering preserves original sample order.
        raw3=np.ascontiguousarray(raw).view('V24').ravel()
        pc3=np.ascontiguousarray(pc).view('V24').ravel()
        if len(pc)==len(raw):cw=by_geom[owners]
        else:
            order=np.argsort(raw3)
            cw=by_geom[owners[order[np.searchsorted(raw3[order],pc3)]]]
        for direction,src,target,w in [('visual_to_collision',pv,pc,weights),('collision_to_visual',pc,pv,cw)]:
            tree=cKDTree(target)
            for start in range(0,len(src),32768):
                x=src[start:start+32768]
                dist,near=tree.query(x)
                ix=np.flatnonzero(dist>.005)
                if not len(ix):continue
                tag=labels[start+ix] if direction=='visual_to_collision' else labels[near[ix]].copy()
                if direction=='collision_to_visual' and furniture:
                    tag[(tag==0)&closed_air(x[ix])]=6
                areas+=np.bincount(tag,weights=w[start+ix],minlength=len(FEATURES))
                remaining=dist[ix[tag!=0]]
                if len(remaining):max_visible=max(max_visible,float(remaining.max()))
                j=dist[ix].argmax(); i=ix[j]
                row=dict(worst_col02_mm=float(dist[i]*1000),blocking_body=name,direction=direction,
                         witness_part_m=((x[i]-closed.xpos[b])@closed.xmat[b].reshape(3,3)).tolist(),
                         feature=FEATURES[tag[j]])
                if worst is None or row['worst_col02_mm']>worst['worst_col02_mm']:worst=row
            if previous and name in previous:
                saved=previous[name][direction]
                x=np.array(saved['source_xyz_m'])
                vi=cKDTree(pv).query(x if direction=='visual_to_collision' else saved['nearest_xyz_m'])[1]
                t=labels[vi]
                if direction=='collision_to_visual' and furniture and t==0 and closed_air(x):t=6
                original_points.setdefault(name,{})[direction]=dict(feature=FEATURES[t],distance_mm=1000*saved['metres'])
    return dict(deviation=worst,over_limit_m2=dict(zip(FEATURES,areas.tolist())),
                under_5mm_without_hidden=max_visible<=.005,nonhidden_over_limit_max_mm=1000*max_visible,
                original_witness_labels=original_points)

