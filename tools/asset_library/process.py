"""Convert one asset into a GLB and an ARS scene-object MJCF directory."""
import argparse
import shutil
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
from ars.world.assets.limits import MAX_COLLIDERS
from ars.base.process.blender import blender_threads
from ars.world.assets.build.gltf_import import import_asset
from ars.base.contracts import world_frame
from textures import normalize, fit_pack_png, dedup_pack_textures
from materials import review,glb_materials

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'assets'))
from convex_decompose import decompose_parts, report as collision_report
from ars.world.assets.collision.convex import components

USD = {'.usd','.usdz','.usda','.usdc'}


def rigid_owner(stage, target):
    from pxr import UsdPhysics
    if not target: return ''
    prim = stage.GetPrimAtPath(target)
    while prim and not prim.IsPseudoRoot():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(prim.GetPath())
        prim = prim.GetParent()
    return target


def usd_filtered_bodies(stage, joints):
    """Resolve collider filtering to the body pairs our convex packs can represent."""
    from itertools import combinations, product
    from pxr import UsdPhysics

    bodies = {j[k] for j in joints for k in ('parent', 'child') if j[k]}
    colliders = {body: [] for body in bodies}
    filtered = set()
    groups = []
    for prim in stage.Traverse():
        path = prim.GetPath()
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            owner = rigid_owner(stage, str(path))
            if owner in colliders:
                colliders[owner].append(path)
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetForwardedTargets():
                filtered.add((path, target))
        if prim.IsA(UsdPhysics.CollisionGroup):
            group = UsdPhysics.CollisionGroup(prim)
            groups.append((group, group.GetCollidersCollectionAPI().ComputeMembershipQuery()))
    if not filtered and not groups:
        return []
    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    membership = {p: [g for g, q in groups if q.IsPathIncluded(p)] for paths in colliders.values() for p in paths}

    def disabled(a, b):
        return (any((a.HasPrefix(x) and b.HasPrefix(y)) or (b.HasPrefix(x) and a.HasPrefix(y))
                    for x, y in filtered) or
                any(not table.IsCollisionEnabled(x, y) for x in membership[a] for y in membership[b]))

    joint_exclusions = {tuple(sorted((j['parent'], j['child']))) for j in joints
                       if j.get('collision_enabled') is False}
    excluded = []
    for a, b in combinations(sorted(bodies), 2):
        if (a, b) in joint_exclusions:
            continue
        flags = {disabled(x, y) for x, y in product(colliders[a], colliders[b])}
        if flags == {True}:
            excluded.append((a, b))
        elif len(flags) == 2:
            raise ValueError(f'USD filters only some colliders between {a} and {b}; body-level hulls cannot preserve this filter')
    return excluded


def usd_graph(stage):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    scale = UsdGeom.GetStageMetersPerUnit(stage) / world_frame.METRES_PER_UNIT
    up = str(UsdGeom.GetStageUpAxis(stage))
    unit = {'X': Gf.Vec3d.XAxis(), 'Y': Gf.Vec3d.YAxis(), 'Z': Gf.Vec3d.ZAxis()}
    rotation = Gf.Rotation(unit[up], unit[world_frame.UP_AXIS])
    cache = UsdGeom.XformCache()
    joints = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint): continue
        joint = UsdPhysics.Joint(p)
        if not joint.GetJointEnabledAttr().Get(): continue
        body = [r.GetTargets() for r in (joint.GetBody0Rel(),joint.GetBody1Rel())]
        if not body[1]:
            raise ValueError(f'{p.GetPath()}: missing child body')
        parent = str(body[0][0]) if body[0] else ''
        child = str(body[1][0])
        # A joint may target a collider below its rigid body. Its local frame
        # still belongs to the relationship target.
        row = dict(parent=rigid_owner(stage,parent),child=rigid_owner(stage,child),path=str(p.GetPath()),type='fixed')
        row['collision_enabled'] = bool(joint.GetCollisionEnabledAttr().Get())
        frames=[]
        for side,target in enumerate((parent,child)):
            transform=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(target)) if target else Gf.Matrix4d(1)
            pos=(joint.GetLocalPos0Attr() if side==0 else joint.GetLocalPos1Attr()).Get()
            quat=(joint.GetLocalRot0Attr() if side==0 else joint.GetLocalRot1Attr()).Get()
            basis=[list(rotation.TransformDir(transform.TransformDir(Gf.Rotation(quat).TransformDir(v))).GetNormalized()) for v in unit.values()]
            frames.append(dict(position_m=list(rotation.TransformDir(transform.Transform(Gf.Vec3d(pos)))*scale),basis_xyz=basis,
                               local_position=list(pos),local_quaternion_wxyz=[quat.GetReal(),*quat.GetImaginary()]))
        row['frames']=frames
        row['anchor_separation_m']=math.dist(frames[0]['position_m'],frames[1]['position_m'])
        if not p.IsA(UsdPhysics.FixedJoint):
            if p.IsA(UsdPhysics.RevoluteJoint): joint,kind = UsdPhysics.RevoluteJoint(p),'hinge'
            elif p.IsA(UsdPhysics.PrismaticJoint): joint,kind = UsdPhysics.PrismaticJoint(p),'slide'
            else: raise ValueError(f'{p.GetPath()}: unsupported joint {p.GetTypeName()}')
            m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))
            axis = unit[str(joint.GetAxisAttr().Get())]
            direction = m.TransformDir(Gf.Rotation(joint.GetLocalRot1Attr().Get()).TransformDir(axis))
            axis = rotation.TransformDir(direction).GetNormalized()
            anchor = rotation.TransformDir(m.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))) * scale
            low,high = joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()
            # Some exporters use the multiple-apply USD limit schema.
            dof = ('rot' if kind=='hinge' else 'trans')+str(joint.GetAxisAttr().Get())
            limit = UsdPhysics.LimitAPI(p,dof) if p.HasAPI(UsdPhysics.LimitAPI,dof) else None
            if limit:
                if not joint.GetLowerLimitAttr().HasAuthoredValueOpinion() and limit.GetLowAttr().HasAuthoredValueOpinion():
                    low=limit.GetLowAttr().Get()
                if not joint.GetUpperLimitAttr().HasAuthoredValueOpinion() and limit.GetHighAttr().HasAuthoredValueOpinion():
                    high=limit.GetHighAttr().Get()
            factor = math.pi/180 if kind=='hinge' else scale
            if low==-math.inf and high==math.inf:
                bounds=None
                row['limit_status']='no finite USD joint limits'
            elif math.isfinite(low) and math.isfinite(high):
                bounds=[low*factor,high*factor]
            else:
                raise ValueError(f'{p.GetPath()}: one-sided joint limit')
            row.update(type=kind,axis=list(axis),pos=list(anchor),range=bounds)
        joints.append(row)
    return joints, dict(up_axis=up,metres_per_unit=scale)


def convert(src, out, blender, mask='', timeout=None):
    args = [blender, *blender_threads(),'-b','--factory-startup','-noaudio','--disable-autoexec','--python-exit-code','1',
            '--python',str(HERE/'blender_import.py'),'--',str(src),str(out),mask]
    with out.with_suffix('.log').open('w') as log:
        subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    return normalize(out)


def numbers(values):
    return ' '.join(format(v,'.12g') for v in values)


# Colliding geoms may overlap up to 1 mm at rest. Smaller overlaps are recorded, not rejected.
REST_PENETRATION_LIMIT_M = 1e-3

# Asset-library COL-02 uses max(5 mm, 2% of bounding-box diagonal), allowing a
# collision-vs-visual error of max(5 mm, 2% of the object's bounding-box diagonal); the two meet at a 25 cm
# diagonal. Robot packs and the real2sim rubric keep their absolute COL-02 limit in rubric/thresholds.json.
COL02_MIN_LIMIT_M = .005
COL02_DIAGONAL_FRACTION = .02


def col02_limit(bounds):
    """COL-02 limit in metres for an object whose parts span the given [min, max] corner rows."""
    diagonal = float(np.linalg.norm(np.ptp(np.asarray(bounds),axis=0)))
    return max(COL02_MIN_LIMIT_M, COL02_DIAGONAL_FRACTION*diagonal)


def rest_pairs(model):
    """Geom pairs MuJoCo's collision driver can collide (mj_collision filters, engine_collision_driver.c).

    MuJoCo has no per-pair query in its API, so this mirrors its filters: same weld body, parent/child welds
    (filterparent, unless disabled or one side is the world), body excludes and contype/conaffinity. Explicit
    <pair> entries bypass those filters."""
    flags = mujoco.mjtDisableBit
    if model.opt.disableflags & (flags.mjDSBL_CONSTRAINT | flags.mjDSBL_CONTACT):
        return
    explicit = {tuple(sorted(p)) for p in zip(model.pair_geom1.tolist(), model.pair_geom2.tolist())}
    yield from sorted(explicit)
    excluded = set(model.exclude_signature.tolist())
    filterparent = not model.opt.disableflags & flags.mjDSBL_FILTERPARENT
    weld = model.body_weldid
    weld_parent = weld[model.body_parentid[weld]]
    contype, conaffinity = model.geom_contype, model.geom_conaffinity
    collision = np.flatnonzero(contype | conaffinity)
    for i, a in enumerate(collision):
        for b in collision[i+1:]:
            if not (contype[a] & conaffinity[b] or contype[b] & conaffinity[a]) or (a, b) in explicit:
                continue
            first, second = sorted((int(model.geom_bodyid[a]), int(model.geom_bodyid[b])))
            w1, w2 = weld[first], weld[second]
            if w1 == w2 or (first << 16 | second) in excluded:
                continue
            if filterparent and w1 and w2 and (w1 == weld_parent[second] or w2 == weld_parent[first]):
                continue
            yield a, b


def validate(entry):
    model = mujoco.MjModel.from_xml_path(str(entry))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    collision = [i for i in range(model.ngeom) if model.geom_contype[i]]
    deepest = (0., None)
    for a,b in rest_pairs(model):
        distance = mujoco.mj_geomDistance(model,data,a,b,.001,None)
        if distance < deepest[0]:
            deepest = (distance, f'{model.geom(a).name}/{model.geom(b).name}')
    if -deepest[0] > REST_PENETRATION_LIMIT_M:
        raise ValueError(f'rest penetration {deepest[1]}: {deepest[0]} m')
    sweeps=[]
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_SLIDE),int(mujoco.mjtJoint.mjJNT_HINGE)): continue
        q = model.jnt_qposadr[j]
        before = data.xmat.copy(), data.xpos.copy()
        moved = False
        bounds=model.jnt_range[j].tolist() if model.jnt_limited[j] else None
        interval=bounds or ([-math.pi,math.pi] if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE else [-.01,.01])
        for v in np.linspace(*interval,9):
            data.qpos[q] = v
            mujoco.mj_forward(model,data)
            if not np.isfinite(data.xpos).all(): raise ValueError('Nonfinite body position')
            moved |= not (np.allclose(before[0],data.xmat) and np.allclose(before[1],data.xpos))
        if not moved: raise ValueError(f'Joint {j} does not move')
        sweeps.append(dict(name=model.joint(j).name,range=bounds,test_interval=interval,samples=9))
        mujoco.mj_resetData(model,data)
        mujoco.mj_forward(model,data)
    mujoco.mj_step(model,data)
    friction=np.unique(model.geom_friction[collision],axis=0)
    return dict(friction=friction[0].tolist() if len(friction)==1 else None,bodies=model.nbody-1,joints=model.njnt,sweeps=sweeps,rest_penetration_limit_m=REST_PENETRATION_LIMIT_M,
                rest_penetration_m=-deepest[0],rest_penetration_pair=deepest[1],mass_kg=float(model.body_mass.sum()),step_s=data.time)


def shell_hull(mesh):
    points = mesh.vertices
    center = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points-center, full_matrices=False)
    if singular[-1] < 1e-8:
        offset = axes[-1] * .00005
        points = np.vstack((points+offset, points-offset))
    return trimesh.convex.convex_hull(points)


def nearby_distance(mesh, points):
    # Candidate selection only. Distances to these triangles upper-bound the
    # nearest-surface distance. The independent robot check evaluates the result.
    from scipy.spatial import cKDTree
    triangles = mesh.triangles
    sites = np.concatenate((triangles.mean(axis=1), *triangles.transpose(1,0,2)))
    k = min(16,len(sites))
    indices = cKDTree(sites).query(points,k=k)[1] % len(triangles)
    query = np.repeat(points,k,axis=0)
    nearest = trimesh.triangles.closest_point(triangles[indices.ravel()],query)
    return np.linalg.norm(nearest-query,axis=1).reshape(len(points),k).min(axis=1)


def fit_region(mesh):
    """Use a small deterministic diagnostic sample to choose cuts. Acceptance uses MJCF."""
    hull = shell_hull(mesh)
    visual, _ = trimesh.sample.sample_surface(mesh, 192, seed=0)
    contact, _ = trimesh.sample.sample_surface(hull, 192, seed=1)
    # Hull vertices already lie on the visual. Sample hull face interiors to detect bridges.
    added = nearby_distance(mesh,contact)
    visual = np.vstack((visual, mesh.vertices[::max(1,len(mesh.vertices)//192)]))
    missing = nearby_distance(hull,visual)
    return (max(float(added.max()), float(missing.max())), mesh, hull)


def split_region(mesh):
    # Separate loose panels before cutting a connected shell. A spatial partition
    # keeps dense collections of screws or disconnected triangles within budget.
    groups = list(mesh.split(only_watertight=False, repair=False))
    if len(groups) > 1:
        centers = np.array([part.bounds.mean(axis=0) for part in groups])
        axis = np.ptp(centers,axis=0).argmax()
        groups = [groups[i] for i in np.argsort(centers[:,axis],kind='stable')]
        split = np.argmin(np.abs(np.cumsum([g.area for g in groups])[:-1] - mesh.area/2))+1
        return [trimesh.util.concatenate(half) for half in (groups[:split],groups[split:])]
    # Open cuts preserve the original shell triangles. The hull supplies the cap.
    axis = np.eye(3)[mesh.extents.argmax()]
    origin = mesh.bounds.mean(axis=0)
    halves = []
    for sign in (1,-1):
        vertices, faces, _ = trimesh.intersections.slice_faces_plane(
            mesh.vertices,mesh.faces,plane_origin=origin,plane_normal=sign*axis)
        halves.append(trimesh.Trimesh(vertices,faces,process=True))
    return halves


def fit_residual(surface, budget):
    groups = list(surface.split(only_watertight=False,repair=False))
    if len(groups) > budget:
        return adaptive_parts(surface, budget)[0]
    pieces = []
    for i, part in enumerate(sorted(groups,key=lambda g:-g.area)):
        available = budget-len(pieces)-(len(groups)-i-1)
        if part.is_convex or available == 1:
            pieces.append(shell_hull(part))
        else:
            pieces.extend(adaptive_parts(part,available)[0])
    return pieces


def adaptive_parts(mesh, budget):
    regions = [fit_region(mesh)]
    while len(regions) < budget:
        index = max(range(len(regions)), key=lambda i: regions[i][0])
        error, region, _ = regions[index]
        if error <= .0025:
            break
        halves = split_region(region)
        if any(not len(part.faces) for part in halves):
            break
        regions[index:index+1] = [fit_region(part) for part in halves]
    pieces = [item[2] for item in regions]
    return pieces, dict(pieces=len(pieces), construction_deviation_m=max(item[0] for item in regions))


def shell_regions(mesh, budget):
    """Group neighbouring surface triangles by normal for hollow or open parts."""
    from scipy.spatial import cKDTree
    # Equal angular sectors keep the cap and wall of a vessel in different pieces.
    directions = trimesh.creation.icosphere(subdivisions=1).vertices
    labels = cKDTree(directions).query(mesh.face_normals)[1]
    adjacency = mesh.face_adjacency
    adjacent = adjacency[labels[adjacency[:,0]] == labels[adjacency[:,1]]]
    clusters = trimesh.graph.connected_components(adjacent,nodes=np.arange(len(mesh.faces)))
    groups = [mesh.submesh([ids],append=True,repair=False) for ids in clusters]
    groups.sort(key=lambda group: -group.area)
    # Attach small isolated patches to the nearest large patch while retaining every triangle.
    if len(groups)>budget:
        main = [[part] for part in groups[:budget]]
        centers = cKDTree([g[0].centroid for g in main])
        for part, index in zip(groups[budget:],centers.query([g.centroid for g in groups[budget:]])[1]):
            main[index].append(part)
        groups = [trimesh.util.concatenate(parts) for parts in main]
    return [shell_hull(group) for group in groups]


def facet_panels(mesh,budget):
    """Fit convex contact patches to large connected flat faces of a shell."""
    facets=list(mesh.facets)
    used=np.zeros(len(mesh.faces),dtype=bool)
    for faces in facets: used[faces]=True
    facets.extend([np.array([i]) for i in np.flatnonzero(~used)])
    facets.sort(key=lambda ids:-mesh.area_faces[ids].sum())
    patches=[]
    for ids in facets:
        area=mesh.area_faces[ids].sum()
        vertices=mesh.vertices[np.unique(mesh.faces[ids])]
        normal=mesh.face_normals[ids[0]]
        if len(ids)>1:
            from scipy.spatial import ConvexHull
            uv=np.delete(vertices,np.abs(normal).argmax(),axis=1)
            projected=area*np.abs(normal).max()
            if ConvexHull(uv).volume>1.05*projected:
                patches.extend((mesh.area_faces[i],mesh.triangles[i],normal) for i in ids)
                continue
        patches.append((area,vertices,normal))
    patches.sort(key=lambda item:-item[0])
    return [trimesh.convex.convex_hull(np.vstack((points,points-normal*.0001)))
            for _,points,normal in patches[:budget]]


def panel_profiles(surface,budget):
    """Keep solid panels intact. Approximate open rails along their measured profile."""
    pieces=[]
    for group in surface.split(only_watertight=False,repair=False):
        points=group.vertices
        _,_,axes=np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
        span=np.ptp(points@axes.T,axis=0)
        if group.is_watertight or min(span)<.004:
            pieces.append(shell_hull(group))
        elif span[0]>=4*max(span[1:]):
            side=np.flatnonzero(np.abs(group.face_normals@axes[0])<.7)
            if not len(side):return []
            cross=group.face_normals[side]@axes[1:].T
            angle=np.arctan2(cross[:,1],cross[:,0])%(2*np.pi)
            order=np.sort(angle)
            gaps=np.diff(order,append=order[0]+2*np.pi)
            start=order[(gaps.argmax()+1)%len(order)]-1e-8
            angle=(angle-start)%(2*np.pi)
            for faces in (side[angle<=angle.max()/2],side[angle>angle.max()/2]):
                if len(faces):
                    pieces.append(shell_hull(group.submesh([faces],append=True,repair=False)))
        else:
            pieces.extend(facet_panels(group,budget-len(pieces)))
        if len(pieces)>budget:return []
    return pieces


def authored_panels(glb,budget):
    from ars.world.assets.build.gltf_import import _read_gltf, _merge, _UP
    _,materials,_=_read_gltf(glb,[])
    pieces=[]
    for mat in materials:
        for batch in mat['batches']:
            vertices,faces,*_=_merge(dict(mat,batches=[batch]),np.array(_UP['+Y']),1.,[])
            node=trimesh.Trimesh(vertices,faces,process=True)
            node.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=6)
            node.update_faces(node.nondegenerate_faces() & node.unique_faces())
            node.remove_unreferenced_vertices()
            if not len(node.faces):continue
            hull=shell_hull(node)
            if min(node.extents)<.001 or node.is_convex or (node.is_watertight and abs(node.volume)>.98*hull.volume):
                pieces.append(hull)
            else:
                if len(node.faces)>1500 and node.area_faces[np.abs(node.face_normals).max(axis=1)>.985].sum()<.55*node.area:
                    return []
                pieces.extend(facet_panels(node,budget))
    return merge_to_budget(pieces,budget)


def merge_to_budget(pieces,budget):
    """Merge nearby fine hulls by the estimated thickness of the added volume."""
    from scipy.spatial import cKDTree,ConvexHull
    active=dict(enumerate(pieces))
    costs={}
    while len(active)>budget:
        keys=list(active)
        points=np.array([active[k].bounds.mean(axis=0) for k in keys])
        neighbors=cKDTree(points).query(points,k=min(9,len(keys)))[1]
        for i,candidates in enumerate(neighbors):
            for j in candidates:
                if i==j: continue
                pair=tuple(sorted((keys[i],keys[j])))
                if pair in costs:continue
                a,b=(active[k] for k in pair)
                hull=ConvexHull(np.vstack((a.vertices,b.vertices)))
                gap=np.maximum(0,np.maximum(a.bounds[0]-b.bounds[1],b.bounds[0]-a.bounds[1]))
                costs[pair]=max(0,hull.volume-a.volume-b.volume)/hull.area+np.linalg.norm(gap)
        pair=min(costs,key=costs.get)
        a,b=[active.pop(k) for k in pair]
        costs={k:v for k,v in costs.items() if not set(k).intersection(pair)}
        index=max([*active,*pair])+1
        active[index]=trimesh.convex.convex_hull(np.vstack((a.vertices,b.vertices)))
    return list(active.values())


def seed_pieces(folder,name,path,budget):
    data=json.loads((folder/'processing.json').read_text())
    part=data.get('parts',{}).get(name,{})
    if part.get('path')!=path: return []
    entry=folder/'asset/model.xml'
    if entry.exists():
        xml=ET.parse(entry)
        body=xml.find(f".//body[@name='{name}']")
        if body is None:return []
        # A seed stores OBJ coordinates in the body's rest frame.
        if any(key in body.attrib for key in ('pos','quat','euler','axisangle','xyaxes','zaxis')):return []
        meshes={e.get('name'):entry.parent/e.get('file') for e in xml.findall('./asset/mesh')}
        files=[meshes[g.get('mesh')] for g in body.findall("geom[@group='3']")]
    else:
        files=[folder/'asset'/f'{name}_collision{i}.obj' for i in range(part['collision']['pieces'])]
    if not files or not all(f.is_file() for f in files):return []
    return merge_to_budget([trimesh.load(f,force='mesh').convex_hull for f in files],budget)


def write_coacd(vertices, faces, budget, threshold, folder):
    import coacd
    coacd.set_log_level('error')
    parts = coacd.run_coacd(coacd.Mesh(vertices,faces),
            threshold=threshold,max_convex_hull=budget,preprocess_mode='auto',preprocess_resolution=40,
            resolution=1200,mcts_nodes=8,mcts_iterations=35,mcts_max_depth=2,seed=0)
    for i,(v,f) in enumerate(parts):
        np.savez(Path(folder)/f'{i}.npz',vertices=v,faces=f)


def capped_coacd(mesh,budget,threshold):
    from multiprocessing import get_context
    with tempfile.TemporaryDirectory() as folder:
        proc=get_context('spawn').Process(target=write_coacd,
                args=(np.asarray(mesh.vertices),np.asarray(mesh.faces,dtype=np.int32),budget,threshold,folder))
        proc.start()
        proc.join(100)
        if proc.is_alive():
            proc.kill()
            proc.join()
            raise TimeoutError('CoACD exceeded 100 seconds')
        if proc.exitcode: raise ValueError(f'CoACD exited {proc.exitcode}')
        pieces=[]
        for f in sorted(Path(folder).glob('*.npz'),key=lambda p:int(p.stem)):
            with np.load(f,allow_pickle=False) as part:
                pieces.append(trimesh.Trimesh(part['vertices'],part['faces'],process=True).convex_hull)
        return pieces


def replace_pieces(xml,entry,body,pieces,density):
    assets = xml.find('asset')
    for geom in list(body.findall('geom')):
        if geom.get('group')=='3':
            (entry.parent/(geom.get('mesh')+'.obj')).unlink()
            assets.remove(assets.find("mesh[@name='"+geom.get('mesh')+"']"))
            body.remove(geom)
    name = body.get('name')
    for i,piece in enumerate(pieces):
        label=f'{name}_collision{i}'
        piece.export(entry.parent/(label+'.obj'))
        ET.SubElement(assets,'mesh',name=label,file=label+'.obj')
        ET.SubElement(body,'geom',name=label,type='mesh',mesh=label,density=str(density),group='3')
    ET.ElementTree(xml).write(entry,encoding='utf-8')
    mujoco.mj_clearCache(mujoco.mj_getCache())


def clip_contact(piece, normal, level):
    distance=piece.vertices@normal-level
    edges=piece.edges_unique
    a,b=edges[(distance[edges[:,0]]<0)!=(distance[edges[:,1]]<0)].T
    points=np.vstack((piece.vertices[distance<=0],piece.vertices[a]+
                      (distance[a]/(distance[a]-distance[b]))[:,None]*(piece.vertices[b]-piece.vertices[a])))
    if len(points)<4 or np.linalg.matrix_rank(points-points.mean(axis=0))<3:
        return None
    return trimesh.convex.convex_hull(points)


def trim_rest_contacts(entry, repairs):
    """Trim only measured overlapping hulls. The final model repeats COL-02 and rest tests."""
    xml=ET.parse(entry)
    files={m.get('name'):entry.parent/m.get('file') for m in xml.findall('./asset/mesh')}
    for _ in range(8):
        model=mujoco.MjModel.from_xml_path(str(entry))
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        changed=set()
        for a,b in rest_pairs(model):
            if a in changed or b in changed: continue
            segment=np.empty(6)
            distance=mujoco.mj_geomDistance(model,data,a,b,.001,segment)
            if distance>=-1e-5: continue
            direction=segment[:3]-segment[3:]
            length=np.linalg.norm(direction)
            if length<1e-10: continue
            direction/=length
            names=[model.geom(g).name for g in (a,b)]
            # Generated bodies share the authored world coordinates at qpos0.
            pieces=[trimesh.load(files[name],force='mesh') for name in names]
            lo,hi=[np.array([min(p.vertices@direction),max(p.vertices@direction)]) for p in pieces]
            if hi[1]-lo[0]<lo[1]-hi[0]:
                direction=-direction
            high=max(pieces[0].vertices@direction)
            low=min(pieces[1].vertices@direction)
            if not 0<high-low<.010: continue
            middle=(high+low)/2
            clipped=[clip_contact(pieces[0],direction,middle-.00001),
                     clip_contact(pieces[1],-direction,-middle-.00001)]
            if any(p is None for p in clipped): continue
            for name,piece in zip(names,clipped):
                piece.export(files[name])
            changed.update((a,b))
            repairs.append(dict(pair=names,distance_m=distance,trim_each_m=(high-low)/2+.00001))
        if not changed: break
        mujoco.mj_clearCache(mujoco.mj_getCache())


def coverage_bound(model,data,collision,visual,probe):
    """Witnesses on both sides. Hidden collider faces can only reduce the first bound."""
    from scipy.spatial import cKDTree
    from ars.agent_workflows_verified.checks.model import inside_geom,sample_geoms
    pc,normals,owners=sample_geoms(model,data,collision,.002)
    if not len(pc) or not len(visual): return 0.
    sample=visual[::max(1,len(visual)//1024)]
    gap=cKDTree(pc).query(sample)[0].max()
    step=max(1,len(pc)//1024)
    points=pc[::step]
    outside=points+normals[::step]*probe
    keep=np.ones(len(points),dtype=bool)
    for g in collision:
        near=np.flatnonzero(keep & (owners[::step]!=g) &
                 (np.max(np.abs(outside-data.geom_xpos[g]),axis=1)<=model.geom_rbound[g]))
        if len(near): keep[near]=~inside_geom(model,data,g,outside[near])
    if keep.any(): gap=max(gap,cKDTree(visual).query(points[keep])[0].max())
    return float(gap)


def measure_coverage(entry, limit, only=None, screen=False):
    # Same per-body visual/exposed-collider comparison as robot collision_coverage.
    from ars.agent_workflows_verified.checks.model import is_visual, is_collision, sample_geoms
    from ars.agent_workflows_verified.checks.mj import _exposed_samples, _surface_deviation
    model = mujoco.MjModel.from_xml_path(str(entry))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rubric = HERE.parents[1]/'src/ars/agent_workflows_verified/rubric/thresholds.json'
    probe = json.loads(rubric.read_text())['COL-02']['surface_probe_m']
    result = {}
    for b in range(1,model.nbody):
        if only is not None and model.body(b).name != only: continue
        geoms = np.flatnonzero(model.geom_bodyid == b)
        visible = [g for g in geoms if is_visual(model,g)]
        collision = [g for g in geoms if is_collision(model,g)]
        if not visible:
            continue
        pv = sample_geoms(model,data,visible,.002)[0]
        error=coverage_bound(model,data,collision,pv,probe) if screen else None
        lower_bound=screen and error>limit
        if not lower_bound:
            pc=_exposed_samples(model,data,collision,collision,probe)
            error=_surface_deviation(pv,pc) if len(pv) and len(pc) else None
        result[model.body(b).name] = dict(deviation_m=error,lower_bound=lower_bound,pieces=len(collision),
                    passed=error is not None and error <= limit)
    return result


def collision_parts(surface,threshold,method):
    if method=='hull':
        pieces=[surface.convex_hull]
        return pieces,collision_report(surface,pieces,samples=20000)
    pieces=[]
    for group in components(surface):
        # An authored sheet has zero volume. Give it 0.1 mm thickness.
        vertices=group.vertices
        _,singular,axes=np.linalg.svd(vertices-vertices.mean(axis=0),full_matrices=False)
        if singular[-1] < 1e-8:
            offset=axes[-1]*.00005
            pieces.append(trimesh.convex.convex_hull(np.vstack((vertices+offset,vertices-offset))))
        else:
            pieces.extend(piece for _,group_pieces,_ in decompose_parts(group,split=False,threshold=threshold) for piece in group_pieces)
    report=collision_report(surface,pieces,samples=20000)
    return pieces,report


def run(a, results):
    src,out = a.input.resolve(),a.out.resolve()
    main = out/'model.glb'
    stage = None
    joints = []
    if src.suffix.lower() in USD:
        from pxr import Usd, UsdGeom, UsdUtils
        stage = Usd.Stage.Open(str(src))
        layers,assets,missing = UsdUtils.ComputeAllDependencies(str(src))
        results.update(dependencies=len(layers)+len(assets),unresolved=list(missing))
        if any(Path(x).suffix.lower() in USD for x in missing): raise ValueError('Unresolved USD geometry')
        joints,results['units'] = usd_graph(stage)
        results['filtered_body_pairs'] = usd_filtered_bodies(stage, joints) if joints else []
        from mass import source_masses
        results['authored_mass_kg']=source_masses(stage)
    results['joints']=joints
    results['textures']=convert(src,main,a.blender,timeout=a.blender_timeout)
    from fingerprint import measure_glb
    results['visual']=measure_glb(main)
    if a.collision != 'round1':
        from preview import sheet
        results['visual']['six_view_sheet'] = str(sheet(main, a.blender, timeout=a.blender_timeout))
        results['visual']['thumbnail'] = results['visual']['six_view_sheet']
    losses=results.setdefault('losses',[])
    losses.extend(line.strip() for line in main.with_suffix('.log').read_text(errors='replace').splitlines()
                  if 'warning' in line.lower() or 'error' in line.lower())
    if stage:
        results['material_review']=review(stage,main)
        for prim in stage.Traverse():
            if prim.GetTypeName()=='Shader':
                shader=prim.GetAttribute('info:id')
                if shader and shader.Get() not in (None,'UsdPreviewSurface','UsdUVTexture','UsdTransform2d') and not str(shader.Get()).startswith('UsdPrimvarReader'):
                    losses.append('Shader requires review: '+str(prim.GetPath())+' '+str(shader.Get()))
            if prim.GetAttribute('info:mdl:sourceAsset'):
                losses.append('MDL material uses the available preview or base colour: '+str(prim.GetPath()))
    paths = sorted({r[k] for r in joints for k in ('parent','child') if r[k]}) or ['']
    def visual(path,name):
        glb = main
        if path:
            glb=out/(name+'.glb')
            with tempfile.TemporaryDirectory() as tmp:
                flat=Path(tmp)/'part.usdc'
                stage.Flatten().Export(str(flat))
                part_stage=Usd.Stage.Open(str(flat))
                # Keep the material and shader prims outside the rigid body's subtree.
                excluded=[]
                for prim in part_stage.Traverse():
                    if prim.IsA(UsdGeom.Gprim):
                        owners=[body for body in paths if prim.GetPath().HasPrefix(body)]
                        if not owners or max(owners,key=len)!=path:
                            excluded.append(prim)
                for prim in excluded:
                    prim.SetActive(False)
                part_stage.GetRootLayer().Save()
                convert(flat,glb,a.blender,timeout=a.blender_timeout)
        return glb
    assemble(out,joints,paths,visual,a.density,a.damping,results,a.concavity,a.collision,a.collision_seed,a.clock)


def fit_look_pngs(pack, look):
    # Materials can share one texture file; shrink each file once.
    stats,seen=[],set()
    for material in look['materials'].values():
        for k, slot in material.items():
            if not isinstance(slot,dict) or 'path' not in slot or slot['path'] in seen: continue
            seen.add(slot['path'])
            role = 'srgb' if k in ('emission_texture','base_color_texture') else 'normal' if k=='normal_texture' else 'linear'
            stat = fit_pack_png(pack/slot['path'],role)
            if stat: stats.append(stat)
    return stats


def texture_multipliers(folder, look):
    # The OBJ importer uses the texture mean as a solid-colour fallback. A reader
    # applying map_Kd needs the authored multiplier so the albedo is applied once.
    for assignment in look['assign']:
        material=look['materials'][assignment['material']]
        if 'base_color_texture' not in material: continue
        path=folder/'meshes'/(assignment['geoms']+'.mtl')
        lines=path.read_text().splitlines()
        path.write_text('\n'.join('Kd '+numbers(material['base_color']) if line.startswith('Kd ') else line
                                  for line in lines)+'\n',encoding='ascii')


def assemble(out,joints,paths,part_visual,density,damping,results,threshold=.03,method='adaptive',seeds=(),clock=None):
    model_dir=out/'asset'
    model_dir.mkdir()
    look=dict(schema='scene-recon.look.v2',object='asset',materials={},assign=[])
    xml = ET.Element('mujoco',model='asset')
    ET.SubElement(xml,'compiler',angle='radian',inertiafromgeom='true')
    assets = ET.SubElement(xml,'asset')
    world = ET.SubElement(xml,'worldbody')
    parts = {p:ET.Element('body',name=f'part{i}') for i,p in enumerate(paths)}
    results['parts'] = {}
    inputs = []
    all_meshes = []
    remaining_pieces=MAX_COLLIDERS
    for i,path in enumerate(paths):
        name = f'part{i}'
        glb=part_visual(path,name)
        pack = out/(name+'-pack')
        import_asset(glb,pack,name=name)
        model = pack/name
        visual=ET.parse(model/(name+'.xml'))
        local_look = json.loads((pack/'evidence'/'look'/(name+'.json')).read_text())
        results['textures'].extend(dict(stat,part=name) for stat in fit_look_pngs(pack,local_look))
        for sub in ('meshes','textures'):
            if (model/sub).exists():
                shutil.copytree(model/sub,model_dir/name/sub)
        texture_multipliers(model_dir/name,local_look)
        for key,material in local_look['materials'].items():
            for slot in material.values():
                if isinstance(slot,dict) and 'path' in slot: slot['path']='asset/'+slot['path']
            look['materials'][name+'_'+key]=material
        for assign in local_look['assign']:
            look['assign'].append(dict(assign,material=name+'_'+assign['material']))
        meshes = []
        for mesh in visual.findall('./asset/mesh'):
            obj=model/'meshes'/mesh.get('file')
            mesh.set('file',(Path(name)/'meshes'/obj.name).as_posix())
            assets.append(mesh)
            meshes.append(obj)
        parts[path].extend(visual.findall('./worldbody/body/geom'))
        results['parts'][name]=dict(path=path,visual=glb.name,materials=glb_materials(glb))
        inputs.append(meshes)
    # Parts are imported one by one, so a texture several parts use is in each part's folder: keep one copy.
    look=dedup_pack_textures(model_dir,look)
    if method=='round1':
        clock.enter('collision')
    surfaces=[]
    for files in inputs:
        surface=trimesh.util.concatenate([trimesh.load(obj,force='mesh',skip_materials=True) for obj in files])
        # Collision component splits would otherwise copy the material image per island.
        surface.visual=trimesh.visual.ColorVisuals(mesh=surface)
        surfaces.append(surface)
    # Parts share the authored world coordinates at qpos0, so their bounds span the whole object.
    limit=results['col02_limit_m']=col02_limit(np.vstack([s.bounds for s in surfaces]))
    for i,(path,surface) in enumerate(zip(paths,surfaces)):
        name=f'part{i}'
        if method=='round1':
            from round_fit import fit
            hull,check=fit(surface,limit)
            pieces=[hull]
            all_meshes.append(surface.bounds)
        else:
            surface.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=6)
            surface.update_faces(surface.unique_faces() & surface.nondegenerate_faces())
            # USD exporters can leave seams and duplicated faces between panels.
            surface.remove_unreferenced_vertices()
            all_meshes.append(surface)
            if method=='adaptive':
                pieces=[shell_hull(surface)]
                check=dict(pieces=1)
            else:
                pieces,check=collision_parts(surface,threshold,method)
        remaining_pieces-=len(pieces)
        results['parts'][name]['collision']=check
        for k,piece in enumerate(pieces):
            label=f'{name}_collision{k}'
            piece.export(model_dir/(label+'.obj'))
            ET.SubElement(assets,'mesh',name=label,file=label+'.obj')
            ET.SubElement(parts[path],'geom',name=label,type='mesh',mesh=label,density=str(density),group='3')
    if remaining_pieces<0: raise ValueError(f'COL-05: {MAX_COLLIDERS-remaining_pieces} pieces exceed 64')
    by_child={j['child']:j for j in joints}
    if len(by_child)!=len(joints): raise ValueError('A body has multiple parent joints')
    for p,body in parts.items():
        edge=by_child.get(p)
        parent=edge['parent'] if edge else ''
        seen={p}
        ancestor=parent
        while ancestor:
            if ancestor in seen: raise ValueError('Closed joint chain')
            seen.add(ancestor)
            ancestor=by_child.get(ancestor,{}).get('parent','')
        (parts[parent] if parent else world).append(body)
        if edge and edge['type']!='fixed':
            joint=ET.SubElement(body,'joint',name=body.get('name')+'_joint',type=edge['type'],axis=numbers(edge['axis']),pos=numbers(edge['pos']),damping=str(damping))
            joint.set('limited','false' if edge['range'] is None else 'true')
            if edge['range'] is not None: joint.set('range',numbers(edge['range']))
    if method=='round1':
        results.update(dimensions_m=np.ptp(np.vstack(all_meshes),axis=0).tolist(),mesh_hash=results['visual']['mesh_hash'])
        clock.enter('validate')
    else:
        surface=trimesh.util.concatenate(all_meshes)
        results.update(dimensions_m=list(surface.extents),mesh_hash=str(surface.identifier_hash))
    excluded = {tuple(sorted(pair)) for pair in results.get('filtered_body_pairs', [])}
    excluded.update(tuple(sorted((j['parent'], j['child']))) for j in joints
                    if j['parent'] and j.get('collision_enabled') is False)
    if excluded:
        contact = ET.SubElement(xml, 'contact')
        for a,b in sorted(excluded):
            ET.SubElement(contact, 'exclude', body1=parts[a].get('name'), body2=parts[b].get('name'))
    if not joints:
        parts[''].insert(0,ET.Element('freejoint',name='asset_free'))
    entry=model_dir/'model.xml'
    ET.ElementTree(xml).write(entry,encoding='utf-8')
    if method=='adaptive':
        coverage=measure_coverage(entry,limit,screen=True)
        fits=results['fit_attempts']={}
        results['collision_coverage']=coverage
        for i,(path,surface) in enumerate(zip(paths,all_meshes)):
            name=f'part{i}'
            best=coverage[name]
            history=fits[name]=[dict(method='part hull',**best)]
            (out/'fit-progress.json').write_text(json.dumps(fits,indent=2))
            if best['passed']: continue
            body=parts[path]
            best_pieces=[shell_hull(surface)]
            budget=MAX_COLLIDERS-sum(v['pieces'] for k,v in coverage.items() if k!=name)
            future=sum(not coverage[f'part{j}']['passed'] for j in range(i+1,len(paths)))
            budget-=min(max(0,(budget-1)//2),3*future)
            from panels import fit_slabs
            groups=list(surface.split(only_watertight=False,repair=False))
            strategies=[]
            seed_trials=[]
            for folder in seeds:
                record=json.loads((folder/'processing.json').read_text())
                trial=(f'seed {folder}',lambda folder=folder:seed_pieces(folder,name,path,budget))
                (strategies if record['status']=='converted' else seed_trials).append(trial)
            slab_cache = {}
            def slab_trial(residual_fit=None):
                if not slab_cache:
                    slabs, tail, fraction = fit_slabs(surface,budget)
                    slab_cache.update(slabs=slabs,tail=tail)
                    results['parts'][name]['panel_fit']=dict(area_fraction=fraction,boxes=len(slabs))
                slabs,tail=slab_cache['slabs'],slab_cache['tail']
                if not slabs or residual_fit is None:return slabs
                if tail is None or len(slabs)==budget:return []
                return slabs+residual_fit(tail,budget-len(slabs))
            strategies.extend([
                ('paired planar slabs',slab_trial),
                ('paired slabs and rail profiles',lambda:slab_trial(panel_profiles)),
                ('open panel and rail profiles',lambda:panel_profiles(surface,budget) if slab_trial() else []),
                ('paired slabs and shell patches',lambda:slab_trial(facet_panels)),
                ('paired slabs and residual hulls',lambda:slab_trial(fit_residual)),
                *seed_trials])
            if 1<len(groups)<=budget:
                strategies.append(('separate components',lambda:[shell_hull(group) for group in groups]))
            strategies.extend([
                ('authored panels',lambda:authored_panels(out/results['parts'][name]['visual'],budget)),
                ('shell patches',lambda:shell_regions(surface,budget)),
                ('spatial refinement',lambda:adaptive_parts(surface,budget)[0]),
                ('capped CoACD',lambda:capped_coacd(surface,budget,threshold)),
                ('merged fine hulls',lambda:merge_to_budget(capped_coacd(surface,-1,max(.01,threshold/2)),budget))])
            from scipy.spatial import QhullError
            for strategy,generate in strategies:
                try:
                    candidate=generate()
                    if not candidate or len(candidate)>budget: continue
                    replace_pieces(xml,entry,body,candidate,density)
                    score=measure_coverage(entry,limit,name,screen=True)[name]
                except (QhullError,ValueError,TimeoutError) as exc:
                    history.append(dict(method=strategy,error=str(exc)))
                    (out/'fit-progress.json').write_text(json.dumps(fits,indent=2))
                    continue
                history.append(dict(method=strategy,**score))
                (out/'fit-progress.json').write_text(json.dumps(fits,indent=2))
                if score['deviation_m'] is not None and (best['deviation_m'] is None or score['deviation_m']<best['deviation_m']):
                    best_pieces,best=candidate,score
                if best['passed']: break
            # Reclaim room for moving siblings when a measured fit used most of
            # the remaining geoms. Accept a merged fit only after full coverage.
            if future and best['passed'] and len(best_pieces)>budget//2:
                target=max(1,len(best_pieces)//(future+1))
                while target<len(best_pieces):
                    merged=merge_to_budget(best_pieces,target)
                    replace_pieces(xml,entry,body,merged,density)
                    compact=measure_coverage(entry,limit,name,screen=True)[name]
                    history.append(dict(method='compact for remaining bodies',**compact))
                    if compact['passed']:
                        best_pieces,best=merged,compact
                        break
                    target*=2
            replace_pieces(xml,entry,body,best_pieces,density)
            coverage[name]=best
            results['parts'][name]['collision'].update(best)

    if joints and method=='adaptive':
        trim_rest_contacts(entry,results.setdefault('contact_repairs',[]))
    if method=='round1' and any(j['type']!='fixed' and j['range'] is None for j in joints):
        clock.enter('infer')
        from round_fit import infer
        infer(entry,xml,parts,joints,max(results['dimensions_m']))
        clock.enter('validate')
    authored=results.get('authored_mass_kg',{})
    targets={f'part{i}':authored[path] for i,path in enumerate(paths) if path in authored}
    if paths==[''] and len(authored)==1: targets={'part0':next(iter(authored.values()))}
    if targets:
        from mass import fit_mass
        results['body_densities_kg_m3']=fit_mass(entry,targets)
    coverage=results['collision_coverage']=({name:p["collision"] for name,p in results["parts"].items()}
        if method=="round1" else measure_coverage(entry,limit))
    for name,metrics in coverage.items():
        results['parts'][name]['collision'].update(metrics)
    failed=[name for name,metrics in coverage.items() if not metrics['passed']]
    results['failed_checks']=['COL-02'] if failed else []
    if any(j.get('limit_status')=='AC-05-inferred' for j in joints):
        results['failed_checks'].append('AC-05-inferred')
    results['mujoco']=validate(entry)
    from ars.world.assets.build.pack import write_pack, write_sidecar
    from ars.app.evaluation.assets.contract import check
    look_dir = out/'evidence'/'look'
    look_dir.mkdir(parents=True)
    (look_dir/'asset.json').write_text(json.dumps(look,indent=2))
    write_pack(out,'asset','asset/model.xml')
    write_sidecar(out,'asset','asset/model.xml','Offline asset library conversion')
    results['object']=dict(kind='mjcf',dir='asset',entry=entry.name)
    results['asset_check']=check(out,'asset/model.xml',pack='packs/asset/manifest.json',load=True)
    if not results['asset_check']['ok']: raise ValueError(results['asset_check']['errors'])


def main(argv=None, clock=None, source_input=None, derived_model=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--blender',required=True)
    p.add_argument('--blender-timeout',type=int)
    p.add_argument('--density',type=float,default=600.)
    p.add_argument('--damping',type=float,default=.1)
    p.add_argument('--concavity',type=float,default=.03,help='CoACD relative concavity threshold')
    p.add_argument('--collision',choices=['adaptive','coacd','hull','round1'],default='adaptive')
    p.add_argument('--collision-seed',action='append',default=[],type=Path,
                   help='Earlier conversion of the same source. Refit and validate its per-body convex hulls.')
    p.add_argument('--package',nargs=2,metavar=('DATASET','KEY'),help='Resolve input relative to a verified raw package')
    a=p.parse_args(argv)
    a.clock=clock
    if a.collision=='round1' and clock is None:
        p.error('round1 requires the batch stage clock')
    if a.package:
        from packages import open_package
        root=open_package(*a.package)
        a.input=(root/a.input).resolve()
        if not a.input.is_relative_to(root):p.error('Entry must be inside the package')
    for folder in a.collision_seed:
        saved=json.loads((folder/'processing.json').read_text())['input']
        if Path(saved).is_absolute():
            same=Path(saved).resolve()==a.input.resolve()
        else:
            from packages import digest
            core=json.loads((folder.parent/'core.json').read_text())
            same=digest(a.input.resolve())==core['source_sha256']
        if not same: p.error(f'{folder} has a different source')

    a.out.mkdir(parents=True,exist_ok=False)
    results=dict(input=source_input or str(a.input),density_kg_m3=a.density,damping=a.damping,concavity=a.concavity,collision=a.collision,status='failed')
    try:
        if a.input.suffix.lower() in ('.glb','.gltf'):
            from gltf_input import prepare
            with tempfile.TemporaryDirectory() as tmp:
                a.input=prepare(a.input.resolve(),Path(tmp),results.setdefault('losses',[]))
                run(a,results)
        elif a.input.suffix.lower()=='.urdf':
            from urdf import stage_for
            with tempfile.TemporaryDirectory() as tmp:
                results['losses']=['URDF import carries visual colour and geometry. Texture files, motors and controller gains are omitted.']
                a.input=stage_for(a.input.resolve(),Path(tmp))
                run(a,results)
        else:
            run(a,results)
        results['status']='deviation_pending_render' if results['failed_checks'] else 'converted'
    except Exception as exc:
        results['error']=str(exc)
        raise
    finally:
        if derived_model is not None:
            if 'visual' in results:
                results['visual']['glb']=str(derived_model/'model.glb')
            if 'asset_check' in results:
                results['asset_check']['root']=str(derived_model)
        (a.out/'processing.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
