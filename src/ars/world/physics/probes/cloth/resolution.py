"""Resolution of the two collision pads nearest each gripper TCP."""
import numpy as np
from scipy.spatial.transform import Rotation
from ars.world.physics.probes.inspection import body_geometry
from ars.world.robots.tcp import descriptors, pose


def _supported_sphere_width(sphere, shapes, toward_tcp):
    """A hemispherical bump on a closing face samples the underlying continuous pad."""
    center = sphere['local'][:3]
    radius = sphere['scale'][0]
    widths = []
    for box in shapes:
        if box['kind'] != 'box':
            continue
        local = box['local']
        inverse = Rotation.from_quat(local[3:]).inv()
        normal = inverse.apply(toward_tcp)
        axis = int(np.argmax(np.abs(normal)))
        offset = inverse.apply(center - local[:3])
        half = box['scale']
        if abs(normal[axis]) < 1 - 1e-6 or abs(offset[axis] - np.sign(normal[axis])*half[axis]) > 1e-7:
            continue
        tangent = np.arange(3) != axis
        if np.all(np.abs(offset[tangent]) + radius <= half[tangent]):
            widths.append(float(half[tangent].min()))
    return min(widths, default=float(radius))


def cloth_pad_report(execution):
    from ars.world.assets.shapes.shell import cloth_surface, surface_spacing
    if not execution.config.model_robots:
        return []
    model = execution.model
    parents = dict(zip(model.joint_child.numpy().tolist(), model.joint_parent.numpy().tolist()))
    poses = execution.state_0.body_q.numpy()
    uipc_cloths = getattr(getattr(execution.config, 'cloth_uipc', None), 'cloths', ()) or ()
    spacing = max(surface_spacing(*cloth_surface(c)) if not getattr(c, "cells", None) else max(c.size[i]/c.cells[i] for i in range(2))
                  for c in (*execution.config.cloths, *uipc_cloths))
    pads = []
    for description in descriptors(execution):
        fingers = description.get('gripper', {}).get('fingers', [])
        if not fingers:continue
        chains = []
        for finger in fingers:
            chain = []; body = finger['body_index']
            while body>=0:
                chain.append(body); body = parents[body]
            chains.append(chain)
        common = next(b for b in chains[0] if all(b in c for c in chains[1:]))
        bodies = {common}
        for child in parents:
            body = child
            while body>=0 and body not in bodies:body = parents[body]
            if body in bodies:bodies.add(child)
        tcp = np.asarray(pose(execution,description)[:3])
        finger = fingers[0]; frame = poses[finger['body_index']]
        rotation = Rotation.from_quat(frame[3:])
        axis = np.asarray(finger['axis'])
        if finger['kind']=='revolute':
            axis = np.cross(axis, rotation.inv().apply(tcp-frame[:3])-finger['anchor'])
        closing = rotation.apply(axis); closing /= np.linalg.norm(closing)
        candidates = {-1:[],1:[]}
        geometry = {body:shapes for body,shapes in body_geometry(execution,bodies).items() if shapes}
        nonterminal = set()
        for body in geometry:
            parent = parents[body]
            while parent in bodies:
                nonterminal.add(parent); parent = parents[parent]
        for body, shapes in geometry.items():
            if body in nonterminal:continue
            body_pose = poses[body]; body_rotation = Rotation.from_quat(body_pose[3:])
            for shape in shapes:
                local = shape['local']; shape_rotation = body_rotation*Rotation.from_quat(local[3:])
                center = body_pose[:3]+body_rotation.apply(local[:3])
                if 'vertices' in shape:
                    lo = np.min(shape['vertices'],axis=0); hi = np.max(shape['vertices'],axis=0)
                else:
                    half = np.array(shape['scale'])
                    if shape['kind']=='sphere':half = np.repeat(half[0],3)
                    elif shape['kind'] in {'capsule','cylinder'}:half = np.array([half[0],half[0],half[1]+(half[0] if shape['kind']=='capsule' else 0)])
                    lo,hi = -half,half
                point = shape_rotation.inv().apply(tcp-center)
                distance = float(np.linalg.norm(point-np.clip(point,lo,hi)))
                normal = shape_rotation.inv().apply(closing)
                width = float(np.delete((hi-lo)/2,int(np.argmax(np.abs(normal)))).min())
                side = 1 if np.dot(center+shape_rotation.apply((lo+hi)/2)-tcp,closing)>0 else -1
                if shape['kind'] == 'sphere':
                    width = _supported_sphere_width(shape, shapes, body_rotation.inv().apply(-side*closing))
                candidates[side].append((distance,body,width))
        for side in (-1,1):
            if not candidates[side]:raise ValueError('opposing finger collision pads are required for cloth resolution')
            _,body,width = min(candidates[side])
            pads.append(dict(robot=description['instance'],finger=str(model.body_label[body]),pad_half_width_m=width,ok=spacing<=width+1e-9))
    missing = {r.name for r in execution.config.model_robots}-{p['robot'] for p in pads}
    if missing:raise ValueError(f'no finger collision geometry for cloth grasp resolution: {sorted(missing)}')
    if any(not p['ok'] for p in pads):raise ValueError(f'cloth spacing exceeds smallest finger-pad half-width: {pads}')
    return pads
