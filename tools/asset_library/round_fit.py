"""Bounded first-round collision fit and joint inference."""

import mujoco
import numpy as np
import trimesh
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints, reference
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
from vtkmodules.vtkFiltersCore import vtkQuadricDecimation

TRIANGLES = 2048
SAMPLES = 2048


def polydata(mesh):
    points = vtkPoints()
    points.SetData(numpy_to_vtk(mesh.vertices, deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(mesh.faces.ravel(), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def distances(points, target):
    locator = vtkStaticCellLocator()
    locator.SetDataSet(target)
    locator.BuildLocator()
    cell, sub, squared = reference(0), reference(0), reference(0.)
    nearest = [0., 0., 0.]
    worst = (-1., None)
    for point in points:
        locator.FindClosestPoint(point, nearest, cell, sub, squared)
        if squared.get() > worst[0]:
            worst = squared.get(), point.tolist()
    return worst[0]**.5, worst[1]


def fit(mesh, limit):
    from process import shell_hull
    original = polydata(mesh)
    proxy = mesh
    if len(mesh.faces) > TRIANGLES:
        decimator = vtkQuadricDecimation()
        decimator.SetInputData(original)
        decimator.SetTargetReduction(1 - (TRIANGLES-4) / len(mesh.faces))
        decimator.Update()
        result = decimator.GetOutput()
        proxy = trimesh.Trimesh(vtk_to_numpy(result.GetPoints().GetData()),
                                vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1, 3), process=False)
    if len(proxy.faces) > TRIANGLES:
        raise ValueError('COL-PROXY-BUDGET')
    hull = shell_hull(proxy)
    visual, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
    contact, _ = trimesh.sample.sample_surface(hull, SAMPLES, seed=1)
    forward = distances(visual, polydata(hull))
    reverse = distances(contact, original)
    (error, point), direction = max([(forward, 'visual_to_collision'), (reverse, 'collision_to_visual')], key=lambda x:x[0][0])
    return hull, dict(pieces=1, method='part hull', original_triangles=len(mesh.faces), proxy_triangles=len(proxy.faces),
                      samples_per_direction=SAMPLES, deviation_m=error, passed=error <= limit,
                      witness_part_m=point, direction=direction)


def infer(entry, xml, parts, joints, span):
    from process import REST_PENETRATION_LIMIT_M, numbers, rest_pairs
    import xml.etree.ElementTree as ET
    sweep = ET.fromstring(ET.tostring(xml))
    meshes = set()
    for body in sweep.iter('body'):
        for geom in body.findall('geom'):
            if geom.get('contype')=='0' and geom.get('conaffinity')=='0':
                body.remove(geom)
            else:
                meshes.add(geom.get('mesh'))
    assets = sweep.find('asset')
    for mesh in assets.findall('mesh'):
        if mesh.get('name') not in meshes:
            assets.remove(mesh)
    sweep.find('compiler').set('meshdir',str(entry.parent))
    model = mujoco.MjModel.from_xml_string(ET.tostring(sweep,encoding='unicode'))
    data = mujoco.MjData(model)
    pairs = list(rest_pairs(model))
    for joint in joints:
        if joint['type'] == 'fixed' or joint['range'] is not None:
            continue
        node = parts[joint['child']].find('joint')
        j = model.joint(node.get('name')).id
        adr = model.jnt_qposadr[j]
        extent = np.pi if joint['type'] == 'hinge' else span
        bounds = []
        for sign in (-1, 1):
            last = 0.
            for value in np.linspace(0., sign * extent, 73):
                data.qpos[adr] = value
                mujoco.mj_forward(model, data)
                if any(mujoco.mj_geomDistance(model,data,a,b,.001,None) < -REST_PENETRATION_LIMIT_M for a,b in pairs):
                    if value == 0:
                        raise ValueError('AC-05 rest penetration')
                    break
                last = float(value)
            bounds.append(last)
        if bounds[0] == bounds[1]:
            raise ValueError('AC-05 no collision-free motion')
        data.qpos[adr] = 0.
        node.set('range', numbers(bounds))
        node.set('limited', 'true')
        joint.update(range=bounds, limit_status='AC-05-inferred')
    ET.ElementTree(xml).write(entry, encoding='utf-8')
