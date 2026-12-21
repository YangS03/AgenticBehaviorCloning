"""Translate the existing ARS URDF importer's rest frames into the USD part pipeline."""
import math
from pathlib import Path

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from ars.agent_workflows_verified.checks.model import geom_local_mesh
from ars.base.contracts.world_frame import UP_AXIS, METRES_PER_UNIT
from ars.world.robots.library.authoring import import_urdf


def stage_for(source, folder):
    pack=folder/'urdf-import'
    import_urdf(source.parent,pack,name='object',entry=source.name)
    model=mujoco.MjModel.from_xml_path(str(pack/'object/model.xml'))
    if model.neq: raise ValueError('URDF mimic coupling requires manual conversion')
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    path=folder/'urdf.usdc'
    stage=Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage,UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(stage,METRES_PER_UNIT)
    paths={i:'/link'+str(i) for i in range(1,model.nbody)}
    for body,prim_path in paths.items():
        link=UsdGeom.Xform.Define(stage,prim_path)
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        for g in range(model.ngeom):
            if model.geom_bodyid[g]!=body or model.geom_group[g]!=1: continue
            vertices,faces=geom_local_mesh(model,g)
            mesh=UsdGeom.Mesh.Define(stage,prim_path+'/geom'+str(g))
            mesh.CreatePointsAttr((vertices@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]).tolist())
            mesh.CreateFaceVertexCountsAttr([3]*len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr('none')
            color=model.geom_rgba[g]
            material=UsdShade.Material.Define(stage,'/Materials/m'+str(g))
            shader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('Surface'))
            from pxr import Sdf
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,color[:3])))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        parent=int(model.body_parentid[body])
        if not parent and not model.body_jntnum[body]: continue
        if model.body_jntnum[body]>1: raise ValueError('Unsupported compound URDF joint')
        jp='/joint'+str(body)
        if model.body_jntnum[body]:
            j=model.body_jntadr[body]
            if not model.jnt_limited[j]: raise ValueError('Unbounded URDF joint needs an explicit validation range')
            hinge=int(model.jnt_type[j])==int(mujoco.mjtJoint.mjJNT_HINGE)
            joint=(UsdPhysics.RevoluteJoint if hinge else UsdPhysics.PrismaticJoint).Define(stage,jp)
            factor=180/math.pi if hinge else 1.
            lo,hi=model.jnt_range[j]
            joint.CreateLowerLimitAttr(float(lo*factor))
            joint.CreateUpperLimitAttr(float(hi*factor))
            joint.CreateAxisAttr('X')
            rot=Gf.Rotation(Gf.Vec3d.XAxis(),Gf.Vec3d(*data.xaxis[j])).GetQuat()
            for create in [joint.CreateLocalRot0Attr,joint.CreateLocalRot1Attr]: create(Gf.Quatf(rot))
            for create in [joint.CreateLocalPos0Attr,joint.CreateLocalPos1Attr]: create(Gf.Vec3f(*map(float,data.xanchor[j])))
        else:
            joint=UsdPhysics.FixedJoint.Define(stage,jp)
        if parent: joint.CreateBody0Rel().SetTargets([paths[parent]])
        joint.CreateBody1Rel().SetTargets([prim_path])
    stage.GetRootLayer().Save()
    return path
