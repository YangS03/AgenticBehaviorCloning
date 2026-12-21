"""Use an authored USD mass for matching bodies and infer their inertia from collision meshes."""
import xml.etree.ElementTree as ET

import mujoco


def source_masses(stage):
    from pxr import Usd,UsdPhysics
    units=UsdPhysics.GetStageKilogramsPerUnit(stage)
    masses={}
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        attr=prim.GetAttribute('physics:mass')
        if attr and attr.HasAuthoredValueOpinion() and attr.Get() and attr.Get()>0:
            masses[str(prim.GetPath())]=float(attr.Get()*units)
    return masses


def fit_mass(entry,targets):
    model=mujoco.MjModel.from_xml_path(str(entry))
    xml=ET.parse(entry)
    densities={}
    for body in xml.findall('.//body'):
        name=body.get('name')
        if name not in targets: continue
        geoms=[g for g in body.findall('geom') if g.get('group')=='3']
        multiplier=targets[name]/float(model.body(name).mass[0])
        for g in geoms:
            density=float(g.get('density'))*multiplier
            g.set('density',format(density,'.12g'))
        densities[name]=density
    xml.write(entry,encoding='utf-8')
    return densities
