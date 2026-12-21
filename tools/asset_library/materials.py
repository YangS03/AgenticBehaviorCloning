"""Measure declared USD material inputs and the texture bindings exported to glTF."""
import json
import struct


def glb_materials(path):
    with path.open('rb') as stream:
        stream.seek(12)
        size,=struct.unpack('<I',stream.read(4))
        stream.read(4)
        document=json.loads(stream.read(size))
    result=[]
    for material in document.get('materials',[]):
        fields=set(material)|set(material.get('pbrMetallicRoughness',{}))
        slots={k[:-7] for k in fields if k.endswith('Texture')}
        if 'metallicRoughness' in slots:
            slots.remove('metallicRoughness')
            slots.update(('metallic','roughness'))
        result.append(dict(name=material.get('name',''),textures=sorted(slots)))
    return result


def review(stage,path):
    from pxr import Usd,UsdShade
    channels={'diffusecolor':'baseColor','basecolortexture':'baseColor','diffuse_texture':'baseColor',
              'metallic':'metallic','roughness':'roughness','normal':'normal','normalmap_texture':'normal',
              'emissivecolor':'emissive','occlusion':'occlusion'}
    source={}
    for material in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not material.IsA(UsdShade.Material): continue
        textures=set()
        mdls=set()
        for prim in Usd.PrimRange(material,Usd.TraverseInstanceProxies()):
            mdl=prim.GetAttribute('info:mdl:sourceAsset')
            if mdl and mdl.Get(): mdls.add(str(mdl.Get()))
            for item in UsdShade.ConnectableAPI(prim).GetInputs():
                key=item.GetBaseName().lower()
                if key in channels and (item.HasConnectedSource() or ('texture' in key and item.Get())):
                    textures.add(channels[key])
        source[str(material.GetPath())]=dict(name=str(material.GetName()),textures=sorted(textures),mdl=sorted(mdls))
    output=glb_materials(path)
    targets={m['name']:m for m in output}
    unmatched=[]
    missing={}
    for key,material in source.items():
        target=targets.get(material['name'])
        if target is None:
            unmatched.append(key)
        else:
            lost=set(material['textures'])-set(target['textures'])
            if lost: missing[key]=sorted(lost)
    return dict(source=source,glb=output,unmatched_source_materials=unmatched,missing_texture_slots=missing)
