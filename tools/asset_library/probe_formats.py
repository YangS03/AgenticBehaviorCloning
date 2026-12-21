"""Generate a format matrix in scratch space and import the successful cells into one ARS scene."""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ars.base.process.blender import blender_threads
from ars.world.assets.build.pack import imported, write_pack

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests' / 'unit'))
from test_gltf_import import Gltf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--blender',help='Include the generated EXR probe using this Blender executable')
    a=p.parse_args()
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    scene=root/'scene'
    scene.mkdir()
    base=Image.new('RGB',(32,32),(35,182,91))
    base.paste((220,51,30),(0,0,16,32))
    exr=root/'pattern.exr'
    code=("import bpy; im=bpy.data.images.new('pattern',32,32,float_buffer=True); "
          "im.pixels[:]=[0.3,0.8,0.1,1.0]*1024; im.file_format='OPEN_EXR'; "
          f"im.filepath_raw={str(exr)!r}; im.save()")
    if a.blender:
        subprocess.run([a.blender, *blender_threads(),'-b','--factory-startup','-noaudio','--disable-autoexec','--python-exit-code','1',
                    '--python-expr',code],check=True)
    rows=[]
    objects=[]
    for label,fmt in [('PNG8','PNG'),('PNG16','PNG'),('PNGalpha','PNG'),('JPEG','JPEG'),('WebP','WEBP'),
                      ('EXR','EXR'),('KTX2','KTX2'),('PNGwide','PNG')]:
        if fmt=='EXR' and not a.blender: continue
        im=base.copy()
        if label=='PNG16': im=Image.fromarray(np.linspace(0,65535,1024).reshape(32,32).astype(np.uint16))
        if label=='PNGalpha':
            im=im.convert('RGBA')
            im.paste((30,150,230,100),(0,0,16,32))
        if label=='PNGwide': im=im.resize((4096,512))
        if fmt=='EXR': payload=exr.read_bytes()
        elif fmt=='KTX2': payload=b''  # the importer rejects the required extension before opening an image
        else:
            buf=io.BytesIO()
            im.save(buf,format=fmt)
            payload=buf.getvalue()
        for external in [False,True]:
            name=label+('External' if external else 'Embedded')
            g=Gltf()
            idx=g.image(payload)
            ext={'WEBP':'EXT_texture_webp','KTX2':'KHR_texture_basisu'}.get(fmt)
            if ext:
                g.doc['extensionsUsed']=[ext]
                g.doc['extensionsRequired']=[ext]
                g.doc['textures'][idx]={'extensions':{ext:{'source':0}}}
            mime='image/'+fmt.lower()
            if external:
                filename=name+'.'+fmt.lower()
                (root/filename).write_bytes(payload)
                g.doc['images'][0]={'uri':filename}
            else:
                g.doc['images'][0]['mimeType']=mime
            mat=g.material(name='Pattern',pbrMetallicRoughness=dict(baseColorTexture={'index':idx},metallicFactor=0),
                           alphaMode='BLEND' if label=='PNGalpha' else 'OPAQUE',doubleSided=True)
            g.node(mesh=g.mesh(mat,positions=[(-.4,0,0),(.4,0,0),(0,.8,0),(0,.2,.35)],
                               indices=[0,2,1,0,1,3,1,2,3,2,0,3],normals=False))
            source=g.write(root/(name+'.glb'))
            single=root/name
            try:
                imported(single,name,source,dict(free=True))
            except (ValueError,OSError) as exc:
                rows.append(dict(name=name,error=str(exc)))
                continue
            import shutil
            shutil.copytree(single/name,scene/name)
            look=scene/'evidence'/'look'
            look.mkdir(parents=True,exist_ok=True)
            shutil.copy2(single/'evidence'/'look'/(name+'.json'),look)
            sha=write_pack(scene,name,f'{name}/{name}.xml')
            j=len(objects)
            objects.append(dict(name=name,source_root='.',pack=f'packs/{name}/manifest.json',pack_sha256=sha,
                                position=[(j%4)*1.1,(j//4)*1.2,0],quaternion=[0,0,0,1]))
            png=next((scene/name/'textures').glob('*.png'))
            with Image.open(png) as decoded:
                rows.append(dict(name=name,mode=decoded.mode,size=decoded.size,alpha=decoded.getchannel('A').getextrema()))
    (root/'matrix.json').write_text(json.dumps(rows,indent=2))
    (scene/'scene.json').write_text(json.dumps(dict(schema_version=1,solver='mujoco',gravity=0,
                                                    ground_height=-10,objects=objects,bodies=[])))
    for args in (['init','-q'],['add','.'],['-c','user.name=ARS probe','-c','user.email=probe@invalid',
                                          'commit','-qm','Generated texture probes']):
        subprocess.run(['git','-C',str(scene),*args],check=True)


if __name__=='__main__':
    main()
