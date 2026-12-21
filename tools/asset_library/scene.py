"""Assemble processed ARS objects in a clean scene root for a physics and render check."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from ars.world.assets.build.pack import write_pack


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(argv)
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/'evidence/look').mkdir(parents=True)
    objects=[]
    offset=0.
    for i,folder in enumerate(a.models):
        record=json.loads((folder/'processing.json').read_text())
        if record['status'] not in ('converted','deviation_pending_render') or not record['asset_check']['ok']:
            raise ValueError(f'{folder} failed object validation')
        name=f'asset{i}'
        shutil.copytree(folder/'asset',root/name)
        pack=f'packs/{name}/manifest.json'
        sha=write_pack(root,name,name+'/model.xml')
        look=json.loads((folder/'evidence/look/asset.json').read_text())
        look['object']=name
        for material in look['materials'].values():
            for slot in material.values():
                if isinstance(slot,dict) and 'path' in slot:
                    slot['path']=name+'/'+slot['path'].removeprefix('asset/')
        (root/'evidence/look'/(name+'.json')).write_text(json.dumps(look))
        bounds=record['asset_check']['stats']['bbox_m']
        lo,hi=bounds['min'],bounds['max']
        objects.append(dict(name=name,source_root='.',pack=pack,pack_sha256=sha,
                            position=[offset-lo[0],-(lo[1]+hi[1])/2,-lo[2]],quaternion=[0,0,0,1]))
        offset+=(hi[0]-lo[0])*1.2+.03
    (root/'scene.json').write_text(json.dumps(dict(schema_version=1,solver='mujoco',gravity=0,
                                                   ground_height=-1,objects=objects,bodies=[]),indent=2))
    for args in (['init','-q'],['add','.'],['-c','user.name=ARS asset library','-c','user.email=assets@invalid',
                                          'commit','-qm','Pin validated scene object files']):
        subprocess.run(['git','-C',str(root),*args],check=True)


if __name__=='__main__':
    main()
