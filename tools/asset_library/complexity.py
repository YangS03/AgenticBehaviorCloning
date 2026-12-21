"""Read topology counts without importing surfaces or unpacking archives."""
import json
from packages import package_folder
import struct


def triangle_count(path):
    with path.open('rb') as stream:
        header = stream.read(20)
        if header[:4] == b'glTF':
            length, kind = struct.unpack_from('<I4s',header,12)
            if kind != b'JSON' or length > 4*2**20:
                return None
            doc=json.loads(stream.read(length))
            total=0
            for mesh in doc.get('meshes',[]):
                for p in mesh['primitives']:
                    idx=p['indices'] if 'indices' in p else p['attributes']['POSITION']
                    count=doc['accessors'][idx]['count']
                    mode=p.get('mode',4)
                    total+=count//3 if mode==4 else max(0,count-2) if mode in (5,6) else 0
            return total
    if header[:8]!=b'PXR-USDC' and not header.startswith(b'#usda'):
        return None
    from pxr import Sdf
    import numpy as np
    layer=Sdf.Layer.FindOrOpen(str(path))
    counts=[]
    def topology(p):
        if p.name=='faceVertexCounts':
            lengths=layer.GetPropertyAtPath(p).default
            if lengths is not None:
                counts.append(int(np.maximum(np.asarray(lengths,dtype=np.int64)-2,0).sum()))
    layer.Traverse('/',topology)
    return sum(counts) if counts else None


def topology(row):
    if row.get('triangles') is not None:
        return row['triangles']
    raw=package_folder(row['source'],row['key'])
    if not raw.is_dir():
        return None
    entry=raw/'physx/model.usdc'
    if entry.is_file():
        return triangle_count(entry)
    candidates=sorted(p for p in raw.iterdir() if p.suffix.lower() in ('.glb','.usdc','.usd'))
    return triangle_count(candidates[0]) if len(candidates)==1 else None


def geometry_size(row, files):
    from pathlib import Path
    import subprocess
    import tarfile

    source=Path(row['source'])
    if source.name=='artvip':
        return sum(f['size'] for f in files if Path(f['path']).stem.startswith('link_') and Path(f['path']).suffix.lower() in ('.usd','.usda','.usdc'))
    if source.name!='simready':
        return None

    def payload(path):
        return Path(path).suffix.lower() in ('.usd','.usdc','.usda') and 'geometr' in path.lower()

    if files:
        return sum(f['size'] for f in files if payload(f['path']))
    archive=source/'archives'/(row['key']+'.tar.zst')
    with subprocess.Popen(['zstd','-dc','--long=27',str(archive)],stdout=subprocess.PIPE) as decoder:
        try:
            with tarfile.open(fileobj=decoder.stdout,mode='r|') as tar:
                for member in tar:
                    if member.name.removeprefix('./')=='.metadata/com.nvidia.simready.packaging.bom.json':
                        items=json.load(tar.extractfile(member))['items']
                        return sum(f['size'] for f in items if payload(f['relative_path']))
        finally:
            decoder.stdout.close()
    return None


def census(rows):
    from collections import defaultdict
    from pathlib import Path
    groups=defaultdict(list)
    for row in rows:
        groups[Path(row['source'])].append(row)
    result={}
    for source,group in groups.items():
        manifest=json.loads((source/'manifest.json').read_text()) if (source/'manifest.json').exists() else {}
        for row in group:
            files=manifest.get(row['key'],{}).get('files',[])
            row['geometry_bytes']=geometry_size(row,files)
            row['triangles']=topology(row)
            if source.name=='robowild':
                path=package_folder(source,row['key'])/'model.usda'
                if path.exists():
                    row['triangles']=triangle_count(path)
        values={k:sorted(r[k] for r in group if r.get(k) is not None)
                for k in ('triangles','parts','joints','geometry_bytes')}
        values={k:v for k,v in values.items() if v and v[-1]>0}
        def candidate(rank):
            return {k:v[min(len(v)-1,rank*len(v)//len(group))] for k,v in values.items()}
        def count(caps):
            return sum(any((r.get(k) or 0)>cap for k,cap in caps.items()) for r in group)
        lo,hi=0,len(group)-1
        while lo<hi:
            mid=(lo+hi)//2
            if count(candidate(mid))>len(group)/8:
                lo=mid+1
            else:
                hi=mid
        caps=min((candidate(lo),candidate(max(0,lo-1))),key=lambda c:abs(count(c)-len(group)/8))
        result[source.name]=dict(caps=caps,skipped=count(caps),population=len(group))
    return result
