"""Create a SimReady texture-recompressed package in a separate directory."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import zlib

import numpy as np
from PIL import Image
from pxr import Sdf, UsdUtils
from packages import digest, open_package


def material_roles(root):
    roles={}
    for path in root.rglob('materials.usd*'):
        layer=Sdf.Layer.FindOrOpen(str(path))
        def inspect(key):
            attr=layer.GetObjectAtPath(key)
            if not isinstance(attr,Sdf.AttributeSpec) or not isinstance(attr.default,Sdf.AssetPath):return
            slot=attr.name.lower()
            role={'inputs:diffuse_texture':'colour','inputs:normalmap_texture':'data','inputs:orm_texture':'data',
                  'inputs:metallic_texture':'data','inputs:roughness_texture':'data'}.get(slot)
            if role:roles.setdefault(Path(attr.default.path).name.lower(),set()).add(role)
        layer.Traverse(Sdf.Path.absoluteRootPath,inspect)
    return roles


def optimize_data_map(path):
    """Recompress IDAT while preserving bit depth, colour metadata and every pixel."""
    data=path.read_bytes()
    chunks=[];encoded=[];i=8
    while i<len(data):
        length=struct.unpack_from('>I',data,i)[0]
        tag=data[i+4:i+8];end=i+12+length
        if tag==b'IDAT':encoded.append(data[i+8:end-4])
        chunks.append((tag,data[i:end]))
        i=end
    with Image.open(path) as image:
        limit=image.height*(8*image.width+7)+7
    decoder=zlib.decompressobj()
    raw=decoder.decompress(b''.join(encoded),limit+1)
    if len(raw)>limit or not decoder.eof:raise ValueError(f'Invalid PNG image stream in {path.name}')
    stream=zlib.compress(raw,9)
    payload=b'IDAT'+stream
    replacement=struct.pack('>I',len(stream))+payload+struct.pack('>I',zlib.crc32(payload))
    result=[data[:8]]
    for tag,chunk in chunks:
        if tag==b'IDAT':
            if replacement:result.append(replacement);replacement=b''
        else:result.append(chunk)
    out=b''.join(result)
    if len(out)<len(data):
        path.write_bytes(out)
        return len(data)-len(out)
    return 0


def colour_candidate(path):
    with Image.open(path) as im:
        if im.mode not in ('RGB','RGBA') or (im.mode=='RGBA' and im.getchannel('A').getextrema()!=(255,255)):
            return None
        rgb=im.convert('RGB')
        for quality in (92,96,99):
            buf=io.BytesIO()
            rgb.save(buf,format='JPEG',quality=quality,subsampling=0,optimize=True,icc_profile=im.info.get('icc_profile'))
            if buf.tell()>=path.stat().st_size:return None
            buf.seek(0)
            original=np.asarray(rgb,dtype=np.float32)
            error=np.mean((original-np.asarray(Image.open(buf)))**2)
            if error<=255**2*10**(-42/10):
                return buf.getvalue(),quality,round(-10*math.log10(error/255**2),3) if error else 'identical'
    return None


def member_path(root, name):
    member = (root / name).resolve()
    if not member.is_relative_to(root.resolve()):
        raise ValueError('Package member outside package directory')
    return member


def update_definition(output):
    definition = output / 'com.nvidia.simready.packaging.json'
    if not definition.exists():
        return
    data = json.loads(definition.read_text())
    metadata = output / '.metadata'
    bom = json.loads((metadata / 'com.nvidia.simready.packaging.bom.json').read_text())
    def field(name, sha):
        return name.encode() + b'\0' + bytes.fromhex(sha)
    content = hashlib.sha256()
    for item in sorted(bom['items'], key=lambda item: item['relative_path']):
        member = member_path(output, item['relative_path'])
        if not member.is_file() or member.stat().st_size != item['size'] or digest(member) != item['hash']['sha256']:
            raise ValueError(f"Bill of materials differs from {item['relative_path']}")
        content.update(field(item['relative_path'], item['hash']['sha256']))
    # A derivative gets its own immutable ID under PKG.HASH.001.
    source_id = data['package_id'].split('.ars-recompression.', 1)[0]
    data['package_id'] = source_id + '.ars-recompression.' + content.hexdigest()
    package = hashlib.sha256(data['package_id'].encode() + b'\0' + data['license'].encode() + b'\0' + content.digest())
    for entry in sorted(data['metadata'], key=lambda entry: entry['name']):
        sha = digest(member_path(metadata, entry['name']))
        entry['hash'] = {'sha256': sha}
        package.update(field(entry['name'], sha))
    data.update(content_hash={'sha256': content.hexdigest()}, package_hash={'sha256': package.hexdigest()})
    definition.write_text(json.dumps(data, indent=2))


def convert(folder, output):
    shutil.copytree(folder,output,copy_function=shutil.copyfile)
    for directory in [output,*(p for p in output.rglob('*') if p.is_dir())]:
        directory.chmod(0o755)
    changes={};lossless={};data_cache={};colour_cache={}
    roles=material_roles(output)
    mdl='\n'.join(p.read_text(errors='replace') for p in output.rglob('*.mdl'))
    for p in sorted(output.rglob('*.png')):
        if '.thumbs' in p.parts:continue
        role=roles.get(p.name.lower(),set())
        if 'data' in role or re.search(r'_(?:orm|nor|normal|roughness|metallic)$',p.stem,re.I):
            sha=digest(p)
            if sha in data_cache:
                first,saved=data_cache[sha]
                if saved:shutil.copyfile(first,p)
            else:
                saved=optimize_data_map(p)
                data_cache[sha]=p,saved
            if saved:lossless[p.relative_to(output).as_posix()]=saved
            continue
        if p.name in mdl:continue
        if not role and not re.search(r'(?:_|-)(?:alb|albedo|basecolor|diffuse)$',p.stem,re.I):continue
        sha=digest(p)
        if sha not in colour_cache:colour_cache[sha]=colour_candidate(p)
        candidate=colour_cache[sha]
        if candidate:
            data,q,psnr=candidate
            new=p.with_suffix('.jpg')
            with new.open('xb') as stream:stream.write(data)
            changes[p.relative_to(output).as_posix()]=dict(path=new.relative_to(output).as_posix(),quality=q,psnr_db=psnr)
    for p in output.rglob('*'):
        if p.suffix.lower() not in {'.usd','.usda','.usdc'}:continue
        layer=Sdf.Layer.FindOrOpen(str(p))
        edited=False
        def rewrite(value):
            nonlocal edited
            dest=(p.parent/value).resolve()
            key=dest.relative_to(output).as_posix() if dest.is_relative_to(output) else None
            if key in changes:
                edited=True
                return value[:-4]+'.jpg'
            return value
        UsdUtils.ModifyAssetPaths(layer,rewrite)
        if edited:layer.Save()
    for old in changes:(output/old).unlink()
    for bom in output.rglob('com.nvidia.simready.packaging.bom.json'):
        data=json.loads(bom.read_text())
        for item in data['items']:
            key=item['relative_path']
            item['relative_path']=changes.get(key,{}).get('path',key)
            member=member_path(output,item['relative_path'])
            item.update(size=member.stat().st_size,hash=dict(sha256=digest(member)))
        bom.write_text(json.dumps(data,indent=2))
    update_definition(output)
    return dict(recipe='JPEG 4:4:4, lowest of Q92/96/99 at texture PSNR >=42 dB and smaller; lossless PNG IDAT level 9 for data maps; preserve alpha and dimensions',textures=changes,data_map_bytes_saved=lossless)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('package');p.add_argument('out',type=Path)
    a=p.parse_args()
    print(json.dumps(convert(open_package(a.source,a.package),a.out.resolve())))

