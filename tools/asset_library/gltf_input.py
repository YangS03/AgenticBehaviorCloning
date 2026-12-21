"""Prepare text glTF for Blender, resolving data inside this asset's directory."""
import base64
import io
import json
from pathlib import Path
import struct
from urllib.parse import unquote, urlsplit

from PIL import Image, UnidentifiedImageError


def data_uri(data, mime):
    return 'data:'+mime+';base64,'+base64.b64encode(data).decode('ascii')


def read_uri(path, root):
    if path.startswith('data:'):
        return base64.b64decode(path.split(',',1)[1],validate=True)
    if urlsplit(path).scheme: raise ValueError('External network references are unsupported')
    file=(root/unquote(path)).resolve()
    if not file.is_relative_to(root): raise ValueError('External resource leaves source directory')
    return file.read_bytes()


def prepare(src, folder, warnings):
    if src.suffix.lower()=='.glb':
        raw=src.read_bytes()
        size,=struct.unpack_from('<I',raw,12)
        doc=json.loads(raw[20:20+size])
        binary=raw[28+size:]
    else:
        doc=json.loads(src.read_text())
        binary=b''
    buffers=[]
    for buf in doc.get('buffers',[]):
        payload=read_uri(buf['uri'],src.parent) if 'uri' in buf else binary
        buffers.append(payload)
        buf['uri']=data_uri(payload,'application/octet-stream')
    bad=set()
    for i,image in enumerate(doc.get('images',[])):
        try:
            if 'uri' in image: blob=read_uri(image['uri'],src.parent)
            else:
                view=doc['bufferViews'][image['bufferView']]
                pos=view.get('byteOffset',0)
                blob=buffers[view['buffer']][pos:pos+view['byteLength']]
            with Image.open(io.BytesIO(blob)) as decoded:
                if decoded.format not in ('PNG','JPEG'):
                    out=io.BytesIO()
                    decoded.save(out,format='PNG')
                    blob=out.getvalue()
                    mime='image/png'
                else: mime=Image.MIME[decoded.format]
            image.pop('bufferView',None)
            image.update(uri=data_uri(blob,mime),mimeType=mime)
        except (FileNotFoundError,UnidentifiedImageError) as exc:
            bad.add(i)
            warnings.append(f'Image {i} unavailable ({type(exc).__name__}); affected slots use material factors')
    textures=doc.get('textures',[])
    broken=set()
    for i,tex in enumerate(textures):
        ext=tex.get('extensions',{})
        choices=[tex.get('source')]+[ext[k]['source'] for k in ('EXT_texture_webp','KHR_texture_basisu') if k in ext]
        source=next((j for j in choices if j is not None and j not in bad),None)
        if source is None: broken.add(i)
        else: tex['source']=source
        for k in ('EXT_texture_webp','KHR_texture_basisu'): ext.pop(k,None)
    def clean(obj):
        if isinstance(obj,dict):
            for key,value in list(obj.items()):
                if key.endswith('Texture') and isinstance(value,dict) and value.get('index') in broken:
                    del obj[key]
                else: clean(value)
        elif isinstance(obj,list):
            for v in obj: clean(v)
    clean(doc.get('materials',[]))
    # Remove images and textures unreachable after replacing missing or unsupported sources.
    good_tex=[i for i in range(len(textures)) if i not in broken]
    good_img=[i for i in range(len(doc.get('images',[]))) if i not in bad]
    def remap(obj):
        if isinstance(obj,dict):
            for key,v in obj.items():
                if key.endswith('Texture') and isinstance(v,dict) and 'index' in v: v['index']=good_tex.index(v['index'])
                else: remap(v)
        elif isinstance(obj,list):
            for v in obj: remap(v)
    remap(doc.get('materials',[]))
    if 'textures' in doc:
        doc['textures']=[textures[i] for i in good_tex]
        for tex in doc['textures']: tex['source']=good_img.index(tex['source'])
    if 'images' in doc: doc['images']=[doc['images'][i] for i in good_img]
    for key in ('extensionsUsed','extensionsRequired'):
        if key in doc: doc[key]=[e for e in doc[key] if e not in ('EXT_texture_webp','KHR_texture_basisu')]
    result=folder/'source.gltf'
    result.write_text(json.dumps(doc))
    return result
