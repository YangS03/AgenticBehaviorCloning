"""Resolve an explicitly selected catalogue item in a user-authorized host run."""
import json
import os
import uuid
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def private_json(url, allowed_host, variable):
    if urlparse(url).hostname != allowed_host:
        raise ValueError('Unexpected authorization endpoint')
    token = os.environ.get(variable)
    if not token:
        raise SystemExit('needs user action: set '+variable+' on the host')
    req = Request(url)
    req.add_unredirected_header('Authorization', 'Bearer '+token)
    with urlopen(req, timeout=60) as stream:
        return json.load(stream)


def resolve(source, ident):
    from harvest import get
    ident = str(uuid.UUID(ident))
    if source == 'sketchfab':
        ident = ident.replace('-','')
        api = 'https://api.sketchfab.com/v3/models/'+ident
        with get(api) as stream: item=json.load(stream)
        endpoint=api+'/download'
        data=private_json(endpoint,'api.sketchfab.com','SKETCHFAB_TOKEN')['glb']
        size=data['size']
        url=data['url']
        license=item['license']['fullName']
        credit=item['user']['displayName']
        page=item['viewerUrl']
        suffix='glb'
    else:
        api='https://www.blenderkit.com/api/v1/assets/'+ident+'/'
        with get(api) as stream: item=json.load(stream)
        f=next(f for f in item['files'] if f['fileType']=='blend')
        endpoint=f['downloadUrl']
        data=private_json(endpoint+'?scene_uuid='+str(uuid.uuid4()),'www.blenderkit.com','BLENDERKIT_TOKEN')
        url=data['filePath']
        with urlopen(Request(url,method='HEAD'),timeout=60) as stream: size=int(stream.headers['Content-Length'])
        license=item['license']
        credit=item['author']['fullName']
        page='https://www.blenderkit.com/asset-gallery-detail/'+ident+'/'
        suffix='blend'
    asset=dict(package=ident,id=ident,license=license,attribution=credit,source=page,size=size,
               files=[dict(path='model.'+suffix,url=endpoint,size=size,sha256=None,git_oid=None)])
    return dict(source=source,revision='catalog',candidates=1,assets=[asset]),url
