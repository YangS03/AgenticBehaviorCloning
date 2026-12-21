"""Plan and mirror revision-pinned model packages from public asset catalogues."""
import argparse
import csv
import io
import datetime
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

HUB = 'https://huggingface.co'
REPOS = {'usdcraft': 'nvidia/USDCraft-10K', 'artvip': 'X-Humanoid/ArtVIP', 'robowild': 'xlangai/RoboWild',
         'simready': 'nvidia/simready-assets', 'geniesim': 'agibot-world/GenieSimAssets'}
DATA = {'.usd', '.usda', '.usdc', '.usdz', '.png', '.jpeg', '.jpg', '.exr', '.dds',
        '.tga', '.tif', '.ktx2', '.json', '.txt', '.glb', '.bin'}


def get(url, user_hub=False, headers=None):
    request = Request(url,headers={'User-Agent':'ARS-asset-library/1', **(headers or {})})
    if user_hub:
        if urlsplit(url).netloc!='huggingface.co': raise ValueError('Unexpected Hub endpoint')
        token=os.environ.get('HF_TOKEN')
        if not token: raise SystemExit('needs user action: approved Hub access and HF_TOKEN on the host')
        request.add_unredirected_header('Authorization','Bearer '+token)
    return urlopen(request,timeout=60)


def listing(url,user_hub=False):
    while url:
        with get(url,user_hub) as stream:
            yield from json.load(stream)
            link = re.search(r'<([^>]+)>; rel="next"', stream.headers.get('Link', ''))
            url = link.group(1) if link else None


def candidates(source, names):
    if source == 'artvip':
        return {n.rsplit('/', 1)[0] for n in names if n.startswith('Articulated_objects/')
                and PurePosixPath(n).match('model_*.usd')}
    if source == 'geniesim':
        return {n.rsplit('/', 1)[0] for n in names if n.startswith('objects/benchmark/') and n.endswith('/Aligned.usd')}
    return {n.rsplit('/', 1)[0] for n in names if (n.startswith('objects/artvip/') and n.endswith('/model.usda')) or (n.startswith('objects/extwin/') and n.count('/')==3 and PurePosixPath(n).match('model*.usd*'))}


def usdcraft_packages(stream):
    packages = {}
    for row in csv.DictReader(stream):
        path = PurePosixPath(row['path'])
        if path.parts[0] not in ('rigid', 'figures') or '..' in path.parts or '\\' in row['path']:
            raise ValueError(row['path'])
        packages[str(path)] = row
    return packages


def plan(source, limit, match, revision=None):
    repo = REPOS[source]
    suffix = '/revision/'+quote(revision, safe='') if revision else ''
    with get(f'{HUB}/api/datasets/{repo}'+suffix) as stream:
        info = json.load(stream)
    if info['gated']:
        raise SystemExit(f'{repo} needs user action: Hub access approval')
    revision = info['sha']
    names = [i['rfilename'] for i in info['siblings']]
    tree = f'{HUB}/api/datasets/{repo}/tree/{revision}'
    if source == 'usdcraft':
        with get(f'{HUB}/datasets/{repo}/resolve/{revision}/manifest.csv') as stream:
            packages = usdcraft_packages(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
    elif source == 'simready':
        packages = {e['path'] for e in listing(tree) if e['type'] == 'directory' and not e['path'].startswith('.')}
    else:
        packages = candidates(source, names)
    licensing = {'usdcraft': ('Apache-2.0', 'NVIDIA'), 'artvip': ('Apache-2.0', 'X-Humanoid ArtVIP team'),
                 'robowild': ('Apache-2.0', 'X-Humanoid ArtVIP team and xlangai/RoboWild'),
                 'simready': ('CC-BY-4.0', 'NVIDIA; retain package .metadata/LICENSE.txt'),
                 'geniesim': ('CC-BY-NC-SA-4.0', 'AgiBot World Genie Sim Assets')}
    selected = []
    for package in sorted(p for p in packages if match in p):
        if len(selected) >= limit:
            break
        license_id, credit = licensing[source]
        if source=='robowild' and package.startswith('objects/extwin/'):
            license_id, credit = ('CC-BY-NC-4.0','Extwin and xlangai/RoboWild; see RoboWild NOTICE')
        entries = list(listing(f'{tree}/{quote(package)}?recursive=true'))
        if any('/NVIDIA/Materials/' in e['path'] for e in entries):
            continue  # separate vMaterials terms
        files = []
        for entry in entries:
            path = PurePosixPath(entry['path'])
            if entry['type'] != 'file' or (source != 'usdcraft' and path.suffix.lower() not in DATA):
                continue
            rel = path.relative_to(package)
            if '..' in rel.parts or '\\' in str(rel):
                raise ValueError(rel)
            sha256 = entry.get('lfs', {}).get('oid')
            if source == 'usdcraft' and str(rel) == 'physx/model.usdc':
                published = packages[package]['physx_sha256']
                if sha256 and sha256 != published:
                    raise ValueError(f'{path}: manifest and tree digests disagree')
                sha256 = published
            files.append(dict(path=str(rel), url=f'{HUB}/datasets/{repo}/resolve/{revision}/{quote(str(path))}',
                              size=entry['size'], sha256=sha256, git_oid=entry['oid']))
        if any(PurePosixPath(f['path']).suffix in ('.usd','.usda','.usdc','.usdz') for f in files):
            selected.append(dict(package=package, id=hashlib.sha256(package.encode()).hexdigest()[:20],
                                 license=license_id, attribution=credit,
                                 source=f'{HUB}/datasets/{repo}/tree/{revision}/{quote(package)}',
                                 files=files, size=sum(f['size'] for f in files)))
    return dict(source=source, revision=revision, candidates=len(packages), assets=selected)


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(value, encoding='utf-8')
    tmp.replace(path)


def transfer(file, dest, download_url=None, user_hub=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {file['size']}\0".encode())
    if not dest.exists():
        offset = part.stat().st_size if part.exists() else 0
        if not offset or offset != file['size']:
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with get(download_url or file['url'], user_hub, headers) as stream:
                append = offset and stream.getcode() == 206
                if append and not stream.headers['Content-Range'].startswith(f'bytes {offset}-'):
                    raise ValueError(f'{dest}: invalid resume offset')
                with part.open('ab' if append else 'wb') as out:
                    while block := stream.read(1024 * 1024):
                        if out.tell() + len(block) > file['size']:
                            raise ValueError(f'{dest}: oversized transfer')
                        out.write(block)
    local = dest if dest.exists() else part
    count = local.stat().st_size
    with local.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            sha.update(block)
            git.update(block)
    ok = sha.hexdigest() == file['sha256'] if file['sha256'] else (not file['git_oid'] or git.hexdigest() == file['git_oid'])
    if count != file['size'] or not ok:
        if local == part and count >= file['size']:
            part.write_bytes(b'')
        raise ValueError(f'{dest}: size or digest mismatch')
    if not dest.exists():
        part.replace(dest)
    dest.chmod(0o444)
    file['sha256'] = sha.hexdigest()


def harvest(plan, base, budget, download_url=None):
    import fcntl
    base.mkdir(exist_ok=True, parents=True)
    manifest = base / 'manifest.json'
    with (base / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = json.loads(manifest.read_text()) if manifest.exists() else {}
        spent = 0
        for asset in plan['assets']:
            key = plan['revision'] + '/' + asset['id']
            archive = base/'archives'/(asset['package']+'.tar.zst')
            packed = records.get(asset['package'],{}).get('recompression') or archive.exists()
            if packed or records.get(key,{}).get('status')=='complete':
                from packages import open_package
                existing=open_package(base,asset['package'] if packed else key)
                if packed:
                    if key not in records:
                        records[key]=dict(asset,status='complete',archive_package=asset['package'])
                        atomic(manifest,json.dumps(records,indent=2))
                    continue
                if all((existing/f['path']).is_file() for f in asset['files']):
                    if plan['source'] == 'usdcraft':
                        for f in asset['files']:
                            transfer(f, existing / f['path'])
                    continue
            folder = base / 'raw' / key
            need = sum(f['size'] for f in asset['files'] if not (folder / f['path']).exists())
            if spent + need > budget:
                break
            raw=base/'raw'
            raw.mkdir(exist_ok=True)
            for parent,child in ((raw,folder.parent),(folder.parent,folder)):
                if not child.exists():
                    parent.chmod(0o755)
                    try:
                        child.mkdir()
                    finally:
                        parent.chmod(0o555)
                else:
                    parent.chmod(0o555)
            if key in records:
                previous = {f['path']: f for f in records[key]['files']}
                for f in asset['files']:
                    if f['path'] in previous and previous[f['path']]['sha256']:
                        f['sha256'] = previous[f['path']]['sha256']
            records[key] = dict(asset, status='downloading')
            atomic(manifest, json.dumps(records, indent=2))
            for f in asset['files']:
                transfer(f, folder / f['path'], download_url, plan.get('user_hub',False))
            for sub in [folder, *folder.rglob('*')]:
                if sub.is_dir(): sub.chmod(0o555)
            records[key]['status'] = 'complete'
            atomic(manifest, json.dumps(records, indent=2))
            spent += need
        if not spent and (base/'archives').is_dir():return spent
        sums = [f"{f['sha256']}  raw/{key}/{f['path']}\n" for key,a in records.items()
                if a['status']=='complete' and not a.get('archive_package') for f in a['files']]
        atomic(base / ('raw-SHA256SUMS' if (base/'archives').is_dir() else 'SHA256SUMS'), ''.join(sums))
        (base / 'derived').mkdir(exist_ok=True)
        licenses=', '.join(sorted({a['license'] for a in records.values() if 'license' in a}))
        method='Hugging Face Hub HTTP' if plan['source'] in (*REPOS,'partnet') else 'Official download API'
        atomic(base/'README.md',f"# {plan['source']}\n\n{method}, {datetime.date.today()}. Licences: {licenses}. "
               "See manifest.json for each source URL, revision and attribution.\n")
    return spent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', choices=[*REPOS, 'partnet', 'sketchfab', 'blenderkit'])
    p.add_argument('--limit', type=int, default=1)
    p.add_argument('--match', default='')
    p.add_argument('--revision')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--root', type=Path)
    p.add_argument('--budget', type=int, default=0)
    p.add_argument('--authorized-item', help='catalogue item ID for a user-operated authenticated download')
    a = p.parse_args()
    download_url = None
    if a.source=='partnet':
        repo='sapien-sim/PartNetMobility'
        with get(f'{HUB}/api/datasets/{repo}') as stream: info=json.load(stream)
        rev=info['sha']
        names=[e['rfilename'] for e in info['siblings'] if e['rfilename'].endswith('.zip')]
        if a.dry_run or not a.authorized_item:
            print(json.dumps(dict(source='partnet',revision=rev,candidates=len(names),selected=0,bytes=0,
                                  status='needs user action: manual Hub approval and host HF_TOKEN')))
            return
        filename=str(int(a.authorized_item))+'.zip'
        if filename not in names: p.error('Unknown PartNet model ID')
        url=f'{HUB}/datasets/{repo}/resolve/{rev}/{filename}'
        meta=next(e for e in listing(f'{HUB}/api/datasets/{repo}/tree/{rev}',True) if e['path']==filename)
        asset=dict(package=filename,id=filename[:-4],license='SAPIEN PartNet-Mobility Dataset Terms of Use',
                   attribution='SAPIEN / PartNet-Mobility',source=f'{HUB}/datasets/{repo}/blob/{rev}/{filename}',
                   size=meta['size'],files=[dict(path=filename,url=url,size=meta['size'],
                                                sha256=meta['lfs']['oid'],git_oid=meta['oid'])])
        data=dict(source='partnet',revision=rev,candidates=len(names),assets=[asset],user_hub=True)
    elif a.source in ('sketchfab', 'blenderkit'):
        url = ('https://api.sketchfab.com/v3/models?downloadable=true&count=1' if a.source == 'sketchfab'
               else 'https://www.blenderkit.com/api/v1/search/?query=asset_type:model&page_size=1')
        with get(url) as stream: result = json.load(stream)
        if a.dry_run or not a.authorized_item:
            print(json.dumps(dict(source=a.source, catalog_count=result.get('count'), bytes=None,
                              status='needs user action: authorized account download', selected=0)))
            return
        from marketplace import resolve
        data, download_url = resolve(a.source, a.authorized_item)
    else:
        data = plan(a.source, a.limit, a.match, a.revision)
    print(json.dumps(dict(source=a.source, revision=data['revision'], candidates=data['candidates'],
                          selected=len(data['assets']), bytes=sum(i['size'] for i in data['assets']),
                          packages=[i['package'] for i in data['assets']])), flush=True)
    if not a.dry_run:
        if not a.root or a.budget <= 0: p.error('downloads require --root and a positive --budget in bytes')
        print(json.dumps(dict(downloaded_bytes=harvest(data, a.root / a.source, a.budget, download_url))))


if __name__ == '__main__':
    main()
