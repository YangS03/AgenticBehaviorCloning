"""Install a verified, smaller SimReady archive after the paired pilot passes."""
import argparse
import fcntl
import json
import shutil
from pathlib import Path
import subprocess
import tempfile

from pxr import Usd, UsdUtils
from packages import digest, open_package
from recompress import convert


def write_archive(folder, path):
    with subprocess.Popen(['tar','--sort=name','--owner=0','--group=0','--mtime=@0','-C',str(folder),'-cf','-','.'],stdout=subprocess.PIPE) as stream:
        subprocess.run(['zstd','-10','--long=27','-T2','-q','-o',str(path)],stdin=stream.stdout,check=True)
        if stream.wait():raise ValueError('Cannot archive package')


def replace(source,key,evidence,blender):
    if len({p['package'] for p in evidence})<30 or not all(p['comparison']['accepted'] for p in evidence):
        raise ValueError('Replacement requires 30 distinct paired packages passing physical and four-renderer comparison')
    if key!=Path(key).name:raise ValueError('Expected an archive package name')
    archive=source/'archives'/(key+'.tar.zst')
    published=source/'archives'/(key+'.lossy.tar.zst')
    manifest=source/'manifest.json'
    with (source/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(manifest.read_text())
        receipt=state.get(key,{}).get('recompression')
        if receipt:
            open_package(source,key)
            if archive.exists() and digest(archive)==receipt['original_sha256']:archive.unlink()
            return receipt
        original=open_package(source,key)
        sha=digest(archive)
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            recipe=convert(original,work/'changed')
            shadow=work/'staged'
            (shadow/'archives').mkdir(parents=True)
            candidate=shadow/'archives'/published.name
            write_archive(work/'changed',candidate)
            if candidate.stat().st_size>=archive.stat().st_size:return dict(status='kept',reason='no size reduction')
            receipt=dict(**recipe,original_sha256=sha,sha256=digest(candidate),bytes_before=archive.stat().st_size,bytes_after=candidate.stat().st_size)
            (shadow/'manifest.json').write_text(json.dumps({key:dict(package=key,recompression=receipt)}))
            rebuilt=open_package(shadow,key)
            expected={p.relative_to(work/'changed'):digest(p) for p in (work/'changed').rglob('*') if p.is_file()}
            if {p.relative_to(rebuilt):digest(p) for p in rebuilt.rglob('*') if p.is_file()}!=expected:
                raise ValueError('Extracted members differ from candidate')
            from process import convert as import_glb
            from fingerprint import measure_glb
            entries=[p for p in (rebuilt/'simready_usd').glob('*') if p.suffix.lower() in ('.usd','.usda','.usdc')]
            if not entries:raise ValueError('No USD entry')
            for i,entry in enumerate(entries):
                if not Usd.Stage.Open(str(entry)):raise ValueError(f'Cannot compose {entry.name}')
                old=original/entry.relative_to(rebuilt)
                missing=lambda p:{str(x) for x in UsdUtils.ComputeAllDependencies(str(p))[2]}
                if missing(entry)-missing(old):raise ValueError(f'New unresolved dependencies in {entry.name}')
                glb=work/f'import-{i}.glb'
                import_glb(entry,glb,blender)
                measure_glb(glb)
            staged=published.with_suffix('.zst.part')
            shutil.copyfile(candidate,staged)
            if digest(staged)!=receipt['sha256']:raise ValueError('Archive copy checksum failed')
            staged.replace(published)
            state.setdefault(key,dict(package=key,status='archived'))['recompression']=receipt
            temp=manifest.with_suffix('.recompression-tmp')
            temp.write_text(json.dumps(state,indent=2))
            temp.replace(manifest)
            if digest(archive)!=sha:raise ValueError('Lossless archive changed during verification')
            archive.unlink()
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path);p.add_argument('package')
    p.add_argument('--pilot',required=True,type=Path);p.add_argument('--blender',required=True)
    a=p.parse_args()
    print(json.dumps(replace(a.dataset,a.package,json.loads(a.pilot.read_text()),a.blender)))

