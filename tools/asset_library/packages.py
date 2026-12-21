"""Open a verified raw package. Derived MJCF and GLB paths are ordinary files."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile

CACHE = Path(os.environ.get('ARS_CACHE_ROOT') or Path.home() / '.cache' / 'ars') / 'assets'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def package_folder(source, package):
    source = Path(source).resolve()
    key = PurePosixPath(package)
    if key.is_absolute() or '..' in key.parts or not key.parts:
        raise ValueError('Package needs a relative catalogue key')
    return source/'raw'/key


def open_package(source, package, cache=CACHE):
    return resolve_package(source,package,cache)[0]


def resolve_package(source,package,cache=CACHE):
    """Return the verified directory and its source-relative archive, if extracted."""
    source = Path(source).resolve()
    key = PurePosixPath(package)
    folder = package_folder(source,package)
    manifest = source/'manifest.json'
    records = json.loads(manifest.read_text()) if manifest.exists() else {}
    record=records.get(str(key),{})
    name=record.get('package',key.name)
    receipt = record.get('recompression') or records.get(name,{}).get('recompression')
    if folder.is_dir() and not receipt:
        return folder,None
    if Path(name).name != name:
        raise ValueError('Archive name must be a package basename')
    archives = source/'archives'
    if receipt:
        archive = archives/(name+'.lossy.tar.zst')
        expected = receipt['sha256']
    else:
        archive = archives/(name+'.tar.zst')
        sums = (archives/'archives.sha256').read_text().splitlines()
        expected = next((row.split()[0] for row in reversed(sums) if row.split(maxsplit=1)[-1].strip()==archive.name),None)
    sha = digest(archive)
    if sha != expected:
        raise ValueError(f'Archive checksum mismatch for {name}')
    cache = Path(cache)
    if os.environ.get('ARS_ASSET_OVERFLOW_CACHE') and not (cache/sha).is_dir():
        cache=Path(os.environ['ARS_ASSET_OVERFLOW_CACHE'])
    cache.mkdir(parents=True,exist_ok=True)
    dest = cache/sha
    with (cache/(sha+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        index=cache/(sha+'.json')
        if dest.is_dir() and index.is_file():
            stored=json.loads(index.read_text())
            if stored=={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file() and not p.is_symlink()} and not any(p.is_symlink() for p in dest.rglob('*')):
                return dest,archive.relative_to(source)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root = Path(tmp)/'package'
            root.mkdir()
            with subprocess.Popen(['zstd','-dc','--long=27',str(archive)],stdout=subprocess.PIPE) as decoder:
                try:
                    with tarfile.open(fileobj=decoder.stdout,mode='r|') as tar:
                        for member in tar:
                            path = PurePosixPath(member.name)
                            if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                                raise ValueError(f'Unsafe archive member {member.name}')
                            target = root/path
                            if member.isdir():
                                target.mkdir(parents=True,exist_ok=True)
                                continue
                            target.parent.mkdir(parents=True,exist_ok=True)
                            with target.open('xb') as out, tar.extractfile(member) as src:
                                shutil.copyfileobj(src,out)
                            target.chmod(0o444)
                    while decoder.stdout.read(1024*1024):
                        pass
                finally:
                    decoder.stdout.close()
                if decoder.wait():
                    raise ValueError(f'Cannot decode {name}')
            sums={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()}
            if dest.exists():
                quarantine=Path(tempfile.mkdtemp(prefix='invalid-'+sha+'-',dir=cache))
                dest.rename(quarantine/'package')
            root.rename(dest)
            index.write_text(json.dumps(sums))
    return dest,archive.relative_to(source)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('package')
    args=parser.parse_args()
    print(open_package(args.source,args.package))

