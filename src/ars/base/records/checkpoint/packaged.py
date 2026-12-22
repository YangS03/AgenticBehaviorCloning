"""The start a scene carries: the one checkpoint of a settle rollout, copied below the scene's `dependencies/`."""
from contextlib import closing
import json
from pathlib import Path
import shutil

from ars.base.contracts.checkpoint import without_host_paths
from ars.base.records.checkpoint.store import (MANIFEST, _canonical, _connect, _file_sha, _sha, read_blob, read_identity,
                                                read_manifest)


def copy_settled_store(receipt, directory):
    """Package the single boundary written by a settle rollout."""
    source = Path(receipt['path'])
    root = Path(directory) / 'dependencies'
    target = root / receipt['sha256']
    if (target / 'blobs' / source.name).resolve() != source.resolve():
        shutil.copytree(source.parent.parent, target, dirs_exist_ok=True)
        digest = _name_files_by_content(target, source.name)
        if digest is not None:
            shutil.rmtree(root / digest, ignore_errors=True)
            target = target.rename(root / digest)
    return (target / 'blobs' / source.name).relative_to(directory).as_posix()


def _name_files_by_content(root, name):
    """Rewrite the identity of the checkpoint `name` in the packaged store `root` when it names files by paths of the
    machine that wrote it (starts saved before identities were path-free); the new sha256 of its file, else None."""
    import numpy as np
    path = root / 'blobs' / name
    manifest = read_manifest(path)
    old = manifest['identity_sha256']
    recorded = json.loads(read_identity(root, old))
    portable = without_host_paths(recorded)
    if portable == recorded:
        return None
    data = _canonical(portable).encode('utf-8')
    manifest['identity_sha256'] = _sha(data)
    encoded = _canonical(manifest)
    _, values = read_blob(path)
    with path.open('wb') as stream:
        np.savez(stream, **{MANIFEST: np.frombuffer(encoded.encode('utf-8'), dtype=np.uint8), **values})
    (root / 'identity' / (old + '.json')).unlink()
    file = 'identity/' + _sha(data) + '.json'
    (root / file).write_bytes(data)
    digest = _file_sha(path)
    with closing(_connect(root)) as db, db:
        db.execute('INSERT INTO identities VALUES (?, ?, ?)', (_sha(data), file, len(data)))
        db.execute('UPDATE checkpoints SET sha256=?, bytes=?, identity_sha256=?, manifest=? WHERE file=?',
                   (digest, path.stat().st_size, _sha(data), encoded, 'blobs/' + name))
        db.execute('DELETE FROM identities WHERE sha256=?', (old,))
    return digest
