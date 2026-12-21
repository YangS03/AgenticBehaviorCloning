"""The self-built asset library from a build session: its catalogue records, and one record's files copied into a work
directory. The library's location, cache and ssh transport are ars.base.records.library_files.
The copied files carry the library path only as a mark (asset_source.library_path = host:path); nothing reads it later."""
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import socket
import uuid

from ars.base.records.library_files import LIST_TIMEOUT, LibraryError, cache_dir, fetch, file_sha, remote, settings

USABLE = ('qualified', 'deviation')
# tools/asset_library/process.py assemble(): the record's look beside its pack directory (<conversion>/asset/).
RECORD_LOOK = 'evidence/look/asset.json'
# copy_record(): a GLB record's stored collision pieces, OBJ files in its import frame (pack spec key "pieces").
RECORD_PIECES = 'collision'


def index_path(config):
    """The local index file; a remote index is refreshed into the cache on every call."""
    if not config.get('host'):
        return Path(config['index'])
    data = remote(config, 'cat -- ' + shlex.quote(config['index']), LIST_TIMEOUT)
    json.loads(data.decode('utf-8-sig'))
    target = cache_dir(config) / 'index.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f'.index.{uuid.uuid4().hex}')
    staging.write_bytes(data)
    os.replace(staging, target)
    return target


def record(config, record_id):
    rows = json.loads(index_path(config).read_text(encoding='utf-8-sig'))
    found = [r for r in rows if r.get('asset_id') == record_id]
    if not found:
        raise LibraryError(f'LIBRARY_UNKNOWN: no record {record_id!r} in the catalogue; use asset_id from the retrieve search')
    return found[0]


def choose(row, fmt=None):
    """('glb', path) or ('mjcf', pack directory, entry): the rules of tools/asset_library/retrieve_import.py."""
    # The status and the reason a record imports as its pack are library bookkeeping: the messages do not name them.
    if row.get('status') not in USABLE:
        raise LibraryError('LIBRARY_STATUS: this record is not importable; take another hit from the retrieve search')
    outputs = row.get('outputs') or {}
    if not outputs.get('mjcf') or row.get('articulated') is None:
        raise LibraryError('LIBRARY_STATUS: this record has no validated scene object')
    if fmt not in (None, 'glb', 'mjcf'):
        raise LibraryError('format is glb or mjcf')
    pack = row['articulated'] or row['status'] == 'deviation' or fmt == 'mjcf' or not outputs.get('glb')
    if pack and fmt == 'glb':
        raise LibraryError('LIBRARY_STATUS: this record imports only as its MJCF pack (format mjcf)')
    if pack:
        mjcf = PurePosixPath(outputs['mjcf'])
        return 'mjcf', str(mjcf.parent), mjcf.name
    return 'glb', outputs['glb'], None


def stored_pieces(entry):
    """Collision OBJ files of a one-body record pack (process.py assemble(): body part0 at the origin, its group-3 mesh
    geoms in the GLB import frame), as paths relative to the pack directory; None when the pack is not that shape."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(entry)
    bodies = root.findall('./worldbody/body')
    placed = {'pos', 'quat', 'euler', 'axisangle', 'xyaxes', 'zaxis'}
    if len(bodies) != 1 or bodies[0].findall('.//body') or placed & set(bodies[0].attrib):
        return None
    files = {m.get('name'): m.get('file') for m in root.findall('./asset/mesh')}
    geoms = [g for g in bodies[0].findall('geom') if g.get('group') == '3']
    if not geoms or any(g.get('type') != 'mesh' or g.get('mesh') not in files or placed & set(g.attrib) for g in geoms):
        return None
    return [files[g.get('mesh')] for g in geoms]


def copy_record(config, record_id, target, fmt=None, row=None):
    """Copy the chosen output of one record into the new directory `target`. Returns (kind, entry, row, asset_source):
    kind 'glb' (target/model.glb, plus the record's stored collision pieces in target/collision/ when its pack has
    them, so an import never decomposes the record again) or 'mjcf' (the pack, entry inside it). An 'mjcf' record's
    look (metal, roughness, texture maps: the pack's MTL files keep only the base colour) comes back as
    asset_source['look'], its texture paths relative to the pack directory (scene_look places it). row: the record when
    the caller has read it (no second catalogue fetch)."""
    row = row or record(config, record_id)
    kind, path, entry = choose(row, fmt)
    look_path = str(PurePosixPath(path).parent / RECORD_LOOK) if kind == 'mjcf' else None
    try:
        found = fetch(config, [path, look_path] if look_path else [path])
    except LibraryError as exc:
        if not (look_path and str(exc).startswith('LIBRARY_PATH')):
            raise
        look_path, found = None, fetch(config, [path])  # a record without a look: the pack's own colours
    source = found[path]
    target = Path(target)
    if kind == 'glb':
        target.mkdir(parents=True)
        shutil.copyfile(source, target / 'model.glb')
        _copy_pieces(config, row, target / RECORD_PIECES)
    else:
        shutil.copytree(source, target, symlinks=False)
    hashes = {p.relative_to(target).as_posix(): file_sha(p) for p in sorted(target.rglob('*')) if p.is_file()}
    # host:path (scp style), a mark only: the seal refuses absolute paths in evidence because it would follow them.
    mark = f'{config.get("host") or socket.gethostname()}:{path}'
    # Provenance only: the record's quality fields (status, worst_col02_mm, ...) stay in the catalogue, out of the
    # scene the agent builds. `format` is the copied output, so checks/mj.py knows the collision is the library's pack.
    asset_source = dict(library_id=row['asset_id'], library_path=mark, sha256=hashes, format=kind,
                        license=row.get('license'), attribution=row.get('attribution'), source=row.get('source'))
    if look_path:
        look = json.loads(found[look_path].read_text(encoding='utf-8'))
        asset_source['look'] = _retarget(look, PurePosixPath(path).name + '/', '')
    return kind, entry, row, asset_source


def _copy_pieces(config, row, target):
    """The record pack's collision OBJs into `target` (piece_<k>.obj); nothing when the record has no pack or its pack
    has another shape (the import then decomposes the GLB)."""
    if not (row.get('outputs') or {}).get('mjcf'):
        return
    mjcf = str(PurePosixPath(row['outputs']['mjcf']))
    try:
        names = stored_pieces(fetch(config, [mjcf])[mjcf].read_text(encoding='utf-8'))
    except LibraryError as exc:
        if str(exc).startswith('LIBRARY_PATH'):
            return
        raise
    if not names:
        return
    paths = [str(PurePosixPath(mjcf).parent / name) for name in names]
    found = fetch(config, paths)
    target.mkdir()
    for k, path in enumerate(paths):
        shutil.copyfile(found[path], target / f'piece_{k}.obj')


def scene_look(look, name):
    """The record look of asset_source['look'] as evidence/look/<name>.json: object `name`, texture paths under <name>/
    (where the pack directory lands in the scene)."""
    return {**_retarget(look, '', f'{name}/'), 'object': name}


def _retarget(look, old, new):
    def move(slot):
        if isinstance(slot, dict) and isinstance(slot.get('path'), str) and slot['path'].startswith(old):
            return {**slot, 'path': new + slot['path'][len(old):]}
        return slot
    return {**look, 'materials': {m: {k: move(v) for k, v in fields.items()} for m, fields in look['materials'].items()}}
