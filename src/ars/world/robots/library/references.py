"""Relative source references for locally authored robot packs, resolved by path."""
import hashlib
import os
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import atomic_json
from ars.world.assets.sources import contained, digest
from ars.base.contracts.validate import read_json
from ars.world.robots.library.cache import publish, staging_directory
from ars.world.robots.model import PreparedRobot, fingerprint


def reference_digest(path):
    content = path.read_bytes()
    if b'\0' not in content[:8000]:
        content = content.replace(b'\r\n', b'\n')
    return hashlib.sha256(content).hexdigest()


def resolve_references(root, rows):
    """{absolute path: sha256} of every file the pack's provenance `references` rows name, read where each row points
    (relative to the pack directory `root`). Resolution goes by path: a referenced file whose content differs from the
    digest recorded at import is loaded as it is now; a missing one is an error."""
    files = {}
    for row in rows:
        if Path(row['path']).is_absolute(): raise ValueError('reference must be relative')
        source = (root / row['path']).resolve()
        for name in row['files']:
            path = contained(source, name)
            if not path.is_file():
                raise FileNotFoundError(f"robot reference missing: {name} under {row['path']} (resolved {source})")
            files[str(path)] = digest(path)
    return files


def source_references(out, components, source_root):
    rows = []
    for manifest, prepared in components:
        manifest = Path(manifest).resolve()
        folder = manifest if manifest.is_dir() else manifest.parent
        sidecar = folder / 'provenance.json'
        if sidecar.exists():
            for row in read_json(sidecar).get('references', []):
                rows.append({**row, 'path': Path(os.path.relpath(folder / row['path'], out)).as_posix()})
        if prepared.ir.source.get('source') == 'local_robot':
            repo = next((p for p in (folder, *folder.parents) if (p / '.git').exists()), folder)
            rows.append({'path': Path(os.path.relpath(repo, out)).as_posix(),
                         'files': {(folder / name).relative_to(repo).as_posix(): sha
                                   for name, sha in prepared.ir.source['files'].items()}})
        elif not sidecar.exists():
            rows.append({'path': Path(os.path.relpath(source_root, out)).as_posix(),
                         'files': {name: reference_digest(contained(source_root, name))
                                   for name in prepared.ir.source['files']}})
    return rows


def referenced_paths(out, rows):
    """{resolved file: its path as the `references` rows of the pack at `out` spell it}. A checkout may symlink its
    Menagerie: a published path must go through the checkout, never through the link's target on this machine."""
    out = Path(out).resolve()
    paths = {}
    for row in rows:
        source = out / row['path']
        for name in row['files']:
            paths[(source / name).resolve()] = Path(os.path.normpath(source / name))
    return paths


def component_record(ir, root, provenance, *, stage_roots=None):
    """Hash the compiled component with source-relative resource names for publication."""
    if 'references' not in ir.source:
        return {'ir_sha256': ir.sha256, 'source': ir.source, 'provenance': provenance}
    model = ir.to_dict()
    source = model['source']
    root = Path(root).resolve()
    # A checkout may symlink its Menagerie. Use the reference as authored by the pack.
    def stage_name(path, relative):
        for base, prefix in stage_roots or ():
            if path.is_relative_to(base):
                return prefix / path.relative_to(base)
        return relative

    names = {}
    digests = {}
    for row in (provenance or {}).get('references', []):
        for name in row['files']:
            relative = Path(row['path']) / name
            path = str((root / relative).resolve())
            names[path] = stage_name(Path(path), relative).as_posix()
    if source['source'] == 'mujoco_menagerie':
        for name in source['files']:
            path = root / name
            digests[str(path)] = source['files'][name] = reference_digest(path)

    def stable(path, sha):
        # A referenced file's content as read now, line-ending neutral (not the digest recorded at import).
        if path not in digests and path in names:
            digests[path] = reference_digest(Path(path))
        return digests.get(path, sha)

    def portable(path):
        return names[path] if path in names else Path(path).relative_to(root).as_posix()

    for field in ('asset_digests', 'references'):
        if field in source:
            source[field] = {portable(path): stable(path, sha) for path, sha in source[field].items()}
    if stage_roots:
        # Generated intermediate MJCF contains paths relative to the requested output.
        # Seal the same XML with checkout-relative resource names at every output depth.
        entry = root / source['entry']
        xml = ET.parse(entry).getroot()
        for asset in xml.findall('./asset/*[@file]'):
            path = str((entry.parent / asset.get('file')).resolve())
            asset.set('file', portable(path))
        source['files'][source['entry']] = hashlib.sha256(ET.tostring(xml, encoding='utf-8')).hexdigest()
        # Publish the intermediate's reference table in the same coordinate system as its seal.
        refs = []
        for row in provenance['references']:
            directory = (root / row['path']).resolve()
            refs.append({**row, 'path': stage_name(directory, Path(row['path'])).as_posix()})
        provenance = {**provenance, 'references': refs, 'files': source['files']}
    if source['source'] == 'local_robot' and source.get('references'):
        source['revision'] = fingerprint({'files': source['files'], 'references': source['references']})
    if source.get('asset_digests'):
        xml = ET.fromstring(model['native']['xml'])
        for asset in xml.findall('./asset/*[@file]'):
            asset.set('file', portable(asset.get('file')))
        model['native']['xml'] = ET.tostring(xml, encoding='unicode')
        if stage_roots:
            model['native']['assets'] = ET.tostring(xml.find('asset'), encoding='unicode')
        for kind in ('meshes', 'textures'):
            for asset in model['resources'][kind]:
                if asset['file']:
                    asset['sha256'] = stable(asset['file'], asset['sha256'])
                    asset['file'] = portable(asset['file'])
    return {'ir_sha256': fingerprint(model), 'source': source, 'provenance': provenance}


def prepare_references(manager, manifest_path, manifest, semantics, files, revision, references, passive, initial_joints,
                       initial_ctrl=None, controller_mode=None):
    from ars.world.robots.importers.mjcf import parse, IMPORTER_VERSION
    from ars.world.robots.validation import validate_semantics
    from ars.base.contracts.robots import controller
    import mujoco
    source = {'source': manifest['source'], 'revision': revision, 'files': files,
              'references': references, 'entry': manifest['entry'], 'pack_id': manifest['id'],
              'manifest_sha256': digest(manifest_path)}
    from ars.world.robots.manager import actuator_limits
    limits = actuator_limits(manifest_path)
    if limits: source['actuator_limits'] = limits
    entry = manager.source_root / manifest['entry']
    ir = parse(entry, source, semantics, manifest.get('overrides', []), initial_joints, passive=passive, initial_ctrl=initial_ctrl,
               controller_mode=None if controller_mode is None else (controller_mode, controller.load(Path(manifest_path).parent)))
    validate_semantics(ir, passive=passive)
    root = ET.fromstring(ir.native['xml'])
    compiler = root.find('compiler')
    options = {} if compiler is None else compiler.attrib.copy()
    allowed = {str(manager.source_root / name) for name in files} | references.keys()
    for node in root.findall('./asset/*'):
        if 'file' not in node.attrib: continue
        path = (entry.parent / options.get('meshdir' if node.tag == 'mesh' else 'texturedir', '') / node.get('file')).resolve()
        if str(path) not in allowed: raise ValueError('unlisted robot reference: ' + str(path))
        source.setdefault('asset_digests', {})[str(path)] = references.get(str(path)) or files[path.relative_to(manager.source_root).as_posix()]
        node.set('file', str(path))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None); compiler.attrib.pop('texturedir', None)
    ir.native['xml'] = ET.tostring(root, encoding='unicode')
    # The resolved XML lives in the cache, not beside the entry: resource files point at the same referenced sources.
    for kind in ('meshes', 'textures'):
        for resource in ir.resources.get(kind, []):
            if resource['file']: resource['file'] = str((entry.parent / resource['file']).resolve())
    key = fingerprint({'ir': ir.sha256, 'importer': IMPORTER_VERSION, 'mujoco': mujoco.__version__})
    target = manager.cache / key
    def cached():
        bundle = read_json(target / 'bundle.json')
        if any(digest(contained(target, p)) != sha for p, sha in bundle.items()):
            raise ValueError('prepared model cache was modified')
        return PreparedRobot(ir, target, target / 'ars_resolved.xml')

    if target.exists():
        return cached()
    stage = staging_directory(manager.cache, 'prepare')
    try:
        (stage / 'ars_resolved.xml').write_text(ir.native['xml'], encoding='utf-8')
        atomic_json(stage / 'ir.json', {'model': ir.to_dict(), 'sha256': ir.sha256})
        atomic_json(stage / 'bundle.json', {p.name: digest(p) for p in stage.iterdir() if p.is_file()})
        if not publish(stage, target):
            return cached()
        return PreparedRobot(ir, target, target / 'ars_resolved.xml')
    finally:
        if stage.exists():
            shutil.rmtree(stage)
