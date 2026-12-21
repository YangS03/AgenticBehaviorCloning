"""Content and binding identity for the existing imported robot owner."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import islice
import hashlib
import json
from pathlib import Path

from ars.world.assets.sources import contained, digest
from ars.base.contracts.robots.pack import read_manifest


def _verify_files(pool, root, files, message):
    def verify(item):
        name, expected = item
        if digest(contained(root, name)) != expected:
            raise ValueError(message + name)
    pending = iter(files.items())
    while batch := tuple(islice(pending, 8)):
        # Consume every result in input order; the caller closes the pool on error.
        for _ in pool.map(verify, batch):
            pass


def identity(execution):
    instances = {item.name:item for item in execution.config.model_robots}
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for binding in execution.model_bindings:
            instance = instances[binding.instance]
            manifest, semantics = read_manifest(instance.pack, instance.pack_sha256)
            roots = {a.name: a.source_root or instance.source_root for a in instance.attachments}
            sources = [(binding.source, instance.source_root)]
            while sources:
                source, root = sources.pop()
                _verify_files(pool, root, source['files'],
                              'checkpoint asset content mismatch: ')
                if source.get('attachment_source'):
                    name = source.get('composition', {}).get('name')
                    sources.append((source['attachment_source'], roots.get(name, instance.source_root)))
            for attachment in instance.attachments:
                read_manifest(attachment.pack, attachment.pack_sha256)
            # Verify the prepared dependency closure too: IK consumes this bundle.
            xml = Path(binding.kinematic_xml)
            bundle_root = next((parent for parent in xml.parents if (parent/'bundle.json').is_file()), None)
            if bundle_root is None:
                raise ValueError('checkpoint prepared asset manifest missing')
            bundle = json.loads((bundle_root/'bundle.json').read_text(encoding='utf-8'))
            _verify_files(pool, bundle_root, bundle,
                          'checkpoint prepared asset content mismatch: ')
            record=asdict(binding)
            record.pop('kinematic_xml')
            record['prepared_files']=bundle
            objective=(getattr(instance,'ik',None) or {}).get('objective')
            if objective:
                # Agent IK objectives are content: the file must still match its revision hash.
                if digest(Path(objective['path'])) != objective['sha256']:
                    raise ValueError('checkpoint IK objective content mismatch: ' + objective['path'])
                record['ik_objective_sha256']=objective['sha256']
            records.append(record)
    return records



def portable_assets(assets):
    """`identity` records without what only names the Git checkout the sources were read from. A sealed scene carries
    the same source files in a repository of its own, so its commit differs, and with it the digest of the IR, which
    contains the commit. The digests of the source and prepared files, the bindings and the semantics stay."""
    def unnamed(source):
        source = {k:v for k,v in source.items() if k != 'revision'}
        if source.get('attachment_source'):
            source['attachment_source'] = unnamed(source['attachment_source'])
        if isinstance(source.get('composition'), dict):
            source['composition'] = {k:v for k,v in source['composition'].items() if k not in ('parent','child')}
        return source
    return [{**{k:v for k,v in record.items() if k != 'model_sha256'}, 'source':unnamed(record['source']),
             'prepared_files':{k:v for k,v in record['prepared_files'].items() if Path(k).name != 'ir.json'}}
            for record in assets]


def portable_config(config):
    value=config.to_dict()
    for item in value.get('objects', []):
        if item.get('pack_sha256'):
            item.pop('source_root', None)
            item.pop('pack', None)
    environment = (value.get('lighting') or {}).get('environment') or {}
    if environment.get('hdr'):  # a file of the ARS checkout or of the unpacked scene: its folder differs between machines
        environment['hdr'] = Path(environment['hdr']).name
    from ars.base.contracts.scene.repo import mesh_collections
    for _, field, items in mesh_collections(value):
        for item in items:
            mesh = item.get(field)
            if mesh and mesh.get('sha256'):
                mesh.pop('root', None)
    for robot in value.get('model_robots',[]):
        robot.pop('source_root',None)
        robot.pop('pack',None)
        if isinstance(robot.get('ik'),dict) and 'objective' in robot['ik']:robot['ik']['objective'].pop('path',None)
        for attachment in robot.get('attachments',[]):
            attachment.pop('pack',None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
