"""Every part.json of a checkout: validation and derived-property refresh."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from ars.base.records.artifacts import atomic_json
from ars.base.contracts.robots.parts import validate_facets, validate_part, validate_tags, validate_taxonomy, validate_relations
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.facets import derive
from ars.world.robots.parts.ports import read_standards

PACK_ROOTS = ('content/robots',)


def part_files(repo):
    repo = Path(repo)
    return sorted(p for root in PACK_ROOTS for p in (repo / root).rglob('part.json'))


def has_joints(pack):
    """Whether a part's model has joints; a pack whose model lives outside it (a source checkout) counts as jointed."""
    if not (pack / 'manifest.json').is_file():
        return False  # an index entry with no model has no dynamics to step
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    entry = pack / manifest['entry'] if manifest.get('source') == 'local_robot' and manifest.get('entry') else None
    if entry is None or not entry.is_file():
        return True
    return any(node.tag in ('joint', 'freejoint') for node in ET.parse(entry).iter())


def verified_evidence(pack, part):
    """A committed part with joints carries the checklist evidence of its step (`timestep_checks.json`) and, when a
    candidate passes, the verified step it chose; one with no passing step has none and composition refuses it. A part
    without joints (a sensor) has no dynamics to verify."""
    from ars.world.robots.adapters.verified import PROPERTY, verified_timestep
    from ars.world.robots.parts.timestep import EVIDENCE, SCHEMA
    field = part.get('properties', {}).get(PROPERTY)
    step = None if field is None else verified_timestep(part, part['pack'])
    path = pack / EVIDENCE
    if not path.is_file():
        if step is not None:
            raise ValueError(f'{PROPERTY} {step:g} s has no {EVIDENCE}')
        if has_joints(pack):
            verified_timestep(part, part['pack'])  # raises: measure it with verify-timestep
        return
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('schema') != SCHEMA or record.get('verified_timestep_s') != step:
        raise ValueError(f'{EVIDENCE} does not verify {PROPERTY} {step} s')


def validate_all(repo):
    repo = Path(repo).resolve()
    standards = read_standards(repo)
    facets = validate_facets(json.loads((repo / 'content/robots/facets.json').read_text(encoding='utf-8')))
    rows, problems = [], []
    taxonomy = validate_taxonomy(json.loads((repo / 'content/robots/taxonomy.json').read_text(encoding='utf-8')))
    validate_relations(json.loads((repo / 'content/robots/relations.json').read_text(encoding='utf-8')), taxonomy)
    for path in part_files(repo):
        pack = path.parent.relative_to(repo).as_posix()
        try:
            part = validate_part(json.loads(path.read_text(encoding='utf-8')))
            if part['pack'] != pack:
                raise ValueError(f'pack field {part["pack"]!r} does not name its directory {pack}')
            for port in part['ports']:
                standard = port['standard']['value']
                if standard == '*' and port['direction'] == 'provides':
                    continue
                if standard is not None and standard not in standards['standards']:
                    raise ValueError(f"port {port['id']}: unknown standard {standard}")
            validate_tags(part.get('tags', {}), facets, taxonomy)
            verified_evidence(path.parent, part)
            rows.append({'pack': pack, 'roles': part['roles'], 'ports': [f"{p['direction']}:{p['kind']}:{p['standard']['value']}" for p in part['ports']]})
        except ValueError as error:
            problems.append({'pack': pack, 'error': str(error)})
    return {'tags': ['structure'], 'parts': rows, 'problems': problems, 'standards': len(standards['standards']), 'facets': len(facets['facets']),
            'contract': 'PASS' if not problems else 'FAIL'}


def derive_all(repo, cache_root, packs=None):
    repo = Path(repo).resolve()
    done = []
    for path in part_files(repo):
        pack = path.parent
        if packs and pack.name not in packs: continue
        root = pack_source_root(pack / 'manifest.json', repo=repo)
        prepared = RobotManager(root, cache_root).prepare(pack / 'manifest.json')
        part = derive(validate_part(json.loads(path.read_text(encoding='utf-8'))), prepared.ir)
        atomic_json(path, part)
        done.append({'pack': pack.relative_to(repo).as_posix(), 'properties': {k: v['value'] for k, v in part['properties'].items()}})
    return {'tags': ['structure'], 'derived': done}
