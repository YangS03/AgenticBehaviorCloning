"""Composition specs on disk: reading, part references and identity."""
import json
from pathlib import Path
from ars.world.assets.sources import contained, digest
from ars.base.contracts.robots.parts import assembly_id, validate_composition  # noqa: F401


def read_spec(path):
    return validate_composition(json.loads(Path(path).read_text(encoding='utf-8')))


def named_elsewhere(repo, pack):
    """'; a pack named <name> is at <paths>' for the catalogue packs (the part roots the search lists) whose directory
    has the name of `pack`, else ''."""
    from ars.world.robots.parts.registry import part_files
    name = Path(pack).name
    found = [p.parent.relative_to(repo).as_posix() for p in part_files(repo)
             if p.parent.name == name and (p.parent / 'manifest.json').is_file()]
    if not found:
        return ''
    return f'; a pack named {name} is at {found[0]}' if len(found) == 1 else f'; packs named {name} are at ' + ', '.join(found)


def resolve_part(repo, ref):
    """The pack directory a spec part reference names (repo-relative, or absolute for generated parts outside the
    checkout), checked against its manifest sha256 when one is given."""
    pack = Path(ref['pack']) if Path(ref['pack']).is_absolute() else contained(Path(repo), ref['pack'])
    manifest = pack / 'manifest.json'
    if not manifest.exists():
        raise ValueError(f'composition part {ref["pack"]}: manifest.json not found' + named_elsewhere(Path(repo), ref['pack']))
    if 'sha256' in ref and digest(manifest) != ref['sha256']:
        raise ValueError(f'composition part {ref["pack"]}: manifest sha256 mismatch')
    return pack
