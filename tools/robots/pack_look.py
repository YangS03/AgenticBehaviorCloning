"""Give a robot pack its real appearance: `python tools/robots/pack_look.py <pack dir>...`.

A pack's `look` (in `hand.json` for packs built by import_menagerie_hand.py, else in `provenance.json`) records what
the real product looks like, for vendor models that only carry debug or converter-default colours:
`materials` (name -> {rgba, metallic, roughness}) adds or restyles <asset><material>; rgba is the display (sRGB) colour
like every robot-pack MJCF rgba, metallic/roughness are MuJoCo material attributes that base.contracts.render.source_material
carries to the renderers. `geoms` rows ({"material": name} plus any of "mesh", "name", "body": regexes searched in the
geom's mesh, geom and parent-body names; every given key must match; first matching row wins) give each matching geom
that material and drop its rgba (a geom rgba overrides the material colour). `source` cites the vendor pages or photos
the colours were read from. Only appearance attributes change: the compiled physics is the same.

The command rewrites the pack's own model (manifest `entry`, local packs only) and refreshes its SHA256 in provenance
`files`. A composed library entry (provenance `components`, built by `ars robots assemble`) takes the looks of its
parts: the arm's rows apply to unprefixed names, the gripper's to `gripper__` names (its materials keep that prefix),
exactly as re-assembling from the restyled parts would colour it.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
PARTS = ('content/robots',)
GRIPPER_PREFIX = 'gripper__'  # ars.world.robots.parts.compose names of the attached part


def read(path):
    """(text with LF newlines, the file's newline): packs keep the line endings they were committed with."""
    raw = path.read_bytes().decode('utf-8')
    return raw.replace('\r\n', '\n'), '\r\n' if '\r\n' in raw else '\n'


def write(path, text, newline):
    with open(path, 'w', encoding='utf-8', newline=newline) as out:
        out.write(text)


def fmt(values):
    return ' '.join(format(float(v), 'g') for v in values)


def apply_look(root, look, prefix='', skip=()):
    """Restyle the MJCF tree `root` in place. `prefix`: names of the look's materials and of the geoms it may touch carry
    this prefix (a composed part); geoms whose mesh/name starts with one of `skip` are left to another part's look."""
    assets, added = root.find('asset'), 0
    for name, row in look['materials'].items():
        name = prefix + name
        node = next((n for n in assets.findall('material') if n.get('name') == name), None)
        if node is None:
            node = ET.Element('material', name=name)
            assets.insert(added, node)
            added += 1
        node.set('rgba', fmt(row['rgba']))
        for key in ('metallic', 'roughness'):
            node.set(key, format(row[key], 'g'))

    def own(value):
        if value is None:
            return None
        if any(value.startswith(s) for s in skip) or not value.startswith(prefix):
            return False
        return value[len(prefix):]

    def visit(body):
        body_name = own(body.get('name', '')) or ''
        for geom in body.findall('geom'):
            names = {'mesh': own(geom.get('mesh')), 'name': own(geom.get('name')), 'body': body_name}
            if False in (names['mesh'], names['name']):
                continue
            for row in look['geoms']:
                keys = [k for k in ('mesh', 'name', 'body') if k in row]
                if all(names[k] is not None and re.search(row[k], names[k]) for k in keys):
                    geom.attrib.pop('rgba', None)
                    geom.set('material', prefix + row['material'])
                    break
        for child in body.findall('body'):
            visit(child)
    visit(root.find('worldbody'))


def pack_dir(pack_id):
    return next(m.parent for p in PARTS for m in (REPO / p).rglob('manifest.json') if m.parent.name == pack_id)


def read_look(pack):
    for name in ('hand.json', 'provenance.json'):
        path = pack / name
        if path.exists():
            look = json.loads(path.read_text(encoding='utf-8')).get('look')
            if look is not None:
                return look
    return None


def part_look(component):
    """A component's look. An intermediate stage of a multi-stage composition (`stage-<n>`, no pack of its own) has
    none when its own parts have none; staged parts with a look are not restyled by this tool."""
    pack_id = component['source']['pack_id']
    if any(m.parent.name == pack_id for p in PARTS for m in (REPO / p).rglob('manifest.json')):
        return read_look(pack_dir(pack_id))
    nested = (component.get('provenance') or {}).get('components', [])
    if not nested or any(part_look(c) is not None for c in nested):
        raise SystemExit(f'{pack_id}: composed stage whose parts carry a look; restyle the parts and re-assemble')
    return None


def looks_of(pack):
    """[(look, prefix, skip)] that make the pack's model: its own look, or a composed entry's part looks."""
    own = read_look(pack)
    if own is not None:
        return [(own, '', ())]
    components = json.loads((pack / 'provenance.json').read_text(encoding='utf-8')).get('components', [])
    rows = []
    for i, component in enumerate(components):
        look = part_look(component)
        if look is not None:
            rows.append((look, GRIPPER_PREFIX if i else '', () if i else (GRIPPER_PREFIX,)))
    return rows


def model_path(pack):
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['source'] != 'local_robot':
        raise SystemExit(f'{pack}: {manifest["source"]} model; the look applies to local pack models only')
    return pack / manifest['entry']


def restyled(pack):
    """(model path, current text, restyled text)."""
    path = model_path(pack)
    text, _ = read(path)
    root = ET.fromstring(text, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    for look, prefix, skip in looks_of(pack):
        apply_look(root, look, prefix, skip)
    out = ET.tostring(root, encoding='unicode')
    if ' />' not in text:  # ElementTree writes '<x />'; keep the model's own '<x/>'
        out = out.replace(' />', '/>')
    return path, text, out + ('\n' if text.endswith('\n') and not out.endswith('\n') else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('packs', nargs='+', type=Path)
    for pack in parser.parse_args().packs:
        pack = pack.resolve()
        path, _, out = restyled(pack)
        write(path, out, read(path)[1])
        provenance = pack / 'provenance.json'
        rel = path.relative_to(pack).as_posix()
        text, newline = read(provenance)
        old = json.loads(text).get('files', {}).get(rel)
        if old is not None:
            write(provenance, text.replace(old, hashlib.sha256(path.read_bytes()).hexdigest()), newline)
        print(pack.relative_to(REPO).as_posix(), rel)


if __name__ == '__main__':
    main()
