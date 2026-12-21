"""Contacts of the video understanding against the task tree and the scene (numbers only, no verdicts).

Contacts are evidence/video.json `contacts[]` (agent_workflows_verified/flows/human2sim/FLOW.md#deliverables-and-dependencies); the task tree is `<D>`/evidence/bt.json. A contact maps
to the node it names, else to every node whose pre or post args name its object. An object is a scene object, root
body or particle entity (cloth, soft, rod), or ``<object>/<shape pattern>`` for some of its shapes; it is missing when
none of them carries the name before the slash. For each `in_way` contact the gap and overlap between its object's world
box at the start and the target region: the box of its `target` (default: the first post arg of the last node) at the
start, or at the last trial sample with --samples. Boxes come from ``ars inspect`` (aabb) in a subprocess of this
interpreter; it measures shapes only, so a row whose object or target is a particle entity names that instead of a gap
(the editor's ars_cloth_state gives a cloth's bbox).

  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.contacts --scene <scene root> [--samples <trial samples>]
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from . import records

SCHEMA = 'ars.h2s-contact-coverage.v1'
HELP = ('Contacts of the video understanding (<scene>/evidence/video.json contacts[]) against the scene, numbers only: '
        'contacted objects missing from scene.json, and for each in_way contact the gap and overlap between its object '
        'and its target region (--samples: where the trial leaves the target).')
PARTICLE_ENTITIES = ('cloths', 'softs', 'rods')  # scene.json lists of particle entities: no shapes for `ars inspect`


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _args(node):
    return {a for c in (node.get('pre') or []) + (node.get('post') or []) for a in c.get('args') or []}


def _box_gap(a, b):
    """(gap, xy gap) in m between boxes [[low], [high]] and the overlap volume over the volume of a."""
    low, high = [max(x, y) for x, y in zip(a[0], b[0])], [min(x, y) for x, y in zip(a[1], b[1])]
    apart = [max(0., l - h) for l, h in zip(low, high)]
    volume = 1.
    for l, h in zip(a[0], a[1]):
        volume *= max(h - l, 1e-9)
    inside = 1.
    for l, h in zip(low, high):
        inside *= max(h - l, 0.)
    return sum(d * d for d in apart) ** .5, (apart[0] ** 2 + apart[1] ** 2) ** .5, inside / volume


def coverage(contacts, nodes, scene, bounds=None):
    """The report for `contacts` (video.json rows), bt.json `nodes` (None: no task tree, no node mapping), scene.json
    `scene` and ``bounds(objects) -> ({object: start box}, {object: target-time box})`` (only called for in_way contacts)."""
    particles = ({e['name'] for key in PARTICLE_ENTITIES for e in scene.get(key) or []}
                 | {e['name'] for e in (scene.get('cloth_uipc') or {}).get('cloths') or []})
    names = {o['name'] for o in scene.get('objects') or []} | {b['name'] for b in scene.get('bodies') or []} | particles
    ids = {n['id'] for n in nodes or []}
    mapped, unmapped, missing, obstructing = [], [], [], []
    last = next((c['args'][0] for c in nodes[-1].get('post') or [] if c.get('args')), None) if nodes else None
    for contact in contacts:
        cid, item = contact.get('id'), contact.get('object', '')
        if nodes is None:
            pass
        elif contact.get('node'):
            if contact['node'] in ids:
                mapped.append(dict(id=cid, nodes=[contact['node']], by='node'))
            else:
                unmapped.append(dict(id=cid, object=item, reason=f"node {contact['node']!r} is not in bt.json"))
        else:
            hits = [n['id'] for n in nodes if item in _args(n)]
            (mapped.append(dict(id=cid, nodes=hits, by='args')) if hits else
             unmapped.append(dict(id=cid, object=item, reason='no node names it')))
        if item.split('/', 1)[0] not in names:
            missing.append(dict(id=cid, object=item))
        elif contact.get('relation') == 'in_way':
            obstructing.append(dict(id=cid, object=item, target=contact.get('target') or last))
    for row in obstructing:
        unmeasured = [n for n in (row['object'], row['target']) if n and n.split('/', 1)[0] in particles]
        if unmeasured:
            row['no_box'] = f'{unmeasured[0]} is a particle entity: no shape box (ars_cloth_state reports a cloth bbox)'
    measured = [o for o in obstructing if 'no_box' not in o]
    if measured and bounds is not None:
        start, end = bounds(sorted({o['object'] for o in measured} | {o['target'] for o in measured if o['target']}))
        for row in measured:
            box, region = start.get(row['object']), end.get(row['target'])
            if box and region:
                gap, flat, overlap = _box_gap(box, region)
                row.update(gap_m=round(gap, 4), gap_xy_m=round(flat, 4), overlap_frac=round(overlap, 4), bounds=box, target_bounds=region)
    mapping = {} if nodes is None else dict(mapped=mapped, unmapped=unmapped)
    return dict(schema=SCHEMA, contacts=len(contacts), **mapping, missing_objects=missing, in_way=obstructing)


def ars_bounds(scene_root, samples, device):
    """bounds() through `ars inspect`: start boxes, and target boxes at the last sample (start without samples)."""
    def run(objects):
        with tempfile.TemporaryDirectory(prefix='h2s-contacts-') as temp:
            request = dict(scene=str(Path(scene_root) / 'scene.json'), device=device, measures=['aabb'], objects=objects, cameras=[],
                           at=[0, -1],
                           **({'samples': str(samples)} if samples else {}))
            path = Path(temp) / 'request.json'
            path.write_text(json.dumps(request), encoding='utf-8')
            proc = subprocess.run([sys.executable, '-B', '-m', 'ars', 'inspect', str(path)], capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError('ars inspect failed: ' + (proc.stderr or proc.stdout)[-1000:])
        result = json.loads(proc.stdout[re.search(r'^\{', proc.stdout, re.M).start():])  # after Warp's start banner
        last = max(r['sample'] for r in result['aabb'])
        return ({r['object']: r['bounds'] for r in result['aabb'] if r['sample'] == 0},
                {r['object']: r['bounds'] for r in result['aabb'] if r['sample'] == last})
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(prog='contacts', description=HELP)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--samples', type=Path, help='trial samples: target regions at the last sample')
    parser.add_argument('--contacts', type=Path, help='a JSON file with contacts[] (default: <scene>/evidence/video.json)')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    contacts = _read(args.contacts or args.scene / 'evidence' / 'video.json').get('contacts') or []
    tree = records.path(args.scene, 'evidence/bt.json')
    nodes = (_read(tree).get('nodes') or []) if tree.is_file() else None
    print(json.dumps(coverage(contacts, nodes, _read(args.scene / 'scene.json'), ars_bounds(args.scene, args.samples, args.device)), indent=1))


if __name__ == '__main__':
    main()
