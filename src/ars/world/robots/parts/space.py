"""Checked single-arm alternatives on wheeled, legged and humanoid roots."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ars.base.records.artifacts import atomic_json
from ars.base.contracts.robots.parts import ports_of, value
from ars.world.robots.parts.checks import torque_checks
from ars.world.robots.parts.compose import compose_tree
from ars.world.robots.parts.index import build


TEMPLATES = {'support.mobile_base': 'mobile_manipulator', 'support.legged': 'legged_manipulator',
             'support.humanoid': 'humanoid_extra_arm'}


def build_space(repo, source_root, cache_root, output, *, only=None, root=None, arm=None):
    repo, source_root, cache_root = repo.resolve(), source_root.resolve(), cache_root.resolve()
    index = build(repo)
    nodes, roots, refused = {}, defaultdict(list), []
    cache_root.mkdir(parents=True, exist_ok=True)
    output = Path(output)

    def node(kind, **fields):
        document = dict(type=kind, **fields)
        key = kind + ':' + sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
        nodes[key] = document
        return key

    # Retain alternative mounts outside a scoped rebuild.
    remaining = defaultdict(list)
    if output.is_file():
        previous = json.loads(output.read_bytes())
        nodes.update(previous['nodes'])
        for template, keys in previous['roots'].items():
            for key in keys:
                old = nodes[key]
                if template not in TEMPLATES.values() or (only and only != template) or (root and root != old['part']):
                    roots[template].append(key)
                elif arm:
                    for port, choice in old['ports'].items():
                        remaining[template, old['part'], port].extend(
                            k for k in nodes[choice]['alternatives'] if nodes[k]['part'] != arm)

    for base in index['parts'].values():
        klass = value(base.get('tags', {}).get('ars:class', ''))
        template = TEMPLATES.get('.'.join(klass.split('.')[:2]))
        if not template or (only and only != template) or (root and root != base['pack']):
            continue
        for mount in ports_of(base, 'provides'):
            if mount['kind'] not in ('mech.fixture_top', 'mech.rail', 'mech.shoulder_socket', 'mech.base_pattern'):
                continue
            alternatives = remaining[template, base['pack'], mount['id']]
            for child in index['parts'].values():
                if 'arm' not in child['roles'] or (arm and child['pack'] != arm):
                    continue
                for socket in ports_of(child, 'accepts', 'mech.base_pattern'):
                    edge = dict(parent='root', port=mount['id'], child_port=socket['id'],
                                child=dict(instance='arm', part=dict(pack=child['pack'])))
                    spec = dict(schema='ars.robot-composition.v1', name=template, edges=[edge],
                                root=dict(instance='root', part=dict(pack=base['pack'])))
                    with TemporaryDirectory(dir=cache_root) as folder:
                        pack = Path(folder) / 'assembly'
                        try:
                            result = compose_tree(spec, pack, repo=repo, cache_root=cache_root, source_root=source_root)
                        except ValueError as error:
                            refused.append(dict(spec=spec, reason=str(error)))
                            continue
                        torque = torque_checks(pack / 'manifest.json')
                        failed = [row for row in torque if row['passed'] is False]
                        if failed:
                            refused.append(dict(spec=spec, reason='torque', checks=failed))
                            continue
                        options = dict(part=child['pack'], port=socket['id'], assembly_id=result['assembly_id'],
                                       adapter=result['edges'][0]['ports']['adapter'],
                                       checks=[{k: row[k] for k in ('check','value','unit','threshold','margin')}
                                               for row in result['tree_load'] + result['support_checks']])
                        alternatives.append(node('and', **options))
            if alternatives:
                port = node('or', port=mount['id'], alternatives=sorted(alternatives))
                roots[template].append(node('and', part=base['pack'], ports={mount['id']:port}, **{'class':klass}))
    reachable = {}
    def visit(key):
        if key in reachable:return
        current = reachable[key] = nodes[key]
        for child in (*current.get('ports', {}).values(), *current.get('alternatives', [])):
            visit(child)
    for keys in roots.values():
        keys.sort()
        for key in keys:visit(key)
    atomic_json(output, dict(schema='ars.robot-assembly-space.v1', roots=roots, nodes=reachable))
    return dict(roots=dict(roots), nodes=len(reachable), refused=refused)
