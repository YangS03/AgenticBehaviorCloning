"""Committed part catalogue, taxonomy walks and bounded facet/graph queries."""
from collections import defaultdict
import hashlib
import json
import operator
from pathlib import Path
import re

from ars.base.records.artifacts import atomic_json
from ars.base.contracts.robots.parts import compatible, validate_facets, validate_part, validate_relations, validate_tags, validate_taxonomy, value
from ars.world.robots.parts.registry import part_files

INDEX_VERSION = 'ars-parts-index-6'
REGISTRIES = ('standards', 'facets', 'taxonomy', 'relations', 'assembly_space')
OPS = ('=', '!=', '<', '<=', '>', '>=', 'in', 'under', 'exists', 'missing')
COMPARE = {'=': operator.eq, '!=': operator.ne, '<': operator.lt, '<=': operator.le, '>': operator.gt, '>=': operator.ge}


def facet_quantities(part, registry):
    rows = {registry.get('aliases', {}).get(k, k): v for k, v in part.get('tags', {}).items()}
    klass = value(rows.get('ars:class', ''))
    morphology = value(rows.get('ars:morphology', ''))
    multiple = re.fullmatch(r'bimanual-(\d+)x.*', morphology)
    arms = int(multiple[1]) if multiple else int(klass == 'arm' or klass.startswith('arm.'))
    ee = (arms or 1) if 'ars:gripper.type' in rows or klass.split('.')[0] in ('gripper', 'hand', 'tool') else 0
    for name, count in (('ars:arm_count', arms), ('ars:ee_count', ee)):
        rows[name] = {'value': count, 'source': 'taxonomy and morphology', 'level': 'derived'}
    for name, rule in registry['facets'].items():
        item = part.get('properties', {}).get(name.removeprefix('ars:'))
        if item is not None and (not rule.get('derived') or item['level'] == 'derived'):
            rows[name] = item
    return rows


def facet_values(part, registry):
    return {k: value(v) for k, v in facet_quantities(part, registry).items()}


def matches(actual, wanted, facet):
    if isinstance(actual, list):
        return any(matches(item, wanted, facet) for item in actual)
    aliases = facet.get('aliases', {})
    actual, wanted = aliases.get(actual, actual), aliases.get(wanted, wanted)
    parents = facet.get('hierarchy', {})
    while actual is not None:
        if actual == wanted:
            return True
        actual = parents.get(actual, actual.rpartition('.')[0] or None if facet.get('open') and isinstance(actual, str) else None)
    return False


def _rule(index, facet):
    rule = index['facets']['facets'][facet]
    if facet in ('ars:class', 'ars:product'):
        nodes = index['tree']['kind' if facet == 'ars:class' else 'product']
        rule = {**rule, 'hierarchy': {n['id']: n['parent'] for n in nodes},
                'aliases': {n['id']: n['alias_of'] for n in nodes if n.get('alias_of')}}
    return rule


def taxonomy_values(index, facet, wanted):
    """The taxonomy ids a class or product query value names: the id itself (or an alias), else every id whose last
    segment or label is the value (`panda` -> franka.panda), else every id containing it; case-insensitive.
    Raises ValueError listing close ids when nothing matches."""
    import difflib
    nodes = index['tree']['kind' if facet == 'ars:class' else 'product']
    ids = {n['id'] for n in nodes} | {n['alias_of'] for n in nodes if n.get('alias_of')}
    if wanted in ids:
        return [wanted]
    text = str(wanted).strip().lower()
    for test in (lambda n: text in (n['id'].lower(), n['id'].rpartition('.')[2].lower(), str(n.get('label', '')).lower()),
                 lambda n: text in n['id'].lower() or text in str(n.get('label', '')).lower()):
        found = sorted({n['id'] for n in nodes if test(n)})
        if found:
            return found
    close = difflib.get_close_matches(text, sorted(ids), n=8, cutoff=.4)
    raise ValueError(f'{facet.removeprefix("ars:")} {wanted!r} names no taxonomy id; close: {close}')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def build(repo, cache_root=None):
    repo = Path(repo).resolve()
    paths = part_files(repo)
    registries = [repo / 'content/robots' / (name + '.json') for name in REGISTRIES]
    specs = sorted(set((repo / 'examples/mobile-robots/robot-composition').rglob('*.json')) |
                   set((repo / 'content/robots').rglob('composition.json')))
    readme = repo / 'content/robots/README.md'
    adapter_files = sorted((repo / 'content/robots/adapters').glob('*/adapter.json'))
    sensor_files = [p.with_name('sensor.json') for p in paths if p.with_name('sensor.json').is_file()]
    inputs = sorted(set(paths + specs + adapter_files + sensor_files + [p for p in [*registries, readme] if p.is_file()]))
    fingerprint = [(p.relative_to(repo).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs]
    sha = hashlib.sha256(json.dumps([INDEX_VERSION, fingerprint], separators=(',', ':')).encode()).hexdigest()
    cache = Path(cache_root) / 'run/robot-cache/parts-index' / (sha + '.json') if cache_root is not None else None
    if cache is not None and cache.is_file():
        return _read(cache)
    facets = validate_facets(_read(registries[1]))
    tree = validate_taxonomy(_read(registries[2]))
    relations = validate_relations(_read(registries[3]), tree)
    parts, standards_index = {}, {}
    for path in paths:
        part = validate_part(_read(path))
        validate_tags(part.get('tags', {}), facets, tree)
        parts[part['pack']] = part
        for port in part['ports']:
            standard = value(port['standard'])
            if standard is None:
                continue
            bucket = standards_index.setdefault(standard, {'providers': [], 'acceptors': [], 'adapters': []})
            row = {'pack': part['pack'], 'port': port['id']}
            bucket['providers' if port['direction'] == 'provides' else 'acceptors'].append(row)
            if matches(value(part.get('tags', {}).get('ars:class')), 'adapter',
                       {'hierarchy': {n['id']: n['parent'] for n in tree['kind']}}):
                bucket['adapters'].append(row)
    sensors = {}  # sensor pack -> its streams as a binding names them (kind, [width, height] modes) and the default one
    for path in sensor_files:
        spec = _read(path)
        streams = {name: {'kind': s['kind'], 'modes': [[m['width'], m['height']] for m in s.get('modes', [])]}
                   for name, s in spec['streams'].items()}
        sensors[path.parent.relative_to(repo).as_posix()] = {'streams': streams, 'default_stream': spec['default_stream']}
    edges = list(relations['edges'])
    def edge(kind, source, target, evidence):
        row = {'type': kind, 'from': source, 'to': target, 'source': evidence, 'level': 'derived'}
        if row not in edges:
            edges.append(row)
    products = {value(part.get('tags', {}).get('ars:product')) for part in parts.values()}
    for node in tree['product']:
        if node['parent'] is not None and node['parent'] in products:
            edge('variant_of', node['id'], node['parent'], 'content/robots/taxonomy.json')
    compositions = {}
    for path in specs:
        spec = _read(path)
        if spec.get('schema') != 'ars.robot-composition.v1':
            continue
        relative = path.relative_to(repo).as_posix()
        nodes = [spec['root'], *(e['child'] for e in spec['edges']), *spec.get('sensors', [])]
        instances = {n['instance']: n['part']['pack'] for n in nodes if 'instance' in n}
        packs = {n['part']['pack'] for n in nodes}
        packs.update(e['adapter']['part']['pack'] for e in spec['edges'] if (e.get('adapter') or {}).get('part'))
        compositions[relative] = packs
        for pack in sorted(packs):
            edge('used_by', 'pack:' + pack, 'library:' + spec['name'], relative)
        for sensor in spec.get('sensors', []):
            target = sensor['target'].get('instance')
            if target in instances:
                edge('bound_on', 'pack:' + sensor['part']['pack'], 'pack:' + instances[target], relative)
    if readme.is_file():
        blocks = re.findall(r'```json robot-index\s*\n(.*?)```', readme.read_text(encoding='utf-8'), re.S)
        for block in blocks:
            for row in json.loads(block):
                packs = {row[k].removesuffix('/manifest.json') for k in ('pack', 'arm') if k in row}
                if 'gripper_pack' in row:
                    gp_raw = row['gripper_pack'].removesuffix('/manifest.json')
                    packs.add(gp_raw if gp_raw.startswith('content/robots/') else 'content/robots/' + gp_raw)
                if 'composition' in row:
                    comp_key = row['composition']
                    comp_key = comp_key if comp_key.startswith('content/robots/') else 'content/robots/' + comp_key
                    packs.update(compositions.get(comp_key, set()))
                for pack in sorted(packs):
                    edge('used_by', 'pack:' + pack, 'library:' + row['entry'], readme.relative_to(repo).as_posix())
                # a ready library robot (arm + gripper) inherits arm/gripper identity tags when absent
                whole = parts.get('content/robots/assemblies/' + row['entry']) or next((p for k, p in parts.items() if Path(k).name == row['entry']), None)
                arm_tags = parts.get(row.get('arm', '').removesuffix('/manifest.json'), {}).get('tags', {})
                if whole is not None and arm_tags:
                    src = f"{readme.relative_to(repo).as_posix()} robot-index arm {row['arm']}"
                    for tag in ('ars:product', 'ars:class', 'ars:vendor', 'ars:morphology'):
                        if tag in arm_tags and tag not in whole.get('tags', {}):
                            whole.setdefault('tags', {})[tag] = {'value': value(arm_tags[tag]), 'source': src, 'level': 'derived'}
                if whole is not None and 'gripper_pack' in row and 'ars:gripper.type' not in whole.get('tags', {}):
                    gp_raw = row['gripper_pack'].removesuffix('/manifest.json')
                    gp = gp_raw if gp_raw.startswith('content/robots/') else 'content/robots/' + gp_raw
                    gtype = parts.get(gp, {}).get('tags', {}).get('ars:gripper.type')
                    if gtype is not None:
                        whole.setdefault('tags', {})['ars:gripper.type'] = {
                            'value': value(gtype), 'source': f"{readme.relative_to(repo).as_posix()} robot-index gripper {gp}",
                            'level': 'derived'}
    from ars.world.robots.parts.mounts import accepted
    mount_adapters = {}  # flange standard -> the children its reviewed standard adapters mount (content/robots/adapters)
    for record in accepted(repo).values():
        if 'standard' in record['parent']:
            mount_adapters.setdefault(record['parent']['standard'], []).append(
                {'pack': record['child']['pack'], 'port': record['child']['port'], 'id': record['id']})
    result = {'parts': parts, 'sensors': sensors, 'standards_index': standards_index, 'edges': edges, 'tree': tree,
              'mount_adapters': mount_adapters,
              'inputs_sha256': sha, 'facets': facets, 'standards': _read(registries[0])}
    if registries[4].is_file():
        result['space'] = _read(registries[4])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(cache, result)
    return result


def mounting_edges(index, target):
    """Resolve one provider target through standards buckets and at most one committed adapter, and through the
    reviewed standard mount adapters (content/robots/adapters; `via: adapter:<id>`; the composer still refuses an arm
    whose rated payload cannot carry the child + adapter)."""
    if target.startswith('standard:'):
        standards = [target.removeprefix('standard:')]
    else:
        part = index['parts'].get(target.removeprefix('pack:'))
        standards = [value(p['standard']) for p in part['ports'] if p['direction'] == 'provides'] if part else []
    result = []
    direct = set()
    for standard, rows in index['standards_index'].items():
        if any(compatible(provider, standard, index['standards']) for provider in standards):
            direct.update(row['pack'] for row in rows['acceptors'])
    for pack in sorted(direct):
        result.append({'type': 'mounts_on', 'from': 'pack:' + pack, 'to': target, 'level': 'derived', 'source': 'compatible:standards'})
    adapters = {row['pack'] for rows in index['standards_index'].values() for row in rows['adapters']} & direct
    for adapter in sorted(adapters):
        providers = [value(p['standard']) for p in index['parts'][adapter]['ports'] if p['direction'] == 'provides']
        for standard, rows in index['standards_index'].items():
            if any(compatible(provider, standard, index['standards']) for provider in providers):
                for row in rows['acceptors']:
                    if row['pack'] not in direct and row['pack'] != adapter:
                        result.append({'type': 'mounts_on', 'from': 'pack:' + row['pack'], 'to': target,
                                       'via': 'pack:' + adapter, 'source': 'compatible:standards', 'level': 'derived'})
    for standard, rows in index.get('mount_adapters', {}).items():
        if any(compatible(provider, standard, index['standards']) for provider in standards):
            for row in rows:
                if row['pack'] not in direct:
                    result.append({'type': 'mounts_on', 'from': 'pack:' + row['pack'], 'to': target, 'via': 'adapter:' + row['id'],
                                   'source': 'content/robots/adapters/' + row['id'], 'level': 'derived'})
    return result


def graph(index, node, edge_type=None, direction='in', transitive=False, levels=None):
    edges = list(index['edges'])
    if edge_type in (None, 'mounts_on'):
        if direction == 'in':
            edges.extend(mounting_edges(index, node))
        else:
            for standard in sorted(set(index['standards_index']) | set(index.get('mount_adapters', {}))):
                edges.extend(e for e in mounting_edges(index, 'standard:' + standard) if e['from'] == node)
    if levels:
        edges = [e for e in edges if e['level'] in levels]
    source, target = ('to', 'from') if direction == 'in' else ('from', 'to')
    frontier, visited, found = {node}, {node}, []
    while frontier:
        following = set()
        for edge in edges:
            if edge[source] in frontier and (edge_type is None or edge['type'] == edge_type):
                if edge not in found:
                    found.append(edge)
                if edge[target] not in visited:
                    following.add(edge[target])
        if not transitive:
            break
        visited.update(following)
        frontier = following
    return found


def query(index, q):
    if not isinstance(q, dict):
        raise ValueError('part query must be an object')
    for key in ('class', 'ars:class', 'drive', 'base.modes', 'product', 'mounts_on', 'sort'):
        if key in q and (q[key] is not None or key == 'sort') and not isinstance(q[key], str):
            raise ValueError(f'{key} must be a string')
    for key in ('where', 'related', 'levels', 'fields'):
        if key in q and not isinstance(q[key], list):
            raise ValueError(f'{key} must be a list')
    if q.get('schema', 'ars.robot-part-query.v1') != 'ars.robot-part-query.v1':
        raise ValueError('unsupported part query schema')
    limit = q.get('limit', 50)
    if type(limit) is not int or limit < 0:
        raise ValueError('limit must be a non-negative integer (at most 100 rows come back)')
    limit = min(limit, 100)  # more rows than 100: `total` and `truncated` say so
    if q.get('scope', 'parts') not in ('parts', 'space', 'all'):
        raise ValueError('scope must be parts, space or all')
    result = {'parts': [], 'total': 0, 'truncated': False, 'edges_considered': []}
    space = index.get('space')
    if q.get('scope') in ('space', 'all'):
        if space is None:
            result['scope_unavailable'] = ['space']
            if q['scope'] == 'space':
                return result
        else:
            root_ids = defaultdict(list)
            for template, roots in space['roots'].items():
                for key in roots:
                    root_ids[space['nodes'][key]['part']].append(dict(template=template, id=key))
            if q['scope'] == 'space':
                index = {**index, 'parts': {key:index['parts'][key] for key in root_ids}}
    predicates = list(q.get('where', []))
    measurement_count = len(predicates)
    if any(not isinstance(p, dict) or not {'facet', 'op'} <= p.keys() for p in predicates):
        raise ValueError('where entries require facet and op')
    predicates += [{'facet': 'ars:' + key, 'op': 'under', 'value': q[key]} for key in ('class', 'product') if q.get(key) is not None]
    if q.get('ars:class'):
        predicates.append({'facet': 'ars:class', 'op': 'under', 'value': q['ars:class']})
    if 'properties.payload_kg' in q:
        predicates.append({'facet': 'ars:payload_kg', 'op': '>=', 'value': q['properties.payload_kg']})
    aliases = index['facets'].get('aliases', {})
    predicates = [{**p, 'facet': aliases.get(p['facet'], p['facet'])} for p in predicates]
    for p in predicates:  # `product: panda`: under any taxonomy id the value names
        if p['facet'] in ('ars:class', 'ars:product') and p['op'] == 'under' and isinstance(p.get('value'), str):
            p['value'] = taxonomy_values(index, p['facet'], p['value'])
    for p in predicates:
        if p['facet'] not in index['facets']['facets'] or p['op'] not in OPS:
            raise ValueError('unknown query facet or operator')
        if p['op'] not in ('exists', 'missing') and 'value' not in p:
            raise ValueError('where predicate requires value')
        if p['op'] in ('<', '<=', '>', '>=') and (
                _rule(index, p['facet'])['type'] not in ('integer', 'number') or type(p['value']) not in (int, float)):
            raise ValueError('ordered predicates require a numeric facet and value')
    constraints = []
    related = list(q.get('related', []))
    if q.get('mounts_on'):
        target = q['mounts_on']
        if not target.startswith(('pack:', 'standard:')):  # a bare value: a catalogue pack, else a standard id
            target = ('pack:' if target in index['parts'] else 'standard:') + target
        related.append({'type': 'mounts_on', 'to': target})
    for relation in related:
        if not isinstance(relation, dict) or not {'type', 'to'} <= relation.keys():
            raise ValueError('related entries require type and to')
        direction = relation.get('direction', 'in')
        if direction not in ('in', 'out'):
            raise ValueError('related direction must be in or out')
        edges = graph(index, relation['to'], relation['type'], direction, relation.get('transitive', False), q.get('levels'))
        result['edges_considered'].extend(e for e in edges if e not in result['edges_considered'])
        constraints.append({e['from' if direction == 'in' else 'to'] for e in edges})
    found, unknown = [], []
    for part in index['parts'].values():
        properties = part.get('properties', {})
        base = part.get('base', {})
        modes = base.get('modes', [base['kind']] if 'kind' in base else [])
        drive_alias = {'differential':'diff','skid_steer':'skid','skid-steer':'skid'}
        drive = value(properties.get('drive'))
        if q.get('drive') and drive_alias.get(drive, drive) != drive_alias.get(q['drive'], q['drive']):
            continue
        if q.get('base.modes') and q['base.modes'] not in modes:
            continue
        quantities = facet_quantities(part, index['facets'])
        values = facet_values(part, index['facets'])
        identities = {'pack:' + part['pack'], values.get('ars:product')}
        if any(not identities.intersection(nodes) for nodes in constraints):
            continue
        missing, rejected = False, False
        for position, predicate in enumerate(predicates):
            key, op = predicate['facet'], predicate['op']
            item = quantities.get(key)
            level = item.get('level') if isinstance(item, dict) else 'declared-uncited'
            actual = values.get(key) if position >= measurement_count or not q.get('levels') or level in q['levels'] else None
            if op in ('exists', 'missing'):
                matched = (actual is not None) == (op == 'exists')
            elif actual is None:
                if _rule(index, key)['type'] in ('number', 'integer'):
                    missing = True
                    continue
                matched = False
            elif op == 'under':
                wanted = predicate['value'] if isinstance(predicate['value'], list) else [predicate['value']]
                matched = any(matches(actual, w, _rule(index, key)) for w in wanted)
            elif op == 'in':
                matched = any(v in predicate['value'] for v in actual) if isinstance(actual, list) else actual in predicate['value']
            else:
                matched = COMPARE[op](actual, predicate['value'])
            if not matched:
                rejected = True
                break
        if rejected:
            continue
        row = {'pack': part['pack'], 'has_end_effector': bool(values.get('ars:ee_count')), 'tags': values, 'ports': part['ports'], **index['sensors'].get(part['pack'], {})}
        if base:
            row.update({'class': values.get('ars:class'), 'drive': value(properties.get('drive')),
                        'base_modes': modes, 'payload_kg': properties.get('payload_kg'),
                        'provided_ports': [p for p in part['ports'] if p['direction'] == 'provides']})
            row.update({key: value(properties.get(key)) for key in ('footprint_m', 'height_m', 'max_speed_m_s')})
        if space is not None and q.get('scope') in ('space', 'all'):
            row['assemblies'] = root_ids.get(part['pack'], [])
        if q.get('fields') is not None:
            row = project(row, values, q['fields'], index['facets']['facets'])
        (unknown if missing else found).append((part['pack'], values, row))
    sort = q.get('sort', 'pack')
    descending = sort.startswith('-')
    key = sort.lstrip('-')
    def ordered(rows):
        known = [r for r in rows if key == 'pack' or r[1].get(key) is not None]
        absent = [r for r in rows if key != 'pack' and r[1].get(key) is None]
        known.sort(key=lambda r: (r[0] if key == 'pack' else r[1][key], r[0]), reverse=descending)
        return [r[2] for r in known + sorted(absent)]
    result.update(parts=ordered(found)[:limit], total=len(found), truncated=len(found) > limit)
    if q.get('include_unknown'):
        result.update(unknown=ordered(unknown)[:limit], unknown_count=len(unknown))
        result['truncated'] |= len(unknown) > limit
    return result


def field_name(name, known):
    """The row key or facet a `fields` entry names: as given, `id` for pack, a facet without `ars:` or `tags.`."""
    for key in (name, name.removeprefix('tags.'), 'ars:' + name.removeprefix('tags.').removeprefix('ars:')):
        if key in known:
            return key
    return 'pack' if name in ('id', 'name', 'part') else None


def project(row, values, fields, facets):
    """The `fields` of one result row (a facet the part has no value for is left out); `pack` always stays, so a row
    names its part. Raises ValueError naming the offered fields when an entry names neither a row key nor a facet."""
    picked = {'pack': row['pack']}
    known = set(row) | set(values) | set(facets)
    for name in fields:
        key = field_name(name, known)
        if key is None:
            raise ValueError(f'fields: unknown {name!r}; rows have {sorted(row)} and the facets {sorted(known - set(row))}')
        if key in row or key in values:
            picked[key] = row[key] if key in row else values[key]
    return picked


def subtree(index, node=None, depth=None):
    result = []
    for tree in ('kind', 'product'):
        nodes = index['tree'][tree]
        facet = 'ars:class' if tree == 'kind' else 'ars:product'
        def branch(item, level):
            row = dict(item)
            row['count'] = sum(matches(facet_values(p, index['facets']).get(facet), item['id'], _rule(index, facet)) for p in index['parts'].values())
            row['chains'] = []
            for part in index['parts'].values():
                values = facet_values(part, index['facets'])
                if values.get(facet) != item['id']:
                    continue
                chain = []
                for name in ('ars:class', 'ars:product'):
                    rule = _rule(index, name)
                    current = values.get(name)
                    path = []
                    while current is not None:
                        path.append(current)
                        current = rule['hierarchy'].get(current)
                    chain.extend(reversed(path))
                row['chains'].append({'pack': part['pack'], 'nodes': chain})
            row['children'] = [branch(child, level + 1) for child in nodes if child['parent'] == item['id']] if depth is None or level < depth else []
            return row
        result.extend(branch(n, 0) for n in nodes if n['id'] == node or (node is None and n['parent'] is None))
    return result


def composite_tags(views, ir, registry):
    declared = defaultdict(dict)
    sums = {'ars:arm_count': 0, 'ars:ee_count': 0, 'ars:dof': 0}
    for instance, (part, _) in views.items():
        values = facet_values(part, registry)
        for key, item in part.get('tags', {}).items():
            if not registry['facets'].get(key, {}).get('derived'):
                declared[key][instance] = item
        for key in sums:
            sums[key] += values.get(key, 0)
    tags = {}
    for key, items in declared.items():
        values = list(items.values())
        if len(items) == len(views) and all(value(item) == value(values[0]) for item in values):
            tags[key] = values[0]
        elif all(isinstance(value(item), list) for item in values):
            tags[key] = list(dict.fromkeys(v for item in values for v in value(item)))
        else:
            tags[key] = items
    tags.update(sums)
    tags['ars:mass_kg'] = sum(body['mass'] for body in ir.bodies)
    return tags
