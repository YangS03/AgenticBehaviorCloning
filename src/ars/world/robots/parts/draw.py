"""Robot choice by draw over the part catalogue: candidate identities, run requirements and the catalogue's options.

The record and the rules shared with the seal check are ars.base.contracts.robots.draw. A candidate is a list of catalogue
packs (a composition's parts, or one ready pack); a ready arm with its own gripper or hand (tag ars:gripper.type)
counts that end effector as `builtin:<pack>`."""
from ars.base.contracts.robots.draw import (CANDIDATES, RECORD, REQUIREMENTS_SCHEMA, ROLES, SCHEMA, check_record,
                                       has_end_effector, home_problems, needed, pick, unmet)
from ars.base.contracts.robots.parts import value
from ars.world.robots.parts.index import facet_values, mounting_edges, taxonomy_values, _rule

__all__ = ['CANDIDATES', 'RECORD', 'SCHEMA', 'check_record', 'has_end_effector', 'home_problems', 'identity',
           'needed', 'options', 'pick', 'requirements', 'unmet']
EE_CLASSES = ('gripper', 'hand', 'tool')


def _chain(index, facet, node):
    rule = _rule(index, facet)
    chain = []
    while node is not None and node not in chain:
        chain.append(node)
        node = rule['hierarchy'].get(node, node.rpartition('.')[0] or None if rule.get('open') else None)
    return chain


def _role(classes):
    top = classes[-1] if classes else None
    return 'arm' if top == 'arm' else 'ee' if top in EE_CLASSES else 'support' if top == 'support' else None


def _builtin(index, values):
    """The taxonomy class of a ready arm's own end effector (tag ars:gripper.type), or None."""
    kind = values.get('ars:gripper.type')
    ids = {n['id'] for n in index['tree']['kind']}
    return next((c for c in (kind, f'gripper.{kind}', f'hand.{kind}') if kind and c in ids), None)


def identity(index, packs):
    """{arm, ee, support: [{pack, product, classes, products}], arm_count, pair} of a candidate's packs. A pack the
    index does not hold counts as an arm named by its pack when it is the only pack."""
    if len(packs) == 1:  # a library pair (robot-index) counts as the arm and gripper it was built from
        used = sorted(e['from'].removeprefix('pack:') for e in index['edges']
                      if e['type'] == 'used_by' and e['to'] == 'library:' + packs[0].rstrip('/').rpartition('/')[2])
        packs = used or packs
    roles = {role: [] for role in ROLES}
    arm_count = 0
    for pack in packs:
        part = index['parts'].get(pack)
        if part is None:
            if len(packs) == 1:
                roles['arm'].append(dict(pack=pack, product='pack:' + pack, classes=[], products=[]))
                arm_count += 1
            continue
        values = facet_values(part, index['facets'])
        classes = _chain(index, 'ars:class', values.get('ars:class'))
        product = values.get('ars:product')
        role = _role(classes)
        if role is None:
            continue
        roles[role].append(dict(pack=pack, product=product or 'pack:' + pack, classes=classes,
                                products=_chain(index, 'ars:product', product)))
        integrated_arm = role == 'support' and 'arm' in part.get('roles', ()) and (values.get('ars:arm_count') or 0) > 0
        if role == 'arm' or integrated_arm:
            count = values.get('ars:arm_count') or 1
            if integrated_arm:
                arm_cls = _chain(index, 'ars:class', 'arm.bimanual' if count >= 2 else 'arm')
                roles['arm'].append(dict(pack=pack, product=product or 'pack:' + pack, classes=arm_cls,
                                         products=_chain(index, 'ars:product', product)))
            arm_count += count
            builtin = _builtin(index, values)
            if builtin:
                roles['ee'].append(dict(pack=pack, product='builtin:' + pack, classes=_chain(index, 'ars:class', builtin),
                                        products=[]))
    pair = [sorted(r['product'] for r in roles['arm']), sorted(r['product'] for r in roles['ee'])]
    return dict(roles, arm_count=arm_count, pair=pair)


def requirements(index, wanted):
    """Run requirements with each class/product resolved to taxonomy ids (taxonomy_values, as the part search does)."""
    if not wanted:
        return {}
    if not isinstance(wanted, dict) or set(wanted) - {'schema', *ROLES, 'arms'}:
        raise ValueError(f'robot requirements take schema, {", ".join(ROLES)} and arms')
    out = {'schema': REQUIREMENTS_SCHEMA}
    for role in ROLES:
        if wanted.get(role):
            if set(wanted[role]) - {'class', 'product'}:
                raise ValueError(f'requirement {role} takes class and product')
            out[role] = {key: taxonomy_values(index, 'ars:' + key, wanted[role][key])
                         for key in ('class', 'product') if wanted[role].get(key)}
    if wanted.get('arms') is not None:
        if type(wanted['arms']) is not int or wanted['arms'] < 1:
            raise ValueError('requirement arms is a positive integer')
        out['arms'] = wanted['arms']
    return out


def _mounted(index, host):
    """Packs that mount on `host`: standard-compatible ports (directly or through one committed adapter), and ports
    of a kind the host provides where either standard is unknown (a generated adapter joins them)."""
    packs = {e['from'].removeprefix('pack:') for e in mounting_edges(index, 'pack:' + host)}
    provided = {p['kind'] for p in index['parts'][host]['ports'] if p['direction'] == 'provides'}
    unknown = {p['kind'] for p in index['parts'][host]['ports'] if p['direction'] == 'provides' and value(p['standard']) is None}
    for pack, part in index['parts'].items():
        if any(p['direction'] == 'accepts' and p['kind'] in provided and (p['kind'] in unknown or value(p['standard']) is None)
               for p in part['ports']):
            packs.add(pack)
    return packs


def options(index, required):
    """The number of distinct (arm, end effector) pairs the catalogue offers under the requirements: ready arms with
    their own end effector, and arm + end effector pairs whose ports mate (_mounted). Supports do not count: generated
    fixtures join an arm to any support."""
    parts = index['parts']
    values_by_pack = {p: facet_values(parts[p], index['facets']) for p in parts}
    role = {p: _role(_chain(index, 'ars:class', values_by_pack[p].get('ars:class'))) for p in parts}
    effectors = {p for p in parts if role[p] == 'ee'}
    required = {k: v for k, v in required.items() if k != 'support'}
    found = set()
    arms = (p for p in parts if role[p] == 'arm'
            or (role[p] == 'support' and 'arm' in parts[p].get('roles', ()) and (values_by_pack[p].get('ars:arm_count') or 0) > 0))
    for arm in arms:
        for packs in [[arm]] + [[arm, ee] for ee in sorted(_mounted(index, arm) & effectors)]:
            ident = identity(index, packs)
            if ident['ee'] and not unmet(ident, required):
                found.add(repr(ident['pair']))
    return len(found)
