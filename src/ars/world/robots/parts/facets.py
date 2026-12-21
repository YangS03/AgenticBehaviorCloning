"""Derived part properties (computed from the prepared IR, never declared) and the playtest configuration of a composition."""
from copy import deepcopy
import numpy as np
from ars.base.contracts.robots.parts import ports_of, value

# property -> derivation named in the quantity source
DERIVATIONS = {
    'mass_kg': 'ir:sum(bodies.mass)',
    'dof': 'ir:count(joints hinge|slide)',
    'actuation': 'ir:actuators(gaintype, biastype, trntype)',
    'chain_length_m': 'ir:chain-length(root -> flange port): sum of link offsets, an upper bound of reach',
}
GRASP_OBJECTS = [{'shape': 'cylinder', 'size_m': [0.033, 0.12], 'mass_kg': 0.35}, {'shape': 'box', 'size_m': [0.066, 0.066, 0.12], 'mass_kg': 0.35}]
GRASP_SOURCE = 'ars.world.robots.parts.facets: neutral test object (66 mm, 120 mm, 350 g) as tests/integration/test_panda_2f85_acceptance.py; width scaled to the gripper stroke by the playtest'


def actuation(ir):
    kinds = set()
    for a in ir.actuators:
        if a['trntype'] == 3: kinds.add('tendon')
        if 'dc_motor' in a: kinds.add('dc_motor')
        elif 'pid' in a: kinds.add('pid')
        elif a['gaintype'] == 0 and a['biastype'] == 1 and a['biasprm'][1] < 0: kinds.add('position_servo')
        elif a['gaintype'] == 0 and a['biastype'] == 1 and a['biasprm'][2] < 0: kinds.add('velocity')
        elif a['biastype'] == 0: kinds.add('effort')
        else: kinds.add('other')
    return sorted(kinds)


def chain_length(ir, port):
    from ars.world.robots.parts.ports import body_pose
    frame = port.get('frame', {})
    if 'site' in frame:
        site = next(s for s in ir.sites if s['name'] == frame['site'])
        body, tip = ir.bodies[site['bodyid']]['name'], np.asarray(site['pos'], dtype=float)
    else:
        body, tip = frame['body'], np.asarray(frame.get('position', [0, 0, 0]), dtype=float)
    length = float(np.linalg.norm(tip))
    bodies = {b['name']: b for b in ir.bodies}
    node = bodies[body]
    while node['id'] != 0:
        length += float(np.linalg.norm(node['pos']))
        node = ir.bodies[node['parentid']]
    return length


def derived(ir, part):
    rows = {'mass_kg': float(sum(b['mass'] for b in ir.bodies)),
            'dof': sum(1 for j in ir.joints if j['type'] in (2, 3)),
            'actuation': actuation(ir)}
    flanges = ports_of(part, 'provides', 'mech.flange')
    if len(flanges) == 1:
        rows['chain_length_m'] = chain_length(ir, flanges[0])
    elif 'arm' in part['roles']:
        from ars.world.robots.parts.compose import singular_frames
        rows['chain_length_m'] = max(chain_length(ir, {'frame': {'site': f['site']}}) for f in singular_frames(ir.semantics).values())
    return {name: {'value': v, 'source': DERIVATIONS[name], 'level': 'derived'} for name, v in rows.items()}


def derive(part, ir):
    """The part with its derived properties recomputed and `exposes` synced to the pack semantics."""
    part = deepcopy(part)
    declared = {k: v for k, v in part.get('properties', {}).items() if v.get('level') != 'derived'}
    for name in declared:
        if name in DERIVATIONS:
            raise ValueError(f'property {name} is derived; it may not be declared')
    part['properties'] = {**declared, **derived(ir, part)}
    exposes = part.setdefault('exposes', {})
    exposes['channels'] = list(ir.semantics.get('channels', {}))
    exposes['home'] = ir.semantics.get('home')
    return part


def playtest_config(parent_part, child_part, *, instance):
    """A `playtest.json` for the composition when both parts declare what it needs, else None."""
    props = child_part.get('properties', {})
    flange = ports_of(parent_part, 'provides', 'mech.flange')
    payload = flange[0].get('load', {}).get('payload_kg') if flange else None
    reach = parent_part.get('properties', {}).get('chain_length_m')
    if not payload or not reach or any(k not in props for k in ('stroke_m', 'open_ctrl', 'closed_ctrl')):
        return None
    cite = lambda q: {'value': q['value'], 'source': q['source']}
    radius = round(0.5 * float(value(reach)), 2)
    return {'rated_payload_kg': cite(payload),
            'grasp_objects': [{'shape': o['shape'], 'size_m': {'value': o['size_m'], 'source': GRASP_SOURCE},
                               'mass_kg': {'value': o['mass_kg'], 'source': GRASP_SOURCE}} for o in GRASP_OBJECTS],
            'grasp_position_m': {'value': [radius, 0.0, 0.1],
                                 'source': f"half the arm chain length {float(value(reach)):.3f} m ({reach['source']}), 0.1 m above the table"},
            'gripper': {'stroke_m': cite(props['stroke_m']), 'open': cite(props['open_ctrl']), 'closed': cite(props['closed_ctrl'])}}
