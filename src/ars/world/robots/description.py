"""Describe the compiled model bundle retained by a running robot instance.

robot_model is the full description (the worker command); robot_view is what the agent tool returns: a compact view
by default, one section (or one named row of it) on request, and a content hash so a repeat read can answer
`unchanged`."""
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree

MODEL_LIMIT = 256 * 1024
# robot_view(section=...): summary row lists, then whole top-level values, then the MJCF text.
ROW_SECTIONS = ('bodies', 'geoms', 'joints', 'actuators', 'sites', 'tcps', 'cameras', 'sensors')
SECTIONS = ROW_SECTIONS + ('instance', 'manifest', 'part', 'units', 'mjcf')
UNITS = ('m, rad, kg; body pos in the parent frame, joint/site/geom pos in the body frame; '
         'quaternions wxyz, xyzw for base_pose and sensor mounts')


def _fields(row, names):
    return {key: row[key] for key in names.split()}


def colliding(ir):
    """The ids of the geometries that can touch something, by their masks or a declared pair."""
    paired = {p[key] for p in ir.contacts['pairs'] for key in ('geom1', 'geom2')}
    return {g['id'] for g in ir.geometries if g['contype'] or g['conaffinity'] or g['id'] in paired}


def tcp_frames(ir):
    """{name: declaration with its site} of every TCP frame. A TCP declared on a body has the site ars_tcp made for it."""
    tcps, own = ir.semantics.get('tcp_frames', {}), ir.semantics.get('tcp', {})
    own = own if 'site' in own else {'site': 'ars_tcp'}
    if not tcps:
        return {'default': own} if own['site'] in {s['name'] for s in ir.sites} else {}
    if 'tcp' in ir.semantics and 'default' not in tcps and own['site'] not in {f['site'] for f in tcps.values()}:
        return {'default': own, **tcps}  # a hand pack: its palm TCP next to its fingertip frames
    return tcps


def model_summary(ir, instance):
    import mujoco

    bodies = [dict(**_fields(b, 'name pos quat mass ipos iquat inertia'),
                   parent=ir.bodies[b['parentid']]['name'] if b['id'] else None,
                   collision_geoms=[], visual_geoms=[]) for b in ir.bodies]
    collides = colliding(ir)
    for g in ir.geometries:
        geom = _fields(g, 'name size pos quat friction contype conaffinity')
        geom['type'] = mujoco.mjtGeom(g['type']).name.removeprefix('mjGEOM_').lower()
        bodies[g['bodyid']]['collision_geoms' if g['id'] in collides else 'visual_geoms'].append(geom)
    joints = [dict(**_fields(j, 'name pos axis limited range damping armature frictionloss'),
                   body=bodies[j['bodyid']]['name'], type=mujoco.mjtJoint(j['type']).name.removeprefix('mjJNT_').lower())
              for j in ir.joints]
    actuators = []
    for a in ir.actuators:
        row = _fields(a, 'name gainprm biasprm dynprm gear ctrllimited ctrlrange forcelimited forcerange')
        transmission = mujoco.mjtTrn(a['trntype']).name.removeprefix('mjTRN_').lower()
        row['transmission'] = transmission
        row['joint'] = joints[a['trnid'][0]]['name'] if transmission in ('joint', 'jointinparent') else None
        if transmission == 'tendon':
            row['tendon'] = ir.tendons[a['trnid'][0]]['name']
        row['gain_model'] = dict(gain=mujoco.mjtGain(a['gaintype']).name.removeprefix('mjGAIN_').lower(),
                           bias=mujoco.mjtBias(a['biastype']).name.removeprefix('mjBIAS_').lower(),
                           dynamics=mujoco.mjtDyn(a['dyntype']).name.removeprefix('mjDYN_').lower())
        gain, bias, dynamics = (row['gain_model'][key] for key in ('gain', 'bias', 'dynamics'))
        kind = 'general'
        if 'dc_motor' in a:
            kind = 'dc_motor'
            row['dc_motor'] = a['dc_motor']
        elif 'pid' in a:
            kind = 'pid'
            row['pid'] = a['pid']
        elif gain == 'muscle':
            kind = 'muscle'
        elif gain == 'fixed' and dynamics == 'none':
            if bias == 'none':
                kind = 'motor'
            elif bias == 'affine' and a['biasprm'][1] < 0:
                kind = 'position'
            elif bias == 'affine' and a['biasprm'][2] < 0:
                kind = 'velocity'
        row['kind'] = kind
        actuators.append(row)
    sites = [dict(**_fields(s, 'name pos quat'), body=bodies[s['bodyid']]['name']) for s in ir.sites]
    from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES
    from ars.world.robots.validation import channel_kind
    end_effectors = sorted(name for name, ch in ir.semantics.get('channels', {}).items()
                           if channel_kind(name, ch) in END_EFFECTOR_ROLES and ch.get('actuators'))
    cameras = [dict(**_fields(c, 'name pos quat fovy resolution'), body=bodies[c['bodyid']]['name']) for c in ir.cameras]
    return dict(bodies=bodies, joints=joints, actuators=actuators, sites=sites, tcps=tcp_frames(ir), cameras=cameras,
                end_effectors=end_effectors, base=ir.semantics.get('base'), sensors=[a.to_dict() for a in instance.attachments if a.sensor_sha256])


def prepared_model(execution, name):
    """(instance, prepared MJCF path, RobotModelIR) of robot instance `name`."""
    from ars.world.robots.model import RobotModelIR

    instance = next((r for r in execution.config.model_robots if r.name == name), None)
    if instance is None:
        raise ValueError(f'no model-pack robot instance {name!r}')
    binding = next(b for b in execution.model_bindings if b.instance == name and b.world_id == 0)
    xml = Path(binding.kinematic_xml)
    bundle = next(p for p in xml.parents if (p / 'bundle.json').is_file())
    return instance, xml, RobotModelIR.read(bundle / 'ir.json')


def robot_model(execution, name):
    from ars.base.contracts.robots.pack import read_manifest

    instance, xml, ir = prepared_model(execution, name)
    manifest, _ = read_manifest(instance.pack, instance.pack_sha256)
    item = dict(name=name, pack=instance.pack, source_root=instance.source_root, initial_joints=instance.initial_joints,
                **({'initial_ctrl': instance.initial_ctrl} if instance.initial_ctrl else {}), base_pose=dict(position=instance.position, quaternion=instance.quaternion))
    with xml.open('rb') as stream:
        mjcf = stream.read(MODEL_LIMIT)
    size = xml.stat().st_size
    part_path = Path(instance.pack).parent / 'part.json'
    part = json.loads(part_path.read_text(encoding='utf-8')) if part_path.is_file() else {}
    return dict(robot=name, instance=item, manifest=manifest, part={k: part[k] for k in ('roles', 'properties', 'tags') if k in part},
                bytes=size, truncated=size > MODEL_LIMIT,
                mjcf=mjcf.decode('utf-8', 'replace'), summary=model_summary(ir, instance),
                units=dict(length='m', angle='rad', mass='kg', inertia='kg m^2', body_pose='parent frame',
                           geom_joint_site_pose='body frame', inertia_frame='principal axes at ipos, oriented by iquat',
                           base_pose='world frame', sensor_pose='mount body frame',
                           quaternion='wxyz in compiled summary; xyzw for base_pose and sensor mounts'))


def content_hash(model):
    """16 hex digits of the SHA-256 of the full description; any change of the compiled model or instance changes it."""
    text = json.dumps(model, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def _vec(values):
    return '[' + ','.join(f'{v:.4g}' for v in values) + ']'


def _axis(v):
    for i, name in enumerate('xyz'):
        if abs(abs(v[i]) - 1) < 1e-9 and all(abs(v[j]) < 1e-9 for j in range(3) if j != i):
            return ('+' if v[i] > 0 else '-') + name
    return _vec(v)


def _actuator_line(a):
    target = a['joint'] or (f"tendon:{a['tendon']}" if a.get('tendon') else a['transmission'])
    out = [a['name'], a['kind'], target]
    if a['ctrllimited']:
        out.append('ctrl' + _vec(a['ctrlrange']))
    if a['forcelimited']:
        out.append('force' + _vec(a['forcerange']))
    gain, bias = a['gainprm'], a['biasprm']
    if a['kind'] == 'position':
        out.append(f'kp{gain[0]:.4g}' + (f' kv{-bias[2]:.4g}' if bias[2] else ''))
    elif a['kind'] == 'velocity':
        out.append(f'kv{gain[0]:.4g}')
    elif a['kind'] == 'motor':
        out.append('gear' + _vec(a['gear'][:1]))
    elif a['kind'] == 'pid':
        p = a['pid']
        out.append(' '.join([f"{p['input']} kp{p['kp']:.4g} kv{p['kv']:.4g} ki{p['ki']:.4g}"]
                            + [f'{k}{p[k]:.4g}' for k in ('imax', 'slewmax') if p[k] is not None]))
    else:
        out.append(f"gain{gain[0]:.4g} bias{_vec(bias[:3])} dyn:{a['gain_model']['dynamics']}")
    return ' '.join(out)


def _chain_m(tcp, site, bodies, joints):
    """Summed link offsets from the first TCP joint's body to the TCP site: an upper bound on the arm's reach."""
    if not tcp.get('joints') or site is None or tcp['joints'][0] not in joints:
        return None
    top, body = joints[tcp['joints'][0]]['body'], bodies[site['body']]
    length = math.dist(site['pos'], (0, 0, 0))
    while body['name'] != top:
        if body['parent'] is None:
            return None
        length += math.dist(body['pos'], (0, 0, 0))
        body = bodies[body['parent']]
    return length


def _tcp_line(tcp, sites, bodies, joints):
    site = sites.get(tcp.get('site'))
    out = [f"site {tcp.get('site')}" + (f" on {site['body']} at {_vec(site['pos'])}" if site else '')]
    out += [f'{key} ' + ('= joints' if key == 'actuators' and tcp[key] == tcp.get('joints') else ' '.join(tcp[key]))
            for key in ('joints', 'actuators', 'gripper') if tcp.get(key)]
    if tcp.get('joints') and not tcp.get('gripper'):
        out.append('gripper none (bare flange)')
    out += [f'{key} {json.dumps(value, separators=(",", ":"))}' for key, value in tcp.items()
            if key not in ('site', 'joints', 'actuators', 'gripper')]
    chain = _chain_m(tcp, site, bodies, joints)
    if chain is not None:
        out.append(f'chain {chain:.3g} m')
    return '; '.join(out)


def _collision(rows):
    out = []
    for body in rows:
        kinds = {}
        for geom in body['collision_geoms']:
            kinds[geom['type']] = kinds.get(geom['type'], 0) + 1
        if kinds:
            out.append(body['name'] + ' ' + '+'.join(f'{n}{kind}' if n > 1 else kind for kind, n in kinds.items()))
    return ', '.join(out)


def compact_view(model, digest):
    """One line per joint, actuator, site and camera; TCP frames with their chains; collision geometry per body."""
    s, manifest, part = model['summary'], model['manifest'], model['part']
    bodies = {b['name']: b for b in s['bodies']}
    joints = {j['name']: j for j in s['joints']}
    sites = {x['name']: x for x in s['sites']}
    base = s['base'] or {'kind': 'free' if any(j['type'] == 'free' for j in s['joints']) else 'fixed'}
    properties = dict(mass_kg=round(sum(b['mass'] for b in s['bodies']), 3),
                      dof=sum(j['type'] in ('hinge', 'slide') for j in s['joints']),
                      has_end_effector=bool(s.get('end_effectors') or any(t.get('gripper') for t in s['tcps'].values())))
    for key, row in part.get('properties', {}).items():
        if row.get('level') != 'derived' and not isinstance(row.get('value'), (dict, list)):
            properties[key] = row['value']
    for key, row in part.get('tags', {}).items():
        value = row.get('value') if isinstance(row, dict) else row
        if isinstance(value, str):
            properties[key] = value
    source = f"{manifest['id']} ({manifest['source']}: {manifest['entry']})"
    if manifest.get('overrides'):
        source += f"; {len(manifest['overrides'])} overrides"
    out = dict(robot=model['robot'], hash=digest, model=source, instance=model['instance'],
               base=' '.join([base['kind'], *(m for m in base.get('modes', []) if m != base['kind'])]),
               properties=properties, units=UNITS,
               joints=[f"{j['name']} {j['type']}"
                       + ('' if j['type'] in ('free', 'ball') else ' ' + _axis(j['axis']))
                       + (' ' + _vec(j['range']) if j['limited'] else ' unlimited')
                       + f" {bodies[j['body']]['parent']}>{j['body']}" for j in s['joints']],
               actuators=[_actuator_line(a) for a in s['actuators']],
               tcps={key: _tcp_line(tcp, sites, bodies, joints) for key, tcp in s['tcps'].items()},
               sites=[f"{x['name']} @{x['body']} {_vec(x['pos'])}" for x in s['sites']],
               collision=_collision(s['bodies']))
    if s['cameras']:
        out['cameras'] = [f"{c['name']} @{c['body']} {_vec(c['pos'])} fovy{c['fovy']:.3g}" for c in s['cameras']]
    if s['sensors']:
        out['sensors'] = [f"{x['name']} @{x.get('body') or x['site']} {Path(x['pack']).parent.name}" for x in s['sensors']]
    return out


def section_view(model, section, name=None):
    """The full rows of one section, or the one row called `name` (for mjcf: the element with that name). Body rows
    count their geoms; the geoms section lists them, and a body name selects that body's geoms."""
    s = model['summary']
    out = dict(robot=model['robot'], section=section)
    if section in ROW_SECTIONS:
        if section == 'tcps':
            rows = [dict(tcp, name=key) for key, tcp in s['tcps'].items()]
        elif section == 'bodies':
            rows = [dict({k: v for k, v in b.items() if not k.endswith('_geoms')},
                         geoms=dict(collision=len(b['collision_geoms']), visual=len(b['visual_geoms']))) for b in s['bodies']]
        elif section == 'geoms':
            rows = [dict(g, body=b['name'], collision=kind == 'collision_geoms')
                    for b in s['bodies'] for kind in ('collision_geoms', 'visual_geoms') for g in b[kind]]
        else:
            rows = s[section]
        if name is not None:
            rows_named = [r for r in rows if name == r['name'] or section == 'geoms' and name == r['body']]
            if not rows_named:
                raise ValueError(f'no {section} row named {name!r}; names: ' + ', '.join(r['name'] for r in rows[:60]))
            rows = rows_named
        out['data'] = rows
    elif section == 'mjcf':
        out['truncated'] = model['truncated']
        if name is None:
            out['data'] = model['mjcf']
        else:
            try:
                root = ElementTree.fromstring(model['mjcf'])
            except ElementTree.ParseError as exc:
                raise ValueError(f'the MJCF text is cut at {MODEL_LIMIT} bytes, so it cannot be searched by name') from exc
            element = next((e for e in root.iter() if e.get('name') == name), None)
            if element is None:
                raise ValueError(f'no MJCF element named {name!r}')
            element.tail = None
            out['data'] = ElementTree.tostring(element, encoding='unicode')
    elif section in SECTIONS:
        if name is not None:
            raise ValueError(f'section {section} has no rows; omit name')
        out['data'] = model[section]
    else:
        raise ValueError(f'section must be one of {list(SECTIONS)}')
    if name is not None:
        out['name'] = name
    return out


def robot_view(model, section=None, name=None, if_changed=None):
    """What ars_robot_model returns for the full description `model`: {unchanged, hash} when `if_changed` is the hash
    this same view had, else the compact view, or one section. A view's hash names its section and row, so the hash of
    one view never answers for another the reader has not seen."""
    digest = content_hash(model)
    if section is not None:
        digest = content_hash([digest, section, name])
    if if_changed == digest:
        return dict(unchanged=True, hash=digest)
    if section is None:
        if name is not None:
            raise ValueError('name selects a row of a section; give section too')
        return compact_view(model, digest)
    return dict(section_view(model, section, name), hash=digest)
