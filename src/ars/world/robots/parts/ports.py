"""Part sidecars, the standards registry and port mating (the frame math of ars.base.contracts.robots.parts)."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ars.base.contracts.robots.parts import DRILLED, compatible, ports_of, quantity, validate_part, validate_standards, value

STANDARDS = Path('content/robots/standards.json')
# A generated adapter is a 10 mm thick aluminium disc between the provider face and the acceptor face, as wide as the
# wider of the two faces (content/robots/README.md: simulated adapter design).
ADAPTER_THICKNESS_M = 0.010
ADAPTER_DENSITY = 2700
ADAPTER_SOURCE = 'content/robots/README.md: simulated adapter design'
ADAPTER_MARGIN_MM = 10
LEVEL_RANK = {'measured': 0, 'datasheet': 1, 'model': 2, 'derived': 3, 'designed': 4, 'inferred': 5, 'listing': 6}  # model: the pack's own site


def weakest(*levels):
    return max(levels, key=LEVEL_RANK.__getitem__)


def read_part(pack):
    pack = Path(pack)
    path = pack / 'part.json' if pack.is_dir() else pack.parent / 'part.json'
    if not path.exists():
        raise ValueError(f'{path.parent}: part.json required for port-based composition')
    return validate_part(json.loads(path.read_text(encoding='utf-8')))


def read_standards(repo):
    return validate_standards(json.loads((Path(repo) / STANDARDS).read_text(encoding='utf-8')))


def body_pose(ir, body_name):
    """Pose (position, xyzw) of a body's frame in the model root frame at the authored zero configuration."""
    bodies = {b['name']: b for b in ir.bodies}
    chain = []
    body = bodies[body_name]
    while body['id'] != 0:
        chain.append(body)
        body = ir.bodies[body['parentid']]
    position, rotation = np.zeros(3), Rotation.identity()
    for body in reversed(chain):
        q = body['quat']  # MuJoCo wxyz
        local = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        position = position + rotation.apply(np.asarray(body['pos'], dtype=float))
        rotation = rotation * local
    return position, rotation


def port_pose(ir, port):
    """Pose of a port frame in the model root frame, and the anchor the composer attaches at.

    Returns (position, Rotation, anchor) with anchor {'site': name} or {'body': name}; for a site frame the pose is the
    site's own pose (the anchor), so the provider offset within the anchor is identity."""
    frame = port.get('frame', {})
    if 'site' in frame:
        site = next(s for s in ir.sites if s['name'] == frame['site'])
        body = ir.bodies[site['bodyid']]['name']
        position, rotation = body_pose(ir, body)
        q = site['quat']
        local = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        return position + rotation.apply(np.asarray(site['pos'], dtype=float)), rotation * local, {'site': frame['site']}
    if 'body' in frame:
        position, rotation = body_pose(ir, frame['body'])
        anchor = {'body': frame['body']}
    else:
        position, rotation, anchor = np.zeros(3), Rotation.identity(), {'body': ir.bodies[1]['name']} if len(ir.bodies) > 1 else {}
    offset = Rotation.from_quat(frame.get('quaternion', [0, 0, 0, 1]))
    return position + rotation.apply(np.asarray(frame.get('position', [0, 0, 0]), dtype=float)), rotation * offset, anchor


def select_port(part, direction, kind, wanted=None):
    """The one port of a direction: by id when `wanted` is given (any kind), else the unique port of `kind`."""
    ports = ports_of(part, direction, None if wanted is not None else kind)
    if wanted is not None:
        ports = [p for p in ports if p['id'] == wanted]
    if len(ports) != 1:
        raise ValueError(f"{part['pack']}: expected one {direction} {kind} port" + (f' named {wanted}' if wanted else '')
                         + f', found {[p["id"] for p in ports]}')
    return ports[0]


def prefixed(part, prefix):
    """The part with its port and TCP frame names as they read inside a lowered composite (`<prefix>name`)."""
    import copy
    part = copy.deepcopy(part)
    for port in part.get('ports', []):
        for key in ('site', 'body'):
            if key in port.get('frame', {}): port['frame'][key] = prefix + port['frame'][key]
    for frame in part.get('exposes', {}).get('tcp_frames', []):
        for key in ('site', 'body'):
            if key in frame: frame[key] = prefix + frame[key]
    return part


def bolt_circle(port, standards):
    row = standards['standards'].get(value(port['standard']) or '', {})
    if 'pitch_circle_mm' in row:
        return float(row['pitch_circle_mm']), f"standard {value(port['standard'])} pitch_circle_mm ({row['source']})"
    if 'pitch_circle_mm' in port:
        return float(value(port['pitch_circle_mm'])), f"port {port['id']} pitch_circle_mm ({port['pitch_circle_mm']['source']})"
    return None, None


def face_diameter(ir, port, standards, model=None):
    """Plate diameter contribution (m), from a bolt circle plus margin, else the contact face (geometry within
    CONTACT_SLAB_M of the mating plane on the part's side), else the footprint of the face geometry (`faces.face_bodies`)."""
    from ars.world.robots.parts.faces import CONTACT_SLAB_M, FACE_TOL_M, face_points, kinematics
    circle, basis = bolt_circle(port, standards)
    if circle is not None:
        return (circle + 2 * ADAPTER_MARGIN_MM) / 1000, f'{basis}: {circle:g} mm + 2 x {ADAPTER_MARGIN_MM} mm'
    position, rotation, anchor = port_pose(ir, port)
    body = (next(ir.bodies[s['bodyid']]['name'] for s in ir.sites if s['name'] == anchor['site']) if 'site' in anchor else anchor['body'])
    points = face_points(model, kinematics(model), model.body(body).id)
    if not len(points):
        raise ValueError(f"port {port['id']}: body {body} and the bodies fixed to it have no geometry to size the mating face")
    local = rotation.inv().apply(points - position)
    side = -1 if port['direction'] == 'provides' else 1
    contact = local[(np.abs(local[:, 2]) <= CONTACT_SLAB_M) & (side * local[:, 2] >= -FACE_TOL_M)]
    if len(contact):
        diameter = 2 * float(np.linalg.norm(contact[:, :2], axis=1).max())
        return diameter, f'contact estimate {diameter * 1000:.1f} mm on {body}, face side within {CONTACT_SLAB_M * 1000:g} mm of mating plane'
    diameter = 2 * float(np.linalg.norm(local[:, :2], axis=1).max())
    return diameter, f'footprint estimate {diameter * 1000:.1f} mm on {body}: no geometry within {CONTACT_SLAB_M * 1000:g} mm of mating plane'


def mating_radius(provider, acceptor, standards):
    for port in (provider, acceptor):
        row = standards['standards'].get(value(port['standard']) or '', {})
        if 'outer_diameter_mm' in row:
            return row['outer_diameter_mm'] / 2000
        circle, _ = bolt_circle(port, standards)
        if circle is not None:
            return (circle + 2 * ADAPTER_MARGIN_MM) / 2000
    return None


def adapter_plate(parent_ir, provider, child_ir, acceptor, standards, *, parent_model=None, child_model=None,
                  parent_pack='', child_pack=''):
    """The generated adapter between two faces that do not mate directly: (geometry, mass_kg, thickness_m, basis).
    Bolt circles plus margin, or contact-face estimates; thickness and density are designed. A contact-face plate wider
    than 1.5 x the parent mount face comes back with a `warning`; `mate` refuses that edge unless a reviewed adapter
    serves the pair (no oversized disc). The disc
    is centred under the child root origin; `mate` moves it under the acceptor face. Returns (geometry, mass_kg,
    thickness_m, basis, warning or None)."""
    dp, bp = (face_diameter(parent_ir, provider, standards, parent_model) if bolt_circle(provider, standards)[0] is not None
              else (0., 'no bolt circle; parent contact face only sets the cap'))
    da, ba = face_diameter(child_ir, acceptor, standards, child_model)
    diameter = max(dp, da)
    contact = bolt_circle(acceptor, standards)[0] is None
    warning = None
    if contact:
        row = standards['standards'].get(value(provider['standard']) or '', {})
        if 'outer_diameter_mm' in row:
            parent_face = row['outer_diameter_mm'] / 1000
        else:
            unpatterned = {k: v for k, v in provider.items() if k != 'pitch_circle_mm'}
            parent_face = face_diameter(parent_ir, unpatterned, {'standards': {}}, parent_model)[0]
        if diameter > 1.5 * parent_face:
            warning = (f"{child_pack} port {acceptor['id']} on {parent_pack} port {provider['id']}: adapter plate "
                       f'{diameter * 1000:.1f} mm exceeds the cap 1.5 x {parent_face * 1000:.1f} mm parent mount face')
    geometry = [{'name': 'adapter', 'type': 'cylinder', 'size': [diameter / 2, ADAPTER_THICKNESS_M / 2],
                 'pos': [0, 0, -ADAPTER_THICKNESS_M / 2], 'density': ADAPTER_DENSITY}]
    mass = ADAPTER_DENSITY * np.pi * (diameter / 2) ** 2 * ADAPTER_THICKNESS_M
    basis = (f'{ADAPTER_SOURCE}; bolt circle + 2 x {ADAPTER_MARGIN_MM} mm, else child contact face; parent contact face only sets cap; '
             f'diameter = max(provider {dp * 1000:.1f} mm, acceptor {da * 1000:.1f} mm) = {diameter * 1000:.1f} mm, '
             f'{ADAPTER_THICKNESS_M * 1000:g} mm, {ADAPTER_DENSITY} kg/m^3; provider: {bp}; acceptor: {ba}')
    if contact:
        basis += f'; cap = 1.5 x parent mount face {parent_face * 1000:.1f} mm' + ('; cap exceeded (reported)' if warning else '')
    return geometry, float(mass), ADAPTER_THICKNESS_M, basis, warning


def mate(parent_ir, parent_part, child_ir, child_part, standards, *, parent_port=None, child_port=None, yaw_offset_deg=0.,
         params=None, parent_model=None, child_model=None, parent_prefix='', adapters=None, adapter_values=None):
    """The mount of a child part on a parent part from their ports: a mount spec in the shape of a mount JSON.

    Every field is `{value, source, level}`. The transform is provider frame -> child model root, i.e. the pose the
    composer gives the adapter body; the child's authored bodies hang under it unchanged. Standards that mate directly
    put the child face on the provider face (a `*` provider adopts the acceptor's standard, yaw designed); otherwise a designed
    adapter plate (`adapter_plate`) is inserted and the yaw is inferred. Without port ids the flange ports are used.
    `yaw_offset_deg` is an edge's declared extra turn; edge `params` (`offset_m`, `rpy_deg` quantities) move the child
    about the provider face before mating. The mating frames are resolved by `faces.resolve` (the compiled models
    `parent_model`/`child_model` give the geometry; `parent_prefix` is the parent instance's name prefix in a composite)
    and checked by `faces.face_overreach`: arm geometry past a flange face or below a base face within the mating
    radius refuses the edge.
    `adapters` maps (parent pack, parent port, child pack, child port), or a flange standard key, to reviewed adapter
    records (`mounts.accepted`, chosen by `mounts.serving`: exact pair first, then the parent port's standard within its
    rated payload): a record for this pair replaces the generated plate: its geometry, its mount offset and yaw (both `designed`),
    rebuilt for `adapter_values` ({parameter: number}, an edge's `adapter.params`; `mounts.realise`). A
    generated contact-face plate over its cap refuses the edge.
    Returns (mount, facts) where facts records the ports, the resolved frames, the standards verdict and the yaw level."""
    from ars.world.robots.parts.faces import FACE_TOL_M, face_overreach, resolve
    from ars.world.robots.parts.mounts import placed, realise, serving
    provider = select_port(parent_part, 'provides', 'mech.flange', parent_port)
    acceptor = select_port(child_part, 'accepts', 'mech.flange', child_port)
    declared_provider = provider
    reviewed, not_served = serving(adapters, parent_part['pack'], provider, child_part['pack'], acceptor['id'], standards,
                                   sum(b['mass'] for b in child_ir.bodies))
    if not_served:  # a reviewed adapter exists for this hand on this flange standard, but the arm cannot carry it
        raise ValueError(f"{child_part['pack']} port {acceptor['id']} on {parent_part['pack']} port {provider['id']}: {not_served}; "
                         'the edge is refused')
    if adapter_values and reviewed is None:
        raise ValueError(f"adapter parameters {sorted(adapter_values)} given but no reviewed adapter serves "
                         f"{parent_part['pack']}:{provider['id']} -> {child_part['pack']}:{acceptor['id']}")
    if reviewed is not None:
        reviewed = realise(reviewed, adapter_values)
    radius = mating_radius(provider, acceptor, standards)
    provider, parent_frame = resolve(parent_model, parent_ir, provider, parent_prefix, radius=radius)
    acceptor, child_frame = resolve(child_model, child_ir, acceptor)
    direct = compatible(value(provider['standard']), value(acceptor['standard']), standards) and reviewed is None
    offset, adapter_yaw = np.zeros(3), 0.
    if reviewed is not None:
        geometry, adapter_mass, thickness, cap_warning = [], float(reviewed['mass_kg']), 0., None
        offset, adapter_yaw = np.asarray(value(reviewed['mount']['offset_m']), dtype=float), float(value(reviewed['mount']['yaw_deg']))
        basis = (f"reviewed adapter {reviewed['id']} (content/robots/adapters/{reviewed['id']}, review {reviewed['review']['verdict']} "
                 f"by {reviewed['review']['reviewer']} {reviewed['review']['date']}); references: "
                 + '; '.join(r['url'] for r in reviewed['references']))
    else:
        geometry, adapter_mass, thickness, basis, cap_warning = ([], 0., 0., None, None) if direct else adapter_plate(
            parent_ir, provider, child_ir, acceptor, standards, parent_model=parent_model, child_model=child_model,
            parent_pack=parent_part['pack'], child_pack=child_part['pack'])
    if radius is None and geometry:
        provider, parent_frame = resolve(parent_model, parent_ir, declared_provider, parent_prefix, radius=geometry[0]['size'][0])
    ppos, prot, anchor = port_pose(parent_ir, provider)
    apos, arot, _ = port_pose(child_ir, acceptor)
    if geometry:
        # The adapter body is the child root: the disc sits under the child's mating face, between it and the provider.
        centre = apos + arot.apply([0, 0, -thickness / 2])
        if not np.allclose(centre, geometry[0]['pos'], rtol=0, atol=1e-12) or arot.magnitude() > 1e-12:
            geometry[0].update(pos=[float(v) for v in centre], quat=[float(v) for v in np.roll(arot.as_quat(), 1)])
    # Provider pose within its anchor: identity for a site anchor, the frame offset for a body anchor.
    if 'site' in anchor:
        anchor_pos, anchor_rot = ppos, prot
    else:
        anchor_pos, anchor_rot = body_pose(parent_ir, anchor['body'])
    local_pos = anchor_rot.inv().apply(ppos - anchor_pos)
    local_rot = anchor_rot.inv() * prot
    params = params or {}
    if params:
        local_pos = local_pos + local_rot.apply(np.asarray(value(params.get('offset_m', {'value': [0, 0, 0]})), dtype=float))
        local_rot = local_rot * Rotation.from_euler('xyz', value(params.get('rpy_deg', {'value': [0, 0, 0]})), degrees=True)
    pins = [p.get('pin', {}).get('angle_deg') for p in (provider, acceptor)]
    yaw = sum(((1, -1)[i] * float(value(pin))) for i, pin in enumerate(pins) if pin is not None) + float(yaw_offset_deg) + adapter_yaw
    drilled = direct and value(provider['standard']) == DRILLED
    yaw_level = ('designed' if drilled or reviewed is not None else 'inferred' if (not direct or any(p is None for p in pins))
                 else weakest(*(pin['level'] for pin in pins)))
    own = standards['standards'].get(value(provider['standard']) or '', {}).get('outer_diameter_mm')
    for model, part, port, provides in ((parent_model, parent_part, provider, True), (child_model, child_part, acceptor, False)):
        if model is None or port['kind'] != ('mech.flange' if provides else 'mech.base_pattern'):
            continue
        # A flange with a standard face is checked within that face: a wider generated plate overhanging the flange link
        # is the seat's case (`compose._assemble` lifts a sinking mount), not a wrong flange frame.
        radius = (own / 2000 if provides and own else geometry[0]['size'][0] if geometry
                  else radius or face_diameter(child_ir, acceptor, standards, child_model)[0] / 2)
        reach = face_overreach(model, port['frame'], radius, provider=provides)
        if reach > FACE_TOL_M:
            raise ValueError(f"{part['pack']} port {port['id']}: its geometry reaches {reach * 1000:.1f} mm "
                             + ('past the flange face' if provides else 'below the base face')
                             + f" within the mating radius {radius * 1000:.0f} mm; the pack's {'flange' if provides else 'base'} frame "
                             + f"is likely wrong ({port['provenance']['source']})")
    if cap_warning:  # after the frame checks: a wrong flange frame is the more basic finding
        raise ValueError(cap_warning + '; no reviewed adapter serves this pair (content/robots/adapters), so the edge is refused')
    mating = Rotation.from_euler('z', yaw, degrees=True)
    # child root = provider ∘ Trans(offset + (0,0,t)) ∘ Rz(yaw) ∘ acceptor⁻¹ (offset: a reviewed adapter's mount)
    root_rot = local_rot * mating * arot.inv()
    lift = offset + [0, 0, thickness]
    root_pos = local_pos + local_rot.apply(lift) + (local_rot * mating).apply(-arot.inv().apply(apos))
    if reviewed is not None:
        geometry = placed(reviewed, (lift + mating.apply(-arot.inv().apply(apos)), mating * arot.inv()))
    frame_level = weakest(provider.get('provenance', {}).get('level', 'inferred'), acceptor.get('provenance', {}).get('level', 'inferred'))
    frames = (f"{parent_part['pack']} port {provider['id']} ({value(provider['standard'])}) -> {child_part['pack']} port {acceptor['id']} ({value(acceptor['standard'])})"
              + ('; drilled for child' if drilled else '')
              + ''.join(f"; edge params {key} {value(field)} ({field['source']})" for key, field in sorted(params.items())))
    mount = {
        'flange': {'value': anchor, 'source': provider.get('provenance', {}).get('source', frames), 'level': frame_level},
        'position': {'value': [float(x) for x in root_pos],
                     'source': frames + ('' if direct else '; ' + (basis if reviewed is not None else ADAPTER_SOURCE)),
                     'level': frame_level if direct else 'designed'},
        'quaternion': {'value': [float(x) for x in root_rot.as_quat()],
                       'source': frames + ''.join(f"; {name} pin {quantity(p['pin']['angle_deg'], 'pin')} deg ({p['pin']['angle_deg']['source']})"
                                                  for name, p in (('provider', provider), ('acceptor', acceptor)) if 'pin' in p)
                       + ('' if all(p is not None for p in pins) else '; undeclared pin: yaw 0 assumed'),
                       'level': yaw_level}}
    if not direct:
        mount['geometry'] = {'value': geometry, 'source': basis, 'level': 'designed'}
    tcp = child_part.get('exposes', {}).get('tcp_frames', [])
    if tcp:
        frame = tcp[0]
        if 'site' in frame:
            mount['tcp_site'] = {'value': frame['site'], 'source': frame['source'], 'level': frame['level']}
        else:
            mount['tcp_body'] = {'value': frame['body'], 'source': frame['source'], 'level': frame['level']}
            mount['tcp_position'] = {'value': frame.get('position', [0, 0, 0]), 'source': frame['source'], 'level': frame['level']}
    facts = {'parent_port': provider['id'], 'child_port': acceptor['id'],
             'provider_standard': value(acceptor['standard']) if drilled else value(provider['standard']),
             'acceptor_standard': value(acceptor['standard']), 'direct': direct,
             'adapter': None if direct else 'reviewed' if reviewed is not None else 'generated',
             'adapter_mass_kg': adapter_mass, 'yaw_deg': yaw, 'yaw_level': yaw_level,
             'parent_frame': parent_frame, 'child_frame': child_frame}
    if reviewed is not None:
        facts.update(adapter_id=reviewed['id'], adapter_basis=basis, adapter_rule='reviewed', adapter_offset_m=offset.tolist(),
                     adapter_com_m=reviewed['com_m'], adapter_values=reviewed['values'])
    elif not direct:
        facts.update(adapter_diameter_m=geometry[0]['size'][0] * 2, adapter_basis=basis,
                     adapter_rule='contact face' if bolt_circle(acceptor, standards)[0] is None else 'bolt circles')
    return mount, facts
