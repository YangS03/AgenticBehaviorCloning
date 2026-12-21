"""Parametric support structures (pedestal, column, lifting column, torso frame) generated as parts.

A fixture is an ordinary local_robot pack plus `part.json`: primitives with declared masses, a `foot` port on the model
root and one or more `top`/shoulder ports a robot base mates with. Fixtures are rigid: the
section only gives outer width and linear mass. Top ports default to the standard `*` (drilled for whatever child is
mounted). Every chosen parameter is `designed`; catalogue sections and densities are `datasheet`.
A lifting column is an actuated part: a slide joint with a position servo, channel `lift` (kind torso)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from ars.world.robots.parts.lift_catalog import PRODUCTS
from ars.base.records.artifacts import atomic_json
from ars.base.contracts.robots.parts import DRILLED, quantity, validate_part, value
from ars.world.robots.library.authoring import numbers, publish, quaternion

# Aluminium extrusion sections (square outer width, linear mass).
PROFILES = {
    'HFS8-4040': {'width_m': 0.040, 'linear_mass_kg_m': 1.73,
                  'source': 'MiSUMi HFS8-4040 aluminium extrusion (40 mm, 1.73 kg/m): https://mx.misumi-ec.com/en/vona2/detail/110302690130', 'level': 'datasheet'},
    'HFS8-8080': {'width_m': 0.080, 'linear_mass_kg_m': 4.57,
                  'source': 'MiSUMi HFS8-8080 aluminium extrusion (80 mm, 4.57 kg/m): https://mx.misumi-ec.com/en/vona2/detail/110302690740', 'level': 'datasheet'},
    'vention-45x45': {'width_m': 0.045, 'linear_mass_kg_m': 2.05,
                      'source': 'Vention 45x45 V2 extrusion (A = 761 mm^2; mass from A x 2700 kg/m^3): https://docs.vention.io/docs/introducing-v2-extrusions-ventions-latest-generation-of-high-performance-t-slot-aluminum-extrusions', 'level': 'datasheet'},
}
MATERIALS = {
    'aluminium': {'density_kg_m3': 2700, 'source': '6060/6063-T5 aluminium extrusion: density 2700 kg/m^3 (Vention extrusion data)', 'level': 'datasheet'},
    'steel': {'density_kg_m3': 7850, 'source': 'S235/A36 structural steel: density 7850 kg/m^3 (EN 10025-2)', 'level': 'datasheet'},
}
WORLD = 'ars:world'
# Parameter families: name -> (type, lower, upper or choices, unit).
COMMON = {'top_standard': ('standard', None, None, ''), 'material': ('choice', None, tuple(MATERIALS), '')}
FAMILIES = {
    'pedestal': {**COMMON, 'section': ('choice', None, ('round', 'square'), ''), 'width_m': ('number', 0.05, 0.40, 'm'),
                 'wall_m': ('number', 0.002, 0.05, 'm'), 'height_m': ('number', 0.2, 1.2, 'm'), 'footprint_m': ('number', 0.3, 1.0, 'm'),
                 'plate_m': ('number', 0.005, 0.05, 'm')},
    'column': {**COMMON, 'profile': ('choice', None, tuple(PROFILES), ''), 'pillars': ('integer', 1, 4, ''), 'pitch_m': ('number', 0.0, 0.6, 'm'),
               'height_m': ('number', 0.2, 1.5, 'm'), 'footprint_m': ('number', 0.1, 1.0, 'm'), 'plate_m': ('number', 0.005, 0.05, 'm')},
    'lifting_column': {**COMMON, 'product': ('choice', None, tuple(PRODUCTS), ''), 'profile': ('choice', None, tuple(PROFILES), ''), 'pillars': ('integer', 1, 2, ''), 'pitch_m': ('number', 0.0, 0.6, 'm'),
                       'height_m': ('number', 0.2, 1.5, 'm'), 'footprint_m': ('number', 0.1, 1.0, 'm'), 'plate_m': ('number', 0.005, 0.05, 'm'),
                       'stroke_m': ('number', 0.1, 0.7, 'm'), 'speed_m_s': ('number', 0.01, 0.1, 'm/s'), 'rated_force_N': ('number', 100, 6000, 'N'),
                       'moving_mass_kg': ('number', 1, 50, 'kg'), 'kp_N_m': ('number', 1e4, 1e7, 'N/m')},
    'torso_frame': {**COMMON, 'profile': ('choice', None, tuple(PROFILES), ''), 'pillars': ('integer', 1, 4, ''), 'height_m': ('number', 0.2, 1.5, 'm'),
                    'footprint_m': ('number', 0.1, 1.0, 'm'), 'plate_m': ('number', 0.005, 0.05, 'm'), 'crossbar_m': ('number', 0.2, 1.2, 'm'),
                    'shoulder_spacing_m': ('number', 0.2, 1.0, 'm'), 'shoulder_height_m': ('number', 0.3, 1.6, 'm'),
                    'shoulder_cant_deg': ('number', -45, 45, 'deg'), 'forward_offset_m': ('number', -0.3, 0.3, 'm')},
}
DEFAULTS = {'top_standard': DRILLED, 'material': 'aluminium', 'pitch_m': 0.0, 'plate_m': 0.01, 'footprint_m': 0.3, 'shoulder_cant_deg': 0., 'forward_offset_m': 0.,
            'section': 'square', 'wall_m': 0.005, 'kp_N_m': 5e5, 'moving_mass_kg': 8., 'speed_m_s': 0.05}


def families():
    """Parameter schema of every fixture family: name -> {parameter: {type, min, max|choices, unit}}; capability, not advice."""
    return {kind: {name: {'type': t, **({'min': lo, 'max': hi} if t in ('number', 'integer') else {}),
                          **({'choices': list(hi)} if t == 'choice' else {}), 'unit': unit}
                   for name, (t, lo, hi, unit) in params.items()} for kind, params in FAMILIES.items()}


def check_parameters(kind, parameters):
    """Values with defaults filled; out-of-family values and unknown parameters are refused."""
    if kind not in FAMILIES:
        raise ValueError(f'unknown fixture family {kind!r}; known: {sorted(FAMILIES)}')
    schema = FAMILIES[kind]
    unknown = set(parameters) - set(schema)
    if unknown:
        raise ValueError(f'{kind}: unknown parameters {sorted(unknown)}')
    product = {}
    if kind == 'lifting_column':
        parameters = dict(parameters)
        product = PRODUCTS.get(value(parameters.get('product')), {})
        for key in product.keys() & schema.keys():
            if key in parameters and value(parameters[key]) != value(product[key]):
                raise ValueError(f'{key} differs from the selected lift product')
            parameters[key] = product[key]
        parameters.setdefault('pillars', 1)
        if value(parameters['pillars']) != 1 and not isinstance(parameters['pillars'], dict):
            raise ValueError('multi-column lift requires a sourced pillars quantity')
        if product and ('profile' in parameters or value(parameters['pillars']) != 1 or 'moving_mass_kg' in parameters):
            raise ValueError('catalogue lift specifies its section, column count and mass')
    out = {}
    for name, (t, lo, hi, unit) in schema.items():
        if (name == 'product' and name not in parameters) or (product and name == 'profile'):
            continue
        if name in parameters:
            raw = parameters[name]
            v = quantity(raw, f'{kind}.{name}') if isinstance(raw, dict) else raw
        elif name in DEFAULTS:
            v = DEFAULTS[name]
        else:
            raise ValueError(f'{kind}: parameter {name} is required')
        if name in product:
            out[name] = v
            continue
        if t in ('number', 'integer'):
            if t == 'integer' and type(v) is not int: raise ValueError(f'{kind}.{name}: integer required')
            if not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f'{kind}.{name}={v!r} outside [{lo}, {hi}] {unit}')
        elif t == 'choice' and v not in hi:
            raise ValueError(f'{kind}.{name}={v!r} not one of {list(hi)}')
        out[name] = v
    return out


def section(params):
    """Outer width, linear mass and their provenance for the chosen section."""
    if 'product' in params:
        xy = PRODUCTS[params['product']]['section_xy_m']
        return {'width_m': value(xy)[0], 'section_xy_m': value(xy)}, xy['source'], xy['level']
    if 'profile' in params:
        row = PROFILES[params['profile']]
        return {k: row[k] for k in ('width_m', 'linear_mass_kg_m')}, row['source'], row['level']
    w, t = params['width_m'], params['wall_m']
    rho = MATERIALS[params['material']]['density_kg_m3']
    A = np.pi * ((w / 2) ** 2 - (w / 2 - t) ** 2) if params['section'] == 'round' else w ** 2 - (w - 2 * t) ** 2
    return ({'width_m': w, 'linear_mass_kg_m': float(rho * A)},
            f"thin-walled {params['section']} tube {w*1000:.0f} x {t*1000:.1f} mm, {params['material']}: area from the closed-form section formula", 'derived')


def _quantity(v, source, level='designed'):
    return {'value': v, 'source': source, 'level': level}


def _port(pid, direction, kind, standard, frame, *, source, pin=True):
    note = {None: 'bolt pattern left open; adapters are generated', DRILLED: source + '; plate drilled for the mounted child (standard *)'}
    port = {'id': pid, 'direction': direction, 'kind': kind,
            'standard': _quantity(standard, note.get(standard, source), 'designed' if standard else 'inferred'),
            'frame': frame, 'provenance': {'source': source, 'level': 'designed'}}
    if pin and direction == 'provides':
        port['pin'] = {'angle_deg': _quantity(0, 'designed plate: reference hole at +X of the port frame')}
    return port


def _lift(root, base, params, sec, product, offsets):
    height, plate, stroke = (params[k] for k in ('height_m', 'plate_m', 'stroke_m'))
    length = height - 2 * plate
    # Leave at least 10% of each sleeve engaged at maximum extension.
    moving = max(int(np.ceil(stroke / (.9 * length))), value(product.get('stages', 2)) - 1)
    xy = np.array(value(product['section_xy_m']) if product else [sec['width_m']] * 2)
    carriage = ET.SubElement(base, 'body', name='carriage', pos=numbers([0, 0, height]))
    ET.SubElement(carriage, 'joint', name='lift', type='slide', axis='0 0 1',
                  range=numbers([0, stroke]), damping='200')
    foot = params['footprint_m']
    spread = max(abs(y) for y in offsets)
    base_xy = np.maximum(foot / 2, xy / 2 + [0, spread])
    cap_xy = np.maximum(foot / 4, xy / 2 + [0, spread])
    base.find("geom[@name='base_plate']").set('size', numbers([*base_xy, plate / 2]))
    fixed_plate = 4 * np.prod(base_xy) * plate * MATERIALS[params['material']]['density_kg_m3']
    if product:
        fixed_mass = moving_mass = (value(product['catalogue_mass_kg']) - fixed_plate) / 2
    else:
        fixed_mass = len(offsets) * sec['linear_mass_kg_m'] * length
        moving_mass = params['moving_mass_kg']
    cap_mass = moving_mass * .1
    ET.SubElement(carriage, 'geom', name='carriage_plate', type='box',
                  size=numbers([*cap_xy, plate / 2]), pos=numbers([0, 0, -plate / 2]),
                  mass=numbers([cap_mass]))
    bodies = [base]
    if moving > 1:
        equality = ET.SubElement(root, 'equality')
    for i in range(1, moving):
        name = f'sleeve_{i}'
        body = ET.SubElement(base, 'body', name=name, pos=numbers([0, 0, height]))
        ET.SubElement(body, 'joint', name=name, type='slide', axis='0 0 1', range=numbers([0, stroke*i/moving]))
        ET.SubElement(equality, 'joint', joint1=name, joint2='lift', polycoef=numbers([0, i/moving, 0, 0, 0]))
        bodies.append(body)
    bodies.append(carriage)
    # Nested envelopes slide through each other; their external contacts stay active.
    contact = ET.SubElement(root, 'contact')
    for i, body in enumerate(bodies[1:], 1):
        for other in bodies[:i]:
            ET.SubElement(contact, 'exclude', body1=body.get('name'), body2=other.get('name'))
    for i, body in enumerate(bodies):
        half_xy = xy * .5 * (.8 ** i)
        z = plate + length/2 if i == 0 else -plate - length/2
        mass = fixed_mass if i == 0 else (moving_mass-cap_mass)/moving
        for column, y in enumerate(offsets):
            ET.SubElement(body, 'geom', name=f'column_{column}_stage_{i}', type='box',
                          size=numbers([*half_xy, length/2]), pos=numbers([0, y, z]),
                          mass=numbers([mass/len(offsets)]), rgba='0.32 0.36 0.40 1' if i == 0 else '0.75 0.78 0.82 1')
    return carriage, moving, moving_mass


def design(kind, parameters, out, *, name):
    """Generate the fixture pack `<out>/` (manifest, semantics, provenance, model.xml, part.json) and return the publish
    result with `part` and the section facts. Parameters may be numbers or `{value, source, level}` quantities."""
    params = check_parameters(kind, parameters)
    out = Path(out).resolve()
    sec, sec_source, sec_level = section(params)
    product = PRODUCTS.get(params.get('product'), {})
    mat = MATERIALS[params['material']]
    # Short source text (it is also a mount-JSON source, and those are probed as file paths); the values are in provenance.json.
    designed = f'ars.world.robots.parts.fixtures {kind}: chosen parameters in provenance.json "parameters"'
    root = ET.Element('mujoco', model=name)
    ET.SubElement(root, 'compiler', angle='radian')
    fixture_default = ET.SubElement(ET.SubElement(root, 'default'), 'default', {'class': 'fixture'})
    ET.SubElement(fixture_default, 'geom', group='2', contype='1', conaffinity='1', rgba='0.75 0.75 0.78 1')
    world = ET.SubElement(root, 'worldbody')
    base = ET.SubElement(world, 'body', name='fixture_base', childclass='fixture')
    plate = params['plate_m']; foot = params['footprint_m']
    ET.SubElement(base, 'geom', name='base_plate', type='box', size=numbers([foot / 2, foot / 2, plate / 2]), pos=numbers([0, 0, plate / 2]),
                  density=str(mat['density_kg_m3']))
    ports, channels, joints, keys, properties = [], {}, [], {'qpos': [], 'ctrl': []}, {}
    ports.append(_port('foot', 'accepts', 'mech.fixture_foot', WORLD, {}, source=designed + '; foot on the model root, rigidly attached to the world or a static table body', pin=False))
    w = sec['width_m']
    height = params['height_m']
    if kind == 'pedestal':
        shape = 'cylinder' if params['section'] == 'round' else 'box'
        size = [w / 2, (height - plate) / 2] if shape == 'cylinder' else [w / 2, w / 2, (height - plate) / 2]
        ET.SubElement(base, 'geom', name='column', type=shape, size=numbers(size), pos=numbers([0, 0, plate + (height - plate) / 2]),
                      mass=numbers([sec['linear_mass_kg_m'] * (height - plate)]))
        top_body = base; top_z = height
    else:
        n = params['pillars']; pitch = params.get('pitch_m', 0.) if n > 1 else 0.
        if kind == 'torso_frame': pitch = params['shoulder_spacing_m'] - w if n == 2 else pitch
        offsets = [((i - (n - 1) / 2) * (pitch + w)) for i in range(n)]
        if kind != 'lifting_column':
            for i, y in enumerate(offsets):
                ET.SubElement(base, 'geom', name=f'pillar_{i}', type='box', size=numbers([w / 2, w / 2, (height - plate) / 2]), pos=numbers([0, y, plate + (height - plate) / 2]),
                              mass=numbers([sec['linear_mass_kg_m'] * (height - plate)]))
        top_body = base; top_z = height
        if kind == 'lifting_column':
            stroke = params['stroke_m']
            carriage, moving, moving_mass = _lift(root, base, params, sec, product, offsets)
            act = ET.SubElement(root, 'actuator')
            ET.SubElement(act, 'position', name='lift', joint='lift', kp=numbers([params['kp_N_m']]), ctrlrange=numbers([0, stroke]),
                          forcerange=numbers([-params['rated_force_N'], params['rated_force_N']]))
            channels['lift'] = {'actuators': ['lift'], 'meaning': 'carriage height above the retracted position in metres', 'kind': 'torso'}
            joints = ['lift']; keys = {'qpos': [0.] * moving, 'ctrl': [0.]}
            top_body, top_z = carriage, 0.
            properties.update(stroke_m=_quantity(stroke, designed), rated_force_N=_quantity(params['rated_force_N'], designed),
                              moving_mass_kg=_quantity(moving_mass, designed), speed_m_s=_quantity(params['speed_m_s'], designed))
    if kind == 'torso_frame':
        bar = params['crossbar_m']; spacing = params['shoulder_spacing_m']; cant = params['shoulder_cant_deg']; fwd = params['forward_offset_m']
        ET.SubElement(base, 'geom', name='crossbar', type='box', size=numbers([w / 2, bar / 2, w / 2]), pos=numbers([fwd, 0, height - w / 2]),
                      mass=numbers([sec['linear_mass_kg_m'] * bar]))
        for side, sign in (('left', 1), ('right', -1)):
            # Shoulder socket: +Z out of the crossbar top, canted outward by shoulder_cant_deg about +X.
            q = quaternion([float(x) for x in _rotation_x(sign * np.radians(cant))])
            ET.SubElement(base, 'site', name=f'shoulder_{side}', pos=numbers([fwd, sign * spacing / 2, params['shoulder_height_m']]), quat=q, size='0.005')
            ports.append(_port(f'shoulder_{side}', 'provides', 'mech.shoulder_socket', params['top_standard'], {'site': f'shoulder_{side}'}, source=designed))
        properties.update(shoulder_spacing_m=_quantity(spacing, designed), shoulder_height_m=_quantity(params['shoulder_height_m'], designed))
    else:
        ET.SubElement(top_body, 'site', name='top', pos=numbers([0, 0, top_z]), size='0.005')
        ports.append(_port('top', 'provides', 'mech.base_pattern', params['top_standard'], {'site': 'top'}, source=designed))
    key = ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='home')
    if keys['qpos']: key.set('qpos', numbers(keys['qpos'])); key.set('ctrl', numbers(keys['ctrl']))
    semantics = {'home': 'home'}
    if channels: semantics.update(channels=channels, joint_groups={'lift': joints})
    provenance = {'schema': 'ars.robot-provenance.v1', 'generator': 'ars.world.robots.parts.fixtures', 'kind': kind, 'parameters': params,
                  'section': {**sec, 'source': sec_source, 'level': sec_level}, 'material': mat}
    if product:
        provenance['catalogue'] = product
        provenance['parameters']['moving_mass_kg'] = moving_mass
    result = publish(out, name, root, semantics, provenance)
    properties.update(height_m=_quantity(height, designed), footprint_m=_quantity(foot, designed),
                      pillars=_quantity(params.get('pillars', 1), designed),
                      **{k: _quantity(v, sec_source, sec_level) for k, v in sec.items()},
                      material=_quantity(params['material'], designed))
    if isinstance(parameters.get('pillars'), dict):
        properties['pillars'] = parameters['pillars']
    if product:
        properties.update(product)
        properties['moving_mass_kg'] = _quantity(moving_mass, 'Half of catalogue mass after subtracting base plate', 'inferred')
        for label, rating in [('dynamic', 'rated_force_N'), ('static', 'static_force_N')]:
            force = product[rating]
            properties[f'{label}_payload_kg'] = _quantity(value(force)/9.80665, force['source'] + '; F/g',
                                                          'inferred' if force['level'] == 'inferred' else 'derived')
        for port in ports:
            if port['id'] == 'top' and 'top_standard' in parameters:
                continue
            port.pop('pin', None)
            port['standard'] = product['mount']
            port['provenance'] = {k: product['mount'][k] for k in ('source', 'level')}
    part = validate_part({'schema': 'ars.robot-part.v1', 'pack': str(out), 'roles': [kind], 'ports': ports, 'properties': properties,
                          'exposes': {'channels': list(channels), 'tcp_frames': [], 'home': 'home'},
                          'tags': {'ars:class': 'support.fixture.' + kind, 'ars:fixture.kind': kind, 'ars:fixture.height_m': _quantity(height, designed)}, 'labels': ['generated fixture']})
    atomic_json(out / 'part.json', part)
    result.update(part=str(out / 'part.json'), kind=kind, parameters=params, section={**sec, 'level': sec_level})
    return result


def _rotation_x(angle):
    """xyzw quaternion of a rotation about +X."""
    return [float(np.sin(angle / 2)), 0., 0., float(np.cos(angle / 2))]
