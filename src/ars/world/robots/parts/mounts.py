"""Reviewed mounting adapters: the support a real integrator builds between a parent port and a child port.

A generated adapter (`ports.adapter_plate`) is one designed disc. A reviewed adapter is built like a real mounting:
4040 aluminium T-slot extrusion members (MiSUMi HFS8-4040: 40 mm, 1.73 kg/m, I = 10.4e4 mm^4), aluminium or steel
plates with the bolt patterns of both sides, and angle brackets. Each one lives in `content/robots/adapters/<id>/`:

- `build.py`: `PARAMS` (every installation choice as a named parameter with default and checked range: height,
  position on the parent face, yaw, arm spacing ...) and `design(**values)`, which lists the members and plates with
  the helpers below; run as a script it calls `write` for the defaults;
- `adapter.json` (schema `ars.robot-mount-adapter.v1`, written by `build.py`): the pair it serves (parent pack + port,
  child pack + port; or a parent tool-flange `standard` such as ISO 9409-1-50-4-M6, serving every parent port of that
  standard, with the `check_parents` its range check composes on), `params` and the default `values`, the mount (child acceptor frame in the parent port frame:
  `offset_m`, `yaw_deg`), the geometry
  (MJCF primitives with declared masses, in the parent port frame: +Z up out of the parent face), the bolt holes of
  both sides, members, the task envelope, references (URL + what was taken from it), licence notes and `review`;
- `checks.json` and stills, written by `tools/robots/mount_adapters.py check` (see `mount_checks`).

The composer uses an adapter for its exact pair, else a standard adapter for the parent port's standard (`serving`),
only when `review.verdict` is `accept` (`accepted`); a standard adapter serves a parent port only when its rated
payload carries the child plus the adapter. It is rebuilt for the
values a composition edge passes in `adapter.params` (`realise`; checked range only); otherwise the generated plate is used within its cap, and beyond the cap the edge refuses. Masses are geometry x catalogue linear
mass (extrusion) or density (plates, brackets); collision = visual = boxes; nothing is welded or pinned."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ars.world.robots.parts.fixtures import MATERIALS, PROFILES

SCHEMA = 'ars.robot-mount-adapter.v1'
ROOT = Path('content/robots/adapters')
PROFILE = 'HFS8-4040'
SECTION = {'HFS8-4040': {'area_m2': 640e-6, 'inertia_m4': 10.4e-8,
                         'source': 'MiSUMi HFS8 series 40 x 40 catalogue table: mass 1.73 kg/m, area 640 mm^2, Ix = Iy = 10.4 x 10^4 mm^4: '
                                   'https://uk.misumi-ec.com/pdf/fa/2014/P2_0629-0630_F40_EN.pdf', 'level': 'datasheet'}}
MODULUS = {'aluminium': 69e9, 'steel': 200e9}
MODULUS_SOURCE = 'Young modulus: aluminium 6063-T5 69 GPa, structural steel 200 GPa (handbook values, e.g. ASM / EN 1993-1-1 3.2.6)'
ALUMINIUM_RGBA = [0.78, 0.80, 0.83, 1]
PLATE_RGBA = {'aluminium': [0.62, 0.64, 0.68, 1], 'steel': [0.36, 0.38, 0.42, 1]}
ISO9409_1_50_4_M6 = (0.050, 4, 0.0066, 45.)  # pitch circle m, holes, M6 clearance (ISO 273 medium) m, first hole angle from the pin (+X)
ISO9409_1_50_4_M6_SOURCE = ('ISO 9409-1 A50: 4 x M6 on a 50 mm pitch circle, 6 H7 locating pin on the circle (content/robots/standards.json '
                            'iso9409-1-50-4-M6); holes at 45 deg to the pin as on the UR e-Series tool flange drawing; '
                            'M6 clearance 6.6 mm per ISO 273 medium')
BRACKET_LEG_M, BRACKET_WALL_M = 0.040, 0.004  # 4040 angle bracket: two 40 x 40 mm legs, 4 mm wall (designed)


def _quat(rotation):
    x, y, z, w = rotation.as_quat()
    return [float(w), float(x), float(y), float(z)]  # MJCF wxyz


def member(name, start, end, *, profile=PROFILE, role='member', span=None):
    """A straight extrusion between two points (its centre line), as a box with the catalogue linear mass.
    `role`: `post` (vertical member carrying the child; the posts of one adapter act as one frame), `cantilever`
    (a horizontal member carrying part of the child beyond its support; `span` = support to load point, default its
    length), or `member`."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length <= 0:
        raise ValueError(f'member {name}: zero length')
    row = PROFILES[profile]
    rotation = Rotation.align_vectors([axis / length], [[0, 0, 1]])[0]
    geom = dict(name=name, type='box', size=[row['width_m'] / 2, row['width_m'] / 2, length / 2], pos=((a + b) / 2).tolist(),
                quat=_quat(rotation), mass=row['linear_mass_kg_m'] * length, rgba=ALUMINIUM_RGBA)
    record = dict(name=name, kind='member', profile=profile, role=role, start=a.tolist(), end=b.tolist(), length_m=length)
    if span is not None:
        record['span_m'] = float(span)
    return geom, record


def plate(name, centre, size_xy, thickness, *, material='aluminium', top=None, holes=(), side=None):
    """A flat plate (box) centred at `centre` (x, y) with its top face at `top` (z); mass from the material density
    (holes ignored). `holes` [(x, y, diameter)] in the same frame belong to `side` ('parent' or 'child')."""
    lx, ly = size_xy
    z = top - thickness / 2
    mass = MATERIALS[material]['density_kg_m3'] * lx * ly * thickness
    geom = dict(name=name, type='box', size=[lx / 2, ly / 2, thickness / 2], pos=[float(centre[0]), float(centre[1]), z],
                mass=mass, rgba=PLATE_RGBA[material])
    return geom, dict(name=name, kind='plate', material=material, thickness_m=thickness, size_m=[lx, ly], top_m=top,
                      holes=[list(map(float, h)) for h in holes], side=side)


def bracket(name, corner, out, up=(0, 0, 1), *, material='aluminium'):
    """A 4040 angle bracket in the corner between a member running along `up` and one along `out`: two legs."""
    corner, out, up = (np.asarray(v, float) for v in (corner, out, up))
    out, up = out / np.linalg.norm(out), up / np.linalg.norm(up)
    side = np.cross(up, out)
    rotation = Rotation.from_matrix(np.column_stack([out, side, up]))
    leg, wall = BRACKET_LEG_M, BRACKET_WALL_M
    rho = MATERIALS[material]['density_kg_m3']
    geoms = []
    for suffix, centre, half in (('a', [leg / 2, 0, wall / 2], [leg / 2, leg / 2, wall / 2]),
                                 ('b', [wall / 2, 0, leg / 2], [wall / 2, leg / 2, leg / 2])):
        geoms.append(dict(name=f'{name}_{suffix}', type='box', size=half, pos=(corner + rotation.apply(centre)).tolist(),
                          quat=_quat(rotation), mass=rho * 8 * np.prod(half), rgba=PLATE_RGBA[material]))
    return geoms, dict(name=name, kind='bracket', material=material, corner=corner.tolist())


def tower(centre, height, *, foot=(0.30, 0.30), foot_thickness=0.010, top=(0.20, 0.20), top_thickness=0.012, post_offset=0.09,
          parent_holes=(), child_holes=(), foot_material='aluminium', top_material='aluminium', prefix='tower'):
    """The common pedestal: a foot plate on the parent face, four 4040 posts at `centre` +/- `post_offset`, a top plate
    whose top face is at `height` (the child acceptor), and an inward angle bracket at both ends of every post (8).
    Holes are (x, y, d) in the parent port frame: `parent_holes` in the foot plate, `child_holes` in the top plate."""
    cx, cy = centre
    low, high = foot_thickness, height - top_thickness
    parts = [plate(f'{prefix}_foot', centre, foot, foot_thickness, material=foot_material, top=foot_thickness, holes=parent_holes, side='parent'),
             plate(f'{prefix}_top', centre, top, top_thickness, material=top_material, top=height, holes=child_holes, side='child')]
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        px, py = cx + sx * post_offset, cy + sy * post_offset
        parts.append(member(f'{prefix}_post{i}', (px, py, low), (px, py, high), role='post'))
        edge = (px - sx * PROFILES[PROFILE]['width_m'] / 2, py)
        parts.append(bracket(f'{prefix}_foot_bracket{i}', (*edge, low), (-sx, 0, 0)))
        parts.append(bracket(f'{prefix}_top_bracket{i}', (*edge, high), (-sx, 0, 0), up=(0, 0, -1)))
    return parts


def flange_adapter(*, flange, hand_size, hand_thickness, hand_holes, hub_height, x_m, y_m, yaw_deg, hand_centre=(0., 0.),
                   hub_size=(0.050, 0.050), flange_size=(0.056, 0.056), flange_thickness=0.010, hand_material='aluminium'):
    """An arm tool-flange -> hand wrist adapter: a flange plate on the arm face with the flange standard's holes
    (`flange` = (pitch circle m, count, clearance diameter m, start angle deg)), a solid hub `hub_height` tall and a
    hand plate whose top face is the hand mounting face: `hand_size` centred at `hand_centre`, holes `hand_holes`
    [(x, y, d)], both in the hand acceptor frame. The hand sits at (x_m, y_m) on the flange axis, turned yaw_deg; the
    hand plate is drilled for that. Returns {parts, mount} for a `design`."""
    pcd, count, diameter, start = flange
    top = flange_thickness + hub_height + hand_thickness
    offset = [x_m, y_m, top]
    centre = to_parent([(*hand_centre, 0.)], offset, yaw_deg)[0][:2]
    parts = [plate('flange_plate', (0, 0), flange_size, flange_thickness, top=flange_thickness,
                   holes=bolt_circle(pcd, count, diameter, start_deg=start), side='parent'),
             plate('hub', (0, 0), hub_size, hub_height, top=flange_thickness + hub_height),
             plate('hand_plate', centre, hand_size, hand_thickness, material=hand_material, top=top,
                   holes=to_parent(hand_holes, offset, yaw_deg), side='child')]
    if yaw_deg:  # the hand plate turns with the hand about the flange axis
        w = np.radians(yaw_deg) / 2
        parts[2][0]['quat'] = [float(np.cos(w)), 0., 0., float(np.sin(w))]
    return dict(parts=parts, mount=dict(offset_m=offset, yaw_deg=yaw_deg,
                                        source='designed: hand face on the hand plate top (flange plate + hub_height + hand plate), '
                                               'hand at (x_m, y_m), turned yaw_deg (PARAMS)'))


def bolt_circle(pitch_circle_m, count, diameter_m, *, centre=(0, 0), start_deg=0.):
    """Holes (x, y, d) equally spaced on a pitch circle."""
    angles = np.radians(start_deg) + 2 * np.pi * np.arange(count) / count
    return [(centre[0] + pitch_circle_m / 2 * np.cos(a), centre[1] + pitch_circle_m / 2 * np.sin(a), diameter_m) for a in angles]


def rectangle(dx, dy, diameter_m, *, centre=(0, 0)):
    """Four holes (x, y, d) on the corners of a dx x dy rectangle."""
    return [(centre[0] + sx * dx / 2, centre[1] + sy * dy / 2, diameter_m) for sx in (-1, 1) for sy in (-1, 1)]


def to_parent(holes, offset, yaw_deg):
    """Child-side holes given in the child acceptor frame, expressed in the parent port frame."""
    rotation = Rotation.from_euler('z', yaw_deg, degrees=True)
    return [(*(np.asarray(offset[:2]) + rotation.apply([x, y, 0])[:2]).tolist(), d) for x, y, d in holes]


def mass_properties(geometry):
    """(total mass, centre of mass) of box geoms with declared masses, parent port frame."""
    masses = np.array([g['mass'] for g in geometry])
    centres = np.array([g['pos'] for g in geometry])
    return float(masses.sum()), (masses @ centres / masses.sum()).tolist()


def corners(geom):
    """The 8 corners of a box geom in its parent frame."""
    w, x, y, z = geom.get('quat', [1, 0, 0, 0])
    rotation = Rotation.from_quat([x, y, z, w])
    half = np.asarray(geom['size'])
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    return np.asarray(geom['pos']) + rotation.apply(signs * half)


def param(default, low, high, unit, why):
    """A named mounting parameter: `default` (what the reference and the checks chose), the range [low, high] the
    builder's range check covers (low == high pins it; `why` says what fixes it), SI `unit`, and `why` (reference
    or constraint that bounds the range)."""
    if not low <= default <= high:
        raise ValueError(f'parameter default {default} outside [{low}, {high}]')
    return dict(default=float(default), min=float(low), max=float(high), unit=unit, why=why)


def resolve(params, values=None):
    """The defaults overridden by `values` ({name: number}); names must be declared and values inside their range."""
    values = dict(values or {})
    unknown = sorted(set(values) - set(params))
    if unknown:
        raise ValueError(f'unknown adapter parameters {unknown}; declared: {sorted(params)}')
    out = {}
    for name, row in params.items():
        v = float(values.get(name, row['default']))
        if not row['min'] - 1e-9 <= v <= row['max'] + 1e-9:
            raise ValueError(f"adapter parameter {name} = {v} {row['unit']} outside its checked range "
                             f"[{row['min']}, {row['max']}]: {row['why']}")
        out[name] = v
    return out


def assemble(design):
    """(geometry, part records, mount, mass, com) of a design result {parts, mount}."""
    geometry, records, flat = [], [], []
    for part in design['parts']:
        flat += part if isinstance(part, list) else [part]  # tower() returns a list of parts
    for geoms, record in flat:
        geometry += geoms if isinstance(geoms, list) else [geoms]
        records.append(record)
    for g in geometry:
        g.update({k: [float(v) for v in g[k]] for k in ('size', 'pos', 'quat', 'rgba') if k in g}, mass=float(g['mass']))
    names = [g['name'] for g in geometry]
    if len(set(names)) != len(names):
        raise ValueError('duplicate geom names')
    mount = dict(design['mount'], offset_m=[float(v) for v in design['mount']['offset_m']],
                 yaw_deg=float(design['mount']['yaw_deg']))
    mass, com = mass_properties(geometry)
    return geometry, records, mount, mass, com


def write(folder, *, id, parent, child, params, design, references, licence, task=None, notes='', check_parents=None):
    """Write `adapter.json` beside `build.py` for the design at its parameter defaults. `parent`/`child`: {pack, port};
    a standard adapter's `parent` is {standard} (a tool-flange standard id of content/robots/standards.json) and
    `check_parents` [{pack, port}] lists the parent ports of that standard its range check composes on;
    `params`: {name: param(...)}: every installation choice (height, position on the parent face, yaw, spacing,
    plate offset ...) is a parameter, never a constant; `design(**values)` returns {parts: member/plate/bracket/tower
    results, mount: {offset_m, yaw_deg, source, optional foot_overhang_m / overhang_reason / payload_kg}} for any
    values in range; `references`: [{url, copied}]; `task`: a reach envelope {min, max, source} in the parent port
    frame (default `mount_checks.default_task`). An existing review is kept only while params, geometry and mount are
    unchanged."""
    folder = Path(folder)
    if not params:
        raise ValueError(f'{id}: an adapter exposes its mounting parameters (height, position, yaw ...)')
    if not references or any(not r.get('url') or not r.get('copied') for r in references):
        raise ValueError(f'{id}: every reference needs a url and what was copied from it')
    if 'standard' in parent and not check_parents:
        raise ValueError(f'{id}: a standard adapter lists the parent ports its range check composes on (check_parents)')
    values = resolve(params)
    geometry, records, mount, mass, com = assemble(design(**values))
    record = dict(schema=SCHEMA, id=id, parent=parent, child=child, params=params, values=values, mount=mount,
                  geometry=geometry, parts=records, mass_kg=mass, com_m=com, task=task, references=references,
                  licence=licence, notes=notes, section=SECTION, modulus=dict(MODULUS, source=MODULUS_SOURCE))
    if check_parents:
        record['check_parents'] = check_parents
    path = folder / 'adapter.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if all(old.get(k) == record[k] for k in ('params', 'geometry', 'mount')):
            record['review'] = old.get('review')
    record.setdefault('review', None)
    record['review'] = record['review'] or {'verdict': 'pending', 'reviewer': None, 'date': None, 'reason': None}
    path.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    return record


def realise(record, values=None):
    """The record rebuilt by its `build.py` design for `values` ({name: number}; the rest at default): geometry, parts,
    mount, mass and CoM follow the values, `values` records what was used. The record itself when nothing differs."""
    chosen = resolve(record['params'], values)
    if chosen == record['values']:
        return record
    import runpy
    design = runpy.run_path(record['build_path'], run_name='ars_mount_design')['design']
    geometry, records, mount, mass, com = assemble(design(**chosen))
    return dict(record, values=chosen, geometry=geometry, parts=records, mount=mount, mass_kg=mass, com_m=com)


def key(parent_pack, parent_port, child_pack, child_port):
    return (str(parent_pack), str(parent_port), str(child_pack), str(child_port))


def read(path):
    """An adapter record with `build_path` (its build.py, which `realise` runs) attached."""
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    if record.get('schema') != SCHEMA:
        raise ValueError(f'{path}: unsupported mount adapter schema')
    return dict(record, build_path=str(Path(path).resolve().parent / 'build.py'))


def standard_key(standard, child_pack, child_port):
    """The key of a standard adapter: any parent port of `standard` -> this child port."""
    return key('standard:' + str(standard), '*', child_pack, child_port)


def record_key(record):
    if 'standard' in record['parent']:
        return standard_key(record['parent']['standard'], record['child']['pack'], record['child']['port'])
    return key(record['parent']['pack'], record['parent']['port'], record['child']['pack'], record['child']['port'])


def serving(adapters, parent_pack, provider, child_pack, child_port, standards, child_mass_kg):
    """(record or None, note): the reviewed adapter for this pair: the exact pair first, else a standard adapter for the
    provider's flange standard or a standard it `mates`. A standard adapter serves only a parent port whose rated
    `load.payload_kg` carries the child plus the adapter; otherwise `note` says why it does not."""
    from ars.base.contracts.robots.parts import value
    adapters = adapters or {}
    exact = adapters.get(key(parent_pack, provider['id'], child_pack, child_port))
    if exact is not None:
        return exact, None
    standard = value(provider.get('standard'))
    if not standard:
        return None, None
    for candidate in [standard, *standards['standards'].get(standard, {}).get('mates', [])]:
        record = adapters.get(standard_key(candidate, child_pack, child_port))
        if record is None:
            continue
        rating = provider.get('load', {}).get('payload_kg')
        carried = float(child_mass_kg) + float(record['mass_kg'])
        if rating is None or carried > float(value(rating)):
            return None, (f"reviewed adapter {record['id']} serves {candidate} flanges, but {parent_pack} port {provider['id']} "
                          + (f"is rated {float(value(rating)):.2f} kg < child {float(child_mass_kg):.2f} kg + adapter {float(record['mass_kg']):.2f} kg"
                             if rating is not None else 'declares no rated payload'))
        return record, None
    return None, None


def accepted(repo):
    """{(parent pack, parent port, child pack, child port): adapter record} of every reviewed, accepted adapter."""
    found = {}
    for path in sorted((Path(repo) / ROOT).glob('*/adapter.json')):
        record = read(path)
        if (record.get('review') or {}).get('verdict') != 'accept':
            continue
        if record_key(record) in found:
            raise ValueError(f'two accepted adapters for {record_key(record)}: {found[record_key(record)]["id"]}, {record["id"]}')
        found[record_key(record)] = record
    return found


def placed(record, provider_to_root):
    """The adapter geometry in the composer's adapter body frame (the child root): `provider_to_root` = (position,
    Rotation) of the child root in the parent port frame."""
    position, rotation = provider_to_root
    inverse = rotation.inv()
    out = []
    for g in record['geometry']:
        w, x, y, z = g.get('quat', [1, 0, 0, 0])
        local = inverse * Rotation.from_quat([x, y, z, w])
        out.append({**g, 'pos': [float(v) for v in inverse.apply(np.asarray(g['pos']) - position)], 'quat': _quat(local)})
    return out
