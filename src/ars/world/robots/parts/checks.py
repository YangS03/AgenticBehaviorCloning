"""Hard plausibility checks of a composition. Thresholds are constants here and cited part
ratings; callers never relax them.

Every row is `{check, value, unit, threshold, passed, level, formula}`; `passed` is None when the rating needed for the
verdict is not declared (reported, not blocking), True/False otherwise. Static supports are rigid:
they get no structural rows; the playtest measurements remain the acceptance."""
import itertools
import json
from pathlib import Path
import numpy as np
from ars.base.contracts.robots.actuation import position_law
from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES, ports_of, value
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.parts.compose import own_frames, singular_frames

G = 9.81
KAPPA = 2.0            # dynamic factor on the worst static moment (mobile-base tipping)
SF_TIPPING = 2.0       # restoring vs overturning moment (mobile-base tipping)
SF_FORCE = 2.0         # actuated fixture rated force vs lifted weight
# Gravity torque rule: every force-limited joint must hold
# |qfrc_bias + J^T m g| <= TORQUE_LIMIT x actuator forcerange with TORQUE_OBJECT_KG at each leaf TCP, over home, all-zero
# and SAMPLES seeded poses. 1.0 is the physical limit (the motor cannot hold more); 0.5 kg keeps sold pairings such as
# Kinova Gen3 + Robotiq 2F-85 (0.95 of joint_2 range) while hands heavier than the arm can carry still fail (Shadow Hand E
# on Unitree Z1: 1.50).
TORQUE_LIMIT = 1.0
TORQUE_OBJECT_KG = 0.5
CARRY_TORQUE_MARGIN = 0.7  # carry-pose search for an arm carrying an arm (1 kg envelope object): not relaxed; it is what
                           # refuses an overloaded stack such as UR5e on UR10e (payload overrun alone is a warning)
CLEARANCE_FRACTION = 0.02
SAMPLES = 200
CARRY_SAMPLES = 128
TEMPLATE_OBJECT_KG = 1.0  # default task object
REACH_M = 1e-3         # position residual at an envelope target (the IK success tolerance)
# Canonical template envelopes: axis-aligned boxes in the support's foot frame (the model root), +X forward, +Z up.
ENVELOPES = {'tabletop': {'min': [0.3, -0.3, 0.0], 'max': [0.6, 0.3, 0.3],
                          'object_kg': {'value': TEMPLATE_OBJECT_KG, 'level': 'designed', 'source': 'default task object'},
                          'source': 'canonical tabletop template: x 0.3-0.6 m forward, y +-0.3 m, z 0-0.3 m above the foot'}}


TABLE_HEIGHT_M = 0.75


def table_ahead(front, floor):
    """Work box of an arm on a moving base: a table top TABLE_HEIGHT_M above the floor, 0.05-0.35 m ahead of the
    chassis front edge `front` (x), |y| <= 0.2 m, up to 0.2 m above the top; in the frame of `front` and `floor` (z)."""
    top = TABLE_HEIGHT_M + floor
    return {'min': [front + 0.05, -0.2, top], 'max': [front + 0.35, 0.2, top + 0.2]}


def base_moves(manifest):
    """Whether the pack's robot base moves (semantics `base.kind`; without one the base is fixed)."""
    semantics = json.loads((Path(manifest).resolve().parent / 'semantics.json').read_text(encoding='utf-8'))
    return semantics.get('base', {}).get('kind', 'fixed') != 'fixed'


def hard_checks(parent_part, port_id, child_ir, *, extra_mass_kg=0., spare_kg=0.):
    """The per-edge payload row, checked before the edge is built. `spare_kg` is the child's own rating when the child is
    an arm (its flange empty yet): a lower bound of the tree load (`tree_load_checks`) on this port. An overrun is a
    warning (`severity`); `margin` (rating - load, negative on an overrun) records by how much."""
    port = next(p for p in parent_part['ports'] if p['id'] == port_id)
    mass = float(sum(b['mass'] for b in child_ir.bodies)) + float(extra_mass_kg) + float(spare_kg)
    rating = port.get('load', {}).get('payload_kg')
    return [{'check': 'payload', 'value': mass, 'unit': 'kg', 'threshold': value(rating) if rating else None,
             'passed': (mass <= float(value(rating))) if rating else None, 'level': rating['level'] if rating else None,
             'margin': float(value(rating)) - mass if rating else None,
             'formula': 'sum(child body mass) + adapter mass' + (' + child arm rating' if spare_kg else '') + ' <= provider load.payload_kg'}]


def refusal(rows):
    """The failed rows of a check list as text: name, value, threshold and margin."""
    return '; '.join(f"{r['check']} {r['value']:.3f} {r['unit']} > {r['threshold']} {r['unit']} (margin {float(r['threshold']) - r['value']:.3f} {r['unit']})"
                     for r in rows) + ': ' + json.dumps(rows)


def instance_record(part, prefix):
    """What the tree checks need of one part instance (recorded in the lowered provenance `instances`)."""
    flanges = ports_of(part, 'provides', 'mech.flange')
    record = {'pack': part['pack'], 'prefix': prefix, 'roles': list(part['roles']),
              'flange': flanges[0]['id'] if len(flanges) == 1 else None,
              'ports': {p['id']: p['load']['payload_kg'] for p in ports_of(part, 'provides') if 'payload_kg' in p.get('load', {})}}
    record.update({key: part['properties'][key] for key in ('payload_kg', 'rated_mass_kg') if key in part.get('properties', {})})
    return record


def is_arm(record):
    return 'arm' in record['roles']


def built_in_end_effector(record):
    return is_arm(record) and bool(END_EFFECTOR_ROLES & set(record['roles']))


def arm_rating(record):
    """rating(A) of an arm: its flange `load.payload_kg`, or the part `payload_kg` of an arm with a built-in end effector."""
    if record['flange'] in record['ports']:
        return float(value(record['ports'][record['flange']]))
    if built_in_end_effector(record) and 'payload_kg' in record:
        return float(value(record['payload_kg']))
    return None


def _tree(provenance):
    """(instances, root, edges [(parent, port, child)], descendants(instance))."""
    edges = [(e['ports']['parent'], e['ports']['parent_port'], e['ports']['child']) for e in provenance.get('edges', [])]
    def descendants(instance):
        found = [c for p, _, c in edges if p == instance]
        return found + [d for c in found for d in descendants(c)]
    return provenance.get('instances'), provenance['composition']['root']['instance'], edges, descendants


TREE_FORMULA = ('compiled model mass below the provider (adapters included) + sum over the downstream arms B of spare(B) '
                '<= rating; spare(A) = max(rating(A) - mass below A\'s flange - sum of spare(B) over the arms B below that flange, 0)')


def tree_loads(instances, edges, carried):
    """Rows of the tree load rule from the instance records, the edges [(parent, port, child)] and `carried(child)`
    (the mass hanging from that edge's provider face, adapter included). Every downstream arm is loaded to its rating
    once: an arm's spare is what its rating leaves after the mass and the spares already below its flange."""
    def descendants(instance):
        found = [c for p, _, c in edges if p == instance]
        return found + [d for c in found for d in descendants(c)]
    def rated_arms(kids):
        return [d for c in kids for d in (c, *descendants(c)) if is_arm(instances[d]) and arm_rating(instances[d]) is not None]
    spares = {}
    def spare(arm):
        if arm not in spares:
            record = instances[arm]
            kids = [c for p, port, c in edges if p == arm and port == record['flange']]
            spares[arm] = max(arm_rating(record) - sum(carried(c) for c in kids) - sum(spare(b) for b in rated_arms(kids)), 0.)
        return spares[arm]
    rows = []
    for name, record in instances.items():
        providers = [(f'payload.{name}/{port}', rating, [c for p, pp, c in edges if p == name and pp == port])
                     for port, rating in record['ports'].items()]
        if not is_arm(record) and 'payload_kg' in record:
            providers.append((f'payload.{name}', record['payload_kg'], [c for p, _, c in edges if p == name]))
        for check, rating, kids in providers:
            if not kids: continue
            mass = sum(carried(c) for c in kids)
            loaded = {a: spare(a) for a in rated_arms(kids)}
            load = mass + sum(loaded.values())
            row = _row(check, load, 'kg', float(value(rating)), load <= float(value(rating)), rating['level'], TREE_FORMULA)
            row['margin'] = row['threshold'] - load
            row['info'] = {'model_mass_kg': mass, 'spare_kg': loaded}
            declared = {d: value(instances[d]['rated_mass_kg']) for c in kids for d in (c, *descendants(c)) if 'rated_mass_kg' in instances[d]}
            if declared:
                row['info']['rated_mass_kg'] = declared
            rows.append(row)
    return rows


def tree_load_checks(pack):
    """Load on every rated provider of a lowered composition after the last edge: `tree_loads` with
    the compiled model mass under each edge's adapter body (recorded in the edge facts). Rated providers: a port with
    `load.payload_kg` (its subtree) and a non-arm part with `properties.payload_kg` (all its provides subtrees). One row
    per provider that carries something; `info.rated_mass_kg` lists declared datasheet masses (information)."""
    import mujoco
    pack = Path(pack)
    provenance = json.loads((pack / 'provenance.json').read_text(encoding='utf-8'))
    instances, _, edges, _ = _tree(provenance)
    adapters = {e['ports']['child']: e['ports']['adapter_body'] for e in provenance['edges']}
    entry = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))['entry']
    mj_model = mujoco.MjModel.from_xml_path(str(pack / entry))
    return tree_loads(instances, edges, lambda child: float(mj_model.body_subtreemass[mj_model.body(adapters[child]).id]))


def home_contact_checks(pack):
    """Contacts at the home keyframe between different parts of a lowered composition (instances and generated
    adapters), the mating pairs excepted (an edge's anchor body with its adapter and with the child's root bodies).
    One row per touching pair, value = penetration; any row refuses. A part's own self-contacts are its pack's matter."""
    import mujoco
    pack = Path(pack)
    provenance = json.loads((pack / 'provenance.json').read_text(encoding='utf-8'))
    mj_model, data = _model(pack / 'manifest.json')
    mujoco.mj_forward(mj_model, data)
    return _contact_rows(mj_model, data, provenance)


# Touching faces come back from MuJoCo at |dist| <= 2.6e-17 m with either sign (agilex-piper fingers link7|link8 in the
# stretched poses on adept-powerbot, MuJoCo 3.15 and 4.1 alike); only a deeper contact is a penetration.
CONTACT_NOISE_M = 1e-12


def _contact_rows(mj_model, data, provenance, *, self_arm=None):
    names = [mj_model.body(i).name for i in range(mj_model.nbody)]
    prefixes = sorted(((r['prefix'], n) for n, r in provenance['instances'].items() if r['prefix']), key=lambda x: -len(x[0]))
    adapters = {e['ports']['adapter_body']: e['ports']['child'] for e in provenance['edges']}
    def owner(body):
        if names[body] in adapters:
            return 'adapter:' + adapters[names[body]]
        return next((n for p, n in prefixes if names[body].startswith(p)), provenance['composition']['root']['instance'])
    mating = set()
    for e in provenance['edges']:
        anchor, adapter = mj_model.body(e['ports']['anchor_body']).id, mj_model.body(e['ports']['adapter_body']).id
        mating |= {frozenset((anchor, adapter))} | {frozenset((anchor, b)) for b in range(mj_model.nbody) if mj_model.body_parentid[b] == adapter}
    worst = {}
    for c in data.contact[:data.ncon]:
        b1, b2 = int(mj_model.geom_bodyid[c.geom1]), int(mj_model.geom_bodyid[c.geom2])
        if c.dist >= -CONTACT_NOISE_M or b1 == b2 or (owner(b1) == owner(b2) and owner(b1) != self_arm) or frozenset((b1, b2)) in mating:
            continue
        key = tuple(sorted((names[b1], names[b2])))
        worst[key] = max(worst.get(key, 0.), -float(c.dist))
    formula = 'penetration at the home keyframe between two parts (mating pairs excepted)'
    return ([_row(f'home_contact.{a}|{b}', depth, 'm', 0., False, 'derived', formula) for (a, b), depth in sorted(worst.items())]
            or [_row('home_contact', 0., 'm', 0., True, 'derived', formula)])


def _row(check, v, unit, threshold, passed, level, formula):
    return {'check': check, 'value': None if v is None else float(v), 'unit': unit, 'threshold': threshold, 'passed': passed, 'level': level, 'formula': formula}


# Severity of the measured composition checks. Only a physically invalid result refuses
# the composition; checks that depend on parameters nobody has measured are reported. Thresholds stay as they are.
#   blocking: the assembly is invalid or the robot cannot hold an object: the grasp checks (object slip and drift), a
#             hold that diverged, faulted, overflowed or penetrates (`playtest.healthy`), and every row not listed below.
#   warning:  load against a rating: payload (per edge) and payload.* (tree load), whose `margin` records the overrun
#             stability and chassis dynamics: tipping.* (margins, or no stretched pose found), stance_hold.*, drive.*,
#             a healthy hold whose pose search, servo settle or static sag check failed, and a check that could not be
#             measured because the pack declares no parameters for it (`unmeasured`, e.g. a gripper without grasp_objects).
#   record:   the robot's own rest-hold drift under gravity (<arm>.hold, <arm>.hold.support_settle), like PHY-02b
#             The value is recorded, with no cap, and is not a failure.
# The composer applies the same rule to its own rows before these checks: port and face sanity, seat interference,
# carry pose and home contact refuse; a payload or tree load overrun comes back as a warning line.
WARNING_CHECKS = ('tipping.', 'stance_hold.', 'drive.', 'payload')


def severity(row):
    """'blocking', 'warning' or 'record' for one measured verification row (see the table above)."""
    check = row['check']
    if check.startswith(WARNING_CHECKS) or row.get('unmeasured'):
        return 'warning'
    if check.endswith('.hold.support_settle'):
        return 'record'
    if check.endswith('.hold') and 'measurements' in row:
        from ars.base.contracts.robots.acceptance import healthy
        metrics = row['measurements']
        if not healthy(metrics):
            return 'blocking'
        servo = all(s.get('settled', True) for s in metrics.get('servo_settle', [])) and metrics.get('static_sag', {}).get('passed', True)
        return 'warning' if 'stretched' not in metrics or not servo else 'record'
    return 'blocking'


def describe(row):
    """One plain line for a reported row: what was measured against which threshold."""
    if row.get('reason'):
        return f"{row['check']}: {row['reason']}"
    if isinstance(row.get('value'), (int, float)) and isinstance(row.get('threshold'), (int, float)):
        unit = row.get('unit', '')
        text = f"{row['check']}: {row['value']:.4g} {unit} against threshold {row['threshold']:.4g} {unit}"
        if 'measured' in row and 'target' in row:
            text += f" (measured {row['measured']:.4g} {unit} for the commanded {row['target']:.4g} {unit})"
        return text + (f" (margin {row['margin']:.4g} {unit})" if row.get('margin') is not None else '')
    metrics = row.get('measurements') or row
    drift = [f"{posture} drift {metrics[posture]['displacement_m'] * 1000:.2f} mm / {metrics[posture]['rotation_deg']:.2f} deg"
             for posture in ('home', 'stretched') if isinstance(metrics.get(posture), dict)]
    if 'displacement_m' in metrics:
        drift.append(f"drift {metrics['displacement_m'] * 1000:.2f} mm / {metrics['rotation_deg']:.2f} deg")
    if 'stretched' not in metrics and 'home' in metrics:
        drift.append('no stretched pose found')
    if not metrics.get('static_sag', {}).get('passed', True):
        drift.append('static sag differs from the recorded robot')
    if not all(s.get('settled', True) for s in metrics.get('servo_settle', [])):
        drift.append('servo did not settle')
    if 'finite' in metrics:
        from ars.base.contracts.robots.acceptance import health_failures
        drift.extend(health_failures(metrics))
    return f"{row['check']}: " + (', '.join(drift) or 'see measurements')


def _model(manifest, repo=None):
    import mujoco
    manifest = Path(manifest).resolve()
    configuration = json.loads(manifest.read_bytes())
    source = pack_source_root(manifest, configuration['source'], repo=repo)
    semantics = json.loads((manifest.parent / configuration['semantics']).read_bytes())
    if configuration['source'] == 'mujoco_menagerie' or configuration.get('overrides'):
        from tempfile import TemporaryDirectory
        from ars.world.robots.manager import RobotManager
        with TemporaryDirectory() as cache:
            # The physical chassis: a planar base must not bring the axes of its default scene mode into the checks.
            base = semantics.get('base') or {}
            virtual = base.get('kind') in ('dynamic_planar', 'planar3', 'floating6') and 'fixed' in base.get('modes', ())
            prepared = RobotManager(source, cache).prepare(manifest, reference_assets=True,
                                                           base_mode='fixed' if virtual else None)
            mj_model = mujoco.MjModel.from_xml_path(str(prepared.xml))
    else:
        spec, tcp = mujoco.MjSpec.from_file(str(source / configuration['entry'])), semantics.get('tcp') or {}
        if 'body' in tcp and spec.site('ars_tcp') is None:  # the site the importer makes for a TCP given on a body
            x, y, z, w = tcp.get('quaternion', [0, 0, 0, 1])
            spec.body(tcp['body']).add_site(name='ars_tcp', pos=tcp['position'], quat=[w, x, y, z])
        mj_model = spec.compile()
    data = mujoco.MjData(mj_model)
    home = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY, semantics.get('home') or '')
    if home >= 0:  # a model without keyframes starts at its joint zero
        mujoco.mj_resetDataKeyframe(mj_model, data, home)
    return mj_model, data


def _poses(mj_model, home, seed, samples):
    """home, all-zero, then `samples` seeded uniform configurations of the hinge/slide joints within their limits."""
    import mujoco
    joints = [j for j in range(mj_model.njnt) if int(mj_model.jnt_type[j]) in {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}]
    lower = np.array([mj_model.jnt_range[j][0] if mj_model.jnt_limited[j] else -np.pi for j in joints])
    upper = np.array([mj_model.jnt_range[j][1] if mj_model.jnt_limited[j] else np.pi for j in joints])
    qadr = np.array([mj_model.jnt_qposadr[j] for j in joints], dtype=int)
    rng = np.random.default_rng(seed)
    zero = home.copy(); zero[qadr] = 0.
    yield home.copy()
    yield zero
    for _ in range(samples):
        q = home.copy(); q[qadr] = lower + rng.random(len(joints)) * (upper - lower)
        yield q


def rated_objects(pack):
    """Rated objects of a lowered composition, every leaf arm loaded to its rating. A TCP frame whose `gripper` belongs
    to a non-arm edge child with a rated parent port carries the spare rating (rating - child mass - adapter, >= 0) at
    the frame site; an arm with a built-in end effector and no arm below it carries its part `payload_kg` at the site of
    its own TCP frame. An arm with an arm on its flange carries none. Returns [(site, kg)], one per site."""
    pack = Path(pack)
    sidecar = pack / 'provenance.json'
    semantics = json.loads((pack / 'semantics.json').read_text(encoding='utf-8'))
    if not sidecar.is_file():
        if not (pack / 'part.json').is_file():
            return []
        part = json.loads((pack / 'part.json').read_bytes())
        rating = part.get('properties', {}).get('payload_kg')
        if built_in_end_effector(part) and rating is not None:
            return [(frame['site'], float(value(rating))) for frame in arm_frames(singular_frames(semantics)).values()]
        return []
    provenance = json.loads(sidecar.read_bytes())
    instances = provenance.get('instances')
    spare, parents = {}, {}
    for edge in provenance.get('edges', []):
        if instances and is_arm(instances[edge['ports']['child']]):
            continue
        row = next((c for c in edge['checks'] if c['check'] == 'payload'), None)
        if row and row['threshold'] is not None:
            prefix = edge['ports']['child'].replace('/', '__') + '__'
            spare[prefix] = max(float(row['threshold']) - row['value'], 0.)
            parents[prefix] = edge['ports']['parent']
    objects, placed = {}, set()
    for frame in (semantics.get('tcp_frames') or singular_frames(semantics)).values():
        owners = [p for p in spare if any(a.startswith(p) for a in frame.get('gripper', []))]
        if owners:
            objects[frame['site']] = spare[max(owners, key=len)]
            placed.add(max(owners, key=len))
    if instances:
        _, root, edges, descendants = _tree(provenance)
        children = [c for _, _, c in edges]
        for prefix in spare.keys() - placed:  # no frame names this effector's actuators: it rides on its arm's TCP
            for frame in own_frames(semantics, parents[prefix], root, children).values():
                objects.setdefault(frame['site'], spare[prefix])
        for name, record in instances.items():
            if not built_in_end_effector(record) or 'payload_kg' not in record or any(is_arm(instances[d]) for d in descendants(name)):
                continue
            for frame in own_frames(semantics, name, root, children).values():
                objects[frame['site']] = float(value(record['payload_kg']))
    return list(objects.items())


def _joint_torque_limits(mj_model):
    """(actuator, torque limit) of each joint actuator with one: |forcerange| of a force-limited actuator; for a DC
    motor its stall torque at the supply voltage or saturation, through the gear (ars.world.robots.actuators.dc_motor.rating)."""
    import mujoco
    from ars.world.robots.actuators.dc_motor import is_dc_motor, rating
    for a in range(mj_model.nu):
        if mj_model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        if is_dc_motor(mj_model, a):
            limit = rating(mj_model, a)['joint_torque_limit']
            if limit is not None:
                yield a, limit
        elif mj_model.actuator_forcelimited[a]:
            yield a, float(np.abs(mj_model.actuator_forcerange[a]).max())


def torque_checks(manifest, *, object_kg=TORQUE_OBJECT_KG, seed=0, samples=SAMPLES, repo=None):
    """Gravity torque margin of every force-limited joint actuator and rated DC motor: tau = qfrc_bias at rest (gravity
    only; gravity compensation is ignored: it is the torque the real motor delivers) + J^T m g at each leaf TCP,
    over home, all-zero and `samples` seeded poses. Template mass decides; rated mass is report only."""
    import mujoco
    mj_model, data = _model(manifest, repo)
    objects = rated_objects(Path(manifest).resolve().parent)
    sites = [(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, site), kg) for site, kg in objects]
    limited = [(a, int(mj_model.actuator_trnid[a][0]), limit) for a, limit in _joint_torque_limits(mj_model)]
    worst = np.zeros((2, len(limited)))
    jacp = np.zeros((3, mj_model.nv))
    for q in _poses(mj_model, data.qpos.copy(), seed, samples):
        data.qpos[:] = q; data.qvel[:] = 0
        mujoco.mj_forward(mj_model, data)
        tau = np.tile(data.qfrc_bias, (2, 1))
        for site, kg in sites:
            mujoco.mj_jacSite(mj_model, data, jacp, None, site)
            tau[0] += jacp[2] * object_kg * G
            tau[1] += jacp[2] * kg * G
        for i, (a, j, limit) in enumerate(limited):
            worst[:, i] = np.maximum(worst[:, i], np.abs(tau[:, mj_model.jnt_dofadr[j]]) / limit)
    rows = []
    for kind, prefix in enumerate(('torque.', 'torque_rated.')):
        load = ', '.join(f'{kg if kind else object_kg:.3g} kg at {site}' for site, kg in objects) or 'no object site'
        rows += [_row(prefix + mj_model.joint(j).name, worst[kind, i], 'fraction', TORQUE_LIMIT,
                      None if kind else bool(worst[kind, i] <= TORQUE_LIMIT), 'derived',
                      f'max |qfrc_bias + J^T m g| / forcerange over home, all-zero and {samples} seeded poses (statistical); {load}'
                      + ('; report only' if kind else '')) for i, (a, j, _) in enumerate(limited)]
    return rows


def carry_poses(pack, views):
    """Search the lower arms root to tip; persist only a successful carrying home."""
    import time
    import mujoco
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation
    from ars.base.records.artifacts import atomic_json
    from ars.world.assets.sources import digest
    from ars.world.robots.library.authoring import numbers
    from ars.world.robots.parts.faces import geom_points, kinematics
    pack = Path(pack)
    provenance = json.loads((pack / 'provenance.json').read_text(encoding='utf-8'))
    instances, root, edges, descendants = _tree(provenance)
    searches = {}
    for name, record in instances.items():
        kids = [c for p, port, c in edges if p == name and port == record['flange']]
        arms = [d for c in kids for d in (c, *descendants(c)) if is_arm(instances[d])]
        if is_arm(record) and arms:
            searches[name] = arms
    if not searches:
        return {}
    model, data = _model(pack / 'manifest.json')
    semantics = json.loads((pack / 'semantics.json').read_text(encoding='utf-8'))
    children = [c for _, _, c in edges]
    home, ctrl = data.qpos.copy(), data.ctrl.copy()
    envelope = ENVELOPES['tabletop']
    lo, hi = np.array(envelope['min']), np.array(envelope['max'])
    # Cache surface vertices in body coordinates; each candidate only transforms their height.
    zero = kinematics(model)
    prefixes = [r['prefix'] for r in instances.values() if r['prefix']]
    adapter_names = {e['ports']['adapter_body'] for e in provenance['edges']}
    surfaces = {}
    moving = np.zeros(model.nbody, dtype=bool)
    for b in range(1, model.nbody):
        body = model.body(b)
        moving[b] = body.jntnum[0] > 0 or moving[body.parentid[0]]
        if moving[b] or model.body(b).name in adapter_names or any(model.body(b).name.startswith(p) for p in prefixes):
            surfaces[b] = (geom_points(model, zero, b) - zero.xpos[b]) @ zero.xmat[b].reshape(3, 3)
    output = {}
    for name, arms in searches.items():
        started = time.perf_counter()
        own = own_frames(semantics, name, root, children)
        joint_names = list(dict.fromkeys(j for f in own.values() for j in f['joints']))
        joints = [model.joint(j).id for j in joint_names]
        qadr = np.array([model.jnt_qposadr[j] for j in joints])
        lower, upper = model.jnt_range[joints].T
        lower = np.where(model.jnt_limited[joints], lower, -np.pi)
        upper = np.where(model.jnt_limited[joints], upper, np.pi)
        limited = [(a, int(model.actuator_trnid[a, 0])) for a in range(model.nu)
                   if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                   and model.actuator_trnid[a, 0] in joints and model.actuator_forcelimited[a]]
        tips = [(arm, next(iter(own_frames(semantics, arm, root, children).values()))) for arm in arms]
        bases = []
        for arm, frame in tips:
            edge = next(e for e in provenance['edges'] if e['ports']['child'] == arm)
            base = edge['ports']['child_frame']['frame']
            prefix = instances[arm]['prefix']
            if 'site' in base:
                site = model.site(prefix + base['site']).id
                bases.append(('site', site, None, None))
            else:
                body = model.body(prefix + base['body']).id
                bases.append(('body', body, np.array(base.get('position', [0, 0, 0])),
                              Rotation.from_quat(base.get('quaternion', [0, 0, 0, 1])).as_matrix()))
        rng = np.random.default_rng(0)
        candidates = [home[qadr].copy(), np.zeros(len(joints)), *rng.uniform(lower, upper, (CARRY_SAMPLES, len(joints)))]
        passed = []
        jacp = np.zeros((3, model.nv))
        for q in candidates:
            data.qpos[:] = home; data.qpos[qadr] = q; data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            if any(r['passed'] is False for r in _contact_rows(model, data, provenance, self_arm=name)):
                continue
            if any(np.any(points @ data.xmat[b].reshape(3, 3)[2] + data.xpos[b, 2] < 0) for b, points in surfaces.items()):
                continue
            positions = []
            for kind, index, offset, rotation in bases:
                if kind == 'site':
                    position, matrix = data.site_xpos[index], data.site_xmat[index].reshape(3, 3)
                else:
                    matrix = data.xmat[index].reshape(3, 3)
                    position = data.xpos[index] + matrix @ offset
                    matrix = matrix @ rotation
                if matrix[2, 2] < 0:
                    break
                positions.append(position.copy())
            if len(positions) != len(bases):
                continue
            tau = data.qfrc_bias.copy()
            for _, frame in tips:
                mujoco.mj_jacSite(model, data, jacp, None, model.site(frame['site']).id)
                tau += jacp[2] * value(envelope['object_kg']) * G
            torque = max((abs(tau[model.jnt_dofadr[j]]) / np.abs(model.actuator_forcerange[a]).max() for a, j in limited), default=0.)
            if torque > CARRY_TORQUE_MARGIN:
                continue
            proxy = sum(np.linalg.norm(p - np.clip(p, lo, hi)) - value(views[arm][0]['properties']['chain_length_m'])
                        for p, (arm, _) in zip(positions, tips))
            passed.append((float(proxy), float(torque), float(np.linalg.norm(q - home[qadr])), q.copy()))
        if not passed:
            raise ValueError(f'{name}: no candidate passes the carrying filters')
        ranked = []
        for _, torque, distance, q in sorted(passed, key=lambda c: c[:3])[:8]:
            candidate_home = home.copy(); candidate_home[qadr] = q
            reached = sum(int(np.count_nonzero(position_ik_residuals(model, data, frame, envelope, candidate_home,
                                                                    np.random.default_rng(0)) <= REACH_M)) for _, frame in tips)
            ranked.append((-reached, torque, distance, q))
        count, torque, _, chosen = min(ranked, key=lambda c: c[:3])
        if count == 0:
            raise ValueError(f'{name}: best candidate reaches 0 targets')
        home[qadr] = chosen
        for a in range(model.nu):
            j = int(model.actuator_trnid[a, 0])
            if (model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and j in joints
                    and position_law(model.actuator_gaintype[a], model.actuator_biastype[a], model.actuator_gainprm[a],
                                     model.actuator_biasprm[a], model.actuator_ctrlspec[a]) is not None):
                ctrl[a] = home[model.jnt_qposadr[j]]
        output[name] = {'joints': dict(zip(joint_names, chosen.tolist())), 'targets_reached': -count,
                        'torque_max': torque, 'candidates_passed': len(passed), 'seconds': time.perf_counter() - started}
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    path = pack / manifest['entry']
    xml = ET.parse(path).getroot()
    key = next(k for k in xml.iter('key') if k.get('name') == 'assembly_home')
    key.set('qpos', numbers(home)); key.set('ctrl', numbers(ctrl))
    path.write_text(ET.tostring(xml, encoding='unicode'), encoding='utf-8')
    provenance['files'] = {p.relative_to(pack).as_posix(): digest(p) for p in sorted(path.parent.rglob('*')) if p.is_file()}
    provenance['carry_pose'] = output
    atomic_json(pack / 'provenance.json', provenance)
    return output


def working_frames(mj_model, frames):
    """The TCP frames a composed robot works with: not a sub-chain of another frame (its joints a strict subset) and
    not upstream of another frame (another frame's site sits on a body below its site's body). An upper arm's own
    frame in an arm-on-arm stack is neither."""
    def ancestors(body):
        found = set()
        while body:
            body = int(mj_model.body_parentid[body]); found.add(body)
        return found
    site_body = {n: int(mj_model.site_bodyid[mj_model.site(f['site']).id]) for n, f in frames.items()}
    return {n: f for n, f in frames.items()
            if not any(set(f['joints']) < set(g['joints']) or (site_body[n] != site_body[m] and site_body[n] in ancestors(site_body[m]))
                       for m, g in frames.items() if m != n)}


def arm_frames(frames):
    """The TCP frames an arm positions: without a hand's fingertip frames, which only the end effector's own actuators
    drive (their actuators are another frame's `gripper`). The fingertips ride on that frame's TCP (the palm)."""
    effector = {a for frame in frames.values() for a in frame.get('gripper', ())}
    return {n: f for n, f in frames.items() if not (f.get('actuators') and set(f['actuators']) <= effector)}


def position_ik_residuals(mj_model, data, frame, envelope, home, rng):
    """Best residual per envelope target, moving only the frame's joints."""
    import mujoco
    lo, hi = np.array(envelope['min'], dtype=float), np.array(envelope['max'], dtype=float)
    targets = [lo + (hi - lo) * np.array(c) for c in itertools.product((0, 1), repeat=3)] + [(lo + hi) / 2]
    jacp = np.zeros((3, mj_model.nv))
    site = mj_model.site(frame['site']).id
    joints = [mj_model.joint(j) for j in frame['joints']]
    qadr = np.array([int(j.qposadr[0]) for j in joints]); dadr = np.array([int(j.dofadr[0]) for j in joints])
    lower = np.array([j.range[0] if j.limited[0] else -np.pi for j in joints])
    upper = np.array([j.range[1] if j.limited[0] else np.pi for j in joints])
    seeds = [home[qadr], (lower + upper) / 2, *(lower + rng.random(len(joints)) * (upper - lower) for _ in range(4))]
    residuals = []
    for target in targets:
        best = np.inf
        for q in seeds:
            for _ in range(200):
                data.qpos[:] = home; data.qpos[qadr] = q
                mujoco.mj_kinematics(mj_model, data); mujoco.mj_comPos(mj_model, data)
                error = target - data.site_xpos[site]
                if np.linalg.norm(error) < 0.1 * REACH_M: break
                mujoco.mj_jacSite(mj_model, data, jacp, None, site)
                J = jacp[:, dadr]
                q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), error), -0.2, 0.2), lower, upper)
            best = min(best, float(np.linalg.norm(error)))
            if best <= REACH_M: break
        residuals.append(best)
    return np.array(residuals)


def reach_checks(manifest, envelope, *, seed=0, repo=None):
    """Every working TCP frame (`working_frames` of the `arm_frames`: a hand is reached at its palm TCP, not per
    fingertip; a pack with only a singular `tcp` has its derived frame) reaches the
    8 corners and the centre of an `envelope` box (position only; damped least squares within joint limits from home,
    the range centre and 4 seeded starts). One row per frame: worst residual."""
    import mujoco
    mj_model, data = _model(manifest, repo)
    home = data.qpos.copy()
    semantics = json.loads((Path(manifest).resolve().parent / 'semantics.json').read_text(encoding='utf-8'))
    lo, hi = np.array(envelope['min'], dtype=float), np.array(envelope['max'], dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for name, frame in working_frames(mj_model, arm_frames(singular_frames(semantics))).items():
        worst = float(position_ik_residuals(mj_model, data, frame, envelope, home, rng).max())
        rows.append(_row('reach.' + name, worst, 'm', REACH_M, worst <= REACH_M, 'derived',
                         f'max over the 8 corners and the centre of {lo.tolist()}..{hi.tolist()} m (foot frame) of the best position-IK residual; {envelope["source"]}'))
    return rows


FIXTURE_GENERATOR = 'ars.world.robots.parts.fixtures'  # provenance.generator of a generated fixture part (fixtures.design)


def fixture_root(manifest, repo=None):
    """The root part directory of a lowered composition rooted on a generated fixture. A repo-relative root resolves
    under `repo` (the part catalogue). Raises ValueError, naming the root, for any other pack."""
    pack = Path(manifest).resolve().parent
    provenance = pack / 'provenance.json'
    spec = json.loads(provenance.read_text(encoding='utf-8')).get('composition') if provenance.is_file() else None
    if not spec:
        raise ValueError('fixture checks need a composition rooted on a generated fixture; this pack is not a composition')
    root_ref = spec['root']['part']['pack']
    if Path(root_ref).is_absolute():
        root_dir = Path(root_ref)
    elif repo is not None:
        root_dir = Path(repo) / root_ref
    else:
        raise ValueError(f'the composition root {root_ref} is catalogue-relative: pass the catalogue as repo')
    root_provenance = root_dir / 'provenance.json'
    generator = json.loads(root_provenance.read_text(encoding='utf-8')).get('generator') if root_provenance.is_file() else None
    if generator != FIXTURE_GENERATOR:
        raise ValueError(f'fixture checks apply only to a composition rooted on a generated fixture; this one is rooted on {root_ref}')
    return root_dir


def fixture_checks(manifest, *, envelope='tabletop', seed=0, samples=SAMPLES, repo=None):
    """Clearance, gravity torque, reach (`ENVELOPES[envelope]`) and lift checks of a lowered composition whose root part
    is a generated fixture.

    The fixture is rigid: no structural rows. Reads the lowered pack (`manifest.json` next to
    `provenance.json` with `composition`) and the fixture's part.json, and samples joint configurations within limits."""
    import mujoco
    manifest = Path(manifest).resolve()
    root_dir = fixture_root(manifest, repo)
    fixture = json.loads((root_dir / 'part.json').read_text(encoding='utf-8'))
    props = {k: value(v) for k, v in fixture.get('properties', {}).items()}
    fixture_bodies = {b.get('name') for b in _bodies(json.loads((root_dir / 'manifest.json').read_text(encoding='utf-8')), root_dir)}
    mj_model, data = _model(manifest, repo)
    body_names = [mj_model.body(i).name for i in range(mj_model.nbody)]
    downstream = [i for i, n in enumerate(body_names) if i and n not in fixture_bodies]
    fixture_ids = {i for i, n in enumerate(body_names) if n in fixture_bodies}
    def mounted_root(body):
        # The robot root sitting on the fixture top (through the massless assembly bodies only): intended contact.
        parent = int(mj_model.body_parentid[body])
        while parent and 'assembly_' in body_names[parent]:
            parent = int(mj_model.body_parentid[parent])
        return parent in fixture_ids
    contact_hits, home_contacts = 0, None
    for k, q in enumerate(_poses(mj_model, data.qpos.copy(), seed, samples)):
        if k == 1: continue  # all-zero is a torque pose, not one of the seeded samples
        data.qpos[:] = q; data.qvel[:] = 0
        mujoco.mj_forward(mj_model, data)
        hits = 0
        for c in data.contact[:data.ncon]:
            b1, b2 = int(mj_model.geom_bodyid[c.geom1]), int(mj_model.geom_bodyid[c.geom2])
            if (b1 in fixture_ids) != (b2 in fixture_ids) and not mounted_root(b2 if b1 in fixture_ids else b1):
                hits += 1
        if k == 0: home_contacts = hits
        elif hits: contact_hits += 1
    rows = [
        _row('clearance.home_contacts', home_contacts, 'count', 0, home_contacts == 0, 'derived', 'fixture-robot contacts at home, mounting pair excluded'),
        _row('clearance.contact_fraction', contact_hits / samples, 'fraction', CLEARANCE_FRACTION, None, 'derived',
             f'share of {samples} seeded random configurations within joint limits that touch the fixture; reported, never blocking (random poses ignore reachability)'),
        *torque_checks(manifest, seed=seed, samples=samples, repo=repo),
        *reach_checks(manifest, ENVELOPES[envelope], seed=seed, repo=repo),
    ]
    if 'rated_force_N' in props:
        need = (float(props['moving_mass_kg']) + float(mj_model.body_mass[downstream].sum())) * G * SF_FORCE
        rows.append(_row('lift.rated_force_N', float(props['rated_force_N']), 'N', need, float(props['rated_force_N']) >= need, 'designed',
                         f'rated push force >= (moving + downstream mass) g x {SF_FORCE}'))
    return rows



def mobile_reach(manifest, *, seed=0, repo=None):
    """Reach of a robot on a moving base over `table_ahead` of its chassis (every body no TCP frame joint moves), rows as
    `reach_checks`. Reported only: the base carries the arm to its work, whose height the pack does not know."""
    import mujoco
    from ars.world.robots.parts.faces import geom_points
    semantics = json.loads((Path(manifest).resolve().parent / 'semantics.json').read_text(encoding='utf-8'))
    frames = arm_frames(singular_frames(semantics))
    if not frames:
        return []
    mj_model, data = _model(manifest, repo)
    mujoco.mj_forward(mj_model, data)
    carried = {int(mj_model.joint(j).bodyid[0]) for f in frames.values() for j in f['joints']}
    for body in range(1, mj_model.nbody):
        if mj_model.body_parentid[body] in carried:
            carried.add(body)
    chassis = np.vstack([geom_points(mj_model, data, b) for b in range(1, mj_model.nbody) if b not in carried])
    source = f'table {TABLE_HEIGHT_M} m above the floor, 0.05-0.35 m ahead of the chassis; reported, the base brings the arm to its work'
    envelope = dict(table_ahead(float(chassis[:, 0].max()), float(chassis[:, 2].min())), source=source)
    return [dict(row, passed=None) for row in reach_checks(manifest, envelope, seed=seed, repo=repo)]


def static_checks(manifest, *, envelope='tabletop', seed=0, samples=SAMPLES, repo=None):
    """The quick static rows of any robot pack, in seconds: `fixture_checks` for a composition rooted on a generated
    fixture, else gravity torque and reach (`ENVELOPES[envelope]`; `mobile_reach` when the base moves). Feasibility
    information; the trial proves the robot."""
    try:
        fixture_root(manifest, repo)
    except ValueError:
        reach = (mobile_reach(manifest, seed=seed, repo=repo) if base_moves(manifest) else
                 reach_checks(manifest, ENVELOPES[envelope], seed=seed, repo=repo))
        return [*torque_checks(manifest, seed=seed, samples=samples, repo=repo), *reach]
    return fixture_checks(manifest, envelope=envelope, seed=seed, samples=samples, repo=repo)

def _bodies(manifest, pack):
    import xml.etree.ElementTree as ET
    root = ET.parse(pack / manifest['entry']).getroot()
    return list(root.iter('body'))
