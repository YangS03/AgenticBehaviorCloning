"""Build a hand-only library part from a Menagerie (or vendor) hand model: `python tools/robots/import_menagerie_hand.py <hand.json>`.

The input `hand.json` (schema `ars.hand-import.v2`, kept in the pack directory) names the Menagerie model, the body the
hand is mounted by and the wrist axis (into the hand, in that body's frame), the fingers (joint-name patterns and
fingertip body or site) and the grasp synergy, with a cited source for every fact. The pack is written
next to it (`content/robots/hands/<id>/`): `<id>/model.xml` (the Menagerie XML with meshes referenced in the
submodule, plus the `mount`, `palm` and `<finger>_tip` sites and a `home` key), manifest, semantics, provenance
(Menagerie references by path) and `part.json`.

`first_obj_only` lists OBJ mesh names for which the pack publishes only the first vendor object, as MuJoCo loads it.

Optional `hand.json` fields: `frames` (name -> site the model itself declares, recorded as extra TCP frames; frames are
never normalised across hands), `option` (replaces the model's <option>), `exclude` (`{"bodies": [a, b], "source": ...}`
rows added as <contact><exclude> pairs, for collision geometry coarser than the real links), `other_joints`,
`properties`, `labels`, `actuator_limits`, `look` (see tools/robots/pack_look.py). `grasp.object` is the designed contact-grasp test object of tests/integration/test_hand_library.py:
shape/radius_m/half_height_m/mass_kg/friction, `contact` (geom contact attributes of the object, e.g. priority/solref/
solimp), `in_palm_m` (object centre in the palm frame at the grasp) and `approach_in_palm` (approach direction, palm
frame; default +Z). `mujoco.pid` plugin actuators become position servos (see pid_as_position; recorded as an
`actuator_surrogate` property).

A vendor model outside Menagerie: `source.root` is a pack-relative directory holding the vendor's original files
(`<pack>/meshes`, files unchanged, `source.commit` the vendor commit); the references row then pins file SHA256s
without a Git commit; `source.docs` lists further vendor files (relative to the root) that the copied docs link
to, pinned the same way. `geom_contact` rows (`{"bodies": regex, "contype": n, "conaffinity": n, "source": ...}`)
set the contact bits of the collision geoms (nonzero contype or conaffinity) of the matching bodies. `undrawn_geoms`
rows (`{"mesh": regex, "source": ...}`) give collision geoms alpha 0 when the vendor draws the same surface with other
meshes, which would flicker against the collision copy. `grip_force`
(`{"source", "level", "forcerange": {actuator: N m}}`) applies the servo rule (tests/integration/
test_gripper_servo_force.py) to every joint position servo: forcerange = the listed value, else the model's own;
ctrlrange = joint range +- forcerange/kp; a listed value also replaces the joint's own actuatorfrcrange, which would
otherwise still clamp the servo to the model's limit; the before/after table goes to provenance `grip_force`. A
`controller.json` in the pack gives the servos the gains and torque limits of the real controller before that rule
(tools/robots/apply_controller.py). The palm frame and the synergies come from the model's own gains, so new gains never
move them.

Derived frames (level `model`, the formula in the source text):
- mount: the face of the mount body's geometry farthest against the wrist axis, centred on the bounding box of the
  geometry within CONTACT_SLAB_M of it; +Z along the wrist axis (into the hand, the acceptor convention), +X along the
  palm normal.
- palm normal: the mean displacement of the non-thumb fingertips from the open synergy (home) to the held closed
  synergy (gravity off), perpendicular to the wrist axis; refused unless the closed non-thumb fingertips lie on its
  side of their finger bases.
- palm site: halfway from the proximal face centre of `palm_body`'s weld group (default the mount body) to the mean
  non-thumb finger base, moved onto the palm surface (that weld group's geometry farthest along the palm normal near it);
  +Z along the palm normal (out of the palm), +X along the wrist axis.
- fingertip site: the declared site, or the point of the fingertip body's geometry farthest from its joint axis anchor.
"""
import argparse
import json
import os
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from apply_controller import apply_controller
from pack_look import apply_look  # hand.json look: the mechanism every robot pack uses

SCHEMA = 'ars.hand-import.v2'
CONTACT_SLAB_M = 0.002
SETTLE_S = 1.5
PALM_RADIUS_M = 0.015


def points(m, d, body, frame_body=None):
    """Geometry points of one body (mesh vertices, primitive centres and extents) in world coordinates."""
    import mujoco
    out = []
    for g in np.flatnonzero(m.geom_bodyid == body):
        R = d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            local = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        else:
            s = m.geom_size[g]
            local = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])]) \
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else np.vstack([np.eye(3) * s[0], -np.eye(3) * s[0]])
        out.append(d.geom_xpos[g] + np.asarray(local, dtype=float) @ R.T)
    return np.vstack(out) if out else np.zeros((0, 3))


def basis(z, x):
    z = z / np.linalg.norm(z)
    x = x - x.dot(z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def fmt(values):
    return ' '.join(format(float(v), '.9g') for v in values)


def proximal_face(P, origin, frame):
    """Centre (world) and radius of the face of points P farthest against frame +Z: the bounding-box centre of the
    points within CONTACT_SLAB_M of the extreme, in the frame's XY."""
    height = (P - origin) @ frame[:, 2]
    face = height.min()
    planar = (P[height <= face + CONTACT_SLAB_M] - origin) @ frame
    centre = (planar.min(axis=0) + planar.max(axis=0)) / 2
    centre[2] = face
    return origin + frame @ centre, float(np.linalg.norm(planar[:, :2] - centre[:2], axis=1).max())


def finger_of(spec, name):
    return next((f for f, row in spec['fingers'].items() if re.search(row['joints'], name)), None)


def synergy(m, spec, which):
    """Control vector of the open or closed synergy: per actuator the first matching pattern's fraction of the control
    range (low -> high), or `home` (the home control)."""
    rows = spec['grasp'][which]['patterns']
    ctrl = {}
    for a in range(m.nu):
        name = m.actuator(a).name
        lo, hi = m.actuator_ctrlrange[a]
        fraction = next((f for pattern, f in rows if re.search(pattern, name)), 'home')
        ctrl[name] = None if fraction == 'home' else float(lo + fraction * (hi - lo))
    return ctrl


def pid_as_position(root):
    """ARS backends refuse MJCF plugins (ars.world.robots.validation.require_dynamics). Each `mujoco.pid` plugin actuator
    becomes a position servo with its instance's kp and kv = kd (the P and D terms are the same force law); the
    integral term (ki, imax) and the setpoint slew limit (slewmax) are dropped. Returns {instance: dropped config}."""
    extension = root.find('extension')
    configs = {}
    for plugin in (list(extension) if extension is not None else []):
        if plugin.get('plugin') != 'mujoco.pid':
            continue
        for instance in plugin.findall('instance'):
            configs[instance.get('name')] = {c.get('key'): float(c.get('value')) for c in instance.findall('config')}
        extension.remove(plugin)
    if extension is not None and not len(extension):
        root.remove(extension)
    actuators = root.find('actuator')
    for index, node in enumerate(list(actuators) if actuators is not None else []):
        if node.tag != 'plugin' or node.get('plugin') != 'mujoco.pid':
            continue
        config = configs[node.get('instance')]
        attrs = {k: v for k, v in node.attrib.items() if k not in ('plugin', 'instance', 'actdim', 'dyntype')}
        attrs.update(kp=format(config['kp'], 'g'), kv=format(config.get('kd', 0.), 'g'))
        actuators.remove(node)
        actuators.insert(index, ET.Element('position', attrs))
    return {k: {key: v for key, v in c.items() if key not in ('kp', 'kd')} for k, c in configs.items()}


def grip_force(m, root, rule):
    """#446 servo rule on the joint position servos: forcerange = rule['forcerange'][name] or the model's own,
    ctrlrange = joint range +- forcerange/kp (kp unchanged). Returns the provenance record."""
    rows = []
    nodes = {node.get('name'): node for node in root.find('actuator') if node.tag == 'position'}
    joints = {node.get('name'): node for node in root.iter('joint')}
    for a in range(m.nu):
        name, node = m.actuator(a).name, nodes.get(m.actuator(a).name)
        if node is None or int(m.actuator_trntype[a]) != 0 or not m.jnt_limited[m.actuator_trnid[a][0]]:
            continue
        joint = int(m.actuator_trnid[a][0])
        kp = float(m.actuator_gainprm[a][0])
        before = m.actuator_forcerange[a].tolist() if m.actuator_forcelimited[a] else None
        if name in rule.get('forcerange', {}):
            force = float(rule['forcerange'][name])
            if m.jnt_actfrclimited[joint]:
                joints[m.joint(joint).name].set('actuatorfrcrange', fmt([-force, force]))
        elif before is not None:
            force = max(-before[0], before[1])
        else:
            raise ValueError(f'{name}: no forcerange in the model or in grip_force.forcerange')
        lo, hi = (float(v) for v in m.jnt_range[joint])
        ctrl = [lo - force / kp, hi + force / kp]
        node.set('forcerange', fmt([-force, force])); node.set('ctrlrange', fmt(ctrl))
        node.set('inheritrange', '0')  # a class default inheritrange (Menagerie sharpa_wave left) would override ctrlrange
        node.attrib.pop('forcelimited', None); node.attrib.pop('ctrllimited', None)
        rows.append(dict(actuator=name, kp=kp, joint_range=[lo, hi], forcerange_before=before,
                         ctrlrange_before=m.actuator_ctrlrange[a].tolist(), forcerange=[-force, force],
                         ctrlrange=[float(format(v, '.9g')) for v in ctrl]))
    return {'rule': ('#446 method for the hand joint position servos: forcerange = the force limit below; ctrlrange = '
                     'joint range +- forcerange/kp, so a target past a joint stop saturates at forcerange; kp unchanged; '
                     'targets inside the joint range keep ctrl = joint position; applied by tools/robots/'
                     'import_menagerie_hand.py grip_force after the synergies'),
            'source': rule['source'], 'level': rule['level'], 'actuators': rows}


def build(spec_path, repo):
    import mujoco
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if spec.get('schema') != SCHEMA:
        raise ValueError(f'{spec_path}: schema {SCHEMA} required')
    out = spec_path.parent
    name = spec['id']
    vendor = 'root' in spec['source']
    menagerie = out / spec['source']['root'] if vendor else repo / 'third_party/mujoco_menagerie'
    source = menagerie / spec['source']['xml']
    model_dir = out / name
    model_dir.mkdir(exist_ok=True)
    root = ET.parse(source).getroot()
    compiler = root.find('compiler')
    meshdir = compiler.get('meshdir', '') if compiler is not None else ''
    texturedir = compiler.get('texturedir', meshdir) if compiler is not None else ''
    used = {spec['source']['xml'], *spec['source'].get('files', [])}
    assets = root.find('asset')
    for node in (assets if assets is not None else []):
        if 'file' in node.attrib:
            path = (source.parent / (meshdir if node.tag == 'mesh' else texturedir) / node.get('file')).resolve()
            relative = path.relative_to(menagerie.resolve()).as_posix()
            used.add(relative)
            if 'name' not in node.attrib:
                node.set('name', Path(node.get('file')).stem)
            target = menagerie / relative
            if node.tag == 'mesh' and node.get('name') in spec.get('first_obj_only', []):
                # MuJoCo uses the first OBJ shape. Other mesh loaders also draw the later objects.
                header, first, *_ = re.split(r'^o ', path.read_text(encoding='utf-8'), flags=re.MULTILINE)
                target = model_dir / path.name
                target.write_text(header + 'o ' + first, encoding='utf-8', newline='\n')
            node.set('file', os.path.relpath(target, model_dir).replace(os.sep, '/'))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None); compiler.attrib.pop('texturedir', None)
    if 'option' in spec:
        for node in root.findall('option'):
            root.remove(node)
        index = list(root).index(compiler) + 1 if compiler is not None else 0
        root.insert(index, ET.Element('option', {k: str(v) for k, v in spec['option']['value'].items()}))
    for node in root.findall('keyframe'):
        root.remove(node)
    if spec.get('exclude'):
        contact = root.find('contact')
        if contact is None:
            contact = ET.SubElement(root, 'contact')
        for row in spec['exclude']:
            body1, body2 = row['bodies']
            ET.SubElement(contact, 'exclude', body1=body1, body2=body2)
    for row in spec.get('geom_contact', []):
        for body in root.iter('body'):
            if re.search(row['bodies'], body.get('name', '')):
                for geom in body.findall('geom'):
                    if geom.get('contype', '1') != '0' or geom.get('conaffinity', '1') != '0':
                        geom.set('contype', str(row['contype'])); geom.set('conaffinity', str(row['conaffinity']))
    for row in spec.get('undrawn_geoms', []):
        for geom in root.iter('geom'):
            if re.search(row['mesh'], geom.get('mesh', '')) and (geom.get('contype'), geom.get('conaffinity')) != ('0', '0'):
                geom.set('rgba', '0 0 0 0')
    if 'look' in spec:
        apply_look(root, spec['look'])
    dropped = pid_as_position(root)
    xml = model_dir / 'model.xml'

    def compile_now():
        xml.write_text(ET.tostring(root, encoding='unicode'), encoding='utf-8', newline='\n')
        return mujoco.MjModel.from_xml_path(str(xml))

    m = compile_now()
    d = mujoco.MjData(m)
    # Home: the authored zero configuration clamped into the joint ranges; open synergy = home unless declared.
    qpos = m.qpos0.copy()
    for j in range(m.njnt):
        if m.jnt_limited[j] and m.jnt_type[j] in (2, 3):
            qpos[m.jnt_qposadr[j]] = np.clip(qpos[m.jnt_qposadr[j]], *m.jnt_range[j])
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    home_ctrl = np.zeros(m.nu)
    for a in range(m.nu):
        trn, target = int(m.actuator_trntype[a]), int(m.actuator_trnid[a][0])
        native = d.qpos[m.jnt_qposadr[target]] if trn == 0 else d.ten_length[target] if trn == 3 else 0.
        home_ctrl[a] = np.clip(native, *m.actuator_ctrlrange[a]) if m.actuator_ctrllimited[a] else native
    opened = synergy(m, spec, 'open')
    closed = synergy(m, spec, 'closed')
    open_ctrl = np.array([home_ctrl[a] if opened[m.actuator(a).name] is None else opened[m.actuator(a).name] for a in range(m.nu)])
    closed_ctrl = np.array([home_ctrl[a] if closed[m.actuator(a).name] is None else closed[m.actuator(a).name] for a in range(m.nu)])
    if any(v is not None for v in opened.values()):
        # A declared open synergy is the home control, so home qpos is the pose it holds (gravity and contacts off):
        # the authored zero configuration can interpenetrate (DEX-EE fingers overlap 8 mm at zero).
        m.opt.gravity[:] = 0
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        sim = mujoco.MjData(m)
        sim.qpos[:] = qpos
        sim.ctrl[:] = open_ctrl
        for _ in range(int(SETTLE_S / m.opt.timestep)):
            mujoco.mj_step(m, sim)
        m = compile_now()
        qpos = sim.qpos.copy()
        d = mujoco.MjData(m)
        d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    penetrating = sorted({tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)))
                          for c in d.contact[:d.ncon] if c.dist < 0})
    if penetrating:
        raise ValueError(f'{name}: the home pose interpenetrates {penetrating}')

    # Fingertip points.
    tips = {}
    for finger, row in spec['fingers'].items():
        if 'tip_site' in row:
            s = m.site(row['tip_site']).id
            tips[finger] = dict(site=row['tip_site'], body=m.body(m.site_bodyid[s]).name, declared=True)
            continue
        body = m.body(row['tip_body']).id
        R, p = d.xmat[body].reshape(3, 3), d.xpos[body]
        local = (points(m, d, body) - p) @ R
        joints = [j for j in range(m.njnt) if m.jnt_bodyid[j] == body]
        anchor = m.jnt_pos[joints[0]] if joints else np.zeros(3)
        axis = m.jnt_axis[joints[0]] if joints else np.zeros(3)
        rel = local - anchor
        radial = rel - np.outer(rel @ axis, axis)
        tip = local[int(np.argmax(np.linalg.norm(radial, axis=1)))]
        tips[finger] = dict(site=f'{finger}_tip', body=row['tip_body'], position=tip.tolist(), declared=False)

    def tip_world(dd):
        out = {}
        for finger, t in tips.items():
            b = m.body(t['body']).id
            local = np.asarray(t['position']) if 'position' in t else None
            if local is None:
                out[finger] = dd.site_xpos[m.site(t['site']).id].copy()
            else:
                out[finger] = dd.xpos[b] + dd.xmat[b].reshape(3, 3) @ local
        return out

    # Palm normal: the non-thumb fingertips' motion from the open synergy (home) to the held closed one (gravity off).
    # Check against the hand's structure: the closed non-thumb fingertips must sit on the palm-normal side of their
    # finger bases (the fingers curl towards the palm face). DEX-EE's authored zero is past closed (fingertips
    # crossed), so measuring from it reversed the normal; the check refuses that.
    mount_body = m.body(spec['mount']['body']).id
    Rm, pm = d.xmat[mount_body].reshape(3, 3), d.xpos[mount_body]
    wrist = Rm @ np.asarray(spec['mount']['axis'], dtype=float)
    wrist /= np.linalg.norm(wrist)
    start = tip_world(d)
    m.opt.gravity[:] = 0
    sim = mujoco.MjData(m)
    sim.qpos[:] = qpos
    sim.ctrl[:] = closed_ctrl
    for _ in range(int(SETTLE_S / m.opt.timestep)):
        mujoco.mj_step(m, sim)
    moved = tip_world(sim)

    fingers = [f for f in tips if not spec['fingers'][f].get('thumb')]
    motion = np.mean([moved[f] - start[f] for f in fingers], axis=0)
    normal = motion - motion.dot(wrist) * wrist
    if np.linalg.norm(normal) < 1e-3:
        raise ValueError(f'{name}: the closed synergy does not move the fingertips across the wrist axis ({motion})')
    normal /= np.linalg.norm(normal)
    base = {f: sim.xpos[m.jnt_bodyid[next(j for j in range(m.njnt) if finger_of(spec, m.joint(j).name) == f)]] for f in fingers}
    curl = float(np.mean([(moved[f] - base[f]) @ normal for f in fingers]))
    if curl <= 0:
        raise ValueError(f'{name}: the closed non-thumb fingertips lie {-curl:.4f} m behind their finger bases along the '
                         'derived palm normal; home is not an open pose')
    closure = {f: float(np.linalg.norm(moved[f] - start[f])) for f in tips}

    # Mount face on the mount body's weld group.
    weld = [b for b in range(1, m.nbody) if m.body_weldid[b] == m.body_weldid[mount_body]]
    frame = basis(wrist, Rm @ spec['mount']['x_axis'] if 'x_axis' in spec['mount'] else normal)
    mount_world, radius = proximal_face(np.vstack([points(m, d, b) for b in weld]), pm, frame)
    mount_R = frame

    # Sites.
    bodies = {b.get('name'): b for b in root.iter('body')}

    def add_site(body, site, pos, R=None):
        attrs = dict(name=site, pos=fmt(pos), size='0.004', group='4', rgba='1 0.5 0 0.5')
        if R is not None:
            attrs['quat'] = fmt(quat_wxyz(R))
        ET.SubElement(bodies[body], 'site', attrs)

    def local_of(body_name, world_p, world_R=None):
        b = m.body(body_name).id
        R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
        return R.T @ (world_p - p), (None if world_R is None else R.T @ world_R)

    pos, R = local_of(spec['mount']['body'], mount_world, mount_R)
    add_site(spec['mount']['body'], 'mount', pos, R)
    # Palm point: halfway from the proximal face centre of the palm body's weld group (the mount face when the palm is
    # rigid with the mount) to the mean non-thumb finger base, on the palm surface (the weld-group geometry farthest
    # along the palm normal within PALM_RADIUS_M of that point).
    palm_body = spec.get('palm_body', spec['mount']['body'])
    palm_weld = [b for b in range(1, m.nbody) if m.body_weldid[b] == m.body_weldid[m.body(palm_body).id]]
    P_palm = np.vstack([points(m, d, b) for b in palm_weld])
    first = {}
    for j in range(m.njnt):
        finger = finger_of(spec, m.joint(j).name)
        if finger in fingers and finger not in first:
            first[finger] = int(m.jnt_bodyid[j])
    palm_start, _ = proximal_face(P_palm, d.xpos[m.body(palm_body).id], frame)
    middle = (palm_start + np.mean([d.xpos[b] for b in first.values()], axis=0)) / 2
    rel = P_palm - middle
    near = rel[np.linalg.norm(rel - np.outer(rel @ normal, normal), axis=1) <= PALM_RADIUS_M]
    palm_world = middle + float((near @ normal).max()) * normal
    palm_R = basis(normal, wrist)
    pos, R = local_of(palm_body, palm_world, palm_R)
    add_site(palm_body, 'palm', pos, R)
    for finger, t in tips.items():
        if not t['declared']:
            add_site(t['body'], t['site'], t['position'])
    key = ET.SubElement(root, 'keyframe')
    ET.SubElement(key, 'key', name='home', qpos=fmt(qpos), ctrl=fmt(open_ctrl))
    controller = None
    if (out / 'controller.json').is_file():
        controller = apply_controller(m, root, json.loads((out / 'controller.json').read_text(encoding='utf-8')))
    if controller:
        m = compile_now()
    # The synergies above are fractions of the model's own control ranges; the servo rule widens them afterwards.
    grip = grip_force(m, root, spec['grip_force']) if 'grip_force' in spec else None
    m = compile_now()

    # Semantics.
    groups = {}
    for j in range(m.njnt):
        finger = finger_of(spec, m.joint(j).name)
        if finger is None and spec.get('other_joints'):
            finger = next((g for g, pattern in spec['other_joints'].items() if re.search(pattern, m.joint(j).name)), None)
        if finger is None:
            raise ValueError(f'{name}: joint {m.joint(j).name} belongs to no finger')
        groups.setdefault(finger, []).append(m.joint(j).name)
    actuators = [m.actuator(a).name for a in range(m.nu)]
    semantics = {'home': 'home', 'joint_groups': groups, 'tcp': {'site': 'palm'},
                 'channels': {'hand': {'actuators': actuators, 'kind': 'hand', 'meaning': spec['channel_meaning']}},
                 'tcp_frames': tip_frames(m, qpos, tips)}
    from ars.world.robots.library.authoring import publish
    from ars.world.robots.library.references import reference_digest
    for folder in ((source.parent, menagerie) if vendor else (source.parent,)):
        docs = tuple(spec['source'].get('docs', ())) if folder == menagerie else ()
        for extra in ('LICENSE', 'README.md', 'CHANGELOG.md', *docs):
            if (folder / extra).is_file():
                used.add((folder / extra).relative_to(menagerie).as_posix())
    if vendor:  # vendor files copied unchanged into the pack
        from ars.world.assets.sources import digest
        reference = {'path': spec['source']['root'], 'files': {f: digest(menagerie / f) for f in sorted(used)}}
    else:
        reference = {'path': os.path.relpath(menagerie, out).replace(os.sep, '/'),
                     'files': {f: reference_digest(menagerie / f) for f in sorted(used)}}
    provenance = {'schema': 'ars.robot-provenance.v1',
                  'references': [reference],
                  'license': spec['license'], 'import': {'tool': 'tools/robots/import_menagerie_hand.py', 'spec': 'hand.json',
                                                         'derived': {}},
                  'conversion': spec['conversion']}
    if vendor:
        provenance['upstream'] = {'url': spec['source']['url'], 'commit': spec['source']['commit']}
    if controller:
        provenance['controller'] = controller
    if grip:
        provenance['grip_force'] = grip
    if dropped:
        provenance['conversion'] += ('; mujoco.pid plugin actuators became position servos (kp, kv = kd; tools/robots/'
                                     f'import_menagerie_hand.py pid_as_position), dropped per instance: {json.dumps(dropped)}')
    # Derived facts for the record.
    to_mount = lambda p: (mount_R.T @ (p - mount_world)).tolist()
    tip_from_mount = {f: to_mount(p) for f, p in tip_world(_home(m, qpos)).items()}
    provenance['import']['derived'] = {
        'mount_face': f'face of {spec["mount"]["body"]} weld-group geometry farthest against the wrist axis '
                      f'{spec["mount"]["axis"]} (body frame), centred on the bounding box of the geometry within '
                      f'{CONTACT_SLAB_M * 1000:g} mm of it; contact radius {radius * 1000:.1f} mm',
        'palm': f'halfway from the proximal face centre of the {palm_body} weld group to the mean non-thumb finger base, on the palm surface (geometry '
                f'farthest along the palm normal within {PALM_RADIUS_M * 1000:g} mm of that point); +Z palm normal, +X wrist axis',
        'palm_normal': 'mean non-thumb fingertip displacement from the open synergy (home) to the held closed synergy (gravity off, '
                       f'{SETTLE_S:g} s), perpendicular to the wrist axis; fingertip travel (m) {closure}',
        'fingertips_in_mount_frame_m': tip_from_mount, 'mount_contact_radius_m': radius}
    # publish() writes model.xml again from the element tree and validates the semantics against the IR.
    if 'contact_pads' in spec:
        from ars.world.physics.backends.mujoco.fingertip_pads import apply_pads
        apply_pads(root, m, spec['contact_pads'])
    publish(out, name, root, semantics, provenance, newline='\n')
    part = part_json(spec, m, out, repo, actuators, open_ctrl, closed_ctrl, tips, radius)
    if dropped:
        part['properties']['actuator_surrogate'] = {'value': {'servo': 'position', 'surrogate_of': 'mujoco.pid', 'dropped': dropped}, 'level': 'designed',
                                           'source': provenance['conversion'].rsplit('; ', 1)[-1]}
    from ars.base.records.artifacts import atomic_json
    atomic_json(out / 'part.json', part, newline='\n')
    return part


def tip_frames(m, qpos, tips):
    """The hand's own fingertip TCP frames (not normalised across hands): `<finger>_tip` = {site,
    joints, actuators} with the joints on the body chain from the hand root to the tip site (root first) and the
    actuators whose transmission moves any of them at home (nonzero moment). A tendon-coupled or passive joint leaves
    fewer actuators than joints; when each joint has one actuator acting on it alone, the actuators follow the joints."""
    d = _home(m, qpos)
    moment = np.zeros((m.nu, m.nv))
    for a in range(m.nu):
        adr, n = d.moment_rowadr[a], d.moment_rownnz[a]
        moment[a, d.moment_colind[adr:adr + n]] = d.actuator_moment[adr:adr + n]
    moves = [set(m.dof_jntid[np.flatnonzero(np.abs(row) > 1e-12)].tolist()) for row in moment]
    frames = {}
    for finger, t in tips.items():
        body, joints = int(m.site_bodyid[m.site(t['site']).id]), []
        while body:
            joints = list(range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body])) + joints
            body = int(m.body_parentid[body])
        acting = [a for a in range(m.nu) if moves[a] & set(joints)]
        if len(acting) == len(joints) and all(len(moves[a]) == 1 for a in acting) and len({min(moves[a]) for a in acting}) == len(joints):
            acting.sort(key=lambda a: joints.index(min(moves[a])))
        if not acting:
            raise ValueError(f'fingertip {t["site"]}: no actuator moves its joints')
        frames[f'{finger}_tip'] = {'site': t['site'], 'joints': [m.joint(j).name for j in joints],
                                   'actuators': [m.actuator(a).name for a in acting]}
    return frames


def _home(m, qpos):
    import mujoco
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    return d


def part_json(spec, m, out, repo, actuators, open_ctrl, closed_ctrl, tips, radius):
    model = f"{spec['source']['url']} ({spec['source']['xml']})"
    derived = f'derived by tools/robots/import_menagerie_hand.py from {model}; formula in provenance.json import.derived'
    port = {'id': 'mount', 'direction': 'accepts', 'kind': 'mech.flange', 'standard': spec['mount']['standard'],
            'frame': {'site': 'mount'}, 'provenance': {'source': f"mount site: {derived}; interface: {spec['mount']['source']}",
                                                       'level': spec['mount'].get('level', 'model')}}
    if 'pitch_circle_mm' in spec['mount']:
        port['pitch_circle_mm'] = spec['mount']['pitch_circle_mm']
    frames = [{'id': 'palm', 'site': 'palm', 'source': f'palm point and axes {derived}', 'level': 'model'}]
    for finger, t in tips.items():
        frames.append({'id': f'{finger}_tip', 'site': t['site'],
                       'source': (f'{model}: site {t["site"]}' if t['declared'] else
                                  f'point of {t["body"]} geometry farthest from its joint axis; {derived}'), 'level': 'model'})
    for name, site in spec.get('frames', {}).items():  # frames the model itself declares (a grasp or tool site)
        frames.append({'id': name, 'site': site, 'source': f'{model}: site {site}', 'level': 'model'})
    grasp_source = spec['grasp']['source']
    properties = dict(spec.get('properties', {}))
    properties['grasp.open_ctrl'] = {'value': dict(zip(actuators, map(float, open_ctrl))), 'source': grasp_source, 'level': 'designed'}
    properties['grasp.closed_ctrl'] = {'value': dict(zip(actuators, map(float, closed_ctrl))), 'source': grasp_source, 'level': 'designed'}
    properties['grasp.object'] = spec['grasp']['object']
    part = {'schema': 'ars.robot-part.v1', 'pack': out.relative_to(repo).as_posix(), 'roles': ['hand'], 'ports': [port],
            'properties': properties,
            'exposes': {'channels': ['hand'], 'tcp_frames': frames, 'home': 'home'},
            'tags': {'ars:vendor': spec['vendor'], 'ars:gripper.type': 'hand.dexterous', 'ars:finger_count': len(tips),
                     'ars:class': {'value': 'hand.dexterous', 'source': f"{out.relative_to(repo).as_posix()}/part.json: roles and fingers", 'level': 'model'},
                     'ars:product': spec['product']},
            'labels': spec.get('labels', [])}
    if spec.get('actuator_limits'):
        part['actuator_limits'] = spec['actuator_limits']
    return part


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('spec', nargs='+')
    parser.add_argument('--repo', default='.')
    args = parser.parse_args()
    for path in args.spec:
        part = build(path, Path(args.repo).resolve())
        print(json.dumps({'pack': part['pack'], 'frames': [f['id'] for f in part['exposes']['tcp_frames']]}))
