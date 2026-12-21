"""Fixed mounting of one part under another: by a cited mount JSON or by the parts' declared ports."""
from copy import deepcopy
from pathlib import Path
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import atomic_json
from ars.world.assets.sources import contained, digest
from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES, value
from ars.world.robots.adapters.newton import arm_gravcomp
from ars.world.robots.composition import bind_default_class, check_composed_looks, isolate_default, mount_worldbody
from ars.world.robots.adapters.verified import OPTIONAL_OPTIONS, PROPERTY, SUPPORT_OPTIONS, demanding_option, merge_options
from ars.world.robots.library.authoring import numbers, quaternion, publish
from ars.world.robots.library.references import component_record, referenced_paths, source_references
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.adapter_geom import ADAPTER_RGBA, SHOWN_GEOM_GROUPS, add_adapter_geometry
from ars.world.robots.validation import channel_kind

LEGACY_GRIPPER_MEANING = 'gripper closure in source actuator units'
MOUNT_KEYS = frozenset({'flange', 'position', 'quaternion', 'geometry', 'omit_geometry', 'tcp_body', 'tcp_position', 'tcp_site', 'site_groups', 'embedded_sensors'})


def cited(spec, key):
    row = spec[key]
    if not row.get('source'): raise ValueError('mount value requires a source: ' + key)
    return row['value']


def gravity_overrides(part, ir, prefix=''):
    """Manifest overrides that make every jointed link of a part gravity compensated when its part.json declares
    `controller.gravity_compensation: true` (the real controller holds the pose under load). Nothing otherwise."""
    fact = part.get('properties', {}).get('controller.gravity_compensation')
    if not fact or not value(fact):
        return []
    links = sorted({ir.bodies[j['bodyid']]['name'] for j in ir.joints})
    return [{'kind': 'body', 'name': prefix + name, 'field': 'gravcomp', 'value': 1.0,
             'reason': 'controller gravity compensation: ' + fact['source']} for name in links]


def add_overrides(out, overrides):
    if not overrides:
        return
    manifest = Path(out) / 'manifest.json'
    configuration = json.loads(manifest.read_text(encoding='utf-8'))
    configuration['overrides'] = configuration.get('overrides', []) + overrides
    atomic_json(manifest, configuration)


def prepare_pack(path, *, source_root=None, cache_root, reference_assets, base_mode=None, repo=None):
    path = Path(path).resolve()
    if path.is_dir(): path = path / 'manifest.json'
    root = pack_source_root(path, repo=repo, menagerie=source_root)
    return RobotManager(root, cache_root).prepare(path, reference_assets=reference_assets, base_mode=base_mode)


def attachment_tag(parent_ir, prefix):
    """Prefix of the generated element names (`assembly_flange`, `assembly_adapter`, `assembly_tcp`, adapter geoms):
    empty for the first attachment of a composite, the child prefix afterwards."""
    used = {b['name'] for b in parent_ir.bodies} | {s['name'] for s in parent_ir.sites}
    return prefix if used & {'assembly_flange', 'assembly_adapter', 'assembly_tcp'} else ''


def singular_frames(semantics):
    """The TCP frames of a pack: `tcp_frames`, or for a pack with only a singular `tcp` the frame tcp.descriptors
    derives from it (its arm group and arm channel)."""
    frames = semantics.get('tcp_frames') or {}
    tcp, groups = semantics.get('tcp'), semantics.get('joint_groups', {})
    if not frames and tcp and groups.get('arm'):
        frames = {'default': {'site': tcp.get('site', 'ars_tcp'), 'joints': list(groups['arm']),
                              'actuators': list(semantics.get('channels', {}).get('arm', {}).get('actuators', []))}}
    return frames


def own_frames(semantics, instance, root, children):
    """The merged TCP frames that move only `instance`'s joints (the root owns every joint outside the child groups)."""
    groups = semantics.get('joint_groups', {})
    frames = semantics.get('tcp_frames') or singular_frames(semantics)
    if instance == root:
        taken = {j for child in children for j in groups.get(child, [])}
        return {n: f for n, f in frames.items() if f.get('joints') and not taken & set(f['joints'])}
    mine = set(groups.get(instance, []))
    return {n: f for n, f in frames.items() if f.get('joints') and set(f['joints']) <= mine}


def mask_excludes(root, model):
    """Write an explicit `<exclude>` into `root` for each body pair of the compiled MuJoCo `model` that only the
    contype/conaffinity masks keep apart (`world.robots.adapters.newton.mask_only_pairs` says why); returns the pairs."""
    from ars.world.robots.adapters.newton import mask_only_pairs
    pairs = mask_only_pairs(model)
    if pairs:
        contact = root.find('contact')
        if contact is None: contact = ET.SubElement(root, 'contact')
        for first, second in pairs:
            ET.SubElement(contact, 'exclude', body1=first, body2=second)
    return pairs


def attach(parent, child, spec, *, instance, folder, reference_assets, parent_label='arm', support_root=False, resolved=None, mount_dir=None,
           references=()):
    """Hang the prepared child model under the parent's flange and merge semantics.

    The child's names get the prefix `<instance>__` (`/` in a path-like instance becomes `__`); every child channel
    becomes `channels[<instance>]` (one channel) or `channels[<instance>/<name>]`, keeping its meaning and kind;
    `joint_groups[<instance>]` lists the child joints and each child group that is a proper subset of them joins as
    `joint_groups[<instance>/<group>]` (a hand's fingers); the child's own TCP frames join as `tcp_frames[<instance>]`
    (one frame of an arm) or `tcp_frames[<instance>/<name>]` with prefixed names. An end-effector TCP (`tcp_body` +
    `tcp_position`, or `tcp_site`) becomes the site of the parent TCP frames whose site sits on the kinematic chain
    carrying the flange, with the child's end-effector actuators as their `gripper`, unless the child brings TCP frames
    of its own arm: then the parent frames are untouched, as are the frames off that chain. Frames driven only by the
    child's end-effector channels (a hand's fingertips) are the effector's own: they join as `<instance>/<name>` and the
    parent frames still move to the end-effector TCP.
    `omit_geometry` lists child bodies whose geoms the mount drops (a coupling the cited mounting does not have).
    A composite with several TCP frames has no singular `tcp`. A physics option both models set to different values
    takes the more demanding one (`demanding_option`, the rule support compositions use); each such choice is appended
    to `resolved` as {option, parent, child, selected}. With `reference_assets`, asset paths are written as the provenance
    `references` rows of the pack (relative to the folder above `folder`) spell them. Returns (model root element, semantics)."""
    unknown = sorted(set(spec) - MOUNT_KEYS)
    if unknown:
        raise ValueError('unknown mount key(s): ' + ', '.join(unknown))
    spelled = referenced_paths(folder.parent, references)
    roots = []
    for label, prepared in [(parent_label, parent), (instance, child)]:
        root = ET.fromstring(prepared.ir.native['xml'])
        for license_path in ([] if reference_assets else prepared.directory.rglob('*')):
            if license_path.is_file() and license_path.name.upper().startswith(('LICENSE', 'NOTICE', 'COPYING')):
                target = folder / 'licenses' / label / license_path.relative_to(prepared.directory)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(license_path, target)
        compiler = root.find('compiler')
        options = {} if compiler is None else compiler.attrib.copy()
        asset = root.find('asset')
        if asset is not None:
            for node in asset:
                if 'file' not in node.attrib: continue
                path = (prepared.xml.parent / options.get('meshdir' if node.tag == 'mesh' else 'texturedir', '') / node.get('file')).resolve()
                if reference_assets:
                    if 'name' not in node.attrib: node.set('name', path.stem)
                    node.set('file', Path(os.path.relpath(spelled.get(path, path), folder)).as_posix())
                    continue
                path = contained(prepared.directory, path.relative_to(prepared.directory).as_posix())
                relative = Path(label) / path.relative_to(prepared.directory)
                target = folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                if 'name' not in node.attrib: node.set('name', path.stem)
                node.set('file', relative.as_posix())
        if compiler is not None:
            compiler.attrib.pop('meshdir', None); compiler.attrib.pop('texturedir', None)
        keys = root.find('keyframe')
        if keys is not None: root.remove(keys)
        mask_excludes(root, compiled(prepared))
        roots.append(root)
    root, extra = roots
    child_options = extra.find('option')
    if child_options is not None:
        options = root.find('option')
        if options is None: options = ET.SubElement(root, 'option')
        for key, value in child_options.attrib.items():
            if support_root and key in SUPPORT_OPTIONS:
                continue
            elif key in options.attrib and options.get(key) != value:
                selected = demanding_option(key, options.get(key), value)
                if resolved is not None:
                    resolved.append(dict(option=key, parent=options.get(key), child=value, selected=selected))
                value = selected
            options.set(key, value)
        if len(child_options): raise ValueError('nested physics options require an explicit shared configuration')
    parent_compiler, child_compiler = root.find('compiler'), extra.find('compiler')
    if child_compiler is not None:
        for key in ('angle', 'eulerseq'):
            defaults = {'angle':'degree', 'eulerseq':'xyz'}
            a = parent_compiler.get(key, defaults[key]) if parent_compiler is not None else defaults[key]
            if child_compiler.get(key, defaults[key]) != a: raise ValueError('incompatible compiler ' + key)
    prefix = instance.replace('/', '__') + '__'
    tag = attachment_tag(parent.ir, prefix)
    references = {'class','childclass','mesh','material','texture','hfield','target','joint','joint1','joint2',
                  'body','body1','body2','site','site1','site2','geom','geom1','geom2','tendon','tendon1','tendon2',
                  'actuator','cranksite','slidersite','refsite','sidesite','objname','refname','instance'}
    for node in extra.iter():
        if 'name' in node.attrib: node.set('name', prefix + node.get('name'))
        for attr in references:
            if attr in node.attrib: node.set(attr, prefix + node.get(attr))
    isolate_default(root)
    default = extra.find('default')
    child_has_direct = default is not None and any(ch.tag != 'default' for ch in default)
    if default is None: default = ET.Element('default')
    default.set('class', prefix + 'main')
    dest = root.find('default')
    if dest is None: dest = ET.SubElement(root, 'default')
    dest.append(default)
    if child_has_direct:
        bind_default_class(extra, prefix + 'main')
    if 'omit_geometry' in spec:
        bodies = {b.get('name'): b for b in extra.iter('body')}
        for omitted in cited(spec, 'omit_geometry'):
            if prefix + omitted not in bodies: raise ValueError('omit_geometry: the child has no body ' + omitted)
            for geom in bodies[prefix + omitted].findall('geom'): bodies[prefix + omitted].remove(geom)
    flange = cited(spec, 'flange')
    if 'site' in flange:
        site = next(s for s in parent.ir.sites if s['name'] == flange['site'])
        owner = parent.ir.bodies[site['bodyid']]['name']
        body = next(b for b in root.iter('body') if b.get('name') == owner)
        body = ET.SubElement(body, 'body', name=tag + 'assembly_flange', pos=numbers(site['pos']), quat=numbers(site['quat']))
    else:
        body = next(b for b in root.iter('body') if b.get('name') == flange['body'])
        if 'position' in flange or 'quaternion' in flange:
            body = ET.SubElement(body, 'body', name=tag + 'assembly_flange',
                                 pos=numbers(flange.get('position', [0, 0, 0])),
                                 quat=quaternion(flange.get('quaternion', [0, 0, 0, 1])))
    adapter = ET.SubElement(body, 'body', name=tag + 'assembly_adapter', pos=numbers(cited(spec, 'position')), quat=quaternion(cited(spec, 'quaternion')), childclass='main')
    if 'geometry' in spec:
        add_adapter_geometry(root, adapter, cited(spec, 'geometry'), tag=tag, folder=folder, mount_dir=mount_dir)
    mount_worldbody(extra.find('worldbody'), adapter, prefix + 'main')
    gravcomp = arm_gravcomp(parent.ir, flange)
    if gravcomp:
        for attached in adapter.iter('body'):
            attached.set('gravcomp', str(gravcomp))
    for section in ('extension','asset','contact','equality','tendon','actuator','sensor'):
        node = extra.find(section)
        if node is None: continue
        dest = root.find(section)
        if dest is None: dest = ET.SubElement(root, section)
        dest.extend(list(node))
    tcp_site = None
    if 'tcp_body' in spec:
        tcp_body = next(b for b in adapter.iter('body') if b.get('name') == prefix + cited(spec, 'tcp_body'))
        ET.SubElement(tcp_body, 'site', name=tag + 'assembly_tcp', pos=numbers(cited(spec, 'tcp_position')), size='0.003')
        tcp_site = tag + 'assembly_tcp'
    elif 'tcp_site' in spec:
        tcp_site = prefix + cited(spec, 'tcp_site')
    if 'site_groups' in spec:
        sites = {site.get('name'): site for site in adapter.iter('site')}
        for name, group in cited(spec, 'site_groups').items():
            sites[name].set('group', str(group))
    # The home keyframe follows the compiled joint order (depth first over bodies), not the attachment order: a child
    # hung under an inner link puts its joints before later siblings. Actuators are appended, so ctrl concatenates.
    home = [next(k for k in p.ir.keyframes if k['name'] == p.ir.semantics['home']) for p in (parent, child)]
    table = {}
    for ir, key, name_prefix in ((parent.ir, home[0], ''), (child.ir, home[1], prefix)):
        for j in ir.joints:
            nq, nv = {0: (7, 6), 1: (4, 3)}.get(j['type'], (1, 1))
            table[name_prefix + j['name']] = (key['qpos'][j['qposadr']:j['qposadr'] + nq], key['qvel'][j['dofadr']:j['dofadr'] + nv])
    order = []
    def walk(node):
        for item in node:
            if item.tag in ('joint', 'freejoint'):
                if item.get('name') not in table: raise ValueError('attach requires named joints with a home value: ' + str(item.get('name')))
                order.append(item.get('name'))
            elif item.tag in ('body', 'frame'): walk(item)
    walk(root.find('worldbody'))
    ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='assembly_home',
                  qpos=numbers([x for n in order for x in table[n][0]]), qvel=numbers([x for n in order for x in table[n][1]]),
                  ctrl=numbers(home[0]['ctrl'] + home[1]['ctrl']))
    semantics = deepcopy(parent.ir.semantics)
    for name, spec in deepcopy(child.ir.semantics.get('embedded_sensors', {})).items():
        spec['body'] = prefix + spec['body']
        for stream in spec['streams'].values():
            stream['site'] = prefix + stream['site']
        sensors = semantics.setdefault('embedded_sensors', {})
        if name in sensors:name = instance + '_' + name
        sensors[name] = spec
    semantics.update(home='assembly_home')
    if tcp_site: semantics['tcp'] = {'site': tcp_site}
    elif 'body' in semantics.get('tcp', {}):  # the parent XML already carries the site its body TCP was published as
        semantics['tcp'] = {'site': 'ars_tcp'}
    # Bodies from the flange up to the root: TCP frames whose site sits on this chain are the ones the child extends.
    anchor = (next(s['bodyid'] for s in parent.ir.sites if s['name'] == flange['site']) if 'site' in flange
              else next(b['id'] for b in parent.ir.bodies if b['name'] == flange['body']))
    chain = set()
    while anchor:
        chain.add(anchor); anchor = parent.ir.bodies[anchor]['parentid']
    site_body = {s['name']: s['bodyid'] for s in parent.ir.sites}
    joint_bodies = {j['bodyid'] for j in parent.ir.joints}
    channels = child.ir.semantics.get('channels', {})
    end_effector = []
    for name, channel in channels.items():
        merged = instance if len(channels) == 1 else f'{instance}/{name}'
        kind = channel_kind(name, channel)
        row = {'actuators': [prefix + a for a in channel['actuators']], 'meaning': channel['meaning']}
        if kind == 'suction': row['contact_radius_m'] = channel['contact_radius_m']
        if channel_kind(merged, {}) != kind: row['kind'] = kind
        semantics.setdefault('channels', {})[merged] = row
        if kind in END_EFFECTOR_ROLES: end_effector += row['actuators']
    semantics.setdefault('joint_groups', {})[instance] = [prefix + j['name'] for j in child.ir.joints]
    for group, joints in child.ir.semantics.get('joint_groups', {}).items():
        if set(joints) < {j['name'] for j in child.ir.joints}:
            semantics['joint_groups'][f'{instance}/{group}'] = [prefix + j for j in joints]
    for name, pair in child.ir.semantics.get('gripper_tips', {}).items():
        merged = instance if len(channels) == 1 else f'{instance}/{name}'
        semantics.setdefault('gripper_tips', {})[merged] = {side: {'site': prefix + tip['site']} for side, tip in pair.items()}
    child_frames = singular_frames(child.ir.semantics)
    effector_actuators = {a for name, channel in channels.items() if channel_kind(name, channel) in END_EFFECTOR_ROLES for a in channel['actuators']}
    effector = bool(child_frames) and all(set(f['actuators']) <= effector_actuators for f in child_frames.values())
    if child_frames and not semantics.get('tcp_frames') and singular_frames(semantics):
        # The parent has only a singular TCP: keep it as its own frame next to the child's (an effector's frames: the
        # parent's own TCP, moved to the effector's below).
        semantics['tcp_frames'] = deepcopy(singular_frames(parent.ir.semantics if effector else semantics))
    parent_frames = [] if child_frames and not effector else list(semantics.get('tcp_frames', {}).values())
    check_frames = parent_frames or ([] if child_frames and not effector else list(singular_frames(parent.ir.semantics).values()))
    attached_ee = 0
    for frame in check_frames:
        body = site_body[frame['site']]
        while body and body not in chain and body not in joint_bodies:
            body = parent.ir.bodies[body]['parentid']
        if body not in chain: continue
        if frame in parent_frames:
            if tcp_site: frame['site'] = tcp_site
            if end_effector:
                frame['gripper'] = end_effector
            elif 'gripper' not in frame:
                frame['gripper'] = []
        if end_effector:
            attached_ee += 1
    if end_effector and check_frames and not attached_ee:
        raise ValueError(f'end effector {instance!r} could not be attached to any parent TCP chain')
    for name, frame in child_frames.items():
        merged = instance if len(child_frames) == 1 and not effector else f'{instance}/{name}'
        semantics.setdefault('tcp_frames', {})[merged] = {**frame, 'site': prefix + frame['site'],
            'joints': [prefix + j for j in frame['joints']], 'actuators': [prefix + a for a in frame['actuators']],
            **({'gripper': [prefix + g for g in frame['gripper']]} if 'gripper' in frame else {})}
    if len(semantics.get('tcp_frames', {})) > 1: semantics.pop('tcp', None)
    return root, semantics


def through_frames(semantics, frames, root, children):
    """Spec `semantics.tcp_frames.<name> = {frame, through}` on merged semantics: the site and gripper of the merged
    frame `frame`, and the joints/actuators of each `through` instance's own TCP frame concatenated root -> tip."""
    merged = semantics.setdefault('tcp_frames', {})
    added = {}
    for name, spec in frames.items():
        where = f'semantics.tcp_frames.{name}'
        if name in merged: raise ValueError(f'{where}: the composite already has a TCP frame {name!r}')
        tip = merged.get(spec['frame'])
        if tip is None: raise ValueError(f"{where}: unknown frame {spec['frame']!r}; merged frames: {sorted(merged)}")
        if spec['frame'] not in own_frames(semantics, spec['through'][-1], root, children):
            raise ValueError(f"{where}: frame {spec['frame']!r} is not the own TCP frame of the tip instance {spec['through'][-1]!r}")
        joints, actuators = [], []
        for instance in spec['through']:
            own = own_frames(semantics, instance, root, children)
            if len(own) != 1: raise ValueError(f'{where}: instance {instance!r} needs exactly one own TCP frame, found {sorted(own)}')
            (frame,) = own.values()
            joints += frame['joints']; actuators += frame['actuators']
        added[name] = {'site': tip['site'], 'joints': joints, 'actuators': actuators,
                       **({'gripper': list(tip['gripper'])} if 'gripper' in tip else {})}
    merged.update(added)
    if len(merged) > 1: semantics.pop('tcp', None)
    return semantics


SEAT_LIFTS = 3  # designed: re-seat passes after the first lift (ray-grid residue), then the seat refuses


def _assemble(arm, gripper, mount, out, *, name, source_root, cache_root, reference_assets, instance, channel_meaning=None, extra=None,
              finish=None, flange_face=None, support_root=False, base_mode=None, physics=None, seat=None, stage_roots=None):
    """Lower one mount. A mounted part that sinks into its flange link (`faces.seat_interference` > FACE_TOL_M) is
    lifted along the face normal by the measured depth so it rests on the highest link feature under it, and the
    assembly is rebuilt; `seat` (lift, first sink, feature) goes to the provenance and the result. A part that still
    sinks after SEAT_LIFTS further lifts refuses. Collisions the lift creates are left to `home_contact_checks`."""
    from ars.world.robots.parts.faces import FACE_TOL_M, _frame, kinematics, resolve, seat_contact
    import numpy as np
    import mujoco
    out = Path(out).resolve()
    spec = json.loads(Path(mount).read_text(encoding="utf-8"))
    prepare = lambda path: prepare_pack(path, source_root=source_root, cache_root=cache_root, reference_assets=reference_assets)
    parent = prepare_pack(arm, source_root=source_root, cache_root=cache_root, reference_assets=reference_assets, base_mode=base_mode)
    child = prepare(gripper)
    if flange_face is None:
        port, flange_face = resolve(compiled(parent), parent.ir,
            dict(id='flange', direction='provides', kind='mech.flange', frame=cited(spec, 'flange'),
                 provenance={'source': spec['flange']['source'], 'level': spec['flange'].get('level', 'inferred')}))
        if port['frame'] != spec['flange']['value']:
            spec['flange'] = dict(value=port['frame'], **port['provenance'])
    folder = out / name
    folder.mkdir(exist_ok=True)
    resolved = []
    references = source_references(out, [(arm, parent), (gripper, child)], source_root) if reference_assets else []
    root, semantics = attach(parent, child, spec, instance=instance, folder=folder, reference_assets=reference_assets,
                             support_root=support_root, resolved=resolved, mount_dir=Path(mount).resolve().parent,
                             references=references)
    if physics:
        options = root.find('option')
        if options is None:
            options = ET.SubElement(root, 'option')
        options.attrib.update({key: str(v) for key, v in physics.items()})
    if 'embedded_sensors' in spec:
        semantics.setdefault('embedded_sensors', {}).update(cited(spec, 'embedded_sensors'))
    if finish: semantics = finish(semantics)
    if (channel_meaning and instance in semantics['channels']
            and not any(a['trntype'] == 5 for a in child.ir.actuators)):
        # Legacy mount JSON: the mounted part is the gripper, whatever its own channel is called (kind from the name).
        semantics['channels'][instance] = {'actuators': semantics['channels'][instance]['actuators'], 'meaning': channel_meaning}
    provenance = {'schema':'ars.robot-provenance.v1', 'mount':spec, 'mount_sha256':digest(mount),
                  'components':[], 'mount_documents':{}, 'flange_face': flange_face}
    if seat:
        provenance['seat'] = seat
    if resolved:
        provenance['physics_options_resolved'] = resolved
    for row in spec.values():
        source = row['source']
        if not source.startswith(('https://', 'http://')) and len(source) < 256 and Path(source).is_file():
            provenance['mount_documents'][source] = {'sha256':digest(source), 'text':Path(source).read_text(encoding="utf-8")}
    for path, prepared in [(arm,parent),(gripper,child)]:
        path = Path(path)
        parent_dir = path if path.is_dir() else path.parent
        sidecar = parent_dir / 'provenance.json'
        root_dir = pack_source_root(parent_dir / 'manifest.json', prepared.ir.source['source'], menagerie=source_root)
        provenance['components'].append(component_record(prepared.ir, root_dir,
            json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else None,
            stage_roots=stage_roots if path == arm else None))
    if reference_assets:
        provenance['references'] = references
    if extra: provenance.update(extra)
    result = publish(out, name, root, semantics, provenance)
    model = mujoco.MjModel.from_xml_path(str(folder / 'model.xml'))
    check_composed_looks(parent.ir, child.ir, model, prefix=instance.replace('/', '__') + '__',
                         omitted=cited(spec, 'omit_geometry') if 'omit_geometry' in spec else ())
    adapter = attachment_tag(parent.ir, instance.replace('/', '__') + '__') + 'assembly_adapter'
    depth, feature = seat_contact(model, flange_face['frame'], adapter)
    if depth > FACE_TOL_M:
        lifts = seat['lifts'] if seat else 0
        if lifts > SEAT_LIFTS:
            (out / 'manifest.json').replace(out / 'manifest.refused.json')
            raise ValueError(f"{name}: the mounted part cannot be seated: it still sinks {depth * 1000:.3f} mm into the flange link "
                             f"({feature}) after lifting {(seat['lift_m'] if seat else 0.) * 1000:.3f} mm")
        data = kinematics(model)
        face = _frame(model, data, flange_face['frame'])[2][:, 2]
        anchor = _frame(model, data, spec['flange']['value'])[2]
        lift = (seat['lift_m'] if seat else 0.) + depth
        spec['position'] = dict(spec['position'], value=[float(v) for v in np.add(spec['position']['value'], depth * (anchor.T @ face))],
                                source=spec['position']['source'].split('; seated: ')[0]
                                + f'; seated: lifted {lift * 1000:.3f} mm along the face normal onto {feature} (composer, measured sink)')
        atomic_json(mount, spec)
        seat = dict(lift_m=lift, sink_m=seat['sink_m'] if seat else depth, feature=seat['feature'] if seat else feature, lifts=lifts + 1)
        return _assemble(arm, gripper, mount, out, name=name, source_root=source_root, cache_root=cache_root,
                         reference_assets=reference_assets, instance=instance, channel_meaning=channel_meaning, extra=extra,
                         finish=finish, flange_face=flange_face, support_root=support_root, base_mode=base_mode,
                         physics=physics, seat=seat, stage_roots=stage_roots)
    limits = deepcopy(parent.ir.source.get('actuator_limits', {}))
    prefix = instance.replace('/', '__') + '__'
    for actuator, row in child.ir.source.get('actuator_limits', {}).items():
        limits[prefix + actuator] = {**row, **{k: prefix + row[k] for k in ('joint', 'tendon') if k in row}}
    if limits:
        sidecar = out / 'part.json'
        repo = next((p for p in out.parents if (p / 'content/robots/standards.json').is_file()), out.parent)
        part = (json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.exists() else
                {'schema': 'ars.robot-part.v1', 'pack': out.relative_to(repo).as_posix(),
                 'roles': ['whole_robot'], 'ports': []})
        part['actuator_limits'] = limits
        atomic_json(sidecar, part)
    from ars.base.contracts.robots import controller
    record = controller.composed([('', controller.load(Path(arm))), (prefix, controller.load(Path(gripper)))])
    if record:
        atomic_json(out / controller.FILE, record)
    if seat:
        result['seat'] = seat
    if resolved:
        result['options_resolved'] = resolved
    return result


def assemble(arm, gripper, mount, out, *, name, source_root, cache_root, reference_assets=False):
    """Mount a gripper pack on an arm pack by a cited mount JSON (every field `{value, source}`).

    The child is the instance `gripper`; its single channel keeps the historical gripper kind and meaning
    and the flange is resolved to its mating face. Suction keeps its vent/vacuum meaning."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    return _assemble(arm, gripper, mount, out, name=name, source_root=source_root, cache_root=cache_root,
                     reference_assets=reference_assets, instance='gripper', channel_meaning=LEGACY_GRIPPER_MEANING)


def compiled(prepared):
    import mujoco
    return mujoco.MjModel.from_xml_path(str(prepared.xml))


# Nested <option> flags a part may declare: those equal to what an ARS scene already runs (multiccd: enabled by default).
SCENE_FLAGS = dict(multiccd='enable')


def mjcf_options(prepared):
    """The solver options a part's MJCF declares, over SUPPORT_OPTIONS: (values, declared keys). Its `timestep` is
    not a requirement and is left out of both; a part's step is its verified one (`part_options`)."""
    node = ET.fromstring(prepared.ir.native['xml']).find('option')
    attrs = dict(node.attrib) if node is not None else {}
    unsupported = attrs.keys() - SUPPORT_OPTIONS.keys() - OPTIONAL_OPTIONS.keys()
    nested = [child for child in (node if node is not None else ())
              if child.tag != 'flag' or any(SCENE_FLAGS.get(k) != v for k, v in child.attrib.items())]
    if unsupported or nested:
        raise ValueError('unsupported verified physics option: ' + ', '.join(sorted(unsupported) or ['nested option']))
    attrs.pop('timestep', None)
    values = {k: type(default)(attrs.get(k, default)) for k, default in SUPPORT_OPTIONS.items() if k != 'timestep'}
    values.update({k: type(default)(attrs[k]) for k, default in OPTIONAL_OPTIONS.items() if k in attrs})
    return values, set(attrs)


def part_options(prepared, part, name='part'):
    """The solver options one part runs with: (values, declared keys). The step is the part's verified step
    (`adapters.verified.verified_timestep`); the other options are its MJCF's (`mjcf_options`). A part without joints (a
    generated fixture) has no dynamics of its own to verify and sets no step."""
    from ars.world.robots.adapters.verified import verified_timestep
    values, declared = mjcf_options(prepared)
    if PROPERTY not in part.get('properties', {}) and not prepared.ir.joints:
        return {**values, 'timestep': math.inf}, declared
    return {**values, 'timestep': verified_timestep(part, name)}, declared | {'timestep'}


def support_options(parts, control_hz=100., required=None):
    """Merge the options of every part of a composed robot (`{instance: (values, declared keys)}`, `part_options`) and
    the scene's `required` options: the smaller timestep and the most demanding value on each solver axis, so no part
    runs softer than it was validated (impratio, iterations, noslip_iterations: the maximum). Returns (options,
    sources): per option the parts that carry the selected value, each 'declared' or 'default'."""
    named = {name: values for name, (values, _) in parts.items()}
    if required:
        named['scene'] = {**SUPPORT_OPTIONS, **required}
    selected = next(iter(named.values()))
    for other in named.values():
        selected = merge_options(selected, other, control_hz)
    if not math.isfinite(selected['timestep']):
        raise ValueError('no part of the composed robot has a verified physics timestep')
    raw = min(v['timestep'] for v in named.values())  # before snapping to the control period
    sources = {key: {name: 'declared' if name == 'scene' or key in parts[name][1] else 'default'
                     for name, v in named.items() if v.get(key, OPTIONAL_OPTIONS.get(key)) == (raw if key == 'timestep' else chosen)}
               for key, chosen in selected.items()}
    return selected, sources


def assemble_parts(arm, child, out, *, name, repo, source_root, cache_root, reference_assets=False, instance='gripper',
                   parent_port=None, child_port=None):
    """Mount a part on an arm by their `part.json` ports: the mount is generated (and written as `<out>/mount.json`),
    the hard checks run first, and provenance records ports, checks and the generated playtest configuration."""
    from ars.world.robots.parts.checks import describe, hard_checks, severity
    from ars.world.robots.parts.facets import playtest_config
    from ars.world.robots.parts.mounts import accepted
    from ars.world.robots.parts.ports import mate, read_part, read_standards
    out = Path(out).resolve()
    prepare = lambda path: prepare_pack(path, source_root=source_root, cache_root=cache_root, reference_assets=reference_assets)
    parent, kid = prepare(arm), prepare(child)
    parent_part, child_part = read_part(arm), read_part(child)
    mount, facts = mate(parent.ir, parent_part, kid.ir, child_part, read_standards(repo), parent_port=parent_port, child_port=child_port,
                        parent_model=compiled(parent), child_model=compiled(kid), adapters=accepted(repo))
    checks = hard_checks(parent_part, facts['parent_port'], kid.ir, extra_mass_kg=facts['adapter_mass_kg'])
    failed = [c for c in checks if c['passed'] is False and severity(c) == 'blocking']
    if failed:
        raise ValueError('composition refused by hard checks: ' + json.dumps(failed))
    out.mkdir(parents=True, exist_ok=False)
    mount_path = out / 'mount.json'
    atomic_json(mount_path, mount)
    result = _assemble(arm, child, mount_path, out, name=name, source_root=source_root, cache_root=cache_root,
                       reference_assets=reference_assets, instance=instance, extra={'ports': facts, 'checks': checks},
                       flange_face=facts['parent_frame'])
    add_overrides(out, gravity_overrides(parent_part, parent.ir))
    playtest = playtest_config(parent_part, child_part, instance=instance)
    if playtest:
        atomic_json(out / 'playtest.json', playtest)
        result['playtest'] = str(out / 'playtest.json')
    result.update(mount=str(mount_path), ports=facts, checks=checks)
    result['warnings'] = [describe(c) for c in checks if c['passed'] is False]  # a payload overrun
    return result


def edge_warnings(edge):
    """Plain lines for the corrections the composer made on one edge (an auto-seated mount, a physics option both parts
    set differently: the more demanding value was taken) and its failed warning rows (a payload overrun)."""
    from ars.world.robots.parts.checks import describe
    label = f"edge {edge['ports']['parent']}/{edge['ports']['parent_port']} -> {edge['ports']['child']}"
    lines = []
    if 'seat' in edge:
        seat = edge['seat']
        lines.append(f"{label}: seat: the mounted part sank {seat['sink_m'] * 1000:.2f} mm into the flange link; lifted "
                     f"{seat['lift_m'] * 1000:.2f} mm along the face normal to rest on {seat['feature']}")
    for row in edge.get('options_resolved', []):
        lines.append(f"{label}: physics option {row['option']}: parent {row['parent']}, child {row['child']}; "
                     f"the composite uses the more demanding {row['selected']}")
    lines += [f'{label}: {describe(row)}' for row in edge['checks'] if row['passed'] is False]
    return lines


def compose_tree(spec, out, *, repo, source_root, cache_root, reference_assets=True, control_hz=100., required_options=None,
                 adapters=None):
    """Lower an `ars.robot-composition.v1` tree into one local_robot pack by attaching the edges in order.

    Each edge mounts its child on the composite built so far (`ports.mate` on the parent instance's prefixed port),
    runs the per-edge hard checks, and publishes an intermediate pack under `<out>/.stages/`; the last stage is the
    result, with the spec `semantics.tcp_frames` applied. The tree load and home contact checks then run on it; a
    refusal raises and leaves the pack as `manifest.refused.json`. Rows refuse by `checks.severity`: a payload or tree
    load overrun is a warning line, a home contact refuses. Provenance records the spec (composer COMPOSER), its
    `assembly_id`, the part instances, per edge the ports facts (resolved frames, anchor and adapter bodies) and checks,
    and the tree load and home contact rows; on a support root each edge also records the solver options merged over
    all parts so far (`support_options`) and the parts each value came from (`physics_option_sources`). On a support
    root the measured verification refuses only on a blocking row (`checks.severity`); its failed warning rows and record-only rows come back as plain lines in `warnings`/`records`.
    Composer corrections (an auto-seated mount) and overruns (`edge_warnings`, then the tree load) lead `warnings` and
    are kept as provenance `composer_warnings`. An edge whose pair has a reviewed adapter (`adapters`, default: the
    accepted ones under content/robots/adapters, `mounts.accepted`) mounts on it instead of a generated plate, rebuilt for
    the edge's `adapter.params` ({name: number quantity}) inside the adapter's checked ranges."""
    from ars.base.contracts.robots.parts import COMPOSER, assembly_id, validate_composition
    from ars.world.robots.parts.facets import derive
    from ars.world.robots.parts.checks import (arm_rating, carry_poses, describe, hard_checks, home_contact_checks, instance_record, is_arm, refusal,
                                         severity, tree_load_checks)
    from ars.world.robots.parts.ports import mate, prefixed, read_part, read_standards
    from ars.world.robots.parts.spec import resolve_part
    from ars.world.robots.parts.timestep import EVIDENCE
    spec = validate_composition(spec)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(repo).resolve()
    standards = read_standards(repo)
    if adapters is None:
        from ars.world.robots.parts.mounts import accepted
        adapters = accepted(repo)
    prepare = lambda path: prepare_pack(path, source_root=source_root, cache_root=cache_root, reference_assets=reference_assets)
    root_pack = resolve_part(repo, spec['root']['part'])
    root_part = read_part(root_pack)
    root_base = root_part.get('base')
    # Publish the physical chassis. RobotManager adds virtual axes for the selected scene mode.
    mount_mode = 'fixed' if root_base and root_base['kind'] == 'dynamic_planar' else None
    composite = prepare_pack(root_pack, source_root=source_root, cache_root=cache_root,
                             reference_assets=reference_assets, base_mode=mount_mode)
    composite_path = root_pack
    part_physics = {}  # instance -> part_options
    # instance -> (part.json as it reads in the composite, name prefix)
    views = {spec['root']['instance']: (root_part, '')}
    root_class = '.'.join(value(root_part.get('tags', {}).get('ars:class', '')).split('.')[:2])
    # An actuated fixture can be assembled for testing before its timestep is measured.
    unmeasured_fixture = (root_class == 'support.fixture' and composite.ir.joints
                          and PROPERTY not in root_part.get('properties', {}) and not (root_pack / EVIDENCE).exists())
    instances = {spec['root']['instance']: instance_record(views[spec['root']['instance']][0], '')}
    overrides = gravity_overrides(views[spec['root']['instance']][0], composite.ir)
    edges = []
    arms = []
    frames = spec.get('semantics', {}).get('tcp_frames', {})
    children = [e['child']['instance'] for e in spec['edges']]
    def finish_final(semantics):
        if root_base is not None:
            semantics['base'] = deepcopy(root_base)
        return through_frames(semantics, frames, spec['root']['instance'], children) if frames else semantics
    finish = finish_final if (frames or root_base is not None) else None
    for index, edge in enumerate(spec['edges']):
        child_pack = resolve_part(repo, edge['child']['part'])
        child, child_part = prepare(child_pack), read_part(child_pack)
        if (set(child_part.get('roles', ())) & END_EFFECTOR_ROLES
                and not any(channel_kind(n, c) in END_EFFECTOR_ROLES and c.get('actuators')
                            for n, c in child.ir.semantics.get('channels', {}).items())):
            raise ValueError(f'edge {index} ({edge["parent"]} -> {edge["child"]["instance"]}): end effector pack '
                             f'{child_part["pack"]} has no end-effector actuators')
        instance = edge['child']['instance']
        parent_view, parent_prefix = views[edge['parent']]
        yaw = float(value(edge['yaw_offset_deg'])) if 'yaw_offset_deg' in edge else 0.
        mount, facts = mate(composite.ir, parent_view, child.ir, child_part, standards,
                            parent_port=edge.get('port'), child_port=edge.get('child_port'), yaw_offset_deg=yaw, params=edge.get('params'),
                            parent_model=compiled(composite), child_model=compiled(child), parent_prefix=parent_prefix,
                            adapters=adapters, adapter_values={k: value(v) for k, v in (edge.get('adapter') or {}).get('params', {}).items()})
        record = instances[instance] = instance_record(child_part, instance.replace('/', '__') + '__')
        if 'lifting_column' in child_part['roles']:
            record['lift_slides'] = [record['prefix'] + joint['name'] for joint in child.ir.joints
                                     if joint['type'] == 2]  # mjJNT_SLIDE
        if root_class.startswith('support.') and is_arm(record):
            arms.append((instance, child_pack, child))
            if record['flange'] and arm_rating(record) is not None:
                from ars.world.robots.parts.faces import resolve
                port = next(p for p in child_part['ports'] if p['id'] == record['flange'])
                _, face = resolve(compiled(child), child.ir, port)
                record['payload_frame'] = {k: record['prefix'] + v if k in ('site', 'body') else v
                                           for k, v in face['frame'].items()}
        playtest = child_pack / 'playtest.json'
        if root_class.startswith('support.') and is_arm(record) and playtest.is_file():
            config = json.loads(playtest.read_bytes())
            record['stretch'] = {key: config[key] for key in ('grasp_position_m', 'grasp_quaternion_xyzw') if key in config}
            record['mount_body'] = record['prefix'] + next(b['name'] for b in child.ir.bodies
                                                            if b['id'] and b['parentid'] == 0)
        anchor = mount['flange']['value']
        facts.update(anchor_body=(next(composite.ir.bodies[s['bodyid']]['name'] for s in composite.ir.sites if s['name'] == anchor['site'])
                                  if 'site' in anchor else anchor['body']),
                     adapter_body=attachment_tag(composite.ir, record['prefix']) + 'assembly_adapter')
        spare = (arm_rating(record) or 0.) if is_arm(record) else 0.
        checks = hard_checks(parent_view, facts['parent_port'], child.ir, extra_mass_kg=facts['adapter_mass_kg'], spare_kg=spare)
        failed = [c for c in checks if c['passed'] is False and severity(c) == 'blocking']
        if failed:
            raise ValueError(f'edge {index} ({edge["parent"]}/{facts["parent_port"]} -> {instance}) refused by hard checks: ' + refusal(failed))
        last = index == len(spec['edges']) - 1
        stage = out if last else out / '.stages' / f'{index}-{instance.replace("/", "__")}'
        stage.mkdir(parents=True, exist_ok=True)
        mount_path = stage / 'mount.json'
        atomic_json(mount_path, mount)
        facts = {**facts, 'parent': edge['parent'], 'child': instance}
        edge_record = {'edge': edge, 'ports': facts, 'checks': checks}
        physics = None
        if not unmeasured_fixture:
            if not part_physics:  # edge 0: the composite is still the root part
                part_physics[spec['root']['instance']] = part_options(composite, root_part, str(root_pack))
            part_physics[instance] = part_options(child, child_part, str(child_pack))
            physics, sources = support_options(part_physics, control_hz, required_options)
            edge_record.update(physics_options=physics, physics_option_sources=sources)
        edges.append(edge_record)
        extra = ({'composition': {**spec, 'composer': COMPOSER}, 'composer': COMPOSER, 'assembly_id': assembly_id(spec),
                  'instances': instances, 'edges': edges} if last else None)
        if last and root_class in ('support.mobile_base', 'support.legged', 'support.humanoid'):
            extra['checklist_sources'] = dict(repo=os.path.relpath(repo, out), models=os.path.relpath(source_root, out))
            extra['support'] = {'class': root_class, 'properties': root_part.get('properties', {})}
            if root_class == 'support.mobile_base':
                extra['support']['support_polygon_m'] = root_part['properties']['support_polygon_m']
        if last and root_base:
            extra['root_base'] = root_base
        result = _assemble(composite_path, child_pack, mount_path, stage, name=spec['name'] if last else f'stage-{index}',
                           source_root=source_root, cache_root=cache_root, reference_assets=reference_assets,
                           instance=instance, extra=extra, finish=finish if last else None, flange_face=facts['parent_frame'],
                           physics=physics, base_mode=mount_mode if index == 0 else None,
                           stage_roots=((out.resolve() / '.stages', Path('.stages')),
                                        (Path(source_root).resolve(), Path('third_party/mujoco_menagerie')),
                                        (Path(repo).resolve(), Path('.'))) if index and reference_assets else None,
                           support_root=root_class in ('support.mobile_base', 'support.legged', 'support.humanoid'))
        if 'seat' in result:
            edge_record['seat'] = result['seat']
        if 'options_resolved' in result:
            edge_record['options_resolved'] = result['options_resolved']
        overrides += gravity_overrides(child_part, child.ir, instance.replace('/', '__') + '__')
        if last:
            add_overrides(stage, overrides)
        composite_path = stage
        composite = prepare(stage / 'manifest.json')
        if set(child_part.get('roles', ())) & END_EFFECTOR_ROLES:
            prefix = instance.replace('/', '__') + '__'
            merged_ee = {a for n, c in composite.ir.semantics.get('channels', {}).items()
                         if channel_kind(n, c) in END_EFFECTOR_ROLES for a in c.get('actuators', ())}
            if not any(a.startswith(prefix) for a in merged_ee):
                raise ValueError(f'edge {index} ({edge["parent"]} -> {instance}): end effector actuators were not preserved')
        if last and root_base is not None:
            published_sem = json.loads((stage / 'semantics.json').read_text(encoding='utf-8'))
            if published_sem.get('base', {}).get('kind') != root_base['kind']:
                raise ValueError(f'composition {spec["name"]}: root base drive {root_base["kind"]!r} was not preserved')
        views[instance] = (prefixed(derive(child_part, child.ir), instance.replace('/', '__') + '__'), instance.replace('/', '__') + '__')
    if not spec['edges']:
        raise ValueError('a composition needs at least one edge')
    try:
        carry = carry_poses(out, views)
    except ValueError as error:
        (out / 'manifest.json').replace(out / 'manifest.refused.json')
        raise ValueError(f'composition {spec["name"]} refused by carry pose: {error}') from error
    tree = tree_load_checks(out)
    # The last edge's seat is known only after its pack was written; composer corrections are reported, not refused.
    composed = [line for e in edges for line in edge_warnings(e)] + [f'tree load: {describe(c)}' for c in tree if c['passed'] is False]
    provenance = {**json.loads((out / 'provenance.json').read_text(encoding='utf-8')), 'edges': edges, 'composer_warnings': composed}
    atomic_json(out / 'provenance.json', {**provenance, 'tree_load': tree})
    failed = [c for c in tree if c['passed'] is False and severity(c) == 'blocking']
    if failed:
        (out / 'manifest.json').replace(out / 'manifest.refused.json')
        raise ValueError(f'composition {spec["name"]} refused by tree load: ' + refusal(failed))
    contacts = home_contact_checks(out)
    atomic_json(out / 'provenance.json', {**provenance, 'tree_load': tree, 'home_contacts': contacts})
    failed = [c for c in contacts if c['passed'] is False]
    if failed:
        (out / 'manifest.json').replace(out / 'manifest.refused.json')
        raise ValueError(f'composition {spec["name"]} refused by home contact: ' + refusal(failed))
    if 'support' in provenance:
        from ars.world.robots.parts.verification import verify
        try:
            verification = verify(out, composite, provenance, arms, repo, source_root, cache_root, physics, control_hz=control_hz)
        except Exception as error:
            verification = dict(options=physics, checks=[], passed=False, transient=True,
                                failure=f'verification: {type(error).__name__}: {error}')
        stability = [row for row in verification['checks'] if row['check'].startswith(('tipping.', 'stance_hold.'))]
        atomic_json(out / 'provenance.json', {**provenance, 'tree_load': tree, 'home_contacts': contacts,
                                              'physics_verification': verification, 'support_checks': stability})
        if not verification['passed']:
            (out / 'manifest.json').replace(out / 'manifest.refused.json')
            raise ValueError(verification['failure'])
        result.update(support_checks=stability, physics_verification=verification,
                      warnings=composed + verification.get('warnings', []), records=verification.get('records', []))
    else:
        result['warnings'] = composed
    result.update(assembly_id=assembly_id(spec), edges=edges, overrides=overrides, tree_load=tree, home_contacts=contacts, carry_pose=carry)
    from ars.world.robots.parts.index import composite_tags
    registry = json.loads((repo / 'content/robots/facets.json').read_text(encoding='utf-8'))
    atomic_json(out / 'facets.json', composite_tags(views, composite.ir, registry))
    return result
