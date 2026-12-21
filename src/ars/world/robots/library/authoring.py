"""Local robot pack publication and URDF conversion."""
from pathlib import Path
import json
import os
import shutil
import tarfile
import zipfile
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import atomic_json
from ars.world.assets.sources import contained, digest
from ars.base.contracts.world_frame import WXYZ_FROM_XYZW
from ars.world.robots.importers.mjcf import parse
from ars.base.contracts.robots.packages import PackageIndex, package_reference
from ars.world.robots.validation import validate_semantics


def numbers(values):
    return ' '.join(format(float(x), '.17g') for x in values)


def quaternion(xyzw):
    return numbers([xyzw[i] for i in WXYZ_FROM_XYZW])


def publish_semantics(out, manifest, semantics, *, newline=os.linesep):
    atomic_json(out / manifest['semantics'], semantics, newline=newline)
    manifest['semantics_sha256'] = digest(out / manifest['semantics'])
    manifest.setdefault('overrides', [])
    atomic_json(out / 'manifest.json', manifest, newline=newline)


def publish(out, name, root, semantics, provenance, *, newline=os.linesep):
    out = Path(out).resolve()
    model_dir = out / name
    model_dir.mkdir(parents=True, exist_ok=True)
    xml = model_dir / 'model.xml'
    xml.write_text(ET.tostring(root, encoding='unicode'), encoding='utf-8', newline=newline)
    ir = parse(xml, {}, semantics)
    validate_semantics(ir)
    manifest = {'schema_version': 2, 'id': name, 'source': 'local_robot', 'entry': name + '/model.xml',
                'semantics': 'semantics.json'}
    publish_semantics(out, manifest, semantics, newline=newline)
    provenance['files'] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(model_dir.rglob('*')) if p.is_file()}
    atomic_json(out / 'provenance.json', provenance, newline=newline)
    return {'tags': ['structure'], 'manifest': str(out / 'manifest.json'), 'source_root': str(out),
            'provenance': str(out / 'provenance.json'), 'contract': 'PASS'}


def import_urdf(source, out, *, name, entry=None, source_url=None, gains=None):
    from scipy.spatial.transform import Rotation
    import numpy as np
    source, out = Path(source).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    original = out / 'original'
    download = None
    if source.is_dir():
        shutil.copytree(source, original)
    elif source.suffix == '.urdf':
        shutil.copytree(source.parent, original)
        entry = source.name
    else:
        download = {'url': source_url, 'sha256': digest(source)}
        original.mkdir()
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as archive:
                for item in archive.infolist(): contained(original, item.filename)
                archive.extractall(original)
        else:
            with tarfile.open(source) as archive: archive.extractall(original, filter='data')
    urdfs = sorted(original.rglob('*.urdf'))
    if entry is None and len(urdfs) != 1: raise ValueError('select the URDF with --entry')
    urdf = contained(original, entry) if entry else urdfs[0]
    # A pack's own provenance (when the source is a pack folder) maps upstream paths to content-addressed copies.
    recorded = {}
    for record in original.glob('provenance.json'):
        data = json.loads(record.read_text(encoding='utf-8'))
        recorded = {**(data.get('original_files') or {}),
                    **{row['path']: row['sha256'] for row in data.get('upstream_files') or [] if {'path', 'sha256'} <= set(row)}}
    packages = PackageIndex(original, recorded)
    gains = json.loads(Path(gains).read_text(encoding='utf-8')) if gains is not None else None
    robot = ET.parse(urdf).getroot()
    root = ET.Element('mujoco', model=name)
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true', fusestatic='false')
    asset = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    actuator = ET.SubElement(root, 'actuator')
    equality = ET.SubElement(root, 'equality')
    folder = out / name
    (folder / 'meshes').mkdir(parents=True)
    links = {node.get('name'): node for node in robot.findall('link')}
    joints = robot.findall('joint')
    children = {node.find('child').get('link'): node for node in joints}
    materials = {node.get('name'): node.find('color').get('rgba') for node in robot.findall('material') if node.find('color') is not None}
    active = []
    def origin(node):
        frame = node.find('origin')
        if frame is None: return {}
        result = {'pos': frame.get('xyz', '0 0 0')}
        if 'rpy' in frame.attrib:
            result['quat'] = quaternion(Rotation.from_euler('xyz', list(map(float, frame.get('rpy').split()))).as_quat())
        return result
    def mesh_path(ref):
        """The file MuJoCo loads for a URDF mesh reference: the mesh itself or the converted STL beside a COLLADA file."""
        if package_reference(ref):
            path = packages.resolve(ref)
        elif ref.startswith('file:///') and not Path(ref[7:]).resolve().is_relative_to(original):
            # an absolute path of the machine that generated the URDF: its longest trailing part found in this tree
            path = packages.resolve('package://host-path/' + ref[8:])
        else:
            path = (urdf.parent / ref).resolve()
            path = contained(original, path.relative_to(original).as_posix())
        if path.suffix.lower() == '.dae':
            converted = path.with_name(path.name + '.stl')
            if not converted.is_file():
                raise ValueError(f'{path.name}: MuJoCo cannot read COLLADA; run tools/robots/convert_dae.py on it '
                                 f'(expects {converted.name} next to it)')
            return converted
        return path
    def copy_asset(path):
        target = folder / 'meshes' / ('mesh_' + digest(path) + path.suffix.lower())
        if not target.exists():
            shutil.copyfile(path, target)
        return 'meshes/' + target.name

    def add_dae_visuals(body, attrs, parts, scale):
        for index, part in enumerate(json.loads(parts.read_text(encoding='utf-8'))):
            name = attrs['name'] + f'_part{index}'
            path = contained(parts.parent, part['file'])
            ET.SubElement(asset, 'mesh', name=name, file=copy_asset(path), scale=scale, inertia='shell')
            surface = {key: str(part[key]) for key in ('roughness', 'metallic') if key in part}
            if 'rgb' in part:
                surface['rgba'] = numbers([*part['rgb'], part.get('alpha', 1)])
            if 'texture' in part:
                texture = contained(parts.parent, part['texture'])
                ET.SubElement(asset, 'texture', name=name, type='2d', file=copy_asset(texture))
                surface['texture'] = name
            geom = dict(attrs, name=name if index else attrs['name'], type='mesh', mesh=name)
            if surface:
                ET.SubElement(asset, 'material', name=name, **surface)
                geom['material'] = name
                geom.pop('rgba', None)
            ET.SubElement(body, 'geom', **geom)

    def link_body(link_name, parent):
        link = links[link_name]
        joint = children.get(link_name)
        body = ET.SubElement(parent, 'body', name=('urdf_world' if link_name == 'world' else link_name), **(origin(joint) if joint is not None else {}))
        if joint is not None and joint.get('type') != 'fixed':
            kind = joint.get('type')
            if kind not in {'revolute', 'continuous', 'prismatic'}: raise ValueError('unsupported URDF joint: ' + kind)
            attrs = {'name': joint.get('name'), 'type': 'slide' if kind == 'prismatic' else 'hinge',
                     'axis': joint.find('axis').get('xyz') if joint.find('axis') is not None else '1 0 0'}
            limit = joint.find('limit')
            if kind != 'continuous': attrs['range'] = limit.get('lower') + ' ' + limit.get('upper')
            else: attrs['limited'] = 'false'
            dynamics = joint.find('dynamics')
            if dynamics is not None:
                for src, dest in [('damping', 'damping'), ('friction', 'frictionloss')]:
                    if src in dynamics.attrib: attrs[dest] = dynamics.get(src)
            ET.SubElement(body, 'joint', **attrs)
            mimic = joint.find('mimic')
            if mimic is not None:
                ET.SubElement(equality, 'joint', joint1=joint.get('name'), joint2=mimic.get('joint'),
                              polycoef=f"{mimic.get('offset', '0')} {mimic.get('multiplier', '1')} 0 0 0")
            else:
                attrs = {'name': joint.get('name') + '_motor', 'joint': joint.get('name')}
                if gains is not None:
                    profile = gains[joint.get('name')]
                    attrs.update(kp=str(profile['kp']), kv=str(profile['kv']))
                    if kind != 'continuous': attrs['ctrlrange'] = limit.get('lower') + ' ' + limit.get('upper')
                    effort = limit.get('effort')
                    attrs['forcerange'] = '-' + effort + ' ' + effort
                    ET.SubElement(actuator, 'position', **attrs)
                else:
                    if limit is not None and float(limit.get('effort', 0)) > 0:
                        effort = limit.get('effort')
                        attrs.update(ctrllimited='true', ctrlrange='-' + effort + ' ' + effort)
                    ET.SubElement(actuator, 'motor', **attrs)
                active.append(joint.get('name'))
        inertial = link.find('inertial')
        if inertial is not None:
            tensor = inertial.find('inertia')
            values = [tensor.get(k) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
            attrs = origin(inertial)
            if 'quat' in attrs:
                q = list(map(float, attrs.pop('quat').split()))
                rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                xx, yy, zz, xy, xz, yz = map(float, values)
                matrix = rotation @ np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]]) @ rotation.T
                values = [matrix[0,0],matrix[1,1],matrix[2,2],matrix[0,1],matrix[0,2],matrix[1,2]]
            ET.SubElement(body, 'inertial', mass=inertial.find('mass').get('value'),
                          fullinertia=' '.join(map(str, values)), **({'pos':'0 0 0'} | attrs))
        elif joint is not None and joint.get('type') != 'fixed':
            # URDF allows a massless link that only carries a (mimicked) driver joint; MuJoCo needs a positive mass
            ET.SubElement(body, 'inertial', mass='0.001', diaginertia='1e-08 1e-08 1e-08', pos='0 0 0')
        for kind in ('visual', 'collision'):
            for index, node in enumerate(link.findall(kind)):
                attrs = {'name': f'{link_name}_{kind}_{index}', **origin(node)}
                if kind == 'visual': attrs.update(contype='0', conaffinity='0', group='1', density='0')
                else: attrs['group'] = '3'
                material = node.find('material')
                if material is not None:
                    color = material.find('color')
                    rgba = color.get('rgba') if color is not None else materials.get(material.get('name'))
                    if rgba is not None:
                        attrs['rgba'] = rgba
                shape = list(node.find('geometry'))[0]
                if shape.tag == 'mesh':
                    path = mesh_path(shape.get('filename'))
                    scale = shape.get('scale', '1 1 1')
                    if kind == 'visual' and path.name.lower().endswith('.dae.stl'):
                        parts = path.with_suffix('.parts.json')
                        if not parts.is_file():
                            raise ValueError(f'run tools/robots/convert_dae.py to generate {parts.name} for this visual')
                        add_dae_visuals(body, attrs, parts, scale)
                        continue
                    asset_name = attrs['name'] + '_mesh'
                    ET.SubElement(asset, 'mesh', name=asset_name, file=copy_asset(path), scale=scale)
                    attrs.update(type='mesh', mesh=asset_name)
                elif shape.tag == 'box': attrs.update(type='box', size=numbers(float(x)/2 for x in shape.get('size').split()))
                elif shape.tag == 'cylinder': attrs.update(type='cylinder', size=shape.get('radius') + ' ' + format(float(shape.get('length'))/2, '.17g'))
                elif shape.tag == 'sphere': attrs.update(type='sphere', size=shape.get('radius'))
                else: raise ValueError('unsupported URDF geometry: ' + shape.tag)
                ET.SubElement(body, 'geom', **attrs)
        for child in joints:
            if child.find('parent').get('link') == link_name: link_body(child.find('child').get('link'), body)
    for link in links:
        if link not in children: link_body(link, world)
    ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='home')
    semantics = {'home': 'home', 'joint_groups': {'arm': active},
                 'channels': {j: {'actuators':[j + '_motor'], 'meaning':('joint position in URDF SI units; ctrl equals joint position; ' + gains[j]['source']) if gains is not None else 'joint effort'} for j in active}}
    provenance = {'schema':'ars.robot-provenance.v1', 'source_url': source_url, 'download':download,
                  'original_files':{p.relative_to(original).as_posix():digest(p) for p in sorted(original.rglob('*')) if p.is_file()},
                  'conversion': 'URDF SI values retained; motor channels use URDF effort limits; no position gains inferred'}
    if gains is not None:
        provenance['gains'] = gains
        provenance['conversion'] = 'URDF SI values retained; supplied position gains, joint control ranges and effort force limits'
    return publish(out, name, root, semantics, provenance)
