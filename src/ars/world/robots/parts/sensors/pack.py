"""Write a sensor part as a 0-DoF local robot pack (`content/robots/sensors/<id>/`).

Layout: `manifest.json` (local_robot), `semantics.json` (`{"home": "home"}`), `provenance.json`, `part.json`
(`ars.robot-part.v1`, one `accepts mech.sensor_mount` port at the model root), `sensor.json` (`ars.sensor-spec.v1`),
`README.md` (the pack card every robot pack carries) and `<id>/model.xml` + `<id>/meshes/`. One body, origin = mount
frame: a visual mesh (group 2, no contacts) and convex collision hulls (group 3, contacts on), the `mount` site and one
`optical_<stream>` site per stream.
Inertia is explicit (mass from the spec, centre of mass and tensor from the caller); geoms carry no density.
"""
from pathlib import Path
import json
import shutil
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import atomic_json
from ars.base.contracts.robots.parts import validate_part
from ars.base.contracts.robots.sensor import validate_sensor_spec
from ars.world.robots.library.authoring import numbers, publish, quaternion

VISUAL_GROUP, COLLISION_GROUP = 2, 3


def model_root(spec, *, visual, hulls, inertial, rgba=(0.12, 0.12, 0.13, 1.)):
    """MJCF root for one sensor body; `visual`/`hulls` are file names under `meshes/`."""
    root = ET.Element('mujoco', model=spec['id'])
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', autolimits='true')
    asset = ET.SubElement(root, 'asset')
    if visual is not None:
        ET.SubElement(asset, 'mesh', name='visual', file=visual)
    for index, hull in enumerate(hulls):
        ET.SubElement(asset, 'mesh', name=f'collision_{index:04d}', file=hull)
    world = ET.SubElement(root, 'worldbody')
    body = ET.SubElement(world, 'body', name='sensor')
    ET.SubElement(body, 'inertial', pos=numbers(inertial['pos']), mass=format(float(inertial['mass']), '.17g'),
                  fullinertia=numbers(inertial['fullinertia']))
    if visual is not None:
        ET.SubElement(body, 'geom', name='visual', type='mesh', mesh='visual', group=str(VISUAL_GROUP), contype='0',
                      conaffinity='0', density='0', rgba=numbers(rgba))
    for index in range(len(hulls)):
        ET.SubElement(body, 'geom', name=f'collision_{index:04d}', type='mesh', mesh=f'collision_{index:04d}',
                      group=str(COLLISION_GROUP), density='0', rgba='0.5 0.5 0.5 0')
    ET.SubElement(body, 'site', name='mount', pos='0 0 0', size='0.002')
    for name, stream in spec['streams'].items():
        frame = stream['frame']['value']
        ET.SubElement(body, 'site', name=stream['site'], pos=numbers(frame['position']), quat=quaternion(frame['quaternion']),
                      size='0.002')
    keyframe = ET.SubElement(root, 'keyframe')
    ET.SubElement(keyframe, 'key', name='home')
    return root


def write_sensor_pack(out, spec, *, visual, hulls, inertial, provenance, part, rgba=(0.12, 0.12, 0.13, 1.)):
    """Copy meshes, publish the pack and write `part.json` + `sensor.json`. Returns the publish record."""
    validate_sensor_spec(spec)
    validate_part(part)
    out = Path(out)
    name = spec['id']
    meshes = out / name / 'meshes'
    if meshes.exists():
        raise ValueError(f'{meshes} exists; sensor packs are written once into an empty directory')
    meshes.mkdir(parents=True)
    names = []
    for index, source in enumerate(hulls):
        target = f'collision_{index:04d}{Path(source).suffix.lower()}'
        shutil.copyfile(source, meshes / target)
        names.append(target)
    visual_name = None
    if visual is not None:
        visual_name = 'visual' + Path(visual).suffix.lower()
        shutil.copyfile(visual, meshes / visual_name)
    root = model_root(spec, visual=visual_name, hulls=names, inertial=inertial, rgba=rgba)
    record = publish(out, name, root, {'home': 'home'}, provenance, newline='\n')
    atomic_json(out / 'part.json', part, newline='\n')
    atomic_json(out / 'sensor.json', spec, newline='\n')
    card = (f'# {name}\n\nThe model entry is `{name}/model.xml` (local_robot).\n\n'
            '[Manifest](manifest.json) · [Semantics](semantics.json) · [Origin](provenance.json)\n')
    (out / 'README.md').write_bytes(card.encode('utf-8'))
    return record


def read_sensor_spec(pack):
    return validate_sensor_spec(json.loads((Path(pack) / 'sensor.json').read_text(encoding='utf-8')))
