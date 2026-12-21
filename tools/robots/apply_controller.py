"""Give a robot pack the joint controller of the real robot: `python tools/robots/apply_controller.py <pack directory>`.

`controller.json` in the pack (ars.base.contracts.robots.controller) states what the real controller does. The numbers of its
default mode replace the gains and force limit of the position servo on each joint, and `rotor_inertia`, `viscous_friction` and
`joint_friction` the armature, damping and friction loss of the joint in the pack's model.xml; a row in `simulation` comes
first. The control ranges stay. The values the model had before go to provenance.json `controller`.
`tools/robots/import_menagerie_hand.py` does the same when it builds a hand.

A pack that refers to a MuJoCo Menagerie model has no model.xml of its own: the same numbers become `overrides` in its
manifest.json, and a gripper servo gets a control range that reaches its force limit past the joint stops. For both kinds of
pack `limits.speed` and `limits.torque` become the `actuator_limits` of part.json.

A mounted robot carries a copy of the hand's model: `--controller <hand pack>/controller.json --prefix hand__` applies the
same rows to its joints `hand__<joint>`.
"""
import argparse
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

from ars.base.contracts.robots.controller import modelled, problems_of


def apply_controller(m, root, controller, prefix=''):
    """Change the MJCF tree `root`, which compiled to the model `m`. Returns the provenance record."""
    servos = {node.get('name'): node for node in root.find('actuator') if node.tag == 'position'}
    joints = {node.get('name'): node for node in root.iter('joint') if node.get('name')}
    driven = {m.joint(int(m.actuator_trnid[a][0])).name: a for a in range(m.nu)
              if m.actuator(a).name in servos and int(m.actuator_trntype[a]) == 0}
    own = [j[len(prefix):] for j in driven if j.startswith(prefix)]
    if not own:
        raise ValueError(f'controller.json: the model has no position servo on a joint named {prefix}*')
    if problems := problems_of(controller, own):
        raise ValueError('controller.json: ' + '; '.join(problems))
    values = modelled(controller, own)
    if 'ki' in values:
        raise ValueError('controller.json: this tool writes position servos, which have no integral part')
    before = {}
    for name in own:
        real = {key: format(values[key][name], '.9g') for key in values if name in values[key]}
        if not {'kp', 'kd', 'torque'} <= set(real):
            continue
        joint = prefix + name
        a, j = driven[joint], m.joint(joint).id
        servo, node, dof = servos[m.actuator(a).name], joints[joint], int(m.jnt_dofadr[j])
        before[joint] = {'kp': float(m.actuator_gainprm[a][0]), 'kd': 0. - float(m.actuator_biasprm[a][2]),
                         'torque_limit': float(m.actuator_forcerange[a][1]) if m.actuator_forcelimited[a] else None,
                         'damping': float(m.dof_damping[dof]), 'armature': float(m.dof_armature[dof])}
        limit = f"-{real['torque']} {real['torque']}"
        servo.set('kp', real['kp'])
        servo.set('kv', real['kd'])
        servo.set('forcerange', limit)
        servo.attrib.pop('dampratio', None)
        servo.attrib.pop('forcelimited', None)
        if m.jnt_actfrclimited[j]:  # the joint's own limit would still clamp the servo
            node.set('actuatorfrcrange', limit)
        for key, attribute, now in (('viscous_friction', 'damping', None), ('rotor_inertia', 'armature', None),
                                    ('joint_friction', 'frictionloss', float(m.dof_frictionloss[dof]))):
            if key in real and float(real[key]) != now:
                node.set(attribute, real[key])
                if key == 'joint_friction':
                    before[joint]['joint_friction'] = now
    return {'source': 'controller.json, which cites the source of every value; applied by tools/robots/apply_controller.py',
            'model_values_before': before}


def manifest_overrides(m, controller, overrides, grippers=()):
    """`overrides` of a manifest with the rows of `controller` in it; `m` is the model compiled with the old ones.
    `grippers` names the actuators whose control range may be extended."""
    driven = {m.joint(int(m.actuator_trnid[a][0])).name: a for a in range(m.nu) if int(m.actuator_trntype[a]) == 0}
    if problems := problems_of(controller, list(driven)):
        raise ValueError('controller.json: ' + '; '.join(problems))
    values = modelled(controller, list(driven))
    if 'ki' in values:
        raise ValueError('controller.json: this tool writes position servos, which have no integral part')
    rows = {(row['kind'], row['name'], row['field']): row for row in overrides}

    def put(kind, name, field, value, *keys):
        reason = 'controller.json: ' + '; '.join(f'{key} {values[key][joint]:g}' for key in keys)
        rows[kind, name, field] = dict(kind=kind, name=name, field=field, value=value, reason=reason)
    for joint, a in driven.items():
        own = {key: values[key][joint] for key in values if joint in values[key]}
        name = m.actuator(a).name
        if {'kp', 'kd'} <= set(own):
            put('actuator', name, 'gainprm', [float(own['kp'])] + 9 * [0.], 'kp')
            put('actuator', name, 'biasprm', [0., -float(own['kp']), -float(own['kd'])] + 7 * [0.], 'kp', 'kd')
        if 'torque' in own:
            put('actuator', name, 'forcerange', [-float(own['torque']), float(own['torque'])], 'torque')
        for key, field in (('viscous_friction', 'damping'), ('rotor_inertia', 'armature'), ('joint_friction', 'frictionloss')):
            if key in own:
                put('joint', joint, field, float(own[key]), key)
        if name in grippers and {'kp', 'torque'} <= set(own):
            past = own['torque'] / own['kp']
            low, high = (float(v) for v in m.joint(joint).range)
            put('actuator', name, 'ctrlrange', [float(f'{low - past:.8g}'), float(f'{high + past:.8g}')], 'torque', 'kp')
            rows['actuator', name, 'ctrlrange']['reason'] += '; joint range +- torque / kp, so a target past the stop squeezes with the full force'
    return list(rows.values())


PART_LEVEL = {'datasheet': 'datasheet', 'firmware': 'datasheet', 'measured': 'measured', 'derived': 'inferred', 'fitted': 'inferred',
              'estimated': 'inferred'}


def part_limits(m, controller):
    """part.json `actuator_limits` from limits.speed and limits.torque; joints without both are left out."""
    from ars.base.contracts.robots.controller import row_values
    joints = {m.joint(int(m.actuator_trnid[a][0])).name: a for a in range(m.nu) if int(m.actuator_trntype[a]) == 0}
    speed, torque = (row_values(controller, 'limits', key, list(joints)) or {} for key in ('speed', 'torque'))

    def field(key, value):
        row = controller['limits'][key]
        source = re.sub('|'.join(sorted(map(re.escape, controller['sources']), key=len, reverse=True)) or '$^',
                        lambda key: controller['sources'][key.group()]['url'], row['source'])
        note = f" ({row['note']})" if row.get('note') else ''
        return dict(value=float(value), source=source + note, level=PART_LEVEL[row['level']])
    result = {}
    for joint, a in joints.items():
        if joint in speed and joint in torque:
            slide = int(m.joint(joint).type[0]) == 2
            result[m.actuator(a).name] = dict(joint=joint, speed_unit='m/s' if slide else 'rad/s', effort_unit='N' if slide else 'N*m',
                                              max_speed=field('speed', speed[joint]), max_effort=field('torque', torque[joint]))
    return result


def write_limits(pack, m, controller):
    from ars.base.records.artifacts import atomic_json
    path = pack / 'part.json'
    if rows := part_limits(m, controller):
        part = json.loads(path.read_text(encoding='utf-8'))
        old = part.get('actuator_limits', {})
        same = lambda a, b: a['joint'] == b['joint'] and all(a[k]['value'] == b[k]['value'] for k in ('max_speed', 'max_effort'))
        part['actuator_limits'] = {**old, **{k: v for k, v in rows.items() if k not in old or not same(old[k], v)}}
        atomic_json(path, part, newline='\n')
    return len(rows)


def apply_to_manifest(pack, controller):
    """The pack of a Menagerie model: overrides in manifest.json."""
    from ars.base.records.artifacts import atomic_json
    from ars.world.robots.parts.checks import _model
    from ars.world.robots.validation import channel_kind
    path = pack / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    m, _ = _model(path, None)
    old = manifest.get('overrides', [])
    # A class with inheritrange wins over a ctrlrange override, so only ranges that can change are written.
    channels = json.loads((pack / manifest['semantics']).read_text(encoding='utf-8')).get('channels', {})
    grippers = {a for n, c in channels.items() if channel_kind(n, c) == 'gripper' for a in c['actuators']}
    if 'inheritrange' in entry_text(manifest):
        grippers &= {row['name'] for row in old if row['field'] == 'ctrlrange'}
    manifest['overrides'] = manifest_overrides(m, controller, old, grippers)
    atomic_json(path, manifest, newline='\n')
    return len(manifest['overrides'])


def entry_text(manifest):
    return (Path(__file__).resolve().parents[2] / 'third_party/mujoco_menagerie' / manifest['entry']).read_text(encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('pack', type=Path)
    parser.add_argument('--controller', type=Path, help='default: controller.json of the pack')
    parser.add_argument('--prefix', default='', help='prefix of the joints in the model')
    args = parser.parse_args()
    import mujoco
    from ars.base.records.artifacts import atomic_json
    from ars.world.assets.sources import digest
    controller = json.loads((args.controller or args.pack / 'controller.json').read_text(encoding='utf-8'))
    manifest = json.loads((args.pack / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['source'] == 'mujoco_menagerie':
        from ars.world.robots.parts.checks import _model
        rows = apply_to_manifest(args.pack, controller)
        limits = write_limits(args.pack, _model(args.pack / 'manifest.json', None)[0], controller)
        print(json.dumps({'pack': str(args.pack), 'overrides': rows, 'actuator_limits': limits}))
        return
    xml = args.pack / manifest['entry']
    tree = ET.parse(xml, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    record = apply_controller(mujoco.MjModel.from_xml_path(str(xml)), tree.getroot(), controller, args.prefix)
    xml.write_text(ET.tostring(tree.getroot(), encoding='unicode') + '\n', encoding='utf-8', newline='\n')
    limits = 0 if args.prefix else write_limits(args.pack, mujoco.MjModel.from_xml_path(str(xml)), controller)
    path = args.pack / 'provenance.json'
    provenance = json.loads(path.read_text(encoding='utf-8'))
    old = provenance.get('controller', {})
    if 'model_values_before' in old:  # a second run keeps the values of the original model
        record['model_values_before'] = old['model_values_before']
    provenance['controller'] = {**old, **record}
    if manifest['entry'] in provenance.get('files', {}):
        provenance['files'][manifest['entry']] = digest(xml)
    atomic_json(path, provenance, newline='\n')
    print(json.dumps({'pack': str(args.pack), 'joints': len(record['model_values_before']), 'actuator_limits': limits}))


if __name__ == '__main__':
    main()
