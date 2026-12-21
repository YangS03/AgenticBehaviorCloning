"""Prepare-time virtual base: a floating or mobile root driven along a recorded base pose by position servos.

``semantics.base.kind`` (validated in ``validation.validate_base``):
- ``fixed``: a root freejoint is removed, so the root is welded at the instance pose.
- ``planar3`` / ``floating6``: also inserts a body chain above the root with joints ``ars_base_x``, ``ars_base_y``,
  [``ars_base_z``] (slides along the instance x/y/z axes) and ``ars_base_yaw``, [``ars_base_pitch``, ``ars_base_roll``]
  (hinges about z, y', x'': R = Rz(yaw) Ry(pitch) Rx(roll), ZYX). The chain starts at the authored root position, so
  q = 0 is the authored root pose at the instance pose. Virtual bodies carry VIRTUAL_MASS kg and VIRTUAL_INERTIA kg m^2
  (MuJoCo needs positive mass on moving bodies; both are negligible beside a robot).

Each virtual joint gets one position servo (general: fixed gain, affine bias): kp = M_ii (2 pi f)^2, kv = 2 M_ii (2 pi f),
a critically damped second-order tracker with natural frequency f = ``servo.bandwidth_hz.value``. M_ii is the joint-space
inertia of that joint at the home keyframe (the carried mass for slides, the carried inertia about the axis for hinges).
The z servo adds the carried weight M_zz |g| as constant feedforward (bias0), so it holds height without a steady-state
error. Forces are unbounded: the base is kinematically servoed along the recorded pose, and balance is not validated.
Keyframes keep every other joint's authored values; a removed freejoint's key pose is dropped (the instance pose places
the root) and virtual joints and their servo targets start at 0.
"""
import math
import xml.etree.ElementTree as ET

VIRTUAL_MASS, VIRTUAL_INERTIA = 1e-3, 1e-6
PREFIX = 'ars_base_'
AXES = {'x': ('slide', '1 0 0'), 'y': ('slide', '0 1 0'), 'z': ('slide', '0 0 1'),
        'yaw': ('hinge', '0 0 1'), 'pitch': ('hinge', '0 1 0'), 'roll': ('hinge', '1 0 0')}
JOINTS = {'fixed': (), 'physics': (), 'planar3': ('x', 'y', 'yaw'), 'dynamic_planar': ('x', 'y', 'yaw'),
          'floating6': ('x', 'y', 'z', 'yaw', 'pitch', 'roll')}


def joint_names(kind):
    return [PREFIX + axis for axis in JOINTS[kind]]


def _number(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def _spec(authored, directory):
    import mujoco
    spec = mujoco.MjSpec.from_string(ET.tostring(authored, encoding='unicode'))
    spec.modelfiledir = directory
    return spec


def _slices(model):
    """name -> (qpos start, qpos size, dof start, dof size) per joint."""
    import mujoco
    sizes = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}
    return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): (int(model.jnt_qposadr[j]), sizes[int(model.jnt_type[j])][0],
            int(model.jnt_dofadr[j]), sizes[int(model.jnt_type[j])][1]) for j in range(model.njnt)}


def rewrite(spec, authored, semantics):
    """Apply semantics.base to the in-memory authored document; return the spec rebuilt from it, the semantics with
    the generated ``base`` channel and joint group, and the servo values {joint: carried, kp, kv, feedforward}."""
    import mujoco
    import numpy as np
    from ars.world.robots.validation import validate_base
    base = semantics['base']
    validate_base(base)
    if base['kind'] == 'physics':
        roots = authored.findall('worldbody/body')
        if len(roots) != 1 or not any(j.tag == 'freejoint' or (j.tag == 'joint' and j.get('type') == 'free') for j in roots[0]):
            raise ValueError('physics base requires one free chassis root')
        return spec, semantics, {}
    dynamic = base['kind'] == 'dynamic_planar'
    names = joint_names(base['kind'])
    if any(e.get('name', '').startswith(PREFIX) for e in authored.iter()):raise ValueError('reserved virtual base name ' + PREFIX + '*')
    if names and ('base' in semantics.get('channels', {}) or 'base' in semantics.get('joint_groups', {})):
        raise ValueError('channel/joint group "base" is reserved for the virtual base')
    old = spec.compile()
    world = authored.find('worldbody')
    roots = [node for node in world if node.tag == 'body']
    if len(roots) != 1:raise ValueError('virtual base requires exactly one root body in worldbody')
    root = roots[0]
    for node in [n for n in root if n.tag == 'freejoint' or (n.tag == 'joint' and n.get('type') == 'free')]:root.remove(node)
    if names:
        position = root.get('pos', '0 0 0')
        root.set('pos', '0 0 0')
        index = list(world).index(root)
        world.remove(root)
        parent = world
        for i, name in enumerate(names):
            body = ET.Element('body', name=name + '_link', pos=position if i == 0 else '0 0 0')
            ET.SubElement(body, 'inertial', pos='0 0 0', mass=repr(VIRTUAL_MASS), diaginertia=_number([VIRTUAL_INERTIA] * 3))
            kind_, axis = AXES[name[len(PREFIX):]]
            # Explicit values so no default class adds limits, damping, armature, friction or springs.
            ET.SubElement(body, 'joint', name=name, type=kind_, axis=axis, pos='0 0 0', limited='false', damping='0', armature='0',
                          frictionloss='0', stiffness='0', ref='0', springref='0', actuatorfrclimited='false')
            if parent is world:world.insert(index, body)
            else:parent.append(body)
            parent = body
        parent.append(root)
        actuators = authored.find('actuator')
        if actuators is None:actuators = ET.SubElement(authored, 'actuator')
        for name in names:
            if dynamic:
                limit = base['actuator_limits']['torque_Nm' if name == PREFIX + 'yaw' else 'force_N']['value']
                bounds = _number([-limit, limit])
                ET.SubElement(actuators, 'motor', name=name, joint=name, gear='1', ctrllimited='true',
                              ctrlrange=bounds, forcelimited='true', forcerange=bounds)
                continue
            ET.SubElement(actuators, 'general', name=name, joint=name, dyntype='none', gaintype='fixed', biastype='affine',
                          gear='1 0 0 0 0 0', ctrllimited='false', forcelimited='false', actlimited='false', gainprm='1', biasprm='0 -1 0')
    # Keyframes by joint/actuator name; the new compiled defaults fill everything else.
    keys = authored.find('keyframe')
    nodes = [] if keys is None else [k for k in keys if k.tag == 'key']
    stored = {}
    for i in range(old.nkey):
        stored[mujoco.mj_id2name(old, mujoco.mjtObj.mjOBJ_KEY, i)] = (old.key_qpos[i].copy(), old.key_qvel[i].copy(), old.key_ctrl[i].copy())
    for node in nodes:
        for field in ('qpos', 'qvel', 'ctrl'):node.attrib.pop(field, None)
    model = _spec(authored, spec.modelfiledir).compile()
    if any(int(t) == mujoco.mjtJoint.mjJNT_FREE for t in model.jnt_type):raise ValueError('virtual base: a free joint remains')
    before, after = _slices(old), _slices(model)
    controls = {mujoco.mj_id2name(old, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a for a in range(old.nu)}
    for node in nodes:
        qpos, qvel, ctrl = stored[node.get('name')]
        new_qpos, new_qvel, new_ctrl = model.qpos0.copy(), np.zeros(model.nv), np.zeros(model.nu)
        for name, (q, nq, d, nd) in after.items():
            if name in before:
                q0, _, d0, _ = before[name]
                new_qpos[q:q+nq], new_qvel[d:d+nd] = qpos[q0:q0+nq], qvel[d0:d0+nd]
        for a in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            if name in controls:new_ctrl[a] = ctrl[controls[name]]
        node.set('qpos', _number(new_qpos)); node.set('qvel', _number(new_qvel)); node.set('ctrl', _number(new_ctrl))
    servos = {}
    if names and not dynamic:
        model = _spec(authored, spec.modelfiledir).compile()
        data = mujoco.MjData(model)
        home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, semantics.get('home', ''))
        if home >= 0:mujoco.mj_resetDataKeyframe(model, data, home)
        mujoco.mj_forward(model, data)
        omega = 2 * math.pi * float(base['servo']['bandwidth_hz']['value'])
        for name in names:
            dof = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            unit, column = np.zeros(model.nv), np.zeros(model.nv)
            unit[dof] = 1.
            mujoco.mj_mulM(model, data, column, unit)
            carried = float(column[dof])
            kp, kv = carried * omega ** 2, 2 * carried * omega
            weight = carried * -float(model.opt.gravity[2]) if name == PREFIX + 'z' else 0.
            servos[name] = dict(carried=carried, kp=kp, kv=kv, feedforward=weight)
            node = next(n for n in authored.find('actuator') if n.get('name') == name)
            node.set('gainprm', _number([kp])); node.set('biasprm', _number([weight, -kp, -kv]))
    semantics = dict(semantics)
    if names:
        if dynamic:
            meaning = 'Planar force along instance x/y (N) and torque about z (Nm).'
        else:
            band = base['servo']['bandwidth_hz']
            meaning = ('Virtual base pose targets x, y' + (', z' if len(names) == 6 else '') + ' (m, instance axes) and yaw'
                       + (', pitch, roll' if len(names) == 6 else '') + ' (rad, ZYX) relative to the instance pose; position servos at '
                       + f"{band['value']:g} Hz ({band['source']}); the base is kinematically servoed, balance not validated.")
        semantics['channels'] = {**semantics.get('channels', {}), 'base': dict(kind='base', actuators=names, meaning=meaning)}
        semantics['joint_groups'] = {**semantics.get('joint_groups', {}), 'base': names}
    return _spec(authored, spec.modelfiledir), semantics, servos
