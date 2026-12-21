"""Read-only joint/actuator/equality description of articulated entities (editor articulation handles).

Everything is read from the finalized model -- joint types, frames, axes and limits from Newton, actuator
transmissions and equality constraints from the MuJoCo attributes when present -- so no asset, joint or axis
name is known here. The editor combines this static description with the published ``body_q``/``joint_q`` to
draw anchors, axes, limit ranges and the target-versus-actual error of a link drag.

Only scene objects are described. Robot instances (``execution.model_bindings``) are controlled through their
TCP/control targets and grippers, so their joints are left out: the editor shows no articulation handles for
them and ``body_drag`` refuses their links.
"""
import math

SCHEMA = 'ars.articulation.v1'
# Newton stores an unlimited coordinate as +-1e10.
UNLIMITED = 1e9
MOVING = ('PRISMATIC', 'REVOLUTE', 'BALL', 'D6')


def _rows(native, prefix, names):
    """Optional MuJoCo attribute arrays as numpy, keyed by the short name."""
    out = {}
    for name in names:
        value = getattr(native, prefix + name, None) if native is not None else None
        if value is not None and hasattr(value, 'numpy'):
            out[name] = value.numpy()
    return out


def _label(values, index):
    try:
        return str(values[index]) if values is not None and index < len(values) else ''
    except Exception:
        return ''


def _enum(enum, value):
    try:
        return enum(int(value)).name
    except Exception:
        return str(int(value))


def _limit(value):
    value = float(value)
    return None if not math.isfinite(value) or abs(value) >= UNLIMITED else value


def _owners(execution):
    """Body index -> entity for every label-prefixed instance (robots from MJCF and passive objects)."""
    model = execution.model
    instances = [(binding.instance, 'robot') for binding in execution.model_bindings]
    instances += [(o.name, 'object') for o in execution.config.objects]
    owners = {}
    for instance, kind in instances:
        for index, label in enumerate(model.body_label):
            if str(label).startswith(instance + '/'):
                owners[index] = (instance, kind)
    return owners


def describe_articulations(execution):
    """The articulated entities of a single-world execution as plain JSON data."""
    import newton
    if hasattr(execution, 'layout'):
        raise ValueError('articulation description supports single-world scenes')
    model = execution.model
    result = {'schema': SCHEMA, 'units': {'length': 'm', 'angle': 'rad', 'quaternion': 'xyzw'},
              'drag': {'supported': getattr(execution, '_body_drag', None) is not None and not execution.checkpoints_enabled,
                       'reason': '' if not execution.checkpoints_enabled else 'body drag is not available with scene checkpoints'},
              'entities': []}
    if not model.joint_count:
        return result
    owners = _owners(execution)
    jtype = model.joint_type.numpy(); parent = model.joint_parent.numpy(); child = model.joint_child.numpy()
    x_p = model.joint_X_p.numpy(); x_c = model.joint_X_c.numpy(); axis = model.joint_axis.numpy()
    q_start = model.joint_q_start.numpy(); qd_start = model.joint_qd_start.numpy(); dof_dim = model.joint_dof_dim.numpy()
    lower = model.joint_limit_lower.numpy(); upper = model.joint_limit_upper.numpy()
    extra = {name: getattr(model, 'joint_' + name).numpy() for name in ('armature', 'friction', 'target_ke', 'target_kd', 'limit_ke', 'limit_kd')
             if getattr(model, 'joint_' + name, None) is not None}
    mass = model.body_mass.numpy(); labels = [str(label) for label in model.body_label]
    joint_labels = list(getattr(model, 'joint_label', []) or [])
    native = getattr(model, 'mujoco', None)
    passive = _rows(native, 'dof_', ('passive_stiffness', 'springref', 'damping', 'frictionloss'))
    actuator = _rows(native, 'actuator_', ('trntype', 'trnid', 'gear', 'ctrlrange', 'ctrllimited', 'gainprm', 'biasprm'))
    tendon = _rows(native, 'tendon_', ('joint_adr', 'joint_num')) if native is not None and hasattr(native, 'tendon_joint') else {}
    tendon_joint = native.tendon_joint.numpy() if tendon else None
    tendon_coef = native.tendon_coef.numpy() if tendon else None
    equality = _rows(native, 'equality_constraint_', ('type', 'objtype', 'enabled', 'joint1', 'joint2', 'body1', 'body2', 'anchor', 'relpose', 'polycoef', 'torquescale'))
    try:
        import mujoco
        eq_type, obj_type = mujoco.mjtEq, mujoco.mjtObj
    except Exception:
        eq_type = obj_type = None

    inbound = {int(c): j for j, c in enumerate(child)}
    children = {}
    for j in range(model.joint_count):
        children.setdefault(int(parent[j]), []).append(int(child[j]))

    def subtree(index):
        total, stack = 0.0, [index]
        while stack:
            body = stack.pop()
            total += float(mass[body])
            stack.extend(children.get(body, ()))
        return total

    def movable(index):
        seen = set()
        while index >= 0 and index not in seen:
            seen.add(index)
            joint = inbound.get(index)
            if joint is None:
                return False
            if int(jtype[joint]) != int(newton.JointType.FIXED):
                return True
            index = int(parent[joint])
        return False

    dof_joint = {}
    for j in range(model.joint_count):
        for k in range(int(dof_dim[j][0]) + int(dof_dim[j][1])):
            dof_joint[int(qd_start[j]) + k] = j

    entities = {}
    for index, (instance, kind) in owners.items():
        if kind != 'object':
            continue  # robots: TCP/control targets only
        entities.setdefault(instance, dict(entity_id=instance, kind=kind, bodies=[], joints=[], actuators=[], equalities=[]))
    for instance, entity in entities.items():
        mine = sorted(i for i, owner in owners.items() if owner[0] == instance)
        for index in mine:
            joint = inbound.get(index)
            entity['bodies'].append(dict(index=index, label=labels[index], link_id=labels[index][len(instance)+1:],
                parent=int(parent[joint]) if joint is not None else -1, joint=joint, mass=float(mass[index]),
                subtree_mass=subtree(index), movable=movable(index)))
        for j in sorted(inbound[i] for i in mine if i in inbound):
            name = _enum(newton.JointType, jtype[j])
            linear, angular = int(dof_dim[j][0]), int(dof_dim[j][1])
            dofs = []
            for k in range(linear + angular):
                d = int(qd_start[j]) + k
                row = dict(index=d, kind='linear' if k < linear else 'angular', axis=[float(v) for v in axis[d]],
                           lower=_limit(lower[d]), upper=_limit(upper[d]))
                row.update({key: float(values[d]) for key, values in extra.items()})
                row.update({key: float(values[d]) for key, values in passive.items() if d < len(values)})
                dofs.append(row)
            entity['joints'].append(dict(index=j, label=_label(joint_labels, j), type=name, parent=int(parent[j]), child=int(child[j]),
                X_p=[float(v) for v in x_p[j]], X_c=[float(v) for v in x_c[j]], q_start=int(q_start[j]), qd_start=int(qd_start[j]),
                q_count=int(q_start[j+1] - q_start[j]) if j + 1 < len(q_start) else int(model.joint_coord_count - q_start[j]), dofs=dofs))
        joints = {row['index'] for row in entity['joints']}
        bodies = set(mine)
        if 'trntype' in actuator:
            act_labels = list(getattr(native, 'actuator_label', []) or [])
            for i, kind in enumerate(actuator['trntype']):
                target = int(actuator['trnid'][i][0]); members = []
                if int(kind) == 0 and target in dof_joint:
                    members = [dict(joint=dof_joint[target], dof=target, coef=float(actuator['gear'][i][0]))]
                elif int(kind) == 2 and tendon_joint is not None and 0 <= target < len(tendon['joint_adr']):
                    adr, count = int(tendon['joint_adr'][target]), int(tendon['joint_num'][target])
                    members = [dict(joint=int(tendon_joint[k]), dof=int(qd_start[int(tendon_joint[k])]), coef=float(tendon_coef[k])) for k in range(adr, adr+count)]
                if members and any(m['joint'] in joints for m in members):
                    entity['actuators'].append(dict(index=i, label=_label(act_labels, i), transmission='joint' if int(kind) == 0 else 'tendon', members=members,
                        ctrlrange=[float(v) for v in actuator['ctrlrange'][i]] if 'ctrlrange' in actuator else None,
                        gain=[float(v) for v in actuator['gainprm'][i][:3]] if 'gainprm' in actuator else None,
                        bias=[float(v) for v in actuator['biasprm'][i][:3]] if 'biasprm' in actuator else None))
        if 'type' in equality:
            eq_labels = list(getattr(native, 'equality_constraint_label', []) or [])
            for i in range(len(equality['type'])):
                ends = {key: int(equality[key][i]) for key in ('joint1', 'joint2', 'body1', 'body2') if key in equality}
                if not (ends.get('joint1', -1) in joints or ends.get('joint2', -1) in joints or ends.get('body1', -1) in bodies or ends.get('body2', -1) in bodies):
                    continue
                row = dict(index=i, label=_label(eq_labels, i), type=_enum(eq_type, equality['type'][i]) if eq_type else str(int(equality['type'][i])),
                           object=_enum(obj_type, equality['objtype'][i]) if obj_type and 'objtype' in equality else None,
                           enabled=bool(equality['enabled'][i]) if 'enabled' in equality else True, **ends)
                for key in ('anchor', 'relpose', 'polycoef'):
                    if key in equality:row[key] = [float(v) for v in equality[key][i]]
                entity['equalities'].append(row)
    for entity in entities.values():
        if entity['kind'] == 'object' and any(j['type'] in MOVING for j in entity['joints']):
            result['entities'].append(entity)
    result['entities'].sort(key=lambda e: e['entity_id'])
    return result
