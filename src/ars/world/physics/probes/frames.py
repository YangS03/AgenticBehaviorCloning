"""The model's coordinate frames for the worker's `frame_tree` read (ars.app.runtime.observe.frames adds the cameras).

Everything comes from the compiled Newton model and the scene configuration, whatever solver steps it: body labels and
the joint tree (joint_parent / joint_child, joint type and label), shapes (a site is a shape with ShapeFlags.SITE;
shape_body / shape_transform), the robot bindings (fixed mount pose or base body, TCP sites) and the declared statics.
Attached frames are given body-local; `reference_body_q` is the reset pose (forward kinematics at the model's joint
coordinates, as Execution's initial state). Metres, xyzw quaternions (ars.base.contracts.world_frame)."""
import newton

from ars.base.contracts.physics.threads import is_thread_part


def _name(enum, value):
    try:
        return enum(int(value)).name.lower()
    except ValueError:
        return str(int(value))


def _tcps(binding):
    """site name -> TCP frame names of one robot binding."""
    semantics = binding.semantics or {}
    frames = dict(semantics.get('tcp_frames') or {})
    if 'tcp' in semantics and 'default' not in frames:
        frames['default'] = semantics['tcp']
    out = {}
    for name, frame in frames.items():
        site = (frame or {}).get('site')
        if site in binding.sites:
            out.setdefault(site, []).append(name)
    return out


def model_frames(execution, geoms=False):
    """{bodies, robots, attached, reference_body_q} of a single-world execution: plain JSON data."""
    if hasattr(execution, 'layout'):
        raise ValueError('the frame tree supports single-world scenes')
    model = execution.model
    labels = [str(label) for label in model.body_label]
    joint_labels = [str(label) for label in getattr(model, 'joint_label', []) or []]
    inbound = {}
    if model.joint_count:
        jtype, parent, child = model.joint_type.numpy(), model.joint_parent.numpy(), model.joint_child.numpy()
        for j in range(model.joint_count):
            inbound[int(child[j])] = (int(parent[j]), j, _name(newton.JointType, jtype[j]))
    bodies = []
    for index, label in enumerate(labels):
        parent, j, kind = inbound.get(index, (-1, None, None))
        bodies.append(dict(label=label, parent=parent, joint=None if j is None else dict(
            label=joint_labels[j] if j < len(joint_labels) else '', type=kind)))
    robots, tcps = [], {}
    for binding in execution.model_bindings:
        if binding.world_id != 0:
            continue
        robots.append(dict(instance=binding.instance, base_body=binding.base_body, mount_pose=[float(v) for v in binding.mount_pose]))
        for site, names in _tcps(binding).items():
            tcps[binding.sites[site]] = names
    attached = []
    statics = {s.name: s for s in execution.config.statics}
    if model.shape_count:
        flags, shape_body = model.shape_flags.numpy(), model.shape_body.numpy()
        poses, types = model.shape_transform.numpy(), model.shape_type.numpy()
        site_flag = int(newton.ShapeFlags.SITE)
        for index, label in enumerate(str(label) for label in model.shape_label):
            body, local = int(shape_body[index]), [float(v) for v in poses[index]]
            if body < 0 and label in statics:
                s = statics[label]
                attached.append(dict(kind='static', label=label, body=-1, local=local,
                                     reference=[*map(float, s.position), *map(float, s.quaternion)]))
            elif int(flags[index]) & site_flag:
                row = dict(kind='site', label=label, body=body, local=local)
                if index in tcps:
                    row.update(kind='tcp', tcp=tcps[index])
                attached.append(row)
            elif geoms and not is_thread_part(label):
                attached.append(dict(kind='geom', label=label, body=body, local=local, type=_name(newton.GeoType, types[index])))
    reference = []
    if model.body_count:
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        reference = [[float(v) for v in row] for row in state.body_q.numpy()]
    return dict(bodies=bodies, robots=robots, attached=attached, reference_body_q=reference)
