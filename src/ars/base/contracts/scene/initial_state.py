"""Resolve named initial joint coordinates on top of an MJCF home keyframe.

Lowest-layer home for every caller (robots, assets, runtime, agent workflows); mujoco is imported lazily.
"""

def initial_keyframe(model, home=None, positions=None, ctrl=None):
    import mujoco
    from ars.base.contracts.robots.actuation import position_law
    from ars.base.contracts.validate import number
    data = mujoco.MjData(model)
    if home is not None:
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, home)
        if key < 0 and not (home == "default" and model.nkey == 0):raise ValueError("unknown initial keyframe: " + home)
        if key >= 0:mujoco.mj_resetDataKeyframe(model, data, key)
    changed = set()
    for name, value in (positions or {}).items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:raise ValueError("unknown initial joint: " + name)
        kind = int(model.jnt_type[joint])
        if kind == 0:raise ValueError("free joint initial positions belong in position/quaternion")
        if kind not in (2, 3):raise ValueError("initial_joints supports slide and hinge joints")
        value = number(value, "initial joint position")
        if model.jnt_limited[joint] and not model.jnt_range[joint, 0] <= value <= model.jnt_range[joint, 1]:
            raise ValueError("initial joint outside range: " + name)
        data.qpos[model.jnt_qposadr[joint]] = value
        for actuator in range(model.nu):
            if (model.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT
                    and model.actuator_trnid[actuator, 0] == joint
                    and (law := position_law(model.actuator_gaintype[actuator], model.actuator_biastype[actuator],
                                             model.actuator_gainprm[actuator], model.actuator_biasprm[actuator],
                                             model.actuator_ctrlspec[actuator])) is not None
                    and law[1] == 0 and law[0] == -law[2]
                    and model.actuator_dyntype[actuator] != mujoco.mjtDyn.mjDYN_INTEGRATOR):
                data.ctrl[actuator] = value * model.actuator_gear[actuator, 0]
                changed.add(actuator)
    # Joint equalities (mimic fingers, coupled linkages): a joint set alone carries its dependents, as the
    # constraint would pull them there in the first steps anyway (joint1 - ref1 = poly(joint2 - ref2)).
    given = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in positions or {}}
    moved = set(given)
    for _ in range(model.neq):
        before = len(moved)
        for eq in range(model.neq):
            j1, j2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
            if model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[eq] or j2 not in moved or j1 in given:
                continue
            a1, a2 = model.jnt_qposadr[j1], model.jnt_qposadr[j2]
            x = data.qpos[a2] - model.qpos0[a2]
            data.qpos[a1] = model.qpos0[a1] + sum(c * x ** k for k, c in enumerate(model.eq_data[eq, :5]))
            moved.add(j1)
        if len(moved) == before:
            break
    for name, value in (ctrl or {}).items():
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator < 0:raise ValueError("unknown initial actuator: " + name)
        data.ctrl[actuator] = number(value, "initial actuator ctrl")
        changed.add(actuator)
    for actuator in sorted(changed):
        if model.actuator_ctrllimited[actuator]:
            value = float(data.ctrl[actuator])
            low, high = model.actuator_ctrlrange[actuator]
            clamped = min(max(value, low), high)
            if clamped != value:
                import warnings
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
                warnings.warn(f"initial ctrl clamped: {name}: {value} -> {clamped}", RuntimeWarning, stacklevel=2)
                data.ctrl[actuator] = clamped
    return data


def unheld_joints(model, home=None, positions=None, ctrl=None):
    """{actuator name: [joint names]}: initial_joints moved away from the home keyframe that an actuator drives (joint or
    tendon transmission, or a joint equality to those) while that actuator keeps its home input, so it drives them back
    at the start (a tendon gripper set closed by its finger joints opens). Advisory: `initial_ctrl` sets the input."""
    import mujoco
    start, rest = initial_keyframe(model, home, positions, ctrl), initial_keyframe(model, home)
    moved = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in positions or {}}
    moved = {j for j in moved if abs(start.qpos[model.jnt_qposadr[j]] - rest.qpos[model.jnt_qposadr[j]]) > 1e-9}
    out = {}
    for a in range(model.nu):
        if start.ctrl[a] != rest.ctrl[a] or model.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE or not model.actuator_biasprm[a, 1]:
            continue  # its input set at the start, or no position feedback (a motor does not pull back)
        kind, target = model.actuator_trntype[a], int(model.actuator_trnid[a, 0])
        driven = {target} if kind == mujoco.mjtTrn.mjTRN_JOINT else {
            int(model.wrap_objid[w]) for w in range(model.tendon_adr[target], model.tendon_adr[target] + model.tendon_num[target])
            if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT} if kind == mujoco.mjtTrn.mjTRN_TENDON else set()
        for _ in range(model.neq):
            more = {int(j) for eq in range(model.neq) if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT and model.eq_active0[eq]
                    for j in (model.eq_obj1id[eq], model.eq_obj2id[eq]) if j >= 0 and {int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])} & driven}
            if more <= driven:
                break
            driven |= more
        hit = sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in driven & moved)
        if hit:
            out[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or str(a)] = hit
    return out


def robot_start_warnings(root, robots):
    """Advisory lines for scene robot rows (pack, source_root, initial_joints, initial_ctrl; paths relative to the scene
    root `root`) whose initial_joints an actuator left at its home input drives back at the start (unheld_joints): a
    gripper set closed without initial_ctrl opens. A pack that cannot be read here gives none (the scene write reports it)."""
    import json
    import mujoco
    from ars.base.contracts.scene.repo import resolve_reference
    out = []
    for r in robots:
        if not r.get("initial_joints"):
            continue
        try:
            pack = resolve_reference(root, r["pack"])
            manifest = json.loads(pack.read_text())
            semantics = json.loads((pack.parent / manifest["semantics"]).read_text())
            model = mujoco.MjModel.from_xml_path(str(resolve_reference(root, r["source_root"]) / manifest["entry"]))
            found = unheld_joints(model, semantics.get("home"), r["initial_joints"], r.get("initial_ctrl"))
        except Exception:  # advisory only
            continue
        out += [f"{r['name']}: initial_joints {', '.join(joints)} move away from home but actuator {actuator} keeps its "
                f"home input and drives them back at the start; set initial_ctrl.{actuator} to hold them (a gripper "
                "closed on an object)" for actuator, joints in found.items()]
    return out
