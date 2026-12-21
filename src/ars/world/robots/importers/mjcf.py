"""Use MuJoCo's compiler as the authority for effective MJCF values."""
import xml.etree.ElementTree as ET
from ars.world.assets.mjcf.surface import material_records
from ars.world.robots.model import RobotModelIR


IMPORTER_VERSION = "ars-mjcf-19"


def _authored_document(path):
    """Expand includes in memory while retaining authored numbers and asset paths."""
    from pathlib import Path
    seen = set()
    def load(filename):
        filename = Path(filename).resolve()
        if filename in seen:
            raise ValueError("repeated or cyclic MJCF include")
        seen.add(filename)
        root = ET.parse(filename).getroot()
        def expand(parent):
            for node in list(parent):
                if node.tag == "include":
                    nested = load(filename.parent / node.attrib["file"])
                    index = list(parent).index(node)
                    parent.remove(node)
                    for offset, child in enumerate(list(nested)):
                        parent.insert(index + offset, child)
                else:
                    expand(node)
        expand(root)
        return root
    return load(path)


def geometry_nodes(authored):
    """Authored geoms in MuJoCo body order, including frame descendants."""
    def elements(parent):
        for child in parent:
            if child.tag == "frame":
                yield from elements(child)
            else:
                yield child
    def geometries(parents):
        children = [child for parent in parents for child in elements(parent)]
        yield from (child for child in children if child.tag == "geom")
        for child in children:
            if child.tag == "body":
                yield from geometries([child])
    return list(geometries(authored.findall("worldbody")))


# Size values each primitive uses (MuJoCo geom_size is always 3 wide).
_PRIMITIVE_SIZES = {"sphere": 1, "capsule": 2, "cylinder": 2, "ellipsoid": 3, "box": 3}


def _fitted_primitive(node, parents, model, geom_id):
    """Write MuJoCo's compiled fit of a primitive geom to its ``mesh`` (type, size, body-frame pos and quat) into
    ``node`` and drop the mesh reference, so the Newton importer does not refit it.

    Newton 1.7 refits such geoms itself and disagrees with MuJoCo: agilex-piper's link2 capsule came out 90 deg off
    its mesh, radius +14 %, centre 3.8 mm away; MuJoCo's compiled fit lines up with the visual mesh."""
    import mujoco
    name = node.get("name", "<unnamed>")
    if parents[node].tag == "frame":
        raise ValueError("a primitive fitted to a mesh inside <frame> is not supported: " + name)
    kind = mujoco.mjtGeom(int(model.geom_type[geom_id])).name.split("_", 1)[1].lower()
    if kind not in _PRIMITIVE_SIZES:
        raise ValueError(f"cannot write the fitted {kind} geom {name}")
    for attribute in ("mesh", "fitscale", "fromto", "axisangle", "euler", "xyaxes", "zaxis"):
        node.attrib.pop(attribute, None)
    node.set("type", kind)
    node.set("size", " ".join(format(float(x), ".17g") for x in model.geom_size[geom_id][:_PRIMITIVE_SIZES[kind]]))
    node.set("pos", " ".join(format(float(x), ".17g") for x in model.geom_pos[geom_id]))
    node.set("quat", " ".join(format(float(x), ".17g") for x in model.geom_quat[geom_id]))


def _free_contacts(authored, nodes, specs, geoms, free_bodies):
    from ars.base.contracts.scene.solver import FREE_CONTACT_DIM, FREE_ANGULAR_FRICTION

    if not free_bodies:
        return
    # Track declarations even when their value equals the MuJoCo default.
    classes = {"main": (False, 0, 0)}

    def defaults(node, dimension=False, coefficients=0, prefix=0):
        geom = node.find("geom")
        if geom is not None:
            dimension |= "condim" in geom.attrib
            if "friction" in geom.attrib:
                prefix = len(geom.attrib["friction"].split())
                coefficients = max(coefficients, prefix)
        classes[node.get("class", "main")] = dimension, coefficients, prefix
        for child in node.findall("default"):
            defaults(child, dimension, coefficients, prefix)
    for node in authored.findall("default"):
        defaults(node)
    for node, spec, geom in zip(nodes, specs, geoms, strict=True):
        if geom["bodyid"] not in free_bodies or not (geom["contype"] or geom["conaffinity"]):
            continue
        dimension, coefficients, prefix = classes[spec.classname.name]
        if not dimension and "condim" not in node.attrib:
            geom["condim"] = FREE_CONTACT_DIM
            node.set("condim", str(FREE_CONTACT_DIM))
        if "friction" in node.attrib:
            prefix = len(node.attrib["friction"].split())
            coefficients = max(coefficients, prefix)
        if geom["condim"] == FREE_CONTACT_DIM and prefix < 3:
            friction = geom["friction"]
            start = max(1, coefficients)
            friction[start:] = FREE_ANGULAR_FRICTION[start-1:]
            node.set("friction", " ".join(map(str, friction)))


def parse(path, source, semantics, overlays=(), initial_joints=None, *, passive=False, initial_ctrl=None, controller_mode=None):
    # controller_mode: (choice, controller.json data); source['controller_mode'] gets what it resolved to.
    import mujoco
    import numpy as np
    spec = mujoco.MjSpec.from_file(str(path))
    authored = _authored_document(path)
    geom_nodes = geometry_nodes(authored)
    compiled = list(spec.geoms)
    if len(geom_nodes) != len(compiled):
        raise ValueError("cannot map authored geometry to effective contact parameters")
    bodies = list(spec.bodies)
    counts = {}
    geom_names = {p.get("name") for p in overlays if p.get("kind") == "geom"}
    for node, geom in zip(geom_nodes, compiled, strict=True):
        body_id = bodies.index(geom.parent)
        index = counts.get(body_id, 0)
        counts[body_id] = index + 1
        if not geom.name:
            owner = geom.parent.name or f"body_{body_id}"
            name = f"ars_geom_{owner}_{index}"
            if name in geom_names:
                geom.name = name; node.set("name", name)
    # MuJoCo regularises joint rows using unscaled inverse weights. As for type screw,
    # solve small-lead linear feeds for angle so gravity cannot pull the slide through.
    for node, eq in zip(authored.findall("equality/*"), spec.equalities):
        if eq.type != mujoco.mjtEq.mjEQ_JOINT or not eq.name2:
            continue
        offset, slope = eq.data[:2]
        if (0 < abs(slope) < 1 and not any(eq.data[2:5])
                and spec.joint(eq.name1).type == mujoco.mjtJoint.mjJNT_SLIDE
                and spec.joint(eq.name2).type == mujoco.mjtJoint.mjJNT_HINGE):
            eq.name1, eq.name2 = eq.name2, eq.name1
            eq.data[:2] = -offset / slope, 1 / slope
            node.attrib.update(joint1=eq.name1, joint2=eq.name2, polycoef=" ".join(map(str, eq.data[:5])))
    # Anonymous equalities get a generated name only when an override targets one, like geometry.
    equality_names = {p.get("name") for p in overlays if p.get("kind") == "equality"}
    equality_parent = authored.find("equality")
    equality_nodes = list(equality_parent) if equality_parent is not None else []
    for index, element in enumerate(spec.equalities):
        name = f"ars_equality_{index}"
        if not element.name and name in equality_names:
            if len(equality_nodes) != len(spec.equalities):
                raise ValueError("anonymous included elements require explicit source names")
            element.name = name; equality_nodes[index].set("name", name)
    for kind, elements, parent_tag, child_tag in (("actuator", list(spec.actuators), "actuator", None), ("key", list(spec.keys), "keyframe", "key")):
        parent = authored.find(parent_tag)
        nodes = list(parent) if parent is not None else []
        if child_tag: nodes = [node for node in nodes if node.tag == child_tag]
        for index, element in enumerate(elements):
            if not element.name:
                name = f"ars_{kind}_{index}"
                if any(e.name == name for e in elements): raise ValueError("reserved generated model name collision")
                if len(nodes) != len(elements): raise ValueError("anonymous included elements require explicit source names")
                element.name = name; nodes[index].set("name", name)
    servos = {}
    if semantics.get("base"):
        from ars.world.robots.virtual_base import rewrite
        spec, semantics, servos = rewrite(spec, authored, semantics)
    allowed = {
        "body": {"mass", "ipos", "inertia", "gravcomp", "pos"},
        "joint": {"range", "damping", "armature", "frictionloss"},
        "geom": {"friction", "condim", "priority", "size", "pos", "quat", "solref", "solimp"},
        "key": {"qpos", "qvel", "ctrl"},
        "actuator": {"gainprm", "biasprm", "ctrlrange", "forcerange", "force_limited_grasp"},
        "equality": {"solref", "solimp"},
    }
    for patch in overlays:
        if set(patch) != {"kind", "name", "field", "value", "reason"} or not patch["reason"]:
            raise ValueError("override requires kind/name/field/value/reason")
        kind = patch["kind"]
        if patch["field"] not in allowed.get(kind, set()):
            raise ValueError("unsupported model override")
        element = getattr(spec, kind)(patch["name"])
        if element is None:
            raise ValueError("override object missing")
        if kind == "actuator" and patch["field"] != "ctrlrange" and element.gaintype == mujoco.mjtGain.mjGAIN_DCMOTOR:
            raise ValueError(f"DC motor {patch['name']}: {patch['field']} is compiled from its electrical constants; "
                             "change motorconst, resistance, saturation or controller in the MJCF instead")
        matches = [e for e in authored.iter() if e.get("name") == patch["name"] and
                   (e.tag == kind or (kind in {"actuator", "equality"} and authored.find(kind) is not None and e in list(authored.find(kind))))]
        if len(matches) != 1:
            raise ValueError("override target must be uniquely authored in entry XML")
        node = matches[0]
        field = patch["field"]
        if field == "force_limited_grasp":
            grasp = patch["value"]
            force, error, damping = grasp["force_limit"], grasp["saturation_error"], grasp["damping"]
            start, end = grasp["target_range"]
            low, high = element.ctrlrange
            if not np.isfinite([force, error, damping, start, end]).all() or min(force, error) <= 0 or damping < 0 or low >= high:
                raise ValueError("force_limited_grasp needs positive force and error, nonnegative damping and a control range")
            kp = force / error
            gain = kp * (end - start) / (high - low)
            element.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            element.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            element.gainprm[0] = gain
            element.biasprm[:3] = [kp * start - gain * low, -kp, -damping]
            element.forcelimited = True
            element.forcerange = [-force, force]
            continue
        if kind == "body" and field not in {"gravcomp", "pos"}:
            node = node.find("inertial")
            if node is None:
                raise ValueError("body override requires explicit inertial")
            field = {"ipos":"pos", "inertia":"diaginertia"}.get(field, field)
        v = np.asarray(patch["value"], dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError("override must be finite")
        node.set(field, " ".join(format(float(x), ".17g") for x in v.reshape(-1)))
        if kind=="joint" and patch["field"]=="damping":
            if v.ndim!=0:raise ValueError("damping override currently supports the linear coefficient only")
            element.damping=[float(v),0.,0.]
        else:
            setattr(element, patch["field"], patch["value"])
    mode_actuators = set()
    if controller_mode is not None:
        from ars.world.robots.actuators import mode
        source['controller_mode'], mode_actuators = mode.apply(spec, authored, *controller_mode)
        if source['controller_mode'] is None: del source['controller_mode']  # the default mode: the pack model as it is
    if initial_joints or initial_ctrl:
        from ars.base.contracts.scene.initial_state import initial_keyframe
        initial = initial_keyframe(spec.compile(), semantics.get("home"), initial_joints, initial_ctrl)
        name = "ars_scene_initial"
        if spec.key(name) is not None:raise ValueError("reserved scene initial keyframe name")
        values = {field: getattr(initial, field).copy() for field in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")}
        values["mpos"] = values.pop("mocap_pos").reshape(-1)
        values["mquat"] = values.pop("mocap_quat").reshape(-1)
        spec.add_key(name=name, **values)
        parent = authored.find("keyframe")
        if parent is None:parent = ET.SubElement(authored, "keyframe")
        ET.SubElement(parent, "key", name=name, **{k: " ".join(format(float(x), ".17g") for x in v) for k, v in values.items() if len(v)})
        semantics = {**semantics, "home": name}
    for sensor in semantics.get('embedded_sensors', {}).values():
        for stream in sensor['streams'].values():
            name, body_name = stream['site'], sensor['body']
            if spec.site(name) is not None:continue  # already present in assembled XML
            frame = stream['frame']['value']
            pos, quat = frame['position'], frame['quaternion']
            from ars.base.contracts.world_frame import WXYZ_FROM_XYZW
            quat = [quat[i] for i in WXYZ_FROM_XYZW]
            spec.body(body_name).add_site(name=name, pos=pos, quat=quat, size=[.001, 0, 0])
            owner = next(node for node in authored.iter('body') if node.get('name') == body_name)
            ET.SubElement(owner, 'site', name=name, pos=' '.join(map(str,pos)), quat=' '.join(map(str,quat)), size='.001')
    tcp = semantics.get("tcp")
    if tcp and "body" in tcp:
        body = spec.body(tcp["body"])
        if body is None or spec.site("ars_tcp") is not None:
            raise ValueError("invalid TCP body or reserved site collision")
        quat = tcp.get("quaternion", [0, 0, 0, 1])
        body.add_site(name="ars_tcp", pos=tcp["position"], quat=[quat[3], *quat[:3]], size=[0.001, 0, 0])
        nodes = [e for e in authored.iter("body") if e.get("name") == tcp["body"]]
        if len(nodes) != 1:
            raise ValueError("TCP body must be authored in entry XML")
        ET.SubElement(nodes[0], "site", name="ars_tcp", pos=" ".join(map(str, tcp["position"])),
                      quat=" ".join(map(str, [quat[3], *quat[:3]])), size="0.001")
    if semantics.get("gripper_tips"):
        tips = {}
        for channel, pair in semantics["gripper_tips"].items():
            tips[channel] = {}
            for side, tip in pair.items():
                if "body" not in tip:
                    tips[channel][side] = tip
                    continue
                name = "ars_" + f"{channel}_{side}".replace("/", "__")
                quat = tip.get("quaternion", [0, 0, 0, 1])
                nodes = [e for e in authored.iter("body") if e.get("name") == tip["body"]]
                if (spec.body(tip["body"]) is None or spec.site(name) is not None or len(nodes) != 1 or len(tip.get("position", [])) != 3
                        or len(quat) != 4 or abs(sum(x*x for x in quat) - 1) > 1e-6):
                    raise ValueError("invalid gripper tip (authored body, position, normalized quaternion) or reserved site collision")
                spec.body(tip["body"]).add_site(name=name, pos=tip["position"], quat=[quat[3], *quat[:3]], size=[0.001, 0, 0])
                ET.SubElement(nodes[0], "site", name=name, pos=" ".join(map(str, tip["position"])),
                              quat=" ".join(map(str, [quat[3], *quat[:3]])), size="0.001")
                tips[channel][side] = {"site": name}
        semantics = {**semantics, "gripper_tips": tips}
    model = spec.compile()
    from ars.world.robots.actuators import dc_motor, pid
    pid.require_inputs(model)
    dc_motor.require_inputs(model)
    # Shortcut actuator tags cannot carry general gain/bias overrides. Serialize only
    # the affected actuators canonically, retaining full compiled numeric precision.
    actuator_names = {p["name"] for p in overlays if p["kind"] == "actuator" and p["field"] in {"gainprm", "biasprm", "force_limited_grasp"}}
    actuator_names.update(node.get("name") for node in authored.findall("actuator/adhesion"))
    actuator_names.update(node.get("name") for node in authored.findall("actuator/pid"))  # Newton reads <general> (actuators.pid)
    actuator_names |= mode_actuators
    if actuator_names:
        canonical = ET.fromstring(spec.to_xml()).find("actuator")
        for node in authored.find("actuator"):
            if node.get("name") not in actuator_names:
                continue
            replacement = next(a for a in canonical if a.get("name") == node.get("name"))
            node.tag, node.attrib = "general", dict(replacement.attrib)
            node.attrib.pop("gain", None)
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, node.get("name"))
            for field, enum in (("dyntype", mujoco.mjtDyn), ("gaintype", mujoco.mjtGain), ("biastype", mujoco.mjtBias)):
                node.set(field, enum(int(getattr(model, "actuator_" + field)[index])).name.split("_", 1)[1].lower())
            for field in ("ctrllimited", "forcelimited", "actlimited"):
                node.set(field, "true" if getattr(model, "actuator_" + field)[index] else "false")
            for field in ("dynprm", "gainprm", "biasprm", "gear", "ctrlrange", "forcerange", "actrange", "lengthrange"):
                node.set(field, " ".join(format(float(x), ".17g") for x in getattr(model, "actuator_" + field)[index]))
            if "cranklength" in node.attrib:
                node.set("cranklength", format(float(model.actuator_cranklength[index]), ".17g"))
    authored_documents={name:ET.fromstring(text) for name,text in source.get("authored_xml",{}).items()}
    def origin(kind,name):
        candidates=[]
        for filename,root in authored_documents.items():
            for element in root.iter():
                if element.get("name")==name and (element.tag==kind or kind in {"actuator","equality","tendon","sensor"}):
                    candidates.append({"file":filename,"tag":element.tag,"attributes":dict(element.attrib)})
        return {"object_type":kind,"name":name,"declarations":candidates,
                "effective_authority":"MuJoCo compiler",
                "absent_attribute":"NOT_EXPLICIT: inherited, compiler-derived or default; not zero"}
    def rows(kind, count, prefix, attributes):
        obj = getattr(mujoco.mjtObj, "mjOBJ_" + kind.upper())
        result = []
        for i in range(count):
            item = {"id": i, "name": mujoco.mj_id2name(model, obj, i) or f"@{kind}:{i}"}
            for field in attributes.split():
                item[field] = np.asarray(getattr(model, prefix + field)[i]).tolist()
            item["origin"]=origin(kind,item["name"])
            result.append(item)
        return tuple(result)
    bodies = rows("body", model.nbody, "body_", "parentid pos quat ipos iquat mass inertia gravcomp mocapid")
    joints = rows("joint", model.njnt, "jnt_", "type bodyid pos axis limited range qposadr dofadr stiffness solref solimp margin actfrclimited actfrcrange actgravcomp")
    for j in joints:
        i = j["id"]
        start = j["dofadr"]
        end = int(model.jnt_dofadr[i + 1]) if i + 1 < model.njnt else model.nv
        j.update(damping=model.dof_damping[start:end].tolist(), armature=model.dof_armature[start:end].tolist(),
                 frictionloss=model.dof_frictionloss[start:end].tolist())
    geoms = rows("geom", model.ngeom, "geom_", "type bodyid dataid pos quat size contype conaffinity condim group friction solref solimp margin gap rgba matid")
    if passive:
        free_bodies = {j["bodyid"] for j in joints if j["type"] == mujoco.mjtJoint.mjJNT_FREE}
        for body in bodies:
            if body["parentid"] in free_bodies:
                free_bodies.add(body["id"])
        _free_contacts(authored, geom_nodes, compiled, geoms, free_bodies)
    parents = {child: parent for parent in authored.iter() for child in parent}
    # Newton raw custom attributes pad partial vectors using its own defaults.
    # Materialize MuJoCo's effective values, including class inheritance, instead.
    for geom_id, (node, geom) in enumerate(zip(geom_nodes, compiled, strict=True)):
        if node.get("name", "") != geom.name:
            raise ValueError("geometry order/name differs from MuJoCo contact authority")
        if not geom.name and (model.geom_matid[geom_id] >= 0 or node.get("mesh") or model.geom_rgba[geom_id, 3] != 1.):
            node.set('name', f'ars_material_geom_{geom_id}')
        for field in ("solref", "solimp"):
            node.set(field, " ".join(format(float(x), ".17g") for x in getattr(geom, field)))
        if "mesh" in node.attrib and int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            _fitted_primitive(node, parents, model, geom_id)
    # MjSpec.to_xml rounds source numbers; retain all other authored precision.
    native_xml = ET.tostring(authored, encoding="unicode")
    for geom, node in zip(geoms, geom_nodes, strict=True):
        geom['render_name'] = node.get('name', geom['name'])
    sites = rows("site", model.nsite, "site_", "bodyid pos quat size type")
    actuators = rows("actuator", model.nu, "actuator_", "trntype trnid dyntype gaintype biastype dynprm gainprm biasprm gear ctrllimited ctrlrange forcelimited forcerange actlimited actrange")
    from ars.world.robots.actuators.dc_motor import is_dc_motor, rating
    for a in actuators:
        if is_dc_motor(model, a["id"]):
            a["dc_motor"] = rating(model, a["id"])
        if pid.is_pid(model, a["id"]):
            a["pid"] = pid.parameters(model, a["id"])
    tendons = rows("tendon", model.ntendon, "tendon_", "adr num limited range stiffness damping frictionloss lengthspring armature solref_lim solimp_lim")
    for t in tendons:
        a, n = t["adr"], t["num"]
        t["wraps"] = [{"type": int(model.wrap_type[k]), "object": int(model.wrap_objid[k]), "parameter": float(model.wrap_prm[k])} for k in range(a, a+n)]
    # A spool's compiled wrap_prm depends on the drum geometry; its authored turns (MuJoCo 4.1) are what Newton needs
    # (adapters.newton). Compiled tendons and their wraps keep the authored order.
    tendon_nodes = [node for section in authored.findall("tendon") for node in section]
    for t in tendons:
        spool_wraps = [w for w in t["wraps"] if w["type"] == int(mujoco.mjtWrap.mjWRAP_SPOOL)]
        if spool_wraps:
            if len(tendon_nodes) != model.ntendon or len(tendon_nodes[t["id"]]) != t["num"]:
                raise ValueError(f"tendon {t['name']}: authored path differs from the compiled one")
            for wrap, node in zip(t["wraps"], tendon_nodes[t["id"]]):
                if wrap["type"] == int(mujoco.mjtWrap.mjWRAP_SPOOL):
                    wrap["turns"] = float(node.get("turns"))
    equalities = rows("equality", model.neq, "eq_", "type obj1id obj2id data solref solimp active0")
    sensors = rows("sensor", model.nsensor, "sensor_", "type objtype objid reftype refid dim adr cutoff noise")
    cameras = rows("camera", model.ncam, "cam_", "bodyid pos quat mode fovy resolution sensorsize intrinsic")
    keys = rows("key", model.nkey, "key_", "time qpos qvel act ctrl mpos mquat")
    if not keys:
        keys = ({"id": -1, "name": "default", "time": 0., "qpos": model.qpos0.tolist(), "qvel": [0.]*model.nv,
                 "act": [0.]*model.na, "ctrl": [0.]*model.nu, "mpos": [], "mquat": []},)
    contacts = {"exclude_signature": model.exclude_signature.tolist(),
                "pairs": rows("pair", model.npair, "pair_", "geom1 geom2 dim friction solref solimp margin gap")}
    options = {k: np.asarray(getattr(model.opt, k)).tolist() for k in
               ("timestep", "gravity", "integrator", "solver", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "cone", "jacobian", "impratio", "enableflags", "disableflags")}
    root = ET.fromstring(native_xml)
    unsupported = []
    if any(np.any(j.damping[1:]) for j in spec.joints):
        unsupported.append("nonlinear_joint_damping")
    for tag in ("flex", "flexcomp", "plugin", "composite"):
        if root.findall(".//" + tag):
            unsupported.append(tag)
    act = root.find("actuator")
    if act is not None:
        unsupported += [e.tag for e in act if e.tag not in {"position", "velocity", "motor", "general", "dcmotor"}]
    if model.nflex:unsupported.append("compiled_flex")
    if model.nplugin:unsupported.append("compiled_plugin")
    if model.nmocap:unsupported.append("mocap_state")
    if any(a["trntype"] not in (0,3,5) for a in actuators):
        unsupported.append("non_joint_or_tendon_transmission")
    from ars.world.robots.actuators.dc_motor import unsupported_features
    dc_motors = [a for a in range(model.nactuator) if is_dc_motor(model, a)]
    unsupported += unsupported_features(model, dc_motors)
    if any(int(kind) not in (int(mujoco.mjtDyn.mjDYN_NONE), int(mujoco.mjtDyn.mjDYN_FILTEREXACT)) and a not in dc_motors
           and not pid.is_pid(model, a)
           for a, kind in enumerate(model.actuator_dyntype)):
        unsupported.append("stateful_actuator")
    if model.nhistory:
        unsupported.append("history_state")
    if model.nuserdata:
        unsupported.append("userdata_state")
    capabilities = []
    for name, present in (("structure", True), ("dynamics", True), ("actuators", bool(actuators)),
                          ("tendons", bool(tendons)), ("equalities", bool(equalities)),
                          ("sensors", bool(sensors)), ("cameras", bool(cameras))):
        capabilities.append({"feature": name, "declared": present, "ir": "EXPRESSED",
                             "newton": "RETAINED_ONLY" if name in {"sensors", "cameras"} else "REQUIRES_VALIDATION",
                             "verification": "NOT_RUN"})
    for feature in unsupported:
        capabilities.append({"feature": feature, "declared": True, "ir": "NATIVE_RETAINED",
                             "newton": "UNSUPPORTED", "verification": "NOT_RUN"})
    from pathlib import Path
    from ars.world.assets.sources import digest
    resources={"schema":"ars.mjcf-resources.v1","meshes":[],"materials":[],"textures":[],
               "units":{"position":"m","angle":"rad","mass":"kg","time":"s","quaternion":"wxyz"},
               "observation_units":"sensor type/ref metadata retained; output units require a validated sensor adapter"}
    for mesh in spec.meshes:
        file=Path(spec.meshdir)/mesh.file if mesh.file else None
        resources["meshes"].append({"name":mesh.name,"file":None if file is None else file.as_posix(),
            "sha256":None if file is None else digest(Path(path).parent/file),
            "scale":mesh.scale.tolist(),"reference_position":mesh.refpos.tolist(),"reference_quaternion":mesh.refquat.tolist()})
    resources["materials"] = material_records(spec)
    for texture in spec.textures:
        file=Path(spec.texturedir)/texture.file if texture.file else None
        resources["textures"].append({"name":texture.name,"type":int(texture.type),"file":None if file is None else file.as_posix(),
             "sha256":None if file is None else digest(Path(path).parent/file)})
    return RobotModelIR("ars.robot-model.v2", source, semantics, bodies, joints, geoms, sites, actuators,
                        tendons, equalities, sensors, cameras, keys, contacts, options,
                        {"format": "mjcf", "compiler_version": mujoco.__version__, "importer_version": IMPORTER_VERSION,
                         "xml": native_xml, "overrides": list(overlays),
                         "defaults": [ET.tostring(e, encoding="unicode") for e in root.findall("default")],
                         "assets": ET.tostring(root.find("asset"), encoding="unicode") if root.find("asset") is not None else "",
                         "effective_value_authority": "MuJoCo compiled model", **({"virtual_base": servos} if servos else {})}, tuple(capabilities), resources)
