"""Import prepared MJCF without changing model authority or state ownership."""
import contextlib
import io
import warnings
from pathlib import Path
from ars.base.contracts.physics.seam import SPRINGYIELD_ATTRIBUTES
from ars.world.robots.manager import compose_attachment
from ars.world.robots.model import CompiledRobotBinding
from ars.world.robots.validation import require_dynamics



def register_springyield(builder):
    """Declare the yield attributes on a builder (after SolverMuJoCo.register_custom_attributes); idempotent."""
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo as NewtonSolver
    if SPRINGYIELD_ATTRIBUTES[0] in builder.custom_attributes:
        return
    NewtonSolver.register_custom_attributes(builder)
    attribute = newton.ModelBuilder.CustomAttribute
    builder.add_custom_attribute(attribute(
        name='dof_springyield', frequency=newton.Model.AttributeFrequency.JOINT_DOF,
        assignment=newton.Model.AttributeAssignment.MODEL, dtype=wp.float32, default=0., namespace='mujoco',
        mjcf_attribute_name='springyield', mjcf_value_transformer=NewtonSolver._angle_value_transformer))
    builder.add_custom_attribute(attribute(
        name='tendon_springyield', frequency='mujoco:tendon', dtype=wp.float32, default=0., namespace='mujoco',
        mjcf_attribute_name='springyield'))


def mask_only_pairs(mj_model):
    """Named body pairs of a compiled MuJoCo model that only contype/conaffinity keep apart: not parent and child,
    not already excluded, no geom pair whose masks meet. Newton converts the masks exactly only while they fit its
    32-bit cover (guaranteed up to 33 shapes); for a larger composed robot it can fall back to colour masks that keep
    body excludes but drop mask-only filters, so a caster wheel inside a chassis box (adept-powerbot, 120 mm)
    collided. The composer writes these pairs as `<exclude>`, which holds on every path."""
    from itertools import combinations
    contype, conaffinity = mj_model.geom_contype, mj_model.geom_conaffinity
    live = {}
    for geom in range(mj_model.ngeom):
        if contype[geom] | conaffinity[geom]:
            live.setdefault(int(mj_model.geom_bodyid[geom]), []).append(geom)
    excluded = {frozenset((int(s) >> 16, int(s) & 0xFFFF)) for s in mj_model.exclude_signature}
    parent = mj_model.body_parentid
    pairs = []
    for a, b in combinations(sorted(live), 2):
        names = mj_model.body(a).name, mj_model.body(b).name
        if not a or not all(names) or parent[a] == b or parent[b] == a or frozenset((a, b)) in excluded:
            continue
        if not any(contype[x] & conaffinity[y] or contype[y] & conaffinity[x] for x in live[a] for y in live[b]):
            pairs.append(names)
    return pairs


def _check_constraints(child, ir):
    from collections import Counter
    import mujoco
    native_eq = Counter(mujoco.mjtEq(e['type']).name.removeprefix('mjEQ_').lower() for e in ir.equalities)
    native_tendon = Counter('fixed' if all(w['type'] == mujoco.mjtWrap.mjWRAP_JOINT for w in t['wraps'])
                            else 'spatial' for t in ir.tendons)
    mismatches = []
    for category, native, key, names in (
        ('equality', native_eq, 'equality_constraint_type', ('connect', 'weld', 'joint', 'tendon')),  # Newton EqType
        ('tendon', native_tendon, 'tendon_type', ('fixed', 'spatial')),
    ):
        attr = child.custom_attributes.get('mujoco:' + key)
        imported = Counter(names[int(value)] for value in attr.values) if attr is not None else Counter()
        for kind in sorted(native.keys() | imported.keys()):
            if native[kind] != imported[kind]:
                mismatches.append(f'{category}/{kind}: native={native[kind]}, imported={imported[kind]}')
    if mismatches:
        raise ValueError('MJCF importer constraint loss: ' + '; '.join(mismatches))


def _spool_turns(child, ir):
    """Write each spool's authored turns into Newton's tendon_wrap_prm of its geom wrap entry, which Newton 1.9 imports
    as a plain cylinder wrap (physics.native.tendons builds it back as a spool). Spatial tendons keep the authored order
    in both, and _check_constraints has matched their counts."""
    import mujoco
    spatial = [t for t in ir.tendons if any(w['type'] != mujoco.mjtWrap.mjWRAP_JOINT for w in t['wraps'])]
    if not any('turns' in w for t in spatial for w in t['wraps']):
        return
    attributes = child.custom_attributes
    kinds, starts = attributes['mujoco:tendon_type'].values, attributes['mujoco:tendon_wrap_adr'].values
    newton = [i for i in range(len(kinds)) if int(kinds[i]) == 1]
    prm = attributes['mujoco:tendon_wrap_prm'].values
    for index, tendon in zip(newton, spatial, strict=True):
        for offset, wrap in enumerate(tendon['wraps']):
            if 'turns' in wrap:
                prm[int(starts[index]) + offset] = wrap['turns']


def _body_path(ir, body):
    """'/worldbody/<tree path>': how Newton labels an MJCF body. Its tail tells a body apart from one whose name ends
    in the same '/<name>' (an MJCF attach prefix such as `arm__wx250s/base_link` against `base_link`)."""
    bodies = {b["id"]: b for b in ir.bodies}
    names = []
    while body["id"] != 0:
        if body["name"].startswith("@body:"):
            raise ValueError("unnamed MJCF body cannot be matched to the importer")
        names.append(body["name"].replace("-", "_"))
        body = bodies[body["parentid"]]
    return "/worldbody/" + "/".join(reversed(names))


def _native_inertia(child, ir):
    """MuJoCo's compiled body inertia is authoritative for imported MJCF.

    Newton derives mesh-body inertia from the exact solid mesh volume while MuJoCo's compiler (default
    mesh inertia mode) gives e.g. a hollow cup 2.9x the mass; Newton then hands its own values to
    MuJoCo as explicit inertials. The prepared IR already holds MuJoCo's compiled mass, ipos, iquat and
    principal inertia per body, so those replace the importer's values. Assets are not modified.
    """
    import numpy as np
    import warp as wp
    if child.body_count != len(ir.bodies) - 1:
        raise ValueError("imported body count differs from the compiled MJCF")
    labels = list(child.body_label)
    for body in (b for b in ir.bodies if b["id"] != 0):
        matches = [i for i, label in enumerate(labels) if label.endswith(_body_path(ir, body))]
        if len(matches) != 1:
            raise ValueError("ambiguous/missing imported body: " + body["name"])
        index = matches[0]
        w, x, y, z = body["iquat"]
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                             [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                             [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        inertia = rotation @ np.diag(body["inertia"]) @ rotation.T
        mass = float(body["mass"])
        child.body_mass[index] = mass
        child.body_com[index] = wp.vec3(*body["ipos"])
        child.body_inertia[index] = wp.mat33(*inertia.reshape(-1))
        child.body_inv_mass[index] = 1.0 / mass if mass > 0.0 else 0.0
        child.body_inv_inertia[index] = (wp.inverse(child.body_inertia[index]) if np.any(inertia)
                                         else child.body_inertia[index])


def _suction_colliders(child, ir):
    """Round cup contacts keep the authored contact plane, margin, gap and body inertia."""
    import newton
    import warp as wp
    from ars.world.robots.validation import channel_kind
    for name, channel in ir.semantics.get("channels", {}).items():
        if channel_kind(name, channel) != "suction":
            continue
        frames = ir.semantics.get("tcp_frames", {})
        tcp = (next((f for f in frames.values() if f.get("gripper") == channel["actuators"]), None)
               if frames else ir.semantics.get("tcp"))
        if not tcp:
            continue
        site_name = tcp.get("site", "ars_tcp")
        site = next(i for i, label in enumerate(child.shape_label) if label.endswith("/" + site_name.replace("-", "_")))
        pose = wp.transform_multiply(child.body_q[child.shape_body[site]], child.shape_transform[site])
        normal = wp.transform_vector(pose, wp.vec3(0., 0., 1.))
        actuators = child.custom_attributes["mujoco:actuator_label"].values
        types = child.custom_attributes["mujoco:actuator_trntype"].values
        targets = child.custom_attributes["mujoco:actuator_trnid"].values
        cups = {int(targets[i][0]) for i, label in enumerate(actuators)
                if label in channel["actuators"] and types[i] == 4}
        radius = channel["contact_radius_m"]
        patches = {}
        for i, body in enumerate(child.shape_body):
            kind = child.shape_type[i]
            if (body not in cups or not child.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES
                    or kind not in (newton.GeoType.BOX, newton.GeoType.CYLINDER)):
                continue
            axis = wp.transform_vector(wp.transform_inverse(child.body_q[body]), normal)
            pose = child.shape_transform[i]
            local = wp.quat_rotate_inv(wp.transform_get_rotation(pose), axis)
            x, y, z = child.shape_scale[i]
            extent = (abs(local[0])*x + abs(local[1])*y + abs(local[2])*z if kind == newton.GeoType.BOX
                      else (local[0]**2 + local[1]**2)**.5*x + abs(local[2])*y)
            height = wp.dot(wp.transform_get_translation(pose), axis) + extent
            patches.setdefault(body, []).append((i, height, extent, axis, pose))
        for shapes in patches.values():
            front = max(shape[1] for shape in shapes)
            for i, height, extent, axis, pose in shapes:
                if front - height > 1e-6:
                    continue
                child.shape_type[i] = newton.GeoType.SPHERE
                child.shape_scale[i] = wp.vec3(radius, 0., 0.)
                child.shape_transform[i] = wp.transform(wp.transform_get_translation(pose) + (extent-radius)*axis,
                                                       wp.transform_get_rotation(pose))


def arm_gravcomp(ir, flange):
    """Effective compensation on the arm link carrying the flange."""
    owner = (next(s["bodyid"] for s in ir.sites if s["name"] == flange["site"]) if "site" in flange
             else next(b["id"] for b in ir.bodies if b["name"] == flange["body"]))
    joint_bodies = {j["bodyid"] for j in ir.joints}
    while owner and owner not in joint_bodies:
        owner = ir.bodies[owner]["parentid"]
    return ir.bodies[owner]["gravcomp"]


def _payload_gravcomp(child, instance, prepared):
    """Apply the assembly convention to previously published local packs too."""
    import json
    ir = prepared.ir
    if ir.source.get("source") != "local_robot":
        return
    provenance = json.loads((Path(instance.pack).parent / "provenance.json").read_text(encoding="utf-8"))
    if "mount" not in provenance:
        return
    gravcomp = arm_gravcomp(ir, provenance["mount"]["flange"]["value"])
    if not gravcomp:
        return
    attached = {b["id"] for b in ir.bodies if b["name"] == "assembly_adapter"}
    for body in ir.bodies:
        if body["parentid"] in attached:
            attached.add(body["id"])
    names = {ir.bodies[i]["name"].replace("-", "_") for i in attached}
    values = child.custom_attributes["mujoco:gravcomp"].values
    for index, label in enumerate(child.body_label):
        if label.rsplit("/", 1)[-1] in names:
            values[index] = gravcomp


def _newton_source(prepared):
    """The resolved MJCF path Newton imports: prepared.xml, or with PID actuators its sibling in Newton's actuator
    vocabulary (actuators.pid.newton_source), written once next to it so relative asset paths still resolve."""
    if not any('pid' in row for row in prepared.ir.actuators):
        return str(prepared.xml)
    import os
    from pathlib import Path
    from ars.world.robots.actuators.pid import newton_source
    text = newton_source(Path(prepared.xml).read_text(encoding='utf-8'))
    target = Path(prepared.xml).with_name(Path(prepared.xml).stem + '.newton.xml')
    if not target.is_file() or target.read_text(encoding='utf-8') != text:
        temporary = target.with_name(f'{target.name}.{os.getpid()}.tmp')
        temporary.write_text(text, encoding='utf-8')
        os.replace(temporary, target)
    return str(target)


# Importer messages with a known model change that keeps the mechanism (capability tree 1.1.5, error test points).
IMPORT_FIXES = {
    'is listed after hinge joint': 'give each joint its own child body (a carrier body per joint, the geoms on the '
                                   'last), so the joints apply in their MJCF order',
}


def add_model(builder, instance, prepared, solver, *, force_sdf=False):
    import newton
    import warp as wp
    ir = prepared.ir
    require_dynamics(ir, solver)
    # MuJoCo joint types: 0 free, 1 ball, 2 slide, 3 hinge. Free bases map to Newton FREE.
    if ball := [j["name"] for j in ir.joints if j["type"] not in (0, 2, 3)]:
        raise ValueError(f"ball joints {ball} are not mapped: the adapter copies free, slide and hinge coordinates "
                         "only; IR remains inspectable; fix: three hinges about orthogonal axes on nested carrier bodies "
                         "at the same anchor")
    # Sensors are retained in IR; no sensor output capability is advertised.
    child = newton.ModelBuilder(gravity=builder.gravity)
    # MJCF's unspecified gap is zero, not Newton's broad-phase default.
    child.rigid_gap = 0.
    # Full-surface VBD contacts sample imported collision meshes through their SDF.
    if force_sdf:child.default_shape_cfg.configure_sdf(force_sdf=True)
    from ars.world.robots.adapters.mesh_parse_cache import install
    install()  # a pipeline run's workers share their mesh-file parses (mesh_parse_cache)
    if solver == "mujoco" and "springyield=" in Path(prepared.xml).read_text():
        register_springyield(child)  # Newton's importer drops MuJoCo 4 spring yield otherwise
    output = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(output):
        warnings.simplefilter("always")
        # An MJCF mesh without maxhullvert has MuJoCo's unlimited convex hull (-1); Newton's importer would
        # substitute its own 64-vertex cap, which MuJoCo then applies when it compiles the collision hull, tilting
        # flat faces of larger hulls (a ball on a 312-vertex tray floor got a 1.4 deg contact normal and rolled off).
        child.add_mjcf(_newton_source(prepared), parse_mujoco_options=False, ctrl_direct=True,
                       convert_mjc_equality_constraints=False, parse_sites=True,
                       collapse_fixed_joints=False, ignore_inertial_definitions=False, mesh_maxhullvert=-1)
    if caught or "warning" in output.getvalue().lower():
        text = output.getvalue() + "; ".join(str(w.message) for w in caught)
        fixes = [fix for signature, fix in IMPORT_FIXES.items() if signature in text]
        raise ValueError("MJCF importer reported possible loss: " + text + "".join("; fix: " + f for f in fixes))
    _check_constraints(child, ir)
    _spool_turns(child, ir)
    if any('pid' in row for row in ir.actuators):
        from ars.world.robots.actuators import pid
        pid.apply(child, ir)
    _native_inertia(child, ir)
    _suction_colliders(child, ir)
    if solver == "mujoco":
        _payload_gravcomp(child, instance, prepared)
    # Passive objects may omit home; they keep the reference pose imported from MJCF.
    home = next(k for k in ir.keyframes if k["name"] == ir.semantics["home"]) if "home" in ir.semantics else None
    limits = {row['joint']: row['max_speed']['value'] for row in ir.source.get('actuator_limits', {}).values() if 'joint' in row}
    for joint in ir.joints:
        matches = [i for i,label in enumerate(child.joint_label) if (label == joint["name"].replace("-","_") or label.endswith("/"+joint["name"].replace("-","_")))]
        if len(matches) != 1:
            raise ValueError("ambiguous/missing imported joint")
        index = matches[0]
        if joint['name'] in limits:
            child.joint_velocity_limit[child.joint_qd_start[index]] = limits[joint['name']]
        if home is None:
            continue
        q, qd = child.joint_q_start[index], child.joint_qd_start[index]
        adr, dof = joint["qposadr"], joint["dofadr"]
        if joint["type"] == 0:
            # MuJoCo free qpos is position + wxyz; Newton stores position + xyzw.
            p = home["qpos"][adr:adr+7]
            child.joint_q[q:q+7] = [*p[:3], *p[4:7], p[3]]
            if any(home["qvel"][dof:dof+6]):
                raise ValueError(f"free joint {joint['name']!r}: nonzero initial velocity is not mapped (the adapter "
                                 "copies free-joint positions only); start it at rest")
        else:
            child.joint_q[q] = home["qpos"][adr]
            child.joint_qd[qd] = home["qvel"][dof]
    # Materialize omitted custom-frequency defaults before merging another instance.
    # None is the builder's explicit request for its registered attribute default.
    for owner in (builder, child):
        counts=getattr(owner, '_custom_frequency_counts', {})
        for attribute in owner.custom_attributes.values():
            count=counts.get(attribute.frequency)
            if count is not None and isinstance(attribute.values, list) and len(attribute.values)<count:
                attribute.values.extend([None]*(count-len(attribute.values)))
    builder.add_builder(child, xform=wp.transform(instance.position, instance.quaternion), label_prefix=instance.name)
    return instance, prepared


def add_instances(builder, instances, *, managers, cache, solver, phase, passive=False, force_sdf=False):
    """Prepare each MJCF instance (composing its attachments) and add it to builder in declaration order.

    One RobotManager per source_root is reused from and recorded in ``managers``.
    Progress reports ``asset_preparation`` then ``model_assembly`` per instance. Returns the
    ``add_model`` results (the ``bind`` input) and ``{instance name: shape indices}``.
    """
    from ars.world.robots.manager import build_manager
    imported, entities = [], {}
    for ordinal,instance in enumerate(instances):
        phase('asset_preparation',completed=ordinal,total=len(instances),entity=instance.name)
        manager=build_manager(managers,instance.source_root,cache)
        prepared = manager.prepare(instance.pack, instance.pack_sha256, passive=passive, initial_joints=instance.initial_joints,
                                   base_mode=instance.base, initial_ctrl=getattr(instance, 'initial_ctrl', None),
                                   controller_mode=instance.controller_mode)
        # Passive objects declare no attachments (SceneConfig rejects them).
        for attachment in instance.attachments:
            prepared = compose_attachment(manager, managers, cache, prepared, attachment)
        phase('model_assembly',completed=ordinal,total=len(instances),entity=instance.name)
        shape_start = builder.shape_count
        imported.append(add_model(builder, instance, prepared, solver, force_sdf=force_sdf))
        entities[instance.name] = tuple(range(shape_start,builder.shape_count))
    return imported, entities


def _index(labels, worlds):
    """(instance, last label component, world) -> label indices; ``worlds`` None means a single world."""
    table = {}
    for index, label in enumerate(labels):
        head, _, tail = label.partition('/')
        table.setdefault((head, tail.rsplit('/', 1)[-1], int(worlds[index]) if worlds is not None else 0), []).append(index)
    return table


def _match(table, labels, instance, name, world):
    """Indices of '<instance>/.../<name>' labels in ``world`` (hyphens in MJCF names become underscores)."""
    leaf = name.replace('-', '_')
    return [i for i in table.get((instance, leaf.rsplit('/', 1)[-1], world), ()) if labels[i].endswith('/' + leaf)]


def _on_site_body(matches, shape_body, body_labels, ir, site):
    """Site shapes among ``matches`` that sit on the site's own body: a name that is a '/'-suffix of another (an MJCF
    attach prefix, e.g. `attachment_site` and `F0/attachment_site`) is told apart by its body (world = -1)."""
    if site["bodyid"] == 0:
        return [i for i in matches if shape_body[i] < 0]
    leaf = '/' + next(b["name"] for b in ir.bodies if b["id"] == site["bodyid"]).replace('-', '_')
    return [i for i in matches if shape_body[i] >= 0 and body_labels[shape_body[i]].endswith(leaf)]


def _render_records(prepared):
    """``base.contracts.render.source_material.render_record`` of each MJCF geom that has one: [(render name, record)]."""
    from mujoco import mjtGeom
    from ars.base.contracts.render.source_material import render_record
    ir = prepared.ir
    root = Path(prepared.xml).parent
    textures = {t['name']: dict(path=str((root / t['file']).resolve()) if t['file'] else None, type=t['type'])
                for t in ir.resources['textures']}
    out = []
    for geom in ir.geometries:
        material = ir.resources['materials'][geom['matid']] if geom['matid'] >= 0 else {}
        obj = ir.resources['meshes'][geom['dataid']]['file'] if geom['type'] == int(mjtGeom.mjGEOM_MESH) else None
        record = render_record(material, textures, root / obj if obj else None, geom['rgba'], geom['size'],
                               prepared.directory, prepared.directory / 'render-textures')
        if record is not None:
            out.append((geom['render_name'], record))
    return out


def _render_materials(labels, shapes, instance, records, world):
    return {index: record for name, record in records for index in _match(shapes, labels, instance.name, name, world)}


def object_render_materials(model, pending, *, replicated=False):
    """Render records (``_render_records``; MJCF rgba is sRGB, as in robot packs) of passive objects by shape index;
    robots keep theirs in their binding."""
    labels = list(model.shape_label)
    shapes = _index(labels, model.shape_world.numpy() if replicated else None)
    result = {}
    for instance, prepared in pending:
        records = _render_records(prepared)
        for world in range(model.world_count if replicated else 1):
            result.update(_render_materials(labels, shapes, instance, records, world))
    return result


def object_render_skins(model, pending):
    """Passive skins in a single render world, bound to Newton's body slots."""
    from ars.world.assets.mjcf.skin import bind_skins
    return tuple(bind_skins(pending, model.body_label))


def object_render_srgb(model, pending, *, replicated=False):
    """Shapes of passive objects whose colour is one of their MJCF rgba values (``_render_srgb``, the robots' rule,
    which also covers unnamed geoms): sRGB. Robots keep theirs in their binding."""
    owned = {}
    for (name, _, w), indices in _index(list(model.shape_label), model.shape_world.numpy() if replicated else None).items():
        owned.setdefault((name, w), []).extend(indices)
    colors = model.shape_color.numpy()
    return tuple(sorted(i for instance, prepared in pending for world in range(model.world_count if replicated else 1)
                        for i in _render_srgb(owned.get((instance.name, world), ()), colors, prepared.ir)))


def _render_srgb(owned, colors, ir):
    """Shapes of one robot instance whose colour is one of its MJCF rgba values (geom or material): a display colour,
    which MuJoCo writes to the framebuffer unconverted, so pack authors pick sRGB values. A geom with neither keeps the
    colour Newton read from its mesh file (e.g. a linear MTL ``Kd`` written by world.assets.build.gltf_import), which stays linear.
    Unnamed geoms get Newton-made labels, so shapes are matched by colour, not by name. ``owned``: the instance's shape
    indices in one world, grouped once by bind (a scan of the whole label table per world was quadratic in the worlds)."""
    explicit = set()
    for geom in ir.geometries:
        default_rgba = list(geom['rgba']) == [.5, .5, .5, 1.]
        if geom['matid'] >= 0 or not default_rgba:
            rgba = ir.resources['materials'][geom['matid']]['rgba'] if geom['matid'] >= 0 and default_rgba else geom['rgba']
            explicit.add(tuple(round(float(c), 5) for c in rgba[:3]))
    return tuple(sorted(int(i) for i in owned if tuple(round(float(c), 5) for c in colors[i][:3]) in explicit))


def bind(model, pending, *, replicated=False):
    """One CompiledRobotBinding per (world, instance); label tables built once keep this linear in the world count."""
    # Newton omits actuator attributes when no imported model declares actuators.
    labels = list(getattr(model.mujoco, "actuator_label", ()))
    qstarts = model.joint_q_start.numpy()
    dstarts = model.joint_qd_start.numpy()
    joint_labels, shape_labels = list(model.joint_label), list(model.shape_label)
    body_labels = list(model.body_label)
    bodies = _index(body_labels, model.body_world.numpy() if replicated else None)
    joints = _index(joint_labels, model.joint_world.numpy() if replicated else None)
    shapes = _index(shape_labels, model.shape_world.numpy() if replicated else None)
    # MJCF keeps site and geom names in separate namespaces: a site binds only to a site shape.
    import newton
    site_shapes = (model.shape_flags.numpy() & int(newton.ShapeFlags.SITE)) != 0
    shape_body = model.shape_body.numpy()
    colors = model.shape_color.numpy()
    actuator_worlds = model.mujoco.actuator_world.numpy() if replicated and labels else None
    actuators_by_label = {}
    for index, label in enumerate(labels):
        actuators_by_label.setdefault((label, int(actuator_worlds[index]) if replicated else 0), []).append(index)
    import json
    from ars.base.contracts.robots.parts import value
    supports = {}
    for instance, prepared in pending:
        if not prepared.ir.semantics.get('base'):
            continue
        from ars.world.robots.adapters.verified import support_timestep
        folder = Path(instance.pack).parent
        if (folder / 'part.json').is_file():
            part = json.loads((folder / 'part.json').read_bytes())
            supports[instance.name] = {'class': value(part.get('tags', {}).get('ars:class')),
                                       'properties': part.get('properties', {})}
            if 'locomotion' in part.get('controllers', {}):
                supports[instance.name]['locomotion'] = str(folder / part['controllers']['locomotion'])
        if (folder / 'provenance.json').is_file():
            support = json.loads((folder / 'provenance.json').read_bytes()).get('support')
            if support:
                supports[instance.name] = support
        if (supports.get(instance.name, {}).get('class') or '').startswith('support.mobile_base'):
            supports[instance.name] = {**supports[instance.name], 'timestep_s': support_timestep(folder)}
    render_records = {instance.name: _render_records(prepared) for instance, prepared in pending}
    owned = {}
    for (name, _, w), indices in shapes.items():
        owned.setdefault((name, w), []).extend(indices)
    # RobotModelIR.sha256 serialises and hashes the whole IR on every access: once per instance, not per world.
    model_sha256 = {instance.name: prepared.ir.sha256 for instance, prepared in pending}
    result = []
    for world, instance, prepared in ((w, i, p) for w in range(model.world_count if replicated else 1) for i,p in pending):
        ir = prepared.ir
        coords, dofs, actuators, ranges, initial, sites = {}, {}, {}, {}, {}, {}
        home = next(k for k in ir.keyframes if k["name"] == ir.semantics["home"])
        for j in ir.joints:
            matches = _match(joints, joint_labels, instance.name, j["name"], world)
            if len(matches) != 1:
                raise ValueError("joint binding is not unique")
            coords[j["name"]] = int(qstarts[matches[0]])
            dofs[j["name"]] = int(dstarts[matches[0]])
        for a in ir.actuators:
            matches = actuators_by_label.get((instance.name+"/"+a["name"], world), [])
            if len(matches) != 1:
                raise ValueError("actuator binding is not unique")
            actuators[a["name"]] = matches[0]
            ranges[a["name"]] = a["ctrlrange"] if a["ctrllimited"] else None
            initial[a["name"]] = home["ctrl"][a["id"]]
        for site in ir.sites:
            matches = [i for i in _match(shapes, shape_labels, instance.name, site["name"], world) if site_shapes[i]]
            if len(matches) > 1:
                matches = _on_site_body(matches, shape_body, body_labels, ir, site)
            if len(matches) != 1:
                raise ValueError("site binding is not unique")
            sites[site["name"]] = matches[0]
        chassis_id, com = None, (0., 0., 0.)
        if 'base' in ir.semantics:
            from ars.world.robots.virtual_base import joint_names
            chain = joint_names(ir.semantics['base']['kind'])
            parent = next(b['id'] for b in ir.bodies if b['name'] == chain[-1] + '_link') if chain else 0
            chassis = next(b for b in ir.bodies if b['id'] and b['parentid'] == parent)
            chassis_id, = [i for i in _match(bodies, body_labels, instance.name, chassis['name'], world)
                           if body_labels[i].endswith(_body_path(ir, chassis))]
            com = tuple(chassis['ipos'])
        result.append(CompiledRobotBinding(instance.name, model_sha256[instance.name], ir.source, coords, dofs, actuators, ranges, initial, sites, ir.capabilities, world, ir.semantics, str(prepared.xml), tuple(instance.position)+tuple(instance.quaternion), _render_materials(shape_labels, shapes, instance, render_records[instance.name], world), chassis_id, com, supports.get(instance.name, {}),
                                           render_srgb=_render_srgb(owned.get((instance.name, world), ()), colors, ir)))
    return tuple(result)
