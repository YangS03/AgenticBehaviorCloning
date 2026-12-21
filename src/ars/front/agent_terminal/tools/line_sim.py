"""Headless plain-MuJoCo scene compile and line-local `ars_scene` / `ars_state` snapshots.

Used on worker lines (git worktrees with no live editor): every scene write compiles the committed line in plain MuJoCo
to catch broken MJCF/meshes/joints immediately, and `ars_scene` / `ars_state` read the line's own committed scene rather
than the parent's live editor. Also reused by PR3's merge physical preview.
"""
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from ars.world.physics.probes.settled_pose import settled_pose
from ars.base.contracts.scene.config import implicit_ground_height
from ars.base.contracts.scene.repo import resolve_reference

HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
FREE = int(mujoco.mjtJoint.mjJNT_FREE)
BALL = int(mujoco.mjtJoint.mjJNT_BALL)
G = mujoco.mjtGeom


def _xyzw_to_wxyz(q):
    x, y, z, w = [float(v) for v in q]
    return [w, x, y, z]


def _wxyz_to_xyzw(q):
    w, x, y, z = [float(v) for v in q]
    return [x, y, z, w]


def _load_spec(entry):
    spec = mujoco.MjSpec.from_file(str(entry))
    base = Path(entry).parent
    for key in ('meshdir', 'texturedir'):
        value = getattr(spec, key) or ''
        if not Path(value).is_absolute():
            setattr(spec, key, str((base / value).resolve()))
    return spec


def _resolve_entity_entry(root, item):
    pack = resolve_reference(root, item['pack'])
    manifest = json.loads(pack.read_text(encoding='utf-8'))
    src_root = resolve_reference(root, item.get('source_root', '.'))
    entry = src_root / manifest['entry']
    sem_path = pack.parent / manifest['semantics'] if manifest.get('semantics') else None
    semantics = json.loads(sem_path.read_text(encoding='utf-8')) if sem_path and sem_path.is_file() else {}
    return entry, manifest, semantics


def compile_line(scene_json_or_repo, *, ground=True, disable_filterparent=False):
    """Compile a scene file (or SceneRepo) in plain MuJoCo and run `mj_forward` at its initial state.

    Returns (model, data, info) where `info` describes objects, robots, and scene metadata.
    """
    scene_path = Path(scene_json_or_repo.scene_json if hasattr(scene_json_or_repo, 'scene_json') else scene_json_or_repo).resolve()
    root = scene_path.parent
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    world = mujoco.MjSpec()
    height = implicit_ground_height(scene)
    if ground and height is not None:
        world.worldbody.add_geom(name='recon_ground', type=G.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, float(height)])

    entities = []
    for collection in ('objects', 'robots'):
        for item in scene.get(collection) or ():
            name = item['name']
            entry, manifest, semantics = _resolve_entity_entry(root, item)
            pos = [float(v) for v in item.get('position', [0.0, 0.0, 0.0])]
            quat = [float(v) for v in item.get('quaternion', [0.0, 0.0, 0.0, 1.0])]
            frame = world.worldbody.add_frame(pos=pos, quat=_xyzw_to_wxyz(quat))
            world.attach(_load_spec(entry), frame=frame, prefix=f'{name}/')
            entities.append(dict(name=name, collection=collection, item=item, entry=entry,
                                 manifest=manifest, semantics=semantics, pos=pos, quat=quat))

    model = world.compile()
    if disable_filterparent:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    data = mujoco.MjData(model)
    # Apply initial_joints (absolute qpos by MJCF joint name, prefixed by `<entity>/`).
    for ent in entities:
        prefix = f"{ent['name']}/"
        init_j = ent['item'].get('initial_joints') or {}
        for jname, val in init_j.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{prefix}{jname}')
            if jid < 0:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0 and model.jnt_type[jid] in (HINGE, SLIDE):
                data.qpos[model.jnt_qposadr[jid]] = float(val)
    mujoco.mj_forward(model, data)
    return model, data, dict(scene=scene, root=root, entities=entities)


def _geom_aabb(model, data, gid):
    """World-space [min_xyz, max_xyz] of geom `gid`."""
    gtype = int(model.geom_type[gid])
    if gtype == G.mjGEOM_PLANE:
        return None
    try:
        from ars.world.assets.mjcf.surface import geom_world_mesh
        verts, _ = geom_world_mesh(model, data, gid)
        if verts is not None and len(verts):
            return verts.min(axis=0), verts.max(axis=0)
    except Exception:
        pass
    c = np.asarray(data.geom_xpos[gid], dtype=float)
    r = float(model.geom_rbound[gid])
    if r <= 0:
        r = float(np.linalg.norm(model.geom_size[gid]))
    return c - r, c + r


def _entity_bodies(model, name):
    prefix = f'{name}/'
    return [b for b in range(1, model.nbody) if (model.body(b).name or '').startswith(prefix)]


def _entity_aabb(model, data, body_ids):
    body_set = set(body_ids)
    mins, maxs = [], []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) not in body_set:
            continue
        box = _geom_aabb(model, data, g)
        if box is not None:
            mins.append(box[0])
            maxs.append(box[1])
    if not mins:
        return None
    lo = np.min(np.vstack(mins), axis=0)
    hi = np.max(np.vstack(maxs), axis=0)
    return [[round(float(v), 6) for v in lo], [round(float(v), 6) for v in hi]]


def _body_pose_xyzw(data, bid):
    p = [round(float(v), 6) for v in data.xpos[bid]]
    q = [round(float(v), 6) for v in _wxyz_to_xyzw(data.xquat[bid])]
    return p + q


def _jtype_name(jtype):
    return {HINGE: 'hinge', SLIDE: 'slide', FREE: 'free', BALL: 'ball'}.get(int(jtype), str(int(jtype)))


def line_scene_snapshot(repo):
    """Build an `ars_scene` response directly from the line worktree's committed scene + headless MuJoCo compile."""
    model, data, info = compile_line(repo)
    scene = info['scene']
    head = repo.head() or 'uncommitted'
    control_hz = float(scene.get('control_hz') or 20.0)

    articulated = []
    robots = []
    static_entities = []
    draggable = []
    placement = {}

    for ent in info['entities']:
        name = ent['name']
        prefix = f'{name}/'
        bodies = _entity_bodies(model, name)
        root_b = bodies[0] if bodies else None
        pose = _body_pose_xyzw(data, root_b) if root_b is not None else [*ent['pos'], *ent['quat']]
        aabb = _entity_aabb(model, data, bodies) if bodies else None
        placement[name] = dict(pose=pose, **({'aabb': aabb} if aabb is not None else {}))

        jids = [j for j in range(model.njnt) if (model.joint(j).name or '').startswith(prefix)]
        has_free = any(int(model.jnt_type[j]) == FREE for j in jids)
        art_jids = [j for j in jids if int(model.jnt_type[j]) in (HINGE, SLIDE, BALL)]
        if ent['collection'] == 'robots':
            robots.append(dict(instance=name, tcp=ent['semantics'].get('tcp'), arm_actuators=None,
                               gripper_actuators=None, ranges=None))
            continue
        if art_jids:
            joints = []
            for j in art_jids:
                jname = (model.joint(j).name or '')[len(prefix):]
                bname = (model.body(model.jnt_bodyid[j]).name or '')[len(prefix):]
                lim = [[round(float(model.jnt_range[j][0]), 6), round(float(model.jnt_range[j][1]), 6)]] if model.jnt_limited[j] else [[None, None]]
                joints.append(dict(label=jname, type=_jtype_name(model.jnt_type[j]), child=bname, limits=lim))
            articulated.append(dict(entity=name, kind='object', movable_joints=joints,
                                    movable_bodies=[(model.body(b).name or '')[len(prefix):] for b in bodies],
                                    actuators=[]))
        elif has_free:
            draggable.append(name)
        else:
            static_entities.append(name)

    return dict(
        schema='ars.agent-scene.v1',
        scene_version=head[:12],
        units={'length': 'm', 'angle': 'rad', 'quaternion': 'xyzw', 'up': 'Z'},
        control_dt_s=round(1.0 / control_hz, 6) if control_hz > 0 else 0.05,
        time=dict(step=0, time_s=0.0, playback='line'),
        control=dict(held=False, by=None),
        articulated_entities=articulated,
        robots=robots,
        static_entities=static_entities,
        draggable_free_bodies=draggable,
        capabilities=dict(line=True, live_sim=False),
        placement=placement,
        history=dict(version=0, can_undo=False, can_redo=False, records=0),
    )


def line_state_snapshot(repo, entity=None):
    """Build an `ars_state` response directly from the line worktree's committed scene + headless MuJoCo compile."""
    from ..session.common import ToolError
    model, data, info = compile_line(repo)
    scene = info['scene']
    head = repo.head() or 'uncommitted'
    control_hz = float(scene.get('control_hz') or 20.0)
    by_name = {ent['name']: ent for ent in info['entities']}
    if entity is not None and entity not in by_name:
        raise ToolError(f'unknown entity {entity!r} on line (available: {sorted(by_name)})', tag='structure')

    joints = {}
    robots = []
    free_bodies = {}
    bodies_map = {}

    for ent in info['entities']:
        name = ent['name']
        prefix = f'{name}/'
        b_ids = _entity_bodies(model, name)
        jids = [j for j in range(model.njnt) if (model.joint(j).name or '').startswith(prefix)]
        jvals = {}
        has_free = False
        for j in jids:
            jt = int(model.jnt_type[j])
            adr = int(model.jnt_qposadr[j])
            if jt == FREE:
                has_free = True
            elif jt in (HINGE, SLIDE):
                jvals[(model.joint(j).name or '')[len(prefix):]] = round(float(data.qpos[adr]), 5)
            elif jt == BALL:
                jvals[(model.joint(j).name or '')[len(prefix):]] = [round(float(v), 5) for v in data.qpos[adr:adr + 4]]
        if ent['collection'] == 'robots':
            root_b = b_ids[0] if b_ids else None
            robots.append(dict(instance=name, tcp=ent['semantics'].get('tcp'),
                               pose=_body_pose_xyzw(data, root_b) if root_b is not None else [*ent['pos'], *ent['quat']],
                               inputs={}))
            if entity is None or entity == name:
                joints[name] = jvals
            if entity == name:
                bodies_map = {(model.body(b).name or ''): _body_pose_xyzw(data, b) for b in b_ids}
        else:
            if jvals and (entity is None or entity == name):
                joints[name] = jvals
            if has_free and b_ids and (entity is None or entity == name):
                free_bodies[name] = dict(pose=_body_pose_xyzw(data, b_ids[0]),
                                         linear_velocity=[0.0, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0])
            elif entity == name and b_ids:
                bodies_map = {(model.body(b).name or ''): _body_pose_xyzw(data, b) for b in b_ids}

    result = dict(
        step=0,
        time_s=0.0,
        control_dt_s=round(1.0 / control_hz, 6) if control_hz > 0 else 0.05,
        playback='line',
        history_version=0,
        scene_version=head[:12],
        control=dict(held=False, by=None),
        joints=joints,
        body_drag=None,
        tcp_goals=None,
        robots=robots,
    )
    if free_bodies:
        result['free_bodies'] = free_bodies
    if bodies_map:
        result['bodies'] = bodies_map
    return result


_BEFORE_CACHE = {}
_BEFORE_CACHE_LIMIT = 8
_NON_PHYSICS_PREFIXES = ('evidence/',)
_NON_PHYSICS_FILES = frozenset({'log.md', '.gitignore'})
_RENDER_SCENE_KEYS = frozenset({'lighting', 'cameras', 'camera_rig'})


def _is_render_only_merge(repo, mine_sha, tree_sha, diff):
    if diff is None:
        return False
    if diff.get('added') or diff.get('removed') or diff.get('moved') or diff.get('changed') or diff.get('params'):
        return False
    files = [f['path'] for f in diff.get('files') or ()]
    if not files:
        return True
    for path in files:
        if path == repo.scene_name:
            try:
                before = repo.scene(mine_sha)
                after = json.loads(repo.show(tree_sha, repo.scene_name))
            except Exception:
                return False
            changed_keys = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
            if not (changed_keys <= _RENDER_SCENE_KEYS):
                return False
        elif path in _NON_PHYSICS_FILES or any(path.startswith(p) for p in _NON_PHYSICS_PREFIXES):
            continue
        else:
            return False
    return True


def _entity_of_name(prefixed_name):
    return prefixed_name.split('/', 1)[0] if '/' in prefixed_name else prefixed_name


def _quat_angle_deg(q1, q2):
    return float(np.degrees(2.0 * np.arccos(min(1.0, abs(float(np.dot(q1, q2)))))))


def _hold_joints(model, data, held_entities):
    """Lock all joints belonging to `held_entities` in place during a settle step."""
    held = []
    prefixes = tuple(f'{e}/' for e in held_entities)
    if not prefixes:
        return held
    for j in range(model.njnt):
        jname = model.joint(j).name or ''
        bname = model.body(int(model.jnt_bodyid[j])).name or ''
        if jname.startswith(prefixes) or bname.startswith(prefixes):
            dadr = int(model.jnt_dofadr[j])
            qadr = int(model.jnt_qposadr[j])
            jt = int(model.jnt_type[j])
            ndof = {FREE: 6, BALL: 3, HINGE: 1, SLIDE: 1}.get(jt, 1)
            nq = {FREE: 7, BALL: 4, HINGE: 1, SLIDE: 1}.get(jt, 1)
            model.dof_armature[dadr:dadr + ndof] = 1e6
            held.append((qadr, nq, dadr, ndof, data.qpos[qadr:qadr + nq].copy()))
    return held


def settle_objects(scene_json_or_repo, names=None, *, max_s=12.0, vel_tol=1e-3, ang_vel_tol=1e-2,
                   max_disp_m=0.05, max_rot_deg=30.0):
    """In-process C-MuJoCo settle bake for free-root objects in `names` (or all free objects when None).

    Steps up to `max_s` s (stopping early once every target free body's linear/angular speed stays below
    `vel_tol`/`ang_vel_tol` for two 0.05 s chunks), computes exact updated scene.json `(position, quaternion)` via
    `T_scene_1 = T_root_1 @ inv(T_root_0) @ T_scene_0`, and aborts any body that tips (> `max_rot_deg`), drops/moves
    off the expected support (> `max_disp_m`), or goes non-finite. Returns `{settled, aborted, elapsed_ms}` without writing files."""
    import time
    t0 = time.monotonic()
    model, data, info = compile_line(scene_json_or_repo, ground=True, disable_filterparent=True)
    robot_names = {ent['name'] for ent in info['entities'] if ent['collection'] == 'robots'}
    ent_by_name = {ent['name']: ent for ent in info['entities'] if ent['collection'] != 'robots'}
    want = set(names) if names is not None else set(ent_by_name)
    owners = {int(b): _entity_of_name(model.body(b).name) for b in model.jnt_bodyid[model.jnt_type == FREE]}
    targets = [b for b, owner in owners.items() if owner in want and owner in ent_by_name]
    root_counts = Counter(owners.values())
    if not targets:
        return dict(settled={}, aborted={}, elapsed_ms=round((time.monotonic() - t0) * 1000.0, 1))

    held_entities = set(robot_names) | (set(ent_by_name) - {owners[b] for b in targets})
    held = _hold_joints(model, data, held_entities)

    init = {}
    for bid in targets:
        dadr = model.jnt_dofadr[model.body_jntadr[bid]]
        ent = ent_by_name[owners[bid]]
        init[bid] = (dadr, data.xpos[bid].copy(), data.xquat[bid].copy(),
                     np.asarray(ent['pos'], dtype=float), np.asarray(ent['quat'], dtype=float))

    dt = float(model.opt.timestep)
    total_steps = max(1, int(round(float(max_s) / dt)))
    chunk_steps = max(1, int(round(0.05 / dt)))
    min_steps = max(1, int(round(0.10 / dt)))
    quiet_chunks = 0
    stepped = 0
    quiet = {}
    original_support = {}
    from ars.world.physics.probes.stability_causes import below, round_body, support_id
    max_tilt = dict.fromkeys(targets, 0.)
    upright = {n: data.xmat[n, 6:].copy() for n in targets if not round_body(model, n)}
    from ars.world.physics.probes.stability import support_bodies
    initial_contacts = support_bodies(model, data)
    for n in targets:
        original_support[n] = initial_contacts.get(n, set())
        if not original_support[n]:
            geom = below(model, data, n)
            if geom >= 0:
                original_support[n] = {support_id(model, geom)}
    while stepped < total_steps:
        nstep = min(chunk_steps, total_steps - stepped)
        for _ in range(nstep):
            mujoco.mj_step(model, data)
            for qadr, nq, dadr, ndof, q0 in held:
                data.qpos[qadr:qadr + nq] = q0
                data.qvel[dadr:dadr + ndof] = 0.0
        stepped += nstep
        for n, axis in upright.items():
            cosine = axis @ data.xmat[n, 6:]
            max_tilt[n] = max(max_tilt[n], np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        if not bool(np.all(np.isfinite(data.qpos))):
            break
        if stepped >= min_steps:
            all_quiet = True
            for n in targets:
                dadr = init[n][0]
                v_lin = float(np.linalg.norm(data.qvel[dadr:dadr + 3]))
                v_ang = float(np.linalg.norm(data.qvel[dadr + 3:dadr + 6]))
                quiet[n] = quiet.get(n, 0) + 1 if v_lin < vel_tol and v_ang < ang_vel_tol else 0
                all_quiet &= quiet[n] > 0
            quiet_chunks = quiet_chunks + 1 if all_quiet else 0
            if quiet_chunks >= 2:
                break
    if held:
        mujoco.mj_forward(model, data)

    settled, aborted = {}, {}
    for n in targets:
        dadr, p0, q0, pos_s0, quat_s0 = init[n]
        p1, q1 = data.xpos[n].copy(), data.xquat[n].copy()
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(q1))):
            aborted[owners[n]] = dict(reason='nonfinite')
            continue
        disp = float(np.linalg.norm(p1 - p0))
        rot = _quat_angle_deg(q1, q0)
        speed = float(np.linalg.norm(data.qvel[dadr:dadr + 3]))
        if max_tilt[n] > max_rot_deg:
            aborted[owners[n]] = dict(reason='tipped', rotation_deg=round(rot, 2), displacement_m=round(disp, 5))
            continue
        supports = support_bodies(model, data).get(n, set())
        caught = supports & original_support[n]
        if disp > max_disp_m and not caught:
            aborted[owners[n]] = dict(reason='fell', displacement_m=round(disp, 5), rotation_deg=round(rot, 2))
            continue
        if quiet.get(n, 0) < 2 or not supports:
            continue
        if disp < 5e-4 and rot < 0.25:
            continue
        if root_counts[owners[n]] > 1:
            continue  # A single scene pose cannot encode independent root transforms.
        settled[owners[n]] = dict(
            **settled_pose(p0, q0, p1, q1, pos_s0, quat_s0),
            displacement_m=round(disp, 5),
            rotation_deg=round(rot, 3),
            speed_mps=round(speed, 5),
        )
    return dict(settled=settled, aborted=aborted, elapsed_ms=round((time.monotonic() - t0) * 1000.0, 1))


def apply_settle(scene_json_path, names=None, **kwargs):
    """Run `settle_objects` on `scene_json_path` and write settled `(position, quaternion)` back to `scene.json`."""
    scene_path = Path(scene_json_path)
    report = settle_objects(scene_path, names=names, **kwargs)
    if report['settled']:
        scene = json.loads(scene_path.read_text(encoding='utf-8'))
        for item in scene.get('objects') or ():
            row = report['settled'].get(item.get('name'))
            if row is not None:
                item['position'] = row['position']
                item['quaternion'] = row['quaternion']
        scene_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def _inspect_physics(scene_json_path, *, settle_s=0.5, pen_max_m=0.001, gap_max_m=0.003,
                     disp_max_m=0.001, rot_max_deg=0.5, prop_disp_max_m=0.003, prop_rot_max_deg=2.0,
                     prop_vel_max_mps=1e-3, task_entities=None):
    """Run in-process plain-MuJoCo PHY-01 (penetration), PHY-11 (floating/support), and PHY-02a (settle)."""
    from ars.world.assets.mjcf.surface import floating_parts, penetrations

    model, data, info = compile_line(scene_json_path, ground=True, disable_filterparent=True)
    ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'recon_ground')

    # 1. Penetrations (PHY-01)
    pens = {}
    for a, b, depth in penetrations(model, data):
        if ground_id in (a, b) or model.geom_bodyid[a] == model.geom_bodyid[b]:
            continue
        if depth > pen_max_m:
            ga, gb = model.geom(a).name, model.geom(b).name
            pair = tuple(sorted((ga, gb)))
            pens[pair] = max(pens.get(pair, 0.0), float(depth))

    # 2. Floating / lost support (PHY-11)
    robot_names = {ent['name'] for ent in info['entities'] if ent['collection'] == 'robots'}
    objects = {ent['name']: _entity_bodies(model, ent['name'])
               for ent in info['entities'] if ent['collection'] != 'robots'}
    floating = {}
    if objects:
        for row in floating_parts(model, data, objects, cap=0.1):
            if row['gap_m'] > gap_max_m:
                floating[row['part']] = dict(row, entity=_entity_of_name(row['part']))

    # 3. Settle drift (PHY-02a), holding any robot bodies fixed
    robot_bodies = set()
    for rname in robot_names:
        robot_bodies.update(_entity_bodies(model, rname))
    robot_qpos = _hold_joints(model, data, robot_names)
    free = model.jnt_bodyid[model.jnt_type == FREE]
    bodies = [b for b in free
              if not (model.body(b).name or '').startswith('recon_') and b not in robot_bodies]
    pos0 = data.xpos[bodies].copy() if bodies else np.zeros((0, 3))
    quat0 = data.xquat[bodies].copy() if bodies else np.zeros((0, 4))
    steps = max(1, int(round(float(settle_s) / float(model.opt.timestep))))
    for _ in range(steps):
        mujoco.mj_step(model, data)
        for qadr, nq, dadr, ndof, q0 in robot_qpos:
            data.qpos[qadr:qadr + nq] = q0
            data.qvel[dadr:dadr + ndof] = 0.0
    if robot_qpos:
        mujoco.mj_forward(model, data)

    nan = not bool(np.all(np.isfinite(data.qpos)))
    drifting = {}
    task_set = set(task_entities) if task_entities is not None else set()
    for i, b in enumerate(bodies):
        bname = model.body(b).name or str(b)
        ent = _entity_of_name(bname)
        disp = float(np.linalg.norm(data.xpos[b] - pos0[i]))
        rot = _quat_angle_deg(data.xquat[b], quat0[i])
        is_free_prop = ent not in task_set
        if is_free_prop and not nan:
            dadr = model.jnt_dofadr[model.body_jntadr[b]]
            lin_v = float(np.linalg.norm(data.qvel[dadr:dadr + 3]))
            ang_v = float(np.linalg.norm(data.qvel[dadr + 3:dadr + 6]))
            within_prop = (disp < prop_disp_max_m and rot < prop_rot_max_deg)
            bakeable = (prop_vel_max_mps > 0 and lin_v < prop_vel_max_mps and ang_v < 10.0 * prop_vel_max_mps
                        and disp < 0.05 and rot < 30.0)
            if within_prop or bakeable:
                continue
        if nan or disp >= disp_max_m or rot >= rot_max_deg:
            drifting[bname] = dict(body=bname, entity=ent,
                                   displacement_m=round(disp, 5), rotation_deg=round(rot, 3))

    return dict(pens=pens, floating=floating, drifting=drifting, nan=nan)


def physical_delta(main_repo, tree_sha, *, diff=None, settle_s=0.5, pen_max_m=0.001, gap_max_m=0.003,
                   disp_max_m=0.001, rot_max_deg=0.5, prop_disp_max_m=0.003, prop_rot_max_deg=2.0):
    """In-process plain-MuJoCo delta between main HEAD and candidate merged `tree_sha`:
    new/fixed penetrations (PHY-01), lost/fixed support (PHY-11), and new/fixed settle drift (PHY-02a)."""
    import os
    import tempfile
    import time

    t0 = time.monotonic()
    mine_sha = main_repo.head()
    if _is_render_only_merge(main_repo, mine_sha, tree_sha, diff):
        return dict(ok=True, skipped='render_only', new_penetrations=[], fixed_penetrations=[],
                    lost_support=[], fixed_support=[], new_settle_drift=[], fixed_settle_drift=[],
                    nan=False, elapsed_ms=round((time.monotonic() - t0) * 1000.0, 1))

    cache_key = (str(main_repo.root), mine_sha, settle_s, pen_max_m, gap_max_m, disp_max_m, rot_max_deg,
                 prop_disp_max_m, prop_rot_max_deg)
    before = _BEFORE_CACHE.get(cache_key)
    if before is None:
        before = _inspect_physics(main_repo.scene_json, settle_s=settle_s, pen_max_m=pen_max_m,
                                  gap_max_m=gap_max_m, disp_max_m=disp_max_m, rot_max_deg=rot_max_deg,
                                  prop_disp_max_m=prop_disp_max_m, prop_rot_max_deg=prop_rot_max_deg)
        if len(_BEFORE_CACHE) >= _BEFORE_CACHE_LIMIT:
            _BEFORE_CACHE.pop(next(iter(_BEFORE_CACHE)))
        _BEFORE_CACHE[cache_key] = before

    with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP') or None) as td:
        cand_scene = main_repo.materialise_tree(tree_sha, Path(td) / 'candidate')
        after = _inspect_physics(cand_scene, settle_s=settle_s, pen_max_m=pen_max_m,
                                 gap_max_m=gap_max_m, disp_max_m=disp_max_m, rot_max_deg=rot_max_deg,
                                 prop_disp_max_m=prop_disp_max_m, prop_rot_max_deg=prop_rot_max_deg)

    new_pens = []
    for pair, depth in sorted(after['pens'].items(), key=lambda kv: -kv[1]):
        old_d = before['pens'].get(pair, 0.0)
        if pair not in before['pens'] or depth > old_d + 0.0005:
            new_pens.append(dict(geoms=list(pair), entities=sorted({_entity_of_name(pair[0]), _entity_of_name(pair[1])}),
                                 depth_m=round(depth, 5)))
    fixed_pens = [dict(geoms=list(pair), entities=sorted({_entity_of_name(pair[0]), _entity_of_name(pair[1])}),
                       depth_m=round(depth, 5))
                  for pair, depth in sorted(before['pens'].items(), key=lambda kv: -kv[1])
                  if pair not in after['pens']]

    lost_support = []
    for part, row in sorted(after['floating'].items(), key=lambda kv: -kv[1]['gap_m']):
        old_r = before['floating'].get(part)
        if old_r is None or row['gap_m'] > old_r['gap_m'] + 0.001:
            lost_support.append(row)
    fixed_support = [row for part, row in sorted(before['floating'].items(), key=lambda kv: -kv[1]['gap_m'])
                     if part not in after['floating']]

    new_drift = []
    for bname, row in sorted(after['drifting'].items(), key=lambda kv: -kv[1]['displacement_m']):
        old_r = before['drifting'].get(bname)
        if (old_r is None or row['displacement_m'] > old_r['displacement_m'] + 0.001
                or row['rotation_deg'] > old_r['rotation_deg'] + 0.5):
            new_drift.append(row)
    fixed_drift = [row for bname, row in sorted(before['drifting'].items())
                   if bname not in after['drifting']]

    ok = (not after['nan']) and (not new_pens) and (not lost_support) and (not new_drift)
    return dict(
        ok=ok,
        new_penetrations=new_pens[:20],
        fixed_penetrations=fixed_pens[:20],
        lost_support=lost_support[:20],
        fixed_support=fixed_support[:20],
        new_settle_drift=new_drift[:20],
        fixed_settle_drift=fixed_drift[:20],
        nan=after['nan'],
        elapsed_ms=round((time.monotonic() - t0) * 1000.0, 1),
    )
