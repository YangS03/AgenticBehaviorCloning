"""Builder checks of one reviewed mounting adapter (`mounts`): compose the pair with it and measure.

Rows (`{check, value, unit, threshold, passed, level, formula}` as in `checks`; `passed=None` = reported only):
- `compose`: the pair composes with the candidate adapter (composer seat, home contact, tree load, carry pose and, on a
  mobile base, the measured verification all run inside `compose_tree`); its warnings are listed.
- `footprint.feet`: every support geom touching the parent face lies inside the parent face (the deck slab within
  10 mm of the port plane, or the flange face within 2 mm) plus `mount.foot_overhang_m` (default 0, at most 0.05 m);
  `footprint.overhang`: how far any support geom reaches past that face; over 0.02 m it needs `mount.overhang_reason`.
- `bolts.child` / `bolts.parent`: the declared holes of each side lie on that side's standard pattern (pitch circle
  within 0.5 mm, hole count) when the standard publishes one, else reported; every hole lies inside its plate with at
  least one hole diameter of edge distance.
- `deflection.frame` / `deflection.<cantilever>`: simple beam estimate for the HFS8-4040 load path under the child
  stretched horizontally with its rated payload: posts as one frame (sum of E (I + A d^2)), cantilevers as end-loaded
  beams; TCP displacement <= 2 mm and tilt <= 0.1 deg (designed thresholds).
- `tipping.*`: the composer's mobile-base rows with the arm stretched (unchanged thresholds; warnings by `severity`).
- `task.reach`: each target of the task envelope (8 corners + centre) is reached within 1 mm by at least one working
  TCP frame, `task.shared_centre`: every frame reaches the centre; `task.collision`: no contact between the child and
  the support or the parent at those IK solutions; `sweep.collision`: share of seeded random child configurations
  touching the support or parent (reported).
- `mass` / `com`: total mass and centre of mass of the support (parent port frame), reported.
`passed` is the AND of the blocking rows (compose, footprint, bolts, deflection, task); tipping rows follow `severity`."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ars.world.robots.parts.checks import table_ahead
from ars.world.robots.parts.mounts import corners, read, realise, record_key

G = 9.81
TILT_MAX_RAD = np.radians(0.1)
TCP_DEFLECTION_MAX_M = 0.002
HOLE_TOL_M = 0.0005
FOOT_Z_M = 0.002
OVERHANG_FREE_M = 0.02
FOOT_OVERHANG_MAX_M = 0.05
REACH_M = 1e-3
SWEEP_SAMPLES = 200
TASK_SOURCE = ('designed task: a table top 0.75 m above the floor (common work table height, e.g. EN 527-1 office desk '
               '0.74 m), 0.05-0.35 m in front of the parent deck front edge, |y| <= 0.2 m, up to 0.2 m above the top')


def _row(check, v, unit, threshold, passed, level, formula, **extra):
    return {'check': check, 'value': None if v is None else float(v), 'unit': unit, 'threshold': threshold, 'passed': None if passed is None else bool(passed),
            'level': level, 'formula': formula, **extra}


def face_points(model, data, frame, kind):
    """Parent geometry points within the face slab of the port plane, in the port frame, and the lowest point (floor)."""
    from ars.world.robots.parts.faces import _frame, geom_points
    _, position, rotation = _frame(model, data, frame)
    points = np.vstack([geom_points(model, data, b) for b in range(1, model.nbody)])
    local = (points - position) @ rotation
    slab = 0.010 if kind == 'mech.fixture_top' else 0.002
    return local[np.abs(local[:, 2]) <= slab], float(local[:, 2].min())


def _in_plate(geom, hole):
    """A hole (x, y, d) of the parent port frame in its plate's own frame (a turned plate keeps its holes inside)."""
    w, x, y, z = geom.get('quat', [1, 0, 0, 0])
    return Rotation.from_quat([x, y, z, w]).inv().apply([hole[0] - geom['pos'][0], hole[1] - geom['pos'][1], 0])[:2]


def static_rows(record, parent_model, parent_data, parent_frame, provider_kind, standards, child_standard, parent_standard):
    rows = []
    face, floor = face_points(parent_model, parent_data, parent_frame, provider_kind)
    lo, hi = face[:, :2].min(0), face[:, :2].max(0)
    allowed = float(record['mount'].get('foot_overhang_m', 0.))
    allowed_ok = allowed <= FOOT_OVERHANG_MAX_M
    feet = [g for g in record['geometry'] if corners(g)[:, 2].min() <= FOOT_Z_M]
    out = max((float(np.max(np.r_[lo - c[:, :2].min(0), c[:, :2].max(0) - hi, 0.])) for c in map(corners, feet)), default=np.inf)
    rows.append(_row('footprint.feet', out, 'm', allowed, bool(feet) and allowed_ok and out <= allowed + 1e-6, 'derived',
                     f'support geoms touching the face ({len(feet)}) past the parent face {lo.round(3).tolist()}..{hi.round(3).tolist()} m '
                     f'(port frame); allowed foot_overhang_m <= {FOOT_OVERHANG_MAX_M} m', face_lo=lo.tolist(), face_hi=hi.tolist()))
    every = np.vstack([corners(g) for g in record['geometry']])
    over = float(np.max(np.r_[lo - every[:, :2].min(0), every[:, :2].max(0) - hi, 0.]))
    reason = record['mount'].get('overhang_reason')
    rows.append(_row('footprint.overhang', over, 'm', OVERHANG_FREE_M, over <= OVERHANG_FREE_M or bool(reason), 'derived',
                     'largest reach of any support geom past the parent face; above the threshold it needs mount.overhang_reason',
                     reason=reason))
    for side, standard in (('child', child_standard), ('parent', parent_standard)):
        plates = [p for p in record['parts'] if p['kind'] == 'plate' and p.get('side') == side]
        holes = [(p, h) for p in plates for h in p['holes']]
        if not holes:
            rows.append(_row(f'bolts.{side}', None, 'm', HOLE_TOL_M, False, 'derived', f'no {side} holes declared'))
            continue
        inside = all(abs(l[0]) <= geom['size'][0] - h[2] and abs(l[1]) <= geom['size'][1] - h[2]
                     for p, h in holes for geom in [next(g for g in record['geometry'] if g['name'] == p['name'])]
                     for l in [_in_plate(geom, h)])
        row = standards['standards'].get(standard or '', {})
        if side == 'child':
            offset, yaw = record['mount']['offset_m'], record['mount']['yaw_deg']
            inverse = Rotation.from_euler('z', yaw, degrees=True).inv()
            local = [inverse.apply([h[0] - offset[0], h[1] - offset[1], 0])[:2] for _, h in holes]
        else:
            local = [np.array(h[:2]) for _, h in holes]
        if 'pitch_circle_mm' in row and 'holes' in row:
            # The standard's pattern is centred on the port origin: one plate carries it.
            pcd = row['pitch_circle_mm'] / 1000
            error = max(abs(float(np.linalg.norm(l)) - pcd / 2) for l in local)
            count = len(holes)
            passed = inside and len(plates) == 1 and count == row['holes'] and error <= HOLE_TOL_M
            rows.append(_row(f'bolts.{side}', error, 'm', HOLE_TOL_M, passed, 'derived',
                             f'{side} holes ({count} on {len(plates)} plate) vs standard {standard} (pitch circle {row["pitch_circle_mm"]} mm, '
                             f'{row["holes"]} holes; {row["source"]}); hole centres at least one diameter inside their plate: {inside}'))
        else:
            rows.append(_row(f'bolts.{side}', None, 'm', HOLE_TOL_M, inside, 'derived',
                             f'{side} standard {standard!r} publishes no pattern: {len(holes)} holes as designed (see references); '
                             f'hole centres at least one diameter inside their plate: {inside}', unverified=True))
    mass, com = record['mass_kg'], record['com_m']
    rows.append(_row('mass', mass, 'kg', None, None, 'derived', 'sum of declared geom masses (catalogue linear mass x length, density x volume)'))
    rows.append(_row('com', None, 'm', None, None, 'derived', 'support centre of mass in the parent port frame', com_m=com))
    return rows, dict(face_lo=lo, face_hi=hi, floor=floor)


def deflection_rows(record, child_mass, payload, reach):
    """Beam estimate of the support's load path: posts as one frame, cantilevers end loaded."""
    from ars.world.robots.parts.mounts import SECTION
    rows = []
    E = record['modulus']['aluminium']
    moment = G * (child_mass * reach / 2 + payload * reach)
    posts = [p for p in record['parts'] if p.get('role') == 'post']
    formula = (f"M = g (m_child r/2 + m_payload r) = {moment:.1f} N m (m_child {child_mass:.2f} kg, payload {payload:.2f} kg, r {reach:.3f} m "
               f"horizontal TCP reach); {record['modulus']['source']}")
    if posts:
        sec = SECTION[posts[0]['profile']]
        xy = np.array([p['start'][:2] for p in posts]); centre = xy.mean(0)
        EI = min(sum(E * (sec['inertia_m4'] + sec['area_m2'] * d ** 2) for d in (xy - centre)[:, axis]) for axis in (0, 1))
        L = max(p['length_m'] for p in posts)
        tilt = moment * L / EI
        tcp = moment * L ** 2 / (2 * EI) + tilt * reach
        rows.append(_row('deflection.frame', tcp, 'm', TCP_DEFLECTION_MAX_M, bool(tcp <= TCP_DEFLECTION_MAX_M and tilt <= TILT_MAX_RAD), 'derived',
                         f'{len(posts)} posts {L:.3f} m as one frame, EI = sum E (I + A d^2) = {EI:.4g} N m^2 ({sec["source"]}); '
                         f'tilt M L/EI = {np.degrees(tilt):.4f} deg (<= 0.1 deg), TCP M L^2/2EI + tilt r; ' + formula,
                         tilt_deg=float(np.degrees(tilt))))
    else:
        rows.append(_row('deflection.frame', None, 'm', TCP_DEFLECTION_MAX_M, None, 'derived', 'no posts declared: plate adapter, not estimated'))
    cantilevers = [p for p in record['parts'] if p.get('role') == 'cantilever']
    for p in cantilevers:
        sec = SECTION[p['profile']]; EI = E * sec['inertia_m4']
        a = p.get('span_m', p['length_m'])
        W = G * (child_mass / len(cantilevers) + payload)
        Mc = G * (child_mass / len(cantilevers) * reach / 2 + payload * reach)
        tilt = W * a ** 2 / (2 * EI) + Mc * a / EI
        tcp = W * a ** 3 / (3 * EI) + Mc * a ** 2 / (2 * EI) + tilt * reach
        rows.append(_row(f'deflection.{p["name"]}', tcp, 'm', TCP_DEFLECTION_MAX_M, bool(tcp <= TCP_DEFLECTION_MAX_M and tilt <= TILT_MAX_RAD), 'derived',
                         f'cantilever span {a:.3f} m, end load W = {W:.1f} N and moment {Mc:.1f} N m; tilt W a^2/2EI + M a/EI = '
                         f'{np.degrees(tilt):.4f} deg; TCP W a^3/3EI + M a^2/2EI + tilt r', tilt_deg=float(np.degrees(tilt))))
    return rows


def _ik(model, data, frame, target, home, rng, free=None):
    """Damped least squares position IK of one TCP frame from up to 8 seeds: (residual, qpos) of the first solution
    within REACH_M that `free()` accepts (collision-free), else of the best residual."""
    import mujoco
    site = model.site(frame['site']).id
    joints = [model.joint(j) for j in frame['joints']]
    qadr = np.array([int(j.qposadr[0]) for j in joints]); dadr = np.array([int(j.dofadr[0]) for j in joints])
    lower = np.array([j.range[0] if j.limited[0] else -np.pi for j in joints]); upper = np.array([j.range[1] if j.limited[0] else np.pi for j in joints])
    jacp = np.zeros((3, model.nv))
    best = (np.inf, home.copy())
    for q in [home[qadr], (lower + upper) / 2, *(lower + rng.random(len(joints)) * (upper - lower) for _ in range(14))]:
        for _ in range(200):
            data.qpos[:] = home; data.qpos[qadr] = q
            mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
            error = target - data.site_xpos[site]
            if np.linalg.norm(error) < 0.1 * REACH_M: break
            mujoco.mj_jacSite(model, data, jacp, None, site)
            J = jacp[:, dadr]
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), error), -0.2, 0.2), lower, upper)
        residual = float(np.linalg.norm(error))
        if residual <= REACH_M and (free is None or free()):
            return residual, data.qpos.copy()
        if residual < best[0]:
            best = (residual, data.qpos.copy())
    return best


def _touching(model, data, child, others):
    """Child-vs-(support or parent) contacts at the current qpos: [(child body, other body, depth)]."""
    import mujoco
    mujoco.mj_kinematics(model, data); mujoco.mj_collision(model, data)
    found = []
    for c in data.contact[:data.ncon]:
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        if c.dist < 0 and ((b1 in child and b2 in others) or (b2 in child and b1 in others)):
            found.append((model.body(b1).name, model.body(b2).name, -float(c.dist)))
    return found


def model_rows(pack, record, provenance, task):
    """Task reach, collisions and the horizontal reach used by the deflection estimate, on the composed pack."""
    import mujoco
    from ars.world.robots.parts.checks import _model, working_frames
    from ars.world.robots.parts.compose import singular_frames
    from ars.world.robots.parts.faces import _frame
    mj, data = _model(pack / 'manifest.json')
    home = data.qpos.copy()
    mujoco.mj_kinematics(mj, data)
    edge = provenance['edges'][0]['ports']
    prefix = provenance['instances'][edge['child']]['prefix']
    names = [mj.body(b).name for b in range(mj.nbody)]
    adapter = mj.body(edge['adapter_body']).id
    weld = mj.body_weldid[adapter]
    # Moving child links vs the support (adapter body) and the parent; the child's own static base is neither.
    child = {b for b in range(1, mj.nbody) if names[b].startswith(prefix) and mj.body_weldid[b] != weld}
    static = [b for b in range(1, mj.nbody) if names[b].startswith(prefix) and mj.body_weldid[b] == weld and b != adapter]
    others = {b for b in range(1, mj.nbody) if not names[b].startswith(prefix)} | {adapter}
    semantics = json.loads((pack / 'semantics.json').read_text(encoding='utf-8'))
    frames = {n: f for n, f in working_frames(mj, singular_frames(semantics)).items()
              if any(j.startswith(prefix) for j in f['joints'])}
    _, position, rotation = _frame(mj, data, edge['parent_frame']['frame'])
    rng = np.random.default_rng(0)
    rows = []
    base_xy = np.array([data.xpos[b][:2] for b in static] or [data.xpos[adapter][:2]])
    # Horizontal reach of the child: farthest TCP from its own root bodies over seeded configurations.
    reach, hits, joints = 0., 0, [mj.joint(j) for f in frames.values() for j in f['joints']]
    for _ in range(SWEEP_SAMPLES):
        data.qpos[:] = home
        for j in joints:
            lo, hi = (j.range if j.limited[0] else (-np.pi, np.pi))
            data.qpos[j.qposadr[0]] = lo + rng.random() * (hi - lo)
        hits += bool(_touching(mj, data, child, others))
        for f in frames.values():
            tcp = data.site_xpos[mj.site(f['site']).id][:2]
            reach = max(reach, float(np.min(np.linalg.norm(base_xy - tcp, axis=1))))
    rows.append(_row('sweep.collision', hits / SWEEP_SAMPLES, '', None, None, 'derived',
                     f'share of {SWEEP_SAMPLES} seeded uniform child configurations with a child-vs-support/parent contact (reported)'))
    if task is None or not frames:
        rows.append(_row('task.reach', None, 'm', REACH_M, None, 'derived', 'no task envelope (flange adapter) or no working TCP frame'))
        return rows, reach
    lo, hi = np.array(task['min'], float), np.array(task['max'], float)
    targets = [lo + (hi - lo) * np.array(c) for c in np.ndindex(2, 2, 2)] + [(lo + hi) / 2]
    world = [position + rotation @ t for t in targets]
    per_target, contacts, centre = [], [], {}
    for i, target in enumerate(world):
        best = (np.inf, None, None)
        for name, frame in frames.items():
            residual, qpos = _ik(mj, data, frame, target, home, rng, free=lambda: not _touching(mj, data, child, others))
            if i == len(world) - 1:
                centre[name] = residual
            if residual < best[0]:
                best = (residual, qpos, name)
        per_target.append(best[0])
        if best[1] is not None and best[0] <= REACH_M:
            data.qpos[:] = best[1]
            contacts += [(i, *c) for c in _touching(mj, data, child, others)]
    worst = float(max(per_target))
    rows.append(_row('task.reach', worst, 'm', REACH_M, worst <= REACH_M, 'derived',
                     f'worst over the 8 corners and centre of {lo.round(3).tolist()}..{hi.round(3).tolist()} m (parent port frame) of the best '
                     f'position-IK residual of any working frame ({sorted(frames)}); {task["source"]}', residuals=per_target))
    if len(frames) > 1:
        shared = max(centre.values())
        rows.append(_row('task.shared_centre', shared, 'm', REACH_M, shared <= REACH_M, 'derived', 'every working frame reaches the envelope centre',
                         residuals=centre))
    rows.append(_row('task.collision', len(contacts), 'contacts', 0, not contacts, 'derived',
                     'child-vs-support/parent contacts at the reached task IK solutions (each target: the first collision-free '
                     'solution of 16 seeds, else the best one)', contacts=contacts[:20]))
    return rows, reach


def default_task(face_hi, floor, provider_kind):
    if provider_kind != 'mech.fixture_top':
        return None
    return dict(table_ahead(float(face_hi[0]), floor), source=TASK_SOURCE)


def check(folder, out, *, repo, source_root, cache_root, render=True, values=None, parent=None):
    """Compose the adapter's pair with it at parameter `values` ({name: number}, others at default; passed through the
    composition edge's `adapter.params` like any composer user), measure every row above, write `<out>/checks.json`
    (+ stills), return the report. `parent` ({pack, port}) is the parent a standard adapter is composed on (one of its
    `check_parents`); an exact-pair adapter uses its own."""
    from ars.base.contracts.robots.parts import value
    from ars.world.robots.parts.compose import compiled, compose_tree, prepare_pack
    from ars.world.robots.parts.faces import kinematics, resolve
    from ars.world.robots.parts.ports import read_part, read_standards, select_port
    from ars.world.robots.parts.spec import resolve_part
    folder, out, repo = Path(folder), Path(out).resolve(), Path(repo).resolve()
    reviewed = read(folder / 'adapter.json')
    record = realise(reviewed, values)
    if parent is None and 'standard' in record['parent']:
        raise ValueError(f"{record['id']}: a standard adapter is checked on one of its check_parents")
    record = dict(record, parent=parent or record['parent'])
    out.mkdir(parents=True, exist_ok=True)
    standards = read_standards(repo)
    parent_pack = resolve_part(repo, {'pack': record['parent']['pack']})
    child_pack = resolve_part(repo, {'pack': record['child']['pack']})
    parent_part, child_part = read_part(parent_pack), read_part(child_pack)
    provider = select_port(parent_part, 'provides', None, record['parent']['port'])
    acceptor = select_port(child_part, 'accepts', None, record['child']['port'])
    prepared = prepare_pack(parent_pack, source_root=source_root, cache_root=cache_root, reference_assets=True)
    model = compiled(prepared)
    provider, _ = resolve(model, prepared.ir, provider)
    rows, face = static_rows(record, model, kinematics(model), provider['frame'], provider['kind'], standards,
                             value(acceptor['standard']), value(provider['standard']))
    task = record.get('task') or default_task(face['face_hi'], face['floor'], provider['kind'])
    spec = dict(schema='ars.robot-composition.v1', name=record['id'], root=dict(instance='parent', part=dict(pack=record['parent']['pack'])),
                edges=[dict(parent='parent', port=record['parent']['port'], child_port=record['child']['port'],
                            child=dict(instance='child', part=dict(pack=record['child']['pack'])))])
    if values:
        spec['edges'][0]['adapter'] = {'params': {k: {'value': float(v), 'source': 'mount_checks range variant', 'level': 'designed'}
                                                  for k, v in values.items()}}
    pack = out / 'pack'
    if pack.exists():
        import shutil
        shutil.rmtree(pack)
    try:
        result = compose_tree(spec, pack, repo=repo, source_root=source_root, cache_root=cache_root, adapters={record_key(reviewed): reviewed})
        rows.insert(0, _row('compose', 0, '', None, True, 'derived', 'compose_tree with this adapter', warnings=result.get('warnings', []),
                            seat=result['edges'][0].get('seat')))
        provenance = json.loads((pack / 'provenance.json').read_text(encoding='utf-8'))
        rows += [dict(r, severity='warning') for r in result.get('support_checks', [])]
        measured, reach = model_rows(pack, record, provenance, task)
        rows += measured
    except Exception as error:  # the refusal is the finding
        rows.insert(0, _row('compose', None, '', None, False, 'derived', 'compose_tree with this adapter', error=f'{type(error).__name__}: {error}'[:2000]))
        reach = None
    declared = record['mount'].get('payload_kg')  # {value, source}: a child without a payload port (e.g. a bimanual pack)
    payload = (value(declared) if declared else
               next((value(p['load']['payload_kg']) for p in child_part['ports'] if p['direction'] == 'provides' and 'payload_kg' in p.get('load', {})),
                    value(child_part.get('properties', {}).get('payload_kg', {'value': 0.}))))
    if reach is None:
        rows.append(_row('deflection.frame', None, 'm', TCP_DEFLECTION_MAX_M, False, 'derived', 'not estimated: the pair did not compose'))
    else:
        child_mass = (value(child_part['properties']['mass_kg']) if 'mass_kg' in child_part.get('properties', {}) else
                      sum(b['mass'] for b in prepare_pack(child_pack, source_root=source_root, cache_root=cache_root, reference_assets=True).ir.bodies))
        rows += deflection_rows(record, float(child_mass), float(payload), reach)
    blocking = [r for r in rows if r['check'].split('.')[0] in ('compose', 'footprint', 'bolts', 'deflection', 'task') and r['passed'] is False]
    report = dict(adapter=record['id'], pair=list(record_key(record)), values=record['values'], passed=not blocking, failed=[r['check'] for r in blocking],
                  warnings=[r['check'] for r in rows if r.get('severity') == 'warning' and r['passed'] is False], rows=rows,
                  task=task, mass_kg=record['mass_kg'], com_m=record['com_m'])
    if render and (pack / 'manifest.json').exists():
        report['stills'] = stills(pack, out)
    (out / 'checks.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    return report


def stills(pack, out, size=(640, 480)):
    """Three views of the composed pack at home and a visual-vs-collision overlay (collision geoms red, translucent),
    tiled into `<out>/stills.png`; plain MuJoCo offscreen renders."""
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    from PIL import Image
    from ars.world.robots.parts.checks import _model
    model, data = _model(Path(pack) / 'manifest.json')
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.7  # brighter stills; the pack keeps its own
    mujoco.mj_forward(model, data)
    solid = model.geom_type != int(mujoco.mjtGeom.mjGEOM_PLANE)
    radius = model.geom_rbound[solid][:, None]
    lo, hi = (data.geom_xpos[solid] - radius).min(0), (data.geom_xpos[solid] + radius).max(0)
    centre, extent = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    views = [('iso', 135, -22), ('front', 180, -8), ('side', 90, -8), ('overlay', 135, -22)]
    tiles = []
    renderer = mujoco.Renderer(model, size[1], size[0])
    for name, azimuth, elevation in views:
        camera = mujoco.MjvCamera(); camera.lookat[:] = centre; camera.distance = 0.95 * extent
        camera.azimuth, camera.elevation = azimuth, elevation
        option = mujoco.MjvOption()
        rgba, matid = model.geom_rgba.copy(), model.geom_matid.copy()
        if name == 'overlay':
            option.geomgroup[:] = 1
            collide = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
            model.geom_rgba[collide] = [1, 0.1, 0.1, 0.45]
            model.geom_matid[collide] = -1
        renderer.update_scene(data, camera, option)
        tiles.append(renderer.render().copy())
        model.geom_rgba[:], model.geom_matid[:] = rgba, matid
    renderer.close()
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    path = Path(out) / 'stills.png'
    Image.fromarray(sheet).save(path)
    return str(path)
