"""CPU verification for the single option set of a supported assembly."""
from ars.base.process.watched import watched_run
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from filelock import FileLock
from types import SimpleNamespace

import mujoco
import numpy as np

from ars.world.robots.drives.live import Drive
from ars.world.robots.drives.checklist import segments, skid_motion
from ars.world.robots.model import fingerprint
from ars.world.robots.parts.checks import _row
DRIVE_ATOL = .002
DRIVE_RTOL = .05
DRIVE_MAX_ERROR = .005


def drive_rows(prepared, support, control_hz=100., timestep=None):
    """The flat-ground drive rows at `timestep` (the model's compiled step when None)."""
    spec = mujoco.MjSpec.from_file(str(prepared.xml))
    spec.worldbody.add_geom(name='checklist_floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .01])
    if timestep is not None:
        spec.option.timestep = timestep
    mj_model = spec.compile()
    support = {**support, 'timestep_s': mj_model.opt.timestep}
    binding = SimpleNamespace(semantics=prepared.ir.semantics, support=support, kinematic_xml=str(prepared.xml),
                              coordinates={mj_model.joint(i).name: mj_model.jnt_qposadr[i] for i in range(mj_model.njnt)},
                              dofs={mj_model.joint(i).name: mj_model.jnt_dofadr[i] for i in range(mj_model.njnt)})
    drive = Drive(binding)
    rows = []
    planar = drive.mode == 'dynamic_planar'
    if planar:
        samples = (dict(segment=name, command=command, achieved=velocity)
                   for name, command, velocity in segments(mj_model, None, drive=drive, control_hz=control_hz))
    else:
        samples = skid_motion(mj_model, drive, control_hz=control_hz)
    for sample in samples:
        name, target, achieved = sample['segment'], sample['command'], sample['achieved']
        for axis, v, wanted in zip(('vx', 'vy', 'yaw'), achieved, target):
            threshold = min(DRIVE_MAX_ERROR, DRIVE_ATOL + DRIVE_RTOL * abs(wanted))
            error = abs(v - wanted)
            row = _row(f'drive.{name}.{axis}', error, 'rad/s' if axis == 'yaw' else 'm/s', threshold,
                       bool(error <= threshold), 'measured', 'mean body twist over the final second')
            rows.append(dict(row, measured=float(v), target=wanted))
        if not planar:
            rows.append(_row(f'drive.{name}.wheel_load', min(sample['min_load_N']), 'N', 0, bool(min(sample['min_load_N']) > 0),
                             'measured', 'minimum driven-wheel floor reaction over the segment must be positive'))
            for axis, err in zip(('vx', 'vy', 'yaw'), abs(sample['odometry'] - achieved)):
                rows.append(_row(f'drive.{name}.odometry.{axis}', err, 'rad/s' if axis == 'yaw' else 'm/s',
                                 DRIVE_MAX_ERROR, bool(err <= DRIVE_MAX_ERROR), 'measured', 'encoder versus measured mean body twist'))
    return rows


def checklist_inputs():
    from ars.world.assets.sources import digest
    from ars.base.contracts.robots import acceptance
    from ars.world.robots.parts.playtest import scenarios as playtest_scenarios
    from ars.world.robots.parts import checks
    root = Path(__file__).resolve().parents[3]
    files = [*sorted((root/'world/robots/drives').glob('*.py')),
             root/'base/contracts/robots/acceptance.py', root/'base/contracts/robots/playtest_config.py',
             *(root/'world/robots/parts/playtest'/name for name in ('scenarios.py', 'config.py')),
             *(root/'world/robots/parts'/name for name in ('verification.py', 'support_checks.py', 'checks.py')),
             root/'app/evaluation/robots/free_block.py', root/'app/evaluation/robots/gripper_checklist.py', root/'app/evaluation/robots/playtest.py', root/'world/physics/core/assembly.py']
    thresholds = {module.__name__ + '.' + k: v for module in (checks, acceptance, playtest_scenarios)
                  for k, v in vars(module).items() if k.isupper() and isinstance(v, (int, float))}
    thresholds.update(drive_atol=DRIVE_ATOL, drive_rtol=DRIVE_RTOL, drive_max_error=DRIVE_MAX_ERROR,
                      wheel_load_min_N=0, stance_displacement_m=.001, pose_residual=.001,
                      servo_speed=.001, servo_quiet_s=.5, servo_limit_s=10.)
    return dict(source={p.relative_to(root).as_posix(): digest(p) for p in files}, thresholds=thresholds)


def cached(cache, inputs, measure):
    from ars.base.records.artifacts import atomic_json
    folder = Path(cache) / 'composition-checks'
    folder.mkdir(exist_ok=True, parents=True)
    key = fingerprint(inputs)
    result = folder / (key + '.json')
    with FileLock(str(result) + '.lock'):
        if result.exists():
            return json.loads(result.read_bytes())
        report = dict(measure(), sha256=key)
        if not report.get('transient'):
            atomic_json(result, report)
        return report


def ground_at_home(prepared):
    spec = mujoco.MjSpec.from_file(str(prepared.xml))
    spec.worldbody.add_geom(name='checklist_floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .01])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(prepared.ir.semantics['home']).id)
    mujoco.mj_forward(model, data)
    floor = model.geom('checklist_floor').id
    return min(mujoco.mj_geomDistance(model, data, floor, g, 10., None) for g in range(model.ngeom)
               if model.geom_bodyid[g] and (model.geom_contype[g] or model.geom_conaffinity[g]))


def base_pose(prepared, body_name):
    """World pose (position, Rotation) of one body at the pack's home keyframe (qpos0 when it has none)."""
    from scipy.spatial.transform import Rotation
    model = mujoco.MjModel.from_xml_path(str(prepared.xml))
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, prepared.ir.semantics.get('home', ''))
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_forward(model, data)
    body = model.body(body_name).id
    return data.xpos[body].copy(), Rotation.from_matrix(data.xmat[body].reshape(3, 3))


SUPPORT_CLEARANCE_M = .002


def mounted_root(arm, prefix):
    """The assembly body name of a mounted part's root body."""
    return prefix + next(b for b in arm.ir.bodies if b['id'] and b['parentid'] == 0)['name']


def supported_config(config, prepared, part_root):
    """Fit the grasp checklist's table to the assembly: (config, None), or (config, reason) when it cannot be measured.

    A part's checklist stands its objects on a table whose top is at the part's mount height. On a support that slab,
    or the object itself, can sit inside the support's own bodies (the deck under a mobile arm); the overlap throws the
    floating base off its pose before the grasp starts, and the grasp then measures nothing. The objects must clear the
    support (every assembly geom outside the part's subtree under part_root) by SUPPORT_CLEARANCE_M at home. The table
    keeps the checklist's size when it clears every assembly geom by that much; otherwise it shrinks, width first down
    to the objects' footprint, then thickness down to a tenth.
    """
    from ars.world.robots.parts.playtest.config import object_parameters, object_half_extents, support_box
    spec = mujoco.MjSpec.from_file(str(prepared.xml))
    for name in ('table', 'object'):
        spec.worldbody.add_geom(name='checklist_' + name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[.01] * 3)
    model = spec.compile()
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, prepared.ir.semantics.get('home', ''))
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_kinematics(model, data)
    top = spec.body(part_root)
    part = {top.id} | {b.id for b in top.find_all(mujoco.mjtObj.mjOBJ_BODY)}

    def in_part(body):
        return int(body) in part

    assembly = [g for g in range(model.ngeom) if model.geom_bodyid[g] and (model.geom_contype[g] or model.geom_conaffinity[g])]
    support = [g for g in assembly if not in_part(model.geom_bodyid[g])]

    def clearance(name, centre, half, geoms):
        geom = model.geom('checklist_' + name).id
        # A world probe box moved and resized in place: MuJoCo places world geoms only at reset, and its compiled
        # bounding volumes must follow the size, or the distance query misses it.
        model.geom_size[geom], model.geom_aabb[geom], model.geom_rbound[geom] = half, [0., 0., 0., *half], np.linalg.norm(half)
        data.geom_xpos[geom], data.geom_xmat[geom] = centre, np.eye(3).ravel()
        distance, nearest = min((mujoco.mj_geomDistance(model, data, geom, g, 1., None), g) for g in geoms)
        return distance, model.body(model.geom_bodyid[nearest]).name

    objects = [object_parameters(config, item) for item in config['grasp_objects']]
    for obj in objects:
        distance, body = clearance('object', support_box(config, obj)[0], object_half_extents(obj), support) if support else (1., '')
        if distance < SUPPORT_CLEARANCE_M:
            return config, (f'not measured: the {obj["shape"]} at the mounted grasp pose is {distance * 1000:.1f} mm from '
                            f'{body} (needs {SUPPORT_CLEARANCE_M * 1000:.0f} mm)')

    def table_clearance(width, thickness):
        trial = dict(config, table_half_width_m=float(width), table_half_thickness_m=float(thickness))
        return min(clearance('table', box[2], box[1], assembly) for box in (support_box(trial, obj) for obj in objects)), trial

    _, (width, _, thickness), _ = support_box(config, objects[0])
    footprint = max(max(object_half_extents(obj)[:2]) for obj in objects)
    widths = np.geomspace(width, footprint, 6) if width > footprint else [width]
    for w in widths:
        for t in np.geomspace(thickness, thickness / 10, 4):
            (distance, _), trial = table_clearance(w, t)
            if distance >= SUPPORT_CLEARANCE_M:
                return (config if (w, t) == (width, thickness) else trial), None
    (distance, body), _ = table_clearance(widths[-1], thickness / 10)
    return config, (f'not measured: no checklist table under the grasp objects clears the assembly at home (the smallest, '
                    f'{widths[-1] * 2000:.0f} mm wide and {thickness / 5 * 1000:.1f} mm thick, is {distance * 1000:.1f} mm '
                    f'from {body}; needs {SUPPORT_CLEARANCE_M * 1000:.0f} mm)')


def mounted_config(config, prepared, arm, prefix):
    """Move a part's checklist poses from the part's own world frame (where its playtest runs them) to the assembly."""
    from copy import deepcopy
    from scipy.spatial.transform import Rotation
    config = deepcopy(config)
    own_position, own_rotation = base_pose(arm, mounted_root(arm, ''))
    mounted_position, mounted_rotation = base_pose(prepared, mounted_root(arm, prefix))
    # The part's world frame, carried with its root body: identity unless that body is offset in the part's MJCF.
    rotation = mounted_rotation * own_rotation.inv()
    offset = mounted_position - rotation.apply(own_position)
    position = config['grasp_position_m']
    position['value'] = (offset + rotation.apply(position['value'])).tolist()
    config['table_height'] = (float(position['value'][2]) - config['table_below_tcp_m'] if 'table_below_tcp_m' in config
                              else float((offset + rotation.apply([0., 0., config.get('table_height', 0.)]))[2]))
    if 'grasp_quaternion_xyzw' in config:
        quat = config['grasp_quaternion_xyzw']
        quat['value'] = (rotation * Rotation.from_quat(quat['value'])).as_quat().tolist()
    if 'static_sag' in config:
        sag = config['static_sag']
        def mounted(values):
            return {prefix + k: v for k, v in values.items()}
        sag['tolerance']['value'] = mounted(sag['tolerance']['value'])
        for point in sag['points']['value']:
            for key in ('command', 'gap'):
                point[key] = mounted(point[key])
            if 'approach' in point:
                point['approach']['commands'] = mounted(point['approach']['commands'])
    return config


def scenario_rows(fixture, options, cache, config, scenario, check):
    import sys
    import tempfile
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        output = Path(tmp) / 'checks.json'
        request = dict(fixture=str(fixture), options=options, config=config, output=str(output), scenario=scenario, check=check)
        run = watched_run([sys.executable, '-m', 'ars', 'robots', 'gripper-checklist'], input=json.dumps(request), relay=True).check_stall()
        if run.returncode:
            detail = run.stderr.strip().splitlines()
            raise RuntimeError(detail[-1] if detail else f'worker exited with status {run.returncode}')
        return json.loads(output.read_bytes())


def model_xml(prepared):
    """Mechanical XML for verification keys, with asset contents in place of their locations."""
    from ars.world.assets.sources import digest
    xml = ET.fromstring(prepared.ir.native['xml'])
    xml.attrib.pop('model', None)
    compiler = xml.find('compiler')
    dirs = {} if compiler is None else {k: compiler.attrib.pop(k, '') for k in ('meshdir', 'texturedir')}
    for asset in xml.findall('asset/*[@file]'):
        folder = dirs.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
        asset.set('file', digest(prepared.xml.parent / folder / asset.get('file')))
    return xml


def verify(pack, prepared, provenance, arms, repo, source_root, cache, options, control_hz=100.):
    from ars.world.assets.sources import digest
    from ars.world.robots.parts.support_checks import support_checks
    from ars.world.robots.parts.checks import describe, severity

    from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES
    from ars.world.robots.parts.spec import resolve_part
    from ars.world.robots.parts.checks import built_in_end_effector
    from ars.world.robots.parts.compose import own_frames
    from ars.world.robots.parts.facets import playtest_config
    from ars.world.robots.parts.ports import read_part
    tools = {}
    for e in provenance['edges']:
        child = e['ports']['child']
        if END_EFFECTOR_ROLES.intersection(provenance['instances'][child]['roles']) and 'arm' not in provenance['instances'][child]['roles']:
            tools[e['ports']['parent']] = (resolve_part(repo, e['edge']['child']['part']), e)
    from importlib.metadata import version
    xml = model_xml(prepared)
    inputs = dict(tool_parts={n:{f:digest(t[0]/f) for f in ('part.json','playtest.json','grasp_fixture.json') if (t[0]/f).exists()} for n,t in tools.items()}, **checklist_inputs(), engines={k:version(k) for k in ('mujoco', 'scipy', 'newton', 'warp-lang')},
                  control_hz=control_hz, options=options, model=ET.tostring(xml, encoding='unicode'), semantics=prepared.ir.semantics,
                  root=provenance['composition']['root']['instance'], support=provenance['support'],
                  base=provenance.get('root_base'), edges=[e['ports'] for e in provenance['edges']],
                  instances=provenance['instances'], parts={name: dict(model=ET.tostring(model_xml(arm), encoding='unicode'), semantics=arm.ir.semantics,
                                    actuator_limits=arm.ir.source.get('actuator_limits', {})) for name, _, arm in arms},
                  configs={n:{f:digest(p/f) for f in ('playtest.json','grasp_fixture.json') if (p/f).exists()} for n,p,_ in arms})
    # Identify the unchanged mechanical assembly when a scene requests a different step.
    xml.remove(xml.find('option'))
    # The parts' verified steps choose the step; they are not mechanics.
    support = {**inputs['support'], 'properties': {k: v for k, v in inputs['support'].get('properties', {}).items()
                                                   if k != 'verified_timestep_s'}}
    mechanics = fingerprint(dict(model=ET.tostring(xml, encoding='unicode'), semantics=inputs['semantics'],
                                 instances=inputs['instances'], support=support, base=inputs['base']))
    def measure():
        rows = []
        def blocked():
            return any(not r['passed'] and severity(r) == 'blocking' for r in rows)
        check = 'tipping' if provenance['support']['class'] == 'support.mobile_base' else 'stance_hold'
        try:
            rows.extend(support_checks(pack, provenance))
            if not blocked():
                if provenance['support']['class'] == 'support.mobile_base':
                    check = 'drive'
                    mode = prepared.ir.semantics['base']['kind']
                    if mode == 'fixed':
                        from ars.world.robots.manager import RobotManager
                        mobile = RobotManager(pack, cache).prepare(pack/'manifest.json', reference_assets=True,
                                                                   base_mode='dynamic_planar')
                    else:
                        mobile = prepared
                    rows.extend(drive_rows(mobile, provenance['support'], control_hz, timestep=options['timestep']))
                for name, path, arm in arms:
                    if blocked():
                        break
                    check = name + '.hold'
                    frames = own_frames(prepared.ir.semantics, name, inputs['root'],
                                        [e['ports']['child'] for e in provenance['edges']])
                    config_path = path/'playtest.json'
                    if not config_path.exists():
                        config_path = path/'grasp_fixture.json'
                    config = json.loads(config_path.read_bytes()) if config_path.exists() else {}
                    tool = tools.get(name)
                    if tool:
                        tool_path, edge = tool
                        tool_config = tool_path/'playtest.json'
                        if not tool_config.exists():
                            tool_config = tool_path/'grasp_fixture.json'
                        config.update(json.loads(tool_config.read_bytes()) if tool_config.exists() else playtest_config(read_part(path), read_part(tool_path),
                                                      instance=edge['ports']['child']) or {})
                    if not frames:
                        raise ValueError(f'{name} has no mounted TCP for hold')
                    if 'grasp_position_m' in config:
                        config = mounted_config(config, prepared, arm, provenance['instances'][name]['prefix'])
                    for tcp in frames:
                        config.update(tcp=tcp, control_hz=control_hz, prefix=provenance['instances'][name]['prefix'])
                        if provenance['support']['class'] == 'support.mobile_base':
                            config['ground_height'] = ground_at_home(prepared)
                        rows.extend(scenario_rows(pack, options, cache, config, 'hold', check))
                        if blocked():
                            break
                    if not blocked() and (tool or built_in_end_effector(provenance['instances'][name])):
                        gripper = tool[0].name if tool else path.name
                        check = f'{path.name}.{gripper}.grasp'
                        if config.get('grasp_protocol') == 'free_block':
                            config.update(part=str(path), source=str(source_root))
                            rows.extend(scenario_rows(pack, options, cache, config, 'free_block', check))
                            continue
                        if 'grasp_setup' in config:
                            setup = mounted_config(config['grasp_setup'], prepared, arm, provenance['instances'][name]['prefix'])
                            config.update(setup)
                        if 'grasp_objects' not in config:
                            rows.append(dict(check=check, passed=False, unmeasured=True,
                                             reason=f'not measured: {gripper} has no declared grasp checklist parameters (playtest.json grasp_objects)'))
                            continue
                        config, unsupported = supported_config(config, prepared, mounted_root(arm, provenance['instances'][name]['prefix']))
                        if unsupported:
                            rows.append(dict(check=check, passed=False, unmeasured=True, reason=unsupported))
                            continue
                        for row in scenario_rows(pack, options, cache, config, config.get('grasp_protocol', 'grasp'), check):
                            if 'table_half_thickness_m' in config:
                                row['fitted_table'] = dict(half_width_m=config['table_half_width_m'], half_thickness_m=config['table_half_thickness_m'])
                            rows.append(row)
        except Exception as error:
            return dict(options=options, checks=rows, passed=False, transient=True,
                        failure=f'{check}: {type(error).__name__}: {error}')
        for row in rows:
            row['severity'] = severity(row)
        failed = next((r for r in rows if not r['passed'] and r['severity'] == 'blocking'), None)
        return dict(options=options, checks=rows, passed=failed is None,
                    failure=None if failed is None else describe(failed),
                    warnings=[describe(r) for r in rows if not r['passed'] and r['severity'] == 'warning'],
                    records=[describe(r) for r in rows if r['severity'] == 'record'])
    try:
        report = cached(cache, inputs, measure)
    except OSError as error:
        report = dict(options=options, checks=[], passed=False, transient=True,
                      failure=f'checklist cache: {type(error).__name__}: {error}')
    return dict(report, mechanics=mechanics, control_hz=control_hz)


def recheck_scene(pack, provenance, options, control_hz, cache):
    import tempfile
    from ars.world.robots.parts.compose import compose_tree
    sources = provenance.get('checklist_sources')
    if not sources:
        raise ValueError('scene requires a different physics timestep; rebuild the pack with compose-tree --control-hz')
    repo = (pack / sources['repo']).resolve()
    models = (pack / sources['models']).resolve()
    spec = dict(provenance['composition'])
    Path(cache).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        result = compose_tree(spec, Path(directory)/'checked', repo=repo, source_root=models,
                              cache_root=cache, control_hz=control_hz, required_options=options)
    checked = result['physics_verification']
    if checked['mechanics'] != provenance['physics_verification']['mechanics'] or checked['options'] != options:
        raise ValueError('scene physics verification used different assembly contents or options')
