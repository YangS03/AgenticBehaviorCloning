"""Simulation runners of the robot-part timestep checklist (ars.world.robots.parts.timestep): the `sweep`/`hold`/`grasp`
playtests on the playtest Rig, `actuation` on a compiled one-part scene and `locomotion` (a legged support on its
locomotion policy) on a compiled one-robot scene. `verify` is `ars robots parts verify-timestep`."""
import json
from pathlib import Path

from ars.app.evaluation.robots.playtest import Rig
from ars.world.robots.parts import timestep as steps


def playtest_rows(pack, timestep, source_root, cache, control_hz, out):
    from ars.world.robots.parts.playtest import scenarios as playtest_scenarios
    from ars.world.robots.parts.compose import mjcf_options, prepare_pack
    manifest = steps._manifest(pack)
    prepared = prepare_pack(manifest, source_root=source_root, cache_root=cache, reference_assets=True)
    options = {**mjcf_options(prepared)[0], 'timestep': timestep}
    config = steps._grasp_config(manifest.parent)
    composed, model_root = steps.as_composed(manifest, Path(out) / 'pack', source_root=source_root, cache=cache)
    # A fixed mount clear of any floor, as the pack's own playtest stands it, unless the grasp table needs one.
    config = {**config, 'ground_height': config.get('ground_height', -1.), 'control_hz': control_hz}

    def rig_type(manifest, config, out, device, **kwargs):
        return Rig(manifest, config, out, device, physics_options=options, source_root=model_root, **kwargs)

    rows = []
    scenarios = ('sweep', 'hold') + (('grasp',) if config.get('grasp_objects') else ())
    for scenario in scenarios:
        try:
            metrics = getattr(playtest_scenarios, scenario)(composed, config, Path(out) / scenario, 'cpu',
                                                             rig_type=rig_type, render=False)
            rows.append(steps._compact(scenario, metrics))
        except Exception as error:  # a crash at a step is that step's failed row, with its reason
            rows.append(dict(check=scenario, passed=False, failed=[f'{type(error).__name__}: {error}']))
    return rows


def actuation_rows(pack, timestep, source_root, cache, control_hz, out):
    import numpy as np
    from ars.world.assets.sources import digest
    from ars.world.physics.probes.inspection import MuJoCoReadback
    from ars.base.project.loading import load_project
    from ars.world.robots.parts.compose import mjcf_options, prepare_pack
    from ars.world.robots.adapters.verified import scene_options
    from ars.base.contracts.robots.acceptance import PEN_M, REST_M
    from ars.world.scene.compiler import compile_scene
    manifest = steps._manifest(pack)
    prepared = prepare_pack(manifest, source_root=source_root, cache_root=cache, reference_assets=True)
    composed, source = steps.as_composed(manifest, Path(out) / 'pack', source_root=source_root, cache=cache)
    scene = dict(schema_version=1, solver='mujoco', control_hz=control_hz, contact_gap=0, bodies=[], ground_height=-10,
                 robots=[dict(name='part', pack=str(composed), source_root=str(source),
                              position=[0, 0, 0])])
    scene.update(scene_options({**mjcf_options(prepared)[0], 'timestep': timestep}, control_hz))
    path = Path(out) / 'scene.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scene), encoding='utf-8')
    # The compiled scene is held as the playtest Rig holds it; native state through MuJoCoReadback (offline probe).
    e = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=Path(out) / 'cache')
    try:
        readback = MuJoCoReadback(e)
        data = readback.data()
        bodies = [i for i in range(data.xpos.shape[0]) if (readback.mj_model.body(i).name or '').startswith('part_')]
        health = dict(finite=True, penetration_m=0.)

        def run(seconds):
            for _ in range(round(seconds * control_hz)):
                e.step(1)
                health['finite'] &= bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
                health['penetration_m'] = max([health['penetration_m'], *(-c.dist for c in data.contact[:data.ncon])])

        def drift(reference):
            return float(np.linalg.norm(data.xpos[bodies] - reference, axis=1).max())

        start = data.xpos[bodies].copy()
        run(1.)
        rest = drift(start)
        home = data.xpos[bodies].copy()
        actuators = [a for a in prepared.ir.actuators if a.get('ctrlrange')]
        controls = {a['name']: float(np.clip(0., *a['ctrlrange'])) for a in actuators}
        if prepared.ir.keyframes and len(prepared.ir.keyframes[0].get('ctrl', [])) == len(prepared.ir.actuators):
            controls = {a['name']: float(c) for a, c in zip(prepared.ir.actuators, prepared.ir.keyframes[0]['ctrl'])
                        if a.get('ctrlrange')}
        for actuator in actuators:
            for value in (*actuator['ctrlrange'], controls[actuator['name']]):
                e.robots.set_actuator_controls('part', {actuator['name']: float(value)})
                run(1.)
        returned = drift(home)
        rows = [dict(check='actuation.health', passed=health['finite'] and e.fault is None
                     and health['penetration_m'] <= PEN_M, **health, fault=None if e.fault is None else str(e.fault),
                     failed=[] if health['penetration_m'] <= PEN_M else
                     [f"penetration {health['penetration_m'] * 1000:.1f} mm > {PEN_M * 1000:.0f} mm"]),
                dict(check='actuation.rest', passed=rest < REST_M, displacement_m=rest, threshold=REST_M),
                dict(check='actuation.return', passed=returned < REST_M, displacement_m=returned, threshold=REST_M,
                     actuators=len(actuators))]
        return rows
    finally:
        e.close()


# A learned policy tracks its twist command within this; a gait sways the body off-axis (0.06 m/s measured turning).
LOCOMOTION_ATOL = .1
LOCOMOTION_RTOL = .2


def locomotion_rows(pack, timestep, source_root, cache, control_hz, out):
    """Stand, walk forward at the pack's speed cap and turn at its yaw cap, 3 s each, on flat ground with the policy's
    integrator and solver iterations; each row compares the mean body twist over the segment's final second with the
    command (standing: with the policy's settle twist)."""
    import math
    import numpy as np
    from ars.world.assets.sources import digest
    from ars.base.contracts.robots.parts import value
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.scene.compiler import compile_scene
    manifest = steps._manifest(pack)
    part = json.loads((manifest.parent / 'part.json').read_bytes())
    contract = json.loads((manifest.parent / part['controllers']['locomotion']).read_bytes())
    config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', control_hz=control_hz,
        substeps=round(1 / (control_hz * timestep)), mujoco_integrator=contract['integrator'],
        solver_iterations=contract['min_solver_iterations'],
        model_robots=[dict(name='part', pack=str(manifest), source_root=str(source_root), pack_sha256=digest(manifest),
                           base='physics')]))
    e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=Path(out) / 'cache')
    try:
        drive = e.base_drives[0, 'part']
        speed, yaw = value(part['properties']['max_speed_m_s']), value(part['properties']['max_yaw_rad_s'])
        rows = []
        for segment, command in (('stand', (0., 0., 0.)), ('walk', (speed, 0., 0.)), ('turn', (0., 0., yaw))):
            drive.drive(command)
            twists = []
            for _ in range(round(3 * control_hz)):
                e.step(1)
                robot = e.snapshot()['model_robots'][0]
                t, heading = robot['base_twist'], math.radians(robot['base_pose']['yaw_deg'])
                c, s = math.cos(heading), math.sin(heading)
                twists.append((c * t['vx_m_s'] + s * t['vy_m_s'], -s * t['vx_m_s'] + c * t['vy_m_s'],
                               math.radians(t['wz_deg_s'])))
            measured = np.mean(twists[-round(control_hz):], axis=0)
            if segment == 'stand':
                limits = (contract['settled']['lin_m_s'], math.radians(contract['settled']['ang_deg_s']))
                errors = (float(np.hypot(*measured[:2])), abs(float(measured[2])))
                rows += [dict(check=f'locomotion.stand.{axis}', value=err, threshold=lim, passed=bool(err <= lim),
                              failed=[] if err <= lim else [f'stand {axis} {err:.4f} > {lim:.4f}'])
                         for axis, err, lim in zip(('lin', 'yaw'), errors, limits)]
                continue
            for axis, got, wanted in zip(('vx', 'vy', 'yaw'), measured, command):
                error, threshold = abs(float(got) - wanted), LOCOMOTION_ATOL + LOCOMOTION_RTOL * abs(wanted)
                rows.append(dict(check=f'locomotion.{segment}.{axis}', measured=float(got), target=wanted, value=error,
                                 threshold=threshold, passed=bool(error <= threshold),
                                 failed=[] if error <= threshold else [f'{segment} {axis} error {error:.3f} > {threshold:.3f}']))
        return rows
    finally:
        e.close()


def verify(pack, **kwargs):
    """timestep.verify with these runners."""
    return steps.verify(pack, runners=(actuation_rows, playtest_rows, locomotion_rows), **kwargs)
