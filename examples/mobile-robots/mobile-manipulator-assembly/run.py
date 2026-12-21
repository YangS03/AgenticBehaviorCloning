"""Assemble a mobile manipulator from catalogue parts and use it: drive to a table, grasp a box by IK and lift it by contact.

Public paths only: `compose_tree` (what `ars robots compose-tree` runs) with the composer's own checks, the composition checks
of `ars.world.robots.parts.checks` (gravity torque, reach), a scene.json, and CommandService commands (`base_move`,
`tcp_target` IK with `step`, `actuators` on the gripper, `contact_forces`), recorded with `render_recording`.
The box is a free rigid body; nothing welds, pins or attaches it to the gripper.

    PYTHONPATH=src python examples/mobile-robots/mobile-manipulator-assembly/run.py --out <dir outside the repo> [--render cuda:0]
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = REPO / 'third_party/mujoco_menagerie'
SPEC = HERE / 'ranger-gen3-2f85.json'
CONTROL_HZ = 100
TABLE_TOP_M = .75
# Deck front edge of the AgileX Ranger in its model frame (content/robots/adapters/agilex-ranger-kinova-gen3 x_m why).
DECK_FRONT_M = .624
DRIVE_M = 1.
# The robot stops with the table edge 5 cm ahead of the deck; the box sits 0.20 m in from the table edge.
TABLE_EDGE_M = DRIVE_M + DECK_FRONT_M + .05
BOX = dict(name='box', half_extents=[.025, .025, .05], density=800., friction=.8)   # 5 x 5 x 10 cm, 0.2 kg
BOX_XY = [TABLE_EDGE_M + .20, 0.]
LIFT_M = .15
# Task envelope of the reviewed adapter checks (content/robots/adapters/README.md): table 0.75 m above the floor,
# 0.05-0.35 m ahead of the deck front edge, |y| <= 0.2 m, 0.2 m up. Model (foot) frame of the composed robot.
ENVELOPE = dict(min=[DECK_FRONT_M + .05, -.2, TABLE_TOP_M], max=[DECK_FRONT_M + .35, .2, TABLE_TOP_M + .2],
                object_kg={'value': .2, 'level': 'designed', 'source': 'the 0.2 kg box of this example'},
                source='adapter task envelope (content/robots/adapters/README.md): 0.75 m table, 0.05-0.35 m ahead of the deck')


def compose(out, cache):
    """Lower the spec into one pack; returns the composer report (tree load, home contacts, support and physics checks)."""
    from ars.world.robots.parts.compose import compose_tree
    spec = json.loads(SPEC.read_bytes())
    return compose_tree(spec, out, repo=REPO, source_root=MODELS, cache_root=cache, control_hz=CONTROL_HZ)


def composition_checks(pack):
    """Gravity torque margin and task-envelope reach of the composed pack (ars.world.robots.parts.checks)."""
    from ars.world.robots.parts.checks import reach_checks, torque_checks
    manifest = pack / 'manifest.json'
    return [*torque_checks(manifest, object_kg=ENVELOPE['object_kg']['value']), *reach_checks(manifest, ENVELOPE)]


def summary(report, checks):
    support = report['support_checks']
    tipping = min(r['threshold'] / r['value'] for r in support if r['check'].startswith('tipping.'))
    torque = [r for r in checks if r['check'].startswith('torque.')]
    reach = [r for r in checks if r['check'].startswith('reach.')]
    verification = {r['check']: r['passed'] for r in report['physics_verification']['checks']
                    if not r['check'].startswith(('drive.', 'tipping.'))}
    return dict(tipping_restoring_over_factored_overturning=tipping, tipping_passed=all(r['passed'] for r in support),
                torque_ratio_max=max(r['value'] for r in torque), torque_ratio_threshold=.7,
                torque_passed=all(r['passed'] for r in torque), reach_residual_m=max(r['value'] for r in reach),
                reach_passed=all(r['passed'] for r in reach), tree_load=[(r['check'], r['value'], r['threshold']) for r in report['tree_load']],
                home_contacts_passed=all(r['passed'] for r in report['home_contacts']), verification=verification,
                warnings=report['warnings'])


def scene(pack, out, camera=True):
    from ars.world.robots.parts.verification import ground_at_home
    from ars.world.robots.adapters.verified import scene_options
    from ars.world.robots.manager import RobotManager
    manifest = pack / 'manifest.json'
    options = json.loads((pack / 'provenance.json').read_bytes())['physics_verification']['options']
    prepared = RobotManager(pack, out / 'cache').prepare(manifest, reference_assets=True)
    half = [.3, .45, TABLE_TOP_M / 2]
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, ground_height=float(ground_at_home(prepared)),
                    contact_gap=0,
                    bodies=[dict(BOX, position=[*BOX_XY, TABLE_TOP_M + BOX['half_extents'][2] + .001])],
                    statics=[dict(name='table', kind='box', position=[TABLE_EDGE_M + half[0], 0., half[2]], half_extents=half, friction=.8)],
                    robots=[dict(name='robot', pack=str(manifest),
                                 source_root=str(pack), position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    document.update(scene_options(options, CONTROL_HZ))
    if camera:
        from scipy.spatial.transform import Rotation
        # Left side, slightly behind the table front: chassis, pedestal, arm and the box on the table top all in view.
        centre = np.array([1.4, 0., .75])
        eye = centre + np.array([-.35, -2.3, .85])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        quaternion = Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat()
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=640, height=360, intrinsics=dict(fx=470., fy=470., cx=319.5, cy=179.5),
            mount=dict(kind='world', position=eye.tolist(), quaternion=quaternion.tolist()))])
    path = out / 'scene.json'
    path.write_text(json.dumps(document, indent=1))
    return path


def top_down(yaw):
    """xyzw quaternion of a TCP whose approach axis (+Z) points at the floor, turned `yaw` about the vertical."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler('zx', [yaw, np.pi]).as_quat().tolist()


def run(out, *, device='cpu', render=None, pack=None):
    """Compose (unless `pack` is given), check, then drive, grasp and lift. Returns the report written to out/report.json."""
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.base.project.loading import load_project
    from ars.app.runtime.session.commands import CommandService
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'cache'
    composed = None
    if pack is None:
        pack = out / 'pack'
        composed = compose(pack, cache)
    pack = Path(pack)
    provenance = json.loads((pack / 'provenance.json').read_bytes())
    composed = composed or dict(support_checks=provenance['support_checks'], physics_verification=provenance['physics_verification'],
                                tree_load=provenance['tree_load'], home_contacts=provenance['home_contacts'],
                                warnings=provenance.get('composer_warnings', []))
    checks = composition_checks(pack)
    report = dict(composition=summary(composed, checks), checks=checks)

    config, _ = load_project(scene(pack, out, camera=render is not None))
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mobile-manipulator-assembly', candidate_commit=head, root=out / 'runs', cache=cache)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    receipts, samples, trace = {}, [], []
    service = CommandService(execution, context)
    try:
        def box():
            state = execution.snapshot()
            return np.array(state['body_q'][state['body_names'].index('box')])

        def run_steps(count, *, before_step=None, after_step=None):
            for index in range(count):
                if before_step and (reason := before_step(index)):
                    return reason
                service.advance_steps(1)
                if render is not None and execution.step_count % 2 == 0:
                    samples.append(service.publish_state())
                if after_step and (reason := after_step(index)):
                    return reason
            return None

        service.motion_runner = service.step_runner = run_steps
        if render is not None:
            samples.append(service.publish_state())

        def execute(rid, name, **payload):
            result = service.execute(dict(schema='ars.command.v1', request_id=rid, generation=execution.generation,
                                          name=name, payload=payload))
            data = result.get('data') if isinstance(result.get('data'), dict) else {}
            receipts[rid] = data
            trace.append(dict(step=rid, receipt=result['status'], error=result.get('error'), box_z=float(box()[2]),
                              **{k: data.get(k) for k in ('status', 'completed', 'reason') if k in data}))
            if result['status'] != 'APPLIED':
                raise RuntimeError(f'{rid}: {result["status"]} {result.get("error") or data.get("reason")} {data.get("waypoint")}')
            return data

        def grip_contacts():
            data = execute('contacts', 'contact_forces', max_contacts=512)
            rows = [c for c in data.get('contacts', []) if any(s['body'] == 'box' for s in c['shapes'])]
            fingers = [c for c in rows if any('gripper' in s['body'] for s in c['shapes'])]
            return dict(count=len(fingers), normal_N=float(sum(c['force_normal_N'] for c in fingers)),
                        support_N=float(sum(c['force_normal_N'] for c in rows if any(s['body'] in ('world', 'table') or 'table' in s['shape'] for s in c['shapes']))))

        execute('settle', 'step', count=50)
        start = box()
        drive = execute('drive', 'base_move', instance='robot', target=dict(x=DRIVE_M, y=0., yaw_deg=0.), frame='world', timeout_s=12.)
        if drive['status'] != 'reached':
            raise RuntimeError(f'base_move: {drive["status"]}')
        execute('arrive', 'step', count=30)
        arrived = next(r for r in execution.snapshot()['model_robots'] if r['instance'] == 'robot')['base_pose']
        from ars.world.robots.tcp import TcpSolver, pose as tcp_pose
        tcp = TcpSolver(execution, 'robot', 'arm').description
        seen = box()   # the box as observed after arrival; the grasp targets its measured pose
        # TCP (pad centre) 1 cm above the box centre: lower, the 2F-85 palm lands on the 10 cm box's top face.
        grasp_z = seen[2] + .01
        quat = top_down(0.)   # the box faces are axis aligned; jaws close along a box face normal
        motions = {}

        def reach(rid, z, steps):
            # IK on the measured box pose (5 mm residual cap), applied as a smooth joint profile, then stepped.
            solved = execute(rid, 'tcp_target', instance='robot', tcp='arm', position=[float(seen[0]), float(seen[1]), float(z)],
                             quaternion=quat, smooth=True, ik=dict(max_residual_m=.005))
            execute(rid + '-move', 'step', count=steps)
            actual = tcp_pose(execution, tcp)
            motions[rid] = dict(tcp_error_m=float(np.linalg.norm(np.subtract(actual[:3], [seen[0], seen[1], z]))),
                                box_minus_tcp_z_m=float(box()[2] - actual[2]), ik_position_error_m=solved['position_error_m'], ik_orientation_error_rad=solved['orientation_error_rad'])

        execute('open', 'actuators', instance='robot', values={'gripper__fingers_actuator': 0.})
        reach('pregrasp', grasp_z + .15, 250)
        for k, dz in enumerate((.10, .05, 0.)):
            reach(f'descend-{k}', grasp_z + dz, 80)
        execute('close', 'actuators', instance='robot', values={'gripper__fingers_actuator': 255.}, release_steps=60)
        execute('squeeze', 'step', count=40)
        closed = grip_contacts()
        closed['box_minus_tcp_z_m'] = float(box()[2] - tcp_pose(execution, tcp)[2])
        for k, dz in enumerate((.05, .10, LIFT_M)):
            reach(f'lift-{k}', grasp_z + dz, 120)
        execute('hold', 'step', count=100)
        held = grip_contacts()
        held['box_minus_tcp_z_m'] = float(box()[2] - tcp_pose(execution, tcp)[2])
        lifted = box()
        state = execution.snapshot()
        base_pose = next(r for r in state['model_robots'] if r['instance'] == 'robot')['base_pose']
    finally:
        service.close()
        execution.close()
    report['run'] = dict(
        base_arrival_error_m=float(np.hypot(arrived['x'] - DRIVE_M, arrived['y'])), base_arrival_yaw_deg=arrived['yaw_deg'],
        base_final=dict(x=base_pose['x'], y=base_pose['y'], yaw_deg=base_pose['yaw_deg']),
        base_move=dict(status=drive['status'], error=drive['error'], path_m=drive.get('path_m'), duration_s=drive.get('duration_s')),
        ik=motions,
        box_start=start[:3].tolist(), box_observed=seen[:3].tolist(), box_lifted=lifted[:3].tolist(),
        lift_m=float(lifted[2] - seen[2]), commanded_lift_m=LIFT_M,
        slip_in_grip_m=float(closed['box_minus_tcp_z_m'] - held['box_minus_tcp_z_m']),
        grip_closed=closed, grip_held=held, trace=trace)
    report['run']['lifted_by_contact'] = bool(report['run']['lift_m'] >= .9 * LIFT_M and held['count'] > 0 and held['support_N'] == 0)
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        write_samples(context.path / 'episode-video-samples.npz', samples)
        video = out / 'mobile-manipulator-assembly.mp4'
        rendered = render_recording(context.path, video, scene=out / 'scene.json', renderer='nyx_fast', cameras=['view'], fps=20,
                                    speed=1., size=(640, 360), device=render, cache=context.cache)
        report['video'] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                               problems=rendered['problems'][:3], bytes=video.stat().st_size if video.is_file() else 0)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu', help='physics device (cpu or cuda:0)')
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    parser.add_argument('--pack', default=None, help='reuse a composed pack directory instead of composing again')
    args = parser.parse_args()
    result = run(args.out, device=args.device, render=args.render, pack=args.pack)
    print(json.dumps(dict(composition={k: v for k, v in result['composition'].items() if k != 'warnings'},
                          run={k: v for k, v in result['run'].items() if k != 'trace'}, video=result.get('video')), indent=1))
