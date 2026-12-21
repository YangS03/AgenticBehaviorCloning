"""The checks' ARS candidate probe (task checks, coupled rest): one child process per request, run with the
workspace's ARS (`ws.ars_command`), so robot, plan, Goal and particle material code is read from the candidate, not
imported here."""
import json

from ars.base.process.watched import watched_run
from ars.agent_workflows_verified.checks.common import Missing

# Run against the workspace's ARS candidate, as checks/ars.py does.
PROBE = '''
import contextlib, hashlib, json, pathlib, sys
request = json.load(sys.stdin)
if request['operation'] == 'plan':
    from ars.base.project.store import ProjectStore
    from ars.base.project.plan import read_plan, read_plan_object
    store = ProjectStore(request['store'])
    plan = read_plan(store, request['plan_id'])
    if request.get('parse_goals'):
        from ars.base.tasks.definition import Goal
        for step in plan['steps']:
            Goal.parse(step['done_when'])
    shots = {s['sha256'] for step in plan['steps'] for s in step['sim_shots']}
    verified = all(hashlib.sha256(read_plan_object(store, sha)).hexdigest() == sha for sha in shots)
    result = {'plan': plan, 'shots_verified': verified}
elif request['operation'] == 'task':
    # The task the driver starts the trial episode with (pipeline.episode_task), loaded as the episode start loads it.
    from ars.agent_workflows_verified.driver.stage import read, write
    from ars.agent_workflows_verified.driver.trial import episode_task
    from ars.base.tasks.definition import load_task
    errors = []
    try:
        raw = episode_task(read(request['task']), pathlib.Path(request['scene']), request['text'],
                           request['trial_budgets'], plan_id=request['plan_id'])
        write(request['output'], raw)
        load_task(request['output'])
    except Exception as exc:
        errors.append(str(exc))
    result = {'errors': errors}
elif request['operation'] == 'evidence_identity':
    from ars.base.project.bundle import evidence_equivalent
    from ars.base.project.scene_repo import SceneRepo
    from ars.world.robots.manager import RobotManager
    result = evidence_equivalent(SceneRepo.open(request['scene']), request['tree'], request['work'],
                                 robot_manager=RobotManager)
elif request['operation'] == 'physical_identity':
    from ars.base.project.bundle import evidence_identity
    from ars.base.project.scene_repo import SceneRepo
    from ars.world.robots.manager import RobotManager
    repo = SceneRepo.open(request['scene'])
    result = evidence_identity(repo, repo.head(), request['work'], robot_manager=RobotManager, live_sources=True)
elif request['operation'] == 'scene_identity':
    from ars.base.project.bundle import same_physics
    from ars.base.project.scene_repo import SceneRepo
    from ars.world.robots.manager import RobotManager
    result = same_physics(SceneRepo.open(request['scene']), request['scene_sha256'], request['work'],
                          robot_manager=RobotManager)
elif request['operation'] == 'trial_identity_matches':
    from types import SimpleNamespace
    from ars.agent_workflows_verified.driver.seal import identity_matches
    from ars.base.project.bundle import evidence_identity
    from ars.base.project.scene_repo import SceneRepo
    from ars.world.robots.manager import RobotManager
    repo = SceneRepo.open(request['scene'])
    ports = SimpleNamespace(evidence_identity=lambda *a, **kw: evidence_identity(*a, robot_manager=RobotManager, **kw))
    result = identity_matches(ports, repo, repo.head(), request['work'], request['expected'],
                              trial_commit=request.get('trial_commit'), live_sources=True)
elif request['operation'] == 'trial_plan':
    from ars.base.project.store import ProjectStore
    from ars.base.project.plan import validate_trial_plan
    result = validate_trial_plan(ProjectStore(request.pop('store')), request.pop('plan_id'),
        request['task'], request['outcome'], task_sha256=request['task_sha256'],
        outcome_sha256=request['outcome_sha256'], scene_sha256=request['scene_sha256'])
elif request['operation'] == 'robot':
    from ars.base.contracts.robots.pack import read_manifest
    from ars.world.robots.model import RobotModelIR
    from ars.world.robots.validation import validate_semantics
    from ars.world.robots.virtual_base import joint_names
    manifest, semantics = read_manifest(request['pack'])
    ir = RobotModelIR.read(request['ir'])
    validate_semantics(ir)
    ir_sem = dict(ir.semantics)
    vnames = joint_names((semantics.get('base') or {}).get('kind', 'fixed'))
    if vnames and 'base' not in semantics.get('channels', {}) and 'base' not in semantics.get('joint_groups', {}):
        bch = ir_sem.get('channels', {}).get('base')
        if bch and bch.get('kind') == 'base' and bch.get('actuators') == vnames and ir_sem.get('joint_groups', {}).get('base') == vnames:
            ir_sem['channels'] = {k: v for k, v in ir_sem['channels'].items() if k != 'base'}
            ir_sem['joint_groups'] = {k: v for k, v in ir_sem['joint_groups'].items() if k != 'base'}
    from ars.agent_workflows_verified.checks.robot_frames import compare_semantics
    equivalent, frames = compare_semantics(ir, semantics, ir_sem)
    result = {'frames': frames, 'sha256': ir.sha256, 'matches': ir.source['pack_id'] == manifest['id'] and equivalent,
              'joints': ir.joints, 'actuators': ir.actuators}
elif request['operation'] == 'goals':
    # Each step Goal over the whole trial (an ars.samples.v1 file, read here): its first-met sample and whether it
    # holds at the final sample. One Goal evaluation per sample and step: OnlineEvaluator's verdict is this
    # evaluator's success on a finite sample until its first terminal sample (success, non-finite or budget).
    from ars.base.records.samples import read_samples
    from ars.base.tasks.goals import GoalEvaluator, finite
    from ars.base.tasks.definition import Budgets, Goal
    with open(request['samples']['path'], 'rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != request['samples']['sha256']:
            raise ValueError('trial samples hash mismatch')
    samples, trial = read_samples(request['samples']['path']), request['trial']
    budgets = Budgets.parse(trial['budgets'])
    articulations = trial.get('articulations')
    states = samples if articulations is None else [{**s, 'articulations': articulations} for s in samples]
    healthy = [finite(state) for state in states]
    stops = [not ok or bool(budgets.exhausted({'sim_steps': s['step'], **s['usage']})) for ok, s in zip(healthy, samples)]
    steps, within_budget = [], not bool(budgets.exhausted(trial.get('outcome_usage', {})))
    for step in request['plan']['steps']:
        final, stopped = GoalEvaluator(Goal.parse(step['done_when'])), False
        row = {'step_id': step['id'], 'first_met': None, 'coord': None, 'holds_at_end': False}
        for index, (sample, state) in enumerate(zip(samples, states)):
            success = bool(final(state).success)
            if success and healthy[index] and not stopped:
                within_budget &= not bool(budgets.exhausted(sample['usage']))
                row.update(first_met=index, coord={k: sample[k] for k in ('worker_session_id', 'generation', 'step')})
            stopped = stopped or success or stops[index]
            row['holds_at_end'] = success
        steps.append(row)
    result = {'steps': steps, 'within_budget': within_budget}
elif request['operation'] == 'key_poses':
    # TSK-03: every plan key pose against the bound trial's samples on each robot's prepared model, per TCP frame.
    from ars.base.contracts.scene.repo import resolve_reference
    from ars.base.records.samples import read_samples
    from ars.world.robots.ik.key_poses import SAMPLE_KEYS, RecordedRobot, key_pose_rows, tcp_frames
    from ars.world.robots.ik.track import prepare_problem
    from ars.world.robots.manager import RobotManager
    samples = read_samples(request['samples'], keys=SAMPLE_KEYS)
    root, cache, robots = pathlib.Path(request['scene_root']), pathlib.Path(request['cache']), {}
    for robot in request['robots']:
        pack, source = resolve_reference(root, robot['pack']), resolve_reference(root, robot['source_root'])
        frames = tcp_frames(RobotManager(source, cache).prepare(pack).ir.semantics)
        robots[robot['name']] = {tcp: RecordedRobot(*prepare_problem(pack, {'tcp': tcp}, source, cache, robot.get('ik'))[:2],
                                                    samples, robot['name']) for tcp in frames}
    result = key_pose_rows(samples, request['steps'], robots, request['default_robot'])
elif request['operation'] == 'labels':
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.base.tasks.definition import Goal
    scene = load_project(pathlib.Path(request['scene']))[0]
    if 'labels' in request:  # the editor worker's check world read them (labels.json)
        joint_types = request['labels']['joint_types']
        bodies, joints = request['labels']['bodies'], request['labels']['joints']
    else:
        with contextlib.redirect_stdout(sys.stderr):
            execution = compile_scene(scene, device='cpu', use_cuda_graph=False, cache=pathlib.Path(request['cache']))
        try:
            from newton import JointType
            joint_types = [JointType(v).name for v in execution.model.joint_type.numpy()]
            bodies, joints = [str(v) for v in execution.model.body_label], [str(v) for v in execution.model.joint_label]
        finally:
            execution.close()
    result = {'errors': {}}
    for where, goal in request['sources'].items():
        try:result['errors'][where] = Goal.parse(goal).check(scene, bodies, joints, path=where, joint_types=joint_types)
        except ValueError as exc:result['errors'][where] = [f'{where}: {exc}']
elif request['operation'] == 'goal_leaves':
    # RBS-05a: each task Goal leaf alone over the trial samples: samples with a signal (no error, present, finite).
    import math
    from ars.base.records.samples import read_samples
    from ars.base.tasks.goals import GoalEvaluator
    from ars.base.tasks.definition import Goal
    ref = request.get('samples')
    if ref and hashlib.sha256(pathlib.Path(ref['path']).read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('trial samples hash mismatch')
    states = (read_samples(request['samples']['path']) if 'samples' in request
              else json.loads(pathlib.Path(request['states']).read_text(encoding='utf-8')))
    def leaves(raw, where):  # every combinator holds its children in `of`
        if not isinstance(raw.get('of'), list):
            yield where, raw
        for i, child in enumerate(raw.get('of') if isinstance(raw.get('of'), list) else ()):
            yield from leaves(child, f'{where}.{i}')
    rows = []
    for where, raw in leaves(request['goal'], 'goal'):
        row = {'leaf': where, 'kind': raw.get('kind'), 'subject': raw.get('subject') or raw.get('surface'),
               'with_signal': 0, 'error': None}
        rows.append(row)
        try:
            evaluator, errors = GoalEvaluator(Goal.parse(raw)), []
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'[:200]
            continue
        for state in states:
            try:
                metrics = evaluator(state).metrics
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}'[:200])
                continue
            numbers = [v for v in (metrics or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            row['with_signal'] += bool(metrics) and metrics.get('goal.present') is not False and (
                not numbers or any(math.isfinite(v) for v in numbers))
        if states and len(errors) == len(states):
            row['error'] = errors[0]
    result = {'leaves': rows}
elif request['operation'] == 'tcp':
    # ROB-02: an assembly's reference and assembled TCP compared on the prepared robot model.
    from ars.world.robots.model import RobotModelIR
    from ars.agent_workflows_verified.checks.robot_frames import RobotFrames
    ir = RobotModelIR.read(request['ir'])
    resolver, prefix = RobotFrames(ir), request['prefix']
    result = {'tcp': resolver.compare(request['reference'], request['actual'], prefix, prefix)}
    if prefix:
        result['prepared_tcp'] = resolver.compare(request['actual'], ir.semantics.get('tcp', {}), prefix)
elif request['operation'] == 'liquid_spacings':
    # PHY-02b: the seeded spacing of each liquid particle entity, as the scene's particles are seeded.
    from ars.world.physics.core.particles.seeding import liquid_spacings
    result = liquid_spacings(request['particles'])
print(json.dumps(result))
'''


def probe(ctx, operation, stall_s=120, **data):
    command, env = ctx.ws.ars_command()
    proc = watched_run([command[0], "-B", "-c", PROBE], input=json.dumps({"operation": operation, **data}),
                          env=env, stall_s=stall_s, relay=True).check_stall()
    if proc.returncode:  # the probe crashed: a checker error (a framework diagnostic, checks/common.py framework_error)
        raise Missing(f"checker error: ARS {operation} probe failed: {proc.stderr.strip()[-500:]}")
    return json.loads(proc.stdout)
