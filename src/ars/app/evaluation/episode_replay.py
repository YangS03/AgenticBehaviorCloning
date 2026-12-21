"""Re-execute an episode from worker receipts at recorded physics boundaries."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

from ars.base.records.artifacts import RunContext
from ars.base.contracts.world_frame import compose_pose
from ars.base.records.samples import read_samples, write_samples
from ars.app.evaluation.online import OnlineEvaluator
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.process import package_digest
from ars.base.tasks.definition import Budgets, Goal


class ReplayError(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details

    @property
    def reason(self):
        return str(self).split(':', 1)[0]


def read(path):
    return path.read_text(encoding='utf-8')


def episode_stem(directory, number):
    tasks = sorted(directory.glob('episode-*-task.json'))
    if not 1 <= number <= len(tasks):
        raise ReplayError(f'EPISODE_NOT_FOUND: episode {number} of {len(tasks)}')
    return tasks[number - 1].name.removesuffix('-task.json')


def backfill(worker, directory, stem, outcome, samples):
    from ars.base.records.episode_commands import export_episode
    if not (worker / 'operations.sqlite').is_file():
        raise ReplayError(f'MISSING_JOURNAL: {worker / "operations.sqlite"}')
    revision_path = directory / (stem + '-scene.json')
    if not revision_path.is_file():
        raise ReplayError(f'MISSING_REVISION: {revision_path}')
    revision = json.loads(read(revision_path))
    worker_identity = json.loads(read(worker / 'manifest.json'))
    if worker_identity['session_id'] != outcome['coord']['worker_session_id']:
        raise ReplayError('WORKER_MISMATCH: session differs from episode outcome')
    config = json.loads(read(worker / 'config.json'))
    if config['sha256'] != revision['config_sha256']:
        raise ReplayError('REVISION_MISMATCH: worker scene differs from episode')
    if samples:
        count = samples[-1]['playback']['receipt_count']
        first = samples[0]
        start = dict(generation=first['generation'], step=first['step'], sequence=first['playback']['receipt_count'])
    else:
        # The editor's termination pause is issued after the last sample and before finalization.
        coord = outcome['coord']
        pauses = []
        for path in worker.glob('command-*.json'):
            receipt = json.loads(path.read_bytes())
            if (receipt['request_id'].startswith('episode-pause-') and receipt['command']['name'] == 'pause'
                    and all(receipt['before'][k] == coord[k] for k in ('generation', 'step'))):
                pauses.append(receipt['sequence'])
        if len(pauses) != 1:
            raise ReplayError('MISSING_BOUNDARY: no unique episode termination pause', step=coord['step'])
        count, = pauses
        start = None
    export_episode(worker, directory / (stem + '-commands.json'), count, revision, True, start=start)


def episode_files(directory, stem, strict):
    path = directory / (stem + '-commands.json')
    if not path.is_file():
        raise ReplayError(f'MISSING_JOURNAL: {path}')
    journal = json.loads(read(path))
    if journal['schema'] != 'ars.episode-commands.v1':
        raise ReplayError('INCOMPLETE_JOURNAL: unknown schema')
    revision = directory / journal['definition']
    if not revision.is_file():
        raise ReplayError(f'MISSING_REVISION: {revision}')
    checkout = Path(__file__).resolve().parents[4]
    head = None
    if (checkout / '.git').exists():
        head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    current = dict(candidate_commit=head, package_sha256=package_digest())
    recorded = {key: journal[key] for key in current}
    same = current['package_sha256'] == recorded['package_sha256'] and (head is None or head == recorded['candidate_commit'])
    code_match = dict(recorded=recorded, current=current, same=same)
    if strict and not same:
        raise ReplayError('CODE_MISMATCH: recorded and current worker code differ', code_match=code_match)
    digest = hashlib.sha256(json.dumps(json.loads(read(revision)), sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != journal['config_sha256']:
        raise ReplayError('REVISION_MISMATCH: recorded scene definition digest differs')
    config, _ = load_project(revision)
    mode = config.solver_options.deterministic if config.solver_options else 'off'
    if journal.get('deterministic', mode) != mode:
        raise ReplayError('REVISION_MISMATCH: deterministic mode differs from recorded scene')
    return journal, config, code_match


def deviations(recorded, replayed, bodies, sites):
    errors = {}
    def add(key, value):
        row = errors.setdefault(key, dict(max=0., final=0.))
        row.update(max=max(row['max'], value), final=value)

    def pose(name, left, right):
        add(name + '/position_m', math.dist(left[:3], right[:3]))
        a, b = left[3:], right[3:]
        # atan2 is accurate close to zero and quaternions q and -q denote the same orientation.
        if sum(x*y for x, y in zip(a, b)) < 0:
            b = [-v for v in b]
        a = [v / math.hypot(*a) for v in a]
        b = [v / math.hypot(*b) for v in b]
        add(name + '/orientation_rad', 4 * math.atan2(math.dist(a, b), math.hypot(*(x+y for x, y in zip(a, b)))))

    for left, right in zip(recorded, replayed, strict=True):
        for robot in left.get('model_robots', []):
            for joint, i in robot['coordinates'].items():
                add(f"joints/{robot['instance']}/{joint}", abs(left['joint_q'][i] - right['joint_q'][i]))
        for i, body in bodies.items():
            pose('bodies/' + body['label'], left['body_q'][i], right['body_q'][i])
        for site in sites:
            i = site['body_index']
            pose(f"tcp/{site['instance']}/{site['tcp']}", compose_pose(left['body_q'][i], site['local_pose']),
                 compose_pose(right['body_q'][i], site['local_pose']))
    return errors


def replay(directory, number=1, device=None, *, strict=False, from_worker=None):
    from ars.world.physics.probes.inspection import free_bodies
    from ars.world.robots.tcp import descriptors
    from ars.app.runtime.control.articulation import describe_articulations
    from ars.world.scene.compiler import compile_scene

    directory = Path(directory)
    stem = episode_stem(directory, number)
    samples_path = directory / (stem + '-samples.npz')
    recorded = read_samples(samples_path) if samples_path.is_file() else []
    outcome_path = directory / (stem + '-outcome.json')
    if from_worker is not None:
        backfill(from_worker, directory, stem, json.loads(read(outcome_path)), recorded)
    journal, config, code_match = episode_files(directory, stem, strict)
    task = json.loads(read(directory / (stem + '-task.json')))
    outcome = json.loads(read(outcome_path))
    device = device or journal['device']
    context = RunContext.create(task_id='episode-replay', candidate_commit=code_match['current']['candidate_commit'] or journal['candidate_commit'])
    # The recording's CUDA graph never reaches a CPU replay, and its boundary checkpoints stay on only where this device
    # supports them (as a worker on that device decides: segments.worker_checkpoints).
    from ars.app.runtime.session.segments import config_checkpoints
    from ars.base.contracts.checkpoint import CheckpointMode
    graph = bool(journal['use_cuda_graph']) and str(device).startswith('cuda')
    checkpoints = config_checkpoints(CheckpointMode.parse(journal['checkpoints']), config, device, graph)
    execution = compile_scene(config, device=device, use_cuda_graph=graph, cache=context.cache, checkpoints=checkpoints)
    try:
        from ars.base.contracts.robots.control import UNRECORDED_SPEED_FRACTION
        from ars.world.physics.control.stack import control_stack_of
        if (stack := control_stack_of(execution)) is not None:
            stack.set_default_speed(journal.get('default_speed_fraction', UNRECORDED_SPEED_FRACTION))
        service = CommandService(execution, context, realtime=True)
        service.allow_ik_objectives = journal['allow_ik_objectives']
        service.articulations = describe_articulations(execution)
        service.worker_session_id = outcome['coord']['worker_session_id']
        service.history.session = service.worker_session_id
        samples = []
        sequence = 0
        start = journal.get('start')
        if not recorded and start is None:
            end = outcome['coord']
            start = dict(generation=end['generation'], step=end['step'] - outcome['usage']['sim_steps'], sequence=0)

        from ars.app.runtime.session.trial_requests import judged_state
        goal = Goal.parse(task['goal'])
        evaluator = OnlineEvaluator(goal, budgets=Budgets.parse(task.get('budgets', {})))
        containers = {leaf.region[1] for *_,leaf in goal.references() if leaf.region[:1]==('named',)}
        contacts = goal.uses_contacts()
        first = start or dict(recorded[0],sequence=recorded[0]['playback']['receipt_count'])
        verdict = None
        judged_step = None

        def sample():
            nonlocal verdict, judged_step
            step = execution.step_count
            if (execution.generation != first['generation'] or sequence < first['sequence']
                    or not first['step'] <= step <= outcome['coord']['step']):return
            wanted = recorded[len(samples)] if len(samples)<len(recorded) else None
            if recorded:
                save = wanted is not None and (step,sequence)==(wanted['step'],wanted['playback']['receipt_count'])
            else:
                save = not samples or samples[-1]['step']!=step
            if not save and judged_step==step:return
            state = judged_state(execution,service.publish_state(),containers,contacts)
            if save:samples.append(state)
            usage = dict(wanted.get('usage', {})) if save and wanted else {}
            usage['sim_steps'] = step-first['step']
            if journal['agent_budgets']:usage.pop('wall_s', None)
            verdict = evaluator(state,usage=usage)
            judged_step = step

        def run_steps(count, *, before_step=None, after_step=None):
            remaining = row['after']['step'] - execution.step_count
            for index in range(remaining + 1 if count is None else count):
                if execution.step_count == row['after']['step'] and row['reason']:
                    return row['reason']
                if before_step:
                    reason = before_step(index)
                    if reason:
                        return reason
                if count is None and index == remaining:
                    raise ReplayError('COMMAND_OUTCOME_MISMATCH: motion outlasted recording', step=execution.step_count)
                service.advance_steps(1)
                if after_step:
                    reason = after_step(index)
                    if reason:
                        return reason
            # A recorded stop that landed on the last requested step (e.g. a trial verdict) is still its reason.
            return row['reason'] if execution.step_count == row['after']['step'] else None

        def playback_to(step):
            for interval in journal['intervals']:
                if execution.step_count == step:
                    break
                if (interval['generation'] == execution.generation
                        and interval['first'] <= execution.step_count < interval['last']):
                    service.advance_steps(min(step, interval['last']) - execution.step_count)
            if execution.step_count != step:
                raise ReplayError(f'INCOMPLETE_JOURNAL: missing playback steps through {step}', step=execution.step_count)

        service.motion_runner = service.step_runner = run_steps
        service.step_sample = sample
        sample()
        for row in journal['commands']:
            if row['command']['name'] == 'set_state':  # debug only, no physics: never part of a replay-valid episode
                raise ReplayError(f"SET_STATE_IN_JOURNAL: sequence {row['sequence']}", step=execution.step_count)
            before = row['before']
            if before['generation'] != execution.generation or before['step'] < execution.step_count:
                raise ReplayError(f"COMMAND_BOUNDARY_MISMATCH: sequence {sequence}", step=execution.step_count)
            playback_to(before['step'])
            sequence = row['sequence'] + 1
            result = service.execute(row['command'])
            if (result['after'], result['status']) != (row['after'], row['status']):
                raise ReplayError(f"COMMAND_OUTCOME_MISMATCH: {row['command']['name']} sequence {row['sequence']}",
                                  step=min(result['after']['step'], row['after']['step']), expected=row['after'],
                                  actual=result['after'], expected_status=row['status'], actual_status=result['status'],
                                  worker_error=result.get('error'))
            sample()
        last_step = recorded[-1]['step'] if recorded else outcome['coord']['step']
        remaining = last_step - execution.step_count
        if remaining > 0:
            playback_to(last_step)
        if recorded and len(samples) != len(recorded):
            raise ReplayError(f'SAMPLE_BOUNDARY_MISMATCH: matched {len(samples)} of {len(recorded)}', step=recorded[len(samples)]['step'])
        path = context.path / (stem + '-samples.npz')
        write_samples(path, samples)
        success = outcome['state'] == 'succeeded'
        return dict(episode=stem, device=device, samples=len(samples), samples_path=str(path),
                    code_match=code_match,
                    deviations=deviations(recorded, samples, free_bodies(execution), descriptors(execution)) if recorded else None,
                    **({} if recorded else dict(reason="no recorded samples")),
                    recorded_success=success, replay_success=verdict['success'], goal_same=success == verdict['success'])
    except ReplayError as error:
        error.details['code_match'] = code_match
        raise
    finally:
        execution.close()
