"""The real2sim flow. recon() is the whole recon stage: the inputs and the recorded robots, a route turn when the inputs
allow several profiles, the build session, the profile's trials (agent trials, replays of the recording, or none),
then the seal gate until nothing blocks the seal. The seal, the episodes, their review and the execution file follow
(STAGES)."""
from contextlib import AsyncExitStack
from pathlib import Path

from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.driver.editor import open_editor
from ars.agent_workflows_verified.driver.seal import recon_result, seal, until_sealable
from ars.agent_workflows_verified.driver.stage import read, recon_prompt, recon_workspace, route_choices, write
from ars.agent_workflows_verified.driver.trial import agent_trials, trial_success
from ars.agent_workflows_verified.flows.real2sim.replay import replay_guard, replay_success, replay_trials
from ars.agent_workflows_verified.flows.teacher_student import flow as teacher_student


async def recon(run, stage):
    workspace, scene, store, handoff, values, inputs = await recon_workspace(
        run, stage, adjust=recorded_robots, scene_robots=replay_robots)
    route_choices(run, workspace, store, handoff, values, camera_values)
    async with AsyncExitStack() as editors:
        editor, session, prompt = await build_session(run, stage, editors, workspace, scene, store, handoff, values)
        built = read(handoff) if handoff.is_file() else await editor.build_handoff(session, prompt, handoff,
            fields=('plan_id',) if run.profile['plan'] else ())
        stage.run_dirs.append(str(editor.directory))

        async def trials(selected):  # the profile's trial mode: agent, replay or none
            if run.profile['trial'] == 'agent':
                return await agent_trials(run, stage, editor, session, workspace, scene, store, selected)
            if run.profile['trial'] == 'replay':
                return await replay_trials(run, stage, editor, session, workspace, scene, inputs)
            return {}, None, {}
        raw, trial, accepted = await trials(built)
        frozen = replay_guard(workspace, scene, inputs) if run.profile['trial'] == 'replay' else None
        gate, raw, trial, accepted = await until_sealable(run, stage, editor, session, workspace, scene, store, built,
            raw, trial, accepted, retrial=trials, frozen=frozen)
    return await recon_result(run, stage, workspace, scene, store, raw, trial, accepted, gate)


STAGES = {'recon': recon, 'seal': seal, 'episodes': teacher_student.episodes, 'review': teacher_student.review,
          'assemble': teacher_student.assemble}


def episode_text(run, raw):
    """The task the teacher and student get: the agent's task.json `text`, else the task.md text."""
    return (raw.get('text') or '').strip() or run.task_text


def last_success(run, workspace):
    """(number, success, accepted) of the workspace's last trial for a reseal, by the profile's trial mode."""
    if run.profile['trial'] == 'agent':return trial_success(workspace, run.profile['id'])
    if run.profile['trial'] == 'replay':return replay_success(workspace)
    raise RuntimeError(f"reseal binds a trial; profile {run.profile['id']} runs none")


def recorded_robots(run, robots, summary, path):
    """real2sim robots stand where the recording has them: a recording identifies the robot, so there is no draw; for
    video-replay the recorded base pose and initial joints, and an ars.recording.v2 recording's IK inputs and replay
    defaults. Returns the inputs summary (rewritten for IK inputs)."""
    from ars.agent_workflows_verified.driver.input_summary import summarize
    from ars.agent_workflows_verified.driver.replay import recorded_base
    robots.pop('draw', None)
    if run.profile['id'] == 'video-replay' and robots['robots']:
        recording = read(run.inputs/'recording.json')
        calibration = read(run.inputs/'cameras.json') if (run.inputs/'cameras.json').exists() else {}
        pose, base = recorded_base(recording, calibration)
        for robot in robots['robots']:
            robot['scene'].update(pose)
            if recording.get('schema') != 'ars.recording.v2':
                robot['scene']['initial_joints'] = dict(zip(robot['arm_joints'], recording['initial']['joint_positions'], strict=True))
            robot['base_source'] = 'recording/calibration robot_base' if base else recording['world_frame']
        if recording.get('schema') == 'ars.recording.v2':
            run.inputs, recording = run.ports.prepare_ik_inputs(robots, recording, run.inputs, run.out)
            summary = summarize(run.inputs, run.task_text)
            write(path, summary)
            mapping = run.ports.replay_defaults(robots, recording)
            if mapping:robots['replay_default'] = mapping
    return summary


def replay_robots(run, scene, robots):
    """video-replay: the recorded robots go into the scene before the agent starts."""
    if run.profile['id'] == 'video-replay' and robots['robots']:
        candidate = read(scene/'scene.json')
        candidate['robots'] = [dict(r['scene']) for r in robots['robots']]
        for robot in candidate['robots']:
            run.ports.import_robot(robot, scene)
        write(scene/'scene.json', candidate)
        run.ports.SceneRepo.open(scene/'scene.json').commit('Provision recorded robots', {})


def camera_values(run, profile, values):
    """A replay profile's prompt values: its camera sentence (camera_instructions)."""
    if profile['trial'] != 'replay':return {}
    return dict(camera_instructions=camera_instructions(run, values['env_config'], profile['id']))


async def build_session(run, stage, editors, workspace, scene, store, handoff, values):
    """(editor, session, first prompt) of the build. When the inputs allow several profiles, the first turn selects
    one (route_turn) and the editor opens again if that changed its behaviour scripts."""
    prompt = recon_prompt(run, run.profile, values, workspace, store, handoff, camera_values)  # last: its docs stay in workspace/agent
    editor = await editors.enter_async_context(open_editor(run, stage, scene/'scene.json', workspace, plan=store))
    session = await editor.start(1)
    if run.route_source is None:
        initial_scripts = run.profile['behaviour_scripts']
        prompt = await route_turn(run, editor, session, workspace)
        if run.profile['behaviour_scripts'] != initial_scripts:
            await editors.aclose()
            editor = await editors.enter_async_context(open_editor(run, stage, scene/'scene.json', workspace, plan=store))
            session = await editor.start(1)
    return editor, session, prompt


async def route_turn(run, editor, session, workspace):
    """The route turn: the agent selects a profile (ars_route_select); the first allowed one by priority when it does not.
    The run continues on that profile; returns its build prompt."""
    config = read(workspace/'route-config.json')
    await editor.turn(session, 'Select a reconstruction profile using ars_route_select(profile, reason). '
        'Allowed profiles: '+', '.join(config['choices'])+'. Inputs: '+str(run.inputs)+
        '\nTask: '+run.task_text+'\nThen follow the returned prompt.')
    path = workspace/'route.json'
    if not path.is_file():
        chosen = next(p for p in profiles.PRIORITY if p in run.allowed)
        write(path, dict(profile=chosen, route_source='fallback', route_reason='first turn ended without a profile selection'))
        ws_path = Path(config['workspace_path'])
        ws = read(ws_path)
        ws['profile'] = profiles.pin(chosen)
        write(ws_path, ws)
    selected = read(path)
    run.profile = profiles.load(selected['profile'])
    run.route_source, run.route_reason = selected['route_source'], selected['route_reason']
    run.stages = run.stages[:len(run.profile['stages'])]
    run.save()
    return config['choices'][run.profile['id']]['result']['prompt']['text']


def camera_instructions(run, env_config, profile='video-replay'):
    """A replay profile's camera sentence: the supplied calibration (video-replay-compose: and the recorded base the
    agent's robot stands at), or how to recover uncalibrated cameras."""
    from ars.agent_workflows_verified.scene_tools.lib import cameras_uncalibrated
    from ars.agent_workflows_verified.driver.replay import recorded_base
    cameras = run.inputs/'cameras.json'
    if not (cameras.is_file() and cameras_uncalibrated(read(cameras))):
        if profile == 'video-replay-compose':
            recording = read(run.inputs/'recording.json')
            base, _ = recorded_base(recording, read(cameras) if cameras.is_file() else {})
            return ('Use the supplied camera calibration; do not estimate or change it. Stand the robot you compose at the '
                    f"recorded base, position {base['position']} and quaternion {base['quaternion']} (xyzw), in the "
                    f"recording world frame ({recording.get('world_frame', 'robot base')}).")
        return 'Use the supplied camera calibration and robot base poses; do not estimate or change them.'
    return ('Recover cameras as docs/VIDEO.md describes, with world = the robot base frame of instance robot_1 '
            '(metres, Z-up); preserve the supplied robot base or origin. Write '+str(Path(env_config).with_name('cameras.inferred.json'))+
            ' in lib.load_cameras format, preserving all frame ids, file paths, dimensions, t_s and source metadata '
            '(file paths remain relative to the input directory). Mark every frame status: "inferred" and '
            'extrinsics_verified: false; record top-level method and provenance. '
            'These cameras are frozen after the first replay.')
