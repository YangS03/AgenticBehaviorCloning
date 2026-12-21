"""Replay a reference report or a recording and its task through the online editor."""
import math
from pathlib import Path
import subprocess
import tempfile

from ars.agent_workflows_verified.driver.editor import open_editor
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage, read, write
from ars.agent_workflows_verified.driver.trial import task
from ...driver.replay import ReplayRunner, replay_samples


def deviations(reference, actual, frames, compose):
    """Compare named robot coordinates and world positions at shared simulation steps."""
    by_step = {s['state']['step']: s['state'] for s in reference}
    rows = []
    for sample in actual:
        state = sample['state']
        old = by_step.get(state['step'])
        if old is None:continue
        before = dict(zip(old['body_names'], old['body_q'], strict=True))
        after = dict(zip(state['body_names'], state['body_q'], strict=True))
        robots = {r['instance']: r for r in old['model_robots']}
        joints = [abs(state['joint_q'][idx] - old['joint_q'][robots[r['instance']]['coordinates'][name]])
                  for r in state['model_robots'] for name, idx in r['coordinates'].items()]
        tcp = []
        for frame in frames:
            body = state['body_names'][frame['body_index']]
            local = frame['local_pose']
            tcp.append(math.dist(compose(before[body], local)[:3], compose(after[body], local)[:3]))
        objects = [math.dist(before[name][:3], pose[:3]) for name, pose in after.items()
                   if name.split('/')[0] not in robots]
        final_step = state['step']
        rows.append(dict(joint_coordinate=max(joints), tcp_m=max(tcp, default=None), object_m=max(objects, default=None)))
    if not rows:raise ValueError('reference and replay have no matching simulation steps')
    return dict(reference_samples=len(reference), actual_samples=len(actual), matched_steps=len(rows),
                max={k: max(r[k] for r in rows) if v is not None else None for k,v in rows[-1].items()},
                final_common_step=final_step, final=rows[-1])


async def run(scene, reference, out, device, ports):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='episode-', dir=out))
    scene = ports.open_scene(scene, dest=work/'scene') if scene.suffix == '.arsscene' else scene.resolve()/'scene.json'
    source = read(reference)
    stored = source.get('schema') in ('ars.replay.v1', 'ars.replay.v2')
    recording = source['recording'] if stored else source
    task_paths = [reference.with_name(reference.name.removesuffix('-replay.json')+'-task.json'),
                  reference.parent/'task.json', scene.parent/'task.json', scene.parent.parent/'task.json']
    task_path = next((p for p in task_paths if p.is_file()), None)
    if task_path is None:raise ValueError('missing episode task sidecar or task.json for replay')
    raw = read(task_path)
    inputs = work/'inputs'
    inputs.mkdir()
    (inputs/'task.md').write_text(raw.get('text') or raw['name'], encoding='utf-8')
    write(inputs/'recording.json', recording)
    pipeline = Pipeline(inputs, work, ports=ports, stages='recon')
    pipeline.candidate = subprocess.check_output(['git', '-C', pipeline.repo, 'rev-parse', 'HEAD'], text=True).strip()
    pipeline.device = device
    stage = Stage(work, 'recon', ports, pipeline.limits)
    mapping = source['mapping'] if stored else raw.get('replay')
    robots = []
    if mapping is None or mapping.get('schema') == 'ars.replay-mapping.v2':
        config, _ = ports.load_project(scene)
        robots = ports.scene_robot_specs(config.model_robots, work)
        if mapping is None:
            if recording.get('schema') == 'ars.recording.v2':
                mapping = ports.replay_defaults({'robots': robots}, recording)
                if mapping is None:raise ValueError('recording needs a replay mapping in task.json or pack replay bindings')
            else:
                robot, = robots
                mapping = dict(instance=robot['scene']['name'], joints=robot['joints'], gripper=robot['gripper'])
    videos = sorted(p for p in reference.parent.iterdir() if p.suffix.lower() in {'.mp4', '.mov', '.mkv'})
    video = next((p for p in videos if recording.get('principal_camera', '') in p.stem), next(iter(videos), None))
    async with open_editor(pipeline, stage, scene, work) as editor:
        bridge = editor.service.tools.bridge
        frames = bridge.manifest()['robots']
        runner = ReplayRunner(editor.startup.episode, bridge, recording, mapping, robots=robots, video=video,
                              worker_command=ports.worker_command)
        result = await runner.run(task(pipeline, raw, scene))
    metrics = None
    if stored:
        samples = replay_samples(reference)
        metrics = deviations(samples, replay_samples(result['replay_path']), frames, ports.compose_pose)
    return dict(replay_path=result['replay_path'], deviation=metrics, goal_results=result['goal_results'])
