"""Action file -> recorded run -> video (``ars video --actions``).

The action file runs once on a fresh compile of the scene through ``run_commands`` (``ars commands``), which records the
editor's display sample after every control step (ars.samples.v1 ``actions-samples.npz`` with its ``-scene.json`` link
in the run directory); ``render_recording`` (``ars video``) then draws that recording. Two action file kinds are read:

- a command script: a nonempty JSON list of ``ars.command.v1``/``v2`` commands, as ``ars commands`` takes;
- an ``ars eval`` action provider (``{"kind": "idle" | "constant", ...}``, ``actions.make_provider``) with a task file as
  the scene: its targets are set once and held for the task's ``max_steps`` (the eval rollout applies the same
  targets every step; the video does not stop early at success).

``scene`` is a scene file or a task file (``ars.task.v1``/``v2``: its scene). The run directory keeps the receipts
(``manifest.json``) and the recording, so ``ars video <run dir>`` renders it again with other cameras or renderers.
"""
import json
from pathlib import Path

SAMPLES = 'actions-samples.npz'


def task_scene(path):
    """(scene file, max_steps, Task) of a task file; (path, None, None) of a scene file."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(raw, dict) and raw.get('schema') in ('ars.task.v1', 'ars.task.v2'):
        from ars.base.tasks.definition import load_task
        task = load_task(path)
        return (path.resolve().parent / raw['scene']).resolve(), task.max_steps, task
    return path.resolve(), None, None


def action_commands(actions, scene):
    """(scene file, command list) for an action file on a scene or task file (module docstring)."""
    from ars.base.contracts.protocol.commands import Command
    from ars.base.contracts.validate import read_json
    scene_path, max_steps, task = task_scene(scene)
    value = read_json(actions)
    if isinstance(value, list):
        if not value:
            raise ValueError('ACTIONS_EMPTY: a command script needs at least one command')
        for row in value:
            Command.from_dict(row)
        return scene_path, value
    if isinstance(value, dict) and 'kind' in value:
        if task is None:
            raise ValueError('ACTIONS_NEED_TASK: an action provider ({"kind": ...}) runs for a task\'s max_steps; pass the '
                             'task file as --scene')
        from ars.app.evaluation.actions import make_provider
        provider = make_provider(value, task.scene)
        commands = [dict(schema='ars.command.v1', request_id=f'actions-target-{i}', generation=0, name='targets',
                         payload=dict(effector_id=key, values=list(values)))
                    for i, (key, values) in enumerate(provider.commands)]
        return scene_path, commands + [dict(schema='ars.command.v1', request_id='actions-hold', generation=0,
                                            name='step', payload=dict(count=max_steps))]
    raise ValueError('ACTIONS_UNKNOWN: an action file is a command list (ars commands) or an action provider '
                     '({"kind": "idle" | "constant"}, ars eval)')


def actions_video(scene, actions, out, *, context, device, use_cuda_graph=True, allow_ik_objectives=False,
                  renderer='nyx_fast', **render):
    """Run ``actions`` on ``scene`` into ``context`` with recorded samples and render them to ``out`` (H.264 mp4 and
    ``out``.json; ``render`` are ``render_recording`` settings). A command that fails still renders the recording up
    to it; the result is then ``status`` FAIL with the ``error``."""
    from ars.app.runtime.media.recording import render_recording
    from ars.app.runtime.session.commands import run_commands
    scene_path, commands = action_commands(actions, scene)
    samples = context.path / SAMPLES
    run = dict(artifact_path=str(context.path), samples_path=str(samples), scene=str(scene_path), commands=len(commands))
    error = None
    try:
        result = run_commands(scene_path, commands, context, device=device, use_cuda_graph=use_cuda_graph,
                              allow_ik_objectives=allow_ik_objectives, samples=samples)
        run.update(samples=result['samples'], status=result['status'])
    except (ValueError, RuntimeError, OSError) as exc:
        error = f'{type(exc).__name__}: {exc}'
        run.update(status='INCOMPLETE', error=error)
        if not samples.is_file():
            raise
    summary = render_recording(samples, out, renderer=renderer, device=device, cache=context.cache, **render)
    status = 'FAIL' if error else summary.get('status', 'PASS')
    return {**summary, 'status': status, 'actions': run, **({'error': error} if error else {})}


def checkout_head():
    """HEAD of the git checkout this ars package runs from (the default run commit of ``ars video --actions``)."""
    import subprocess
    root = Path(__file__).resolve().parents[4]
    try:
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        raise ValueError('--candidate required: this ars package is not run from a git checkout') from None


def run_actions_video(args, settings):
    """``ars video --actions`` (front.cli): the run directory (``runs/video-actions/<id>``) and actions_video."""
    from ars.base.records.artifacts import RunContext
    if args.source is not None or args.scene is None or args.scene_commit:
        raise ValueError('--actions runs on --scene (a scene or task file); no recording or --scene-commit')
    context = RunContext.create(task_id='video-actions', candidate_commit=args.candidate or checkout_head(),
                                root=args.output_root, cache=args.cache_root)
    return actions_video(args.scene, args.actions, args.out, context=context, device=args.device,
                         use_cuda_graph=not args.eager, allow_ik_objectives=args.allow_ik_objectives,
                         renderer=args.renderer or 'nyx_fast', **settings)
