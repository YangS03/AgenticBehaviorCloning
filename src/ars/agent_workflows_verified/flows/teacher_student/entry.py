"""Sealed-scene rollout command, using the pipeline editor lifecycle."""
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from ars.agent_workflows_verified.driver.editor import open_editor
from ars.agent_workflows_verified.driver.run import run_settings
from ars.agent_workflows_verified.driver.stage import Stage, environment, framework_bug, read, write
from ars.agent_workflows_verified.driver.trial import collection_task, episode_task
from ars.base.contracts.agent import budgets


def rollout_run(ports, candidate, device, repo, task_text, agent_proxy, out):
    """The run object open_editor, Editor and the teacher_student rollout read (driver/run.py Pipeline has the same
    fields): no human2sim profile here, so knowledge access follows the rubric default of knowledge_tree (as the
    teacher's text, assemble.flow_session), behaviour scripts are on as in every verified profile, framework bugs go
    to this command's --out and no run profile is recorded (profile.json is a pipeline run's)."""
    from ars.agent_workflows_verified import assemble
    from ars.agent_workflows_verified.driver.session import denied_paths, knowledge_env
    knowledge = assemble.feature({}, 'knowledge_tree')
    return SimpleNamespace(
        ports=ports, candidate=candidate, device=device, editor_root=Path(repo)/'src/ars/front/editor/web',
        task_text=task_text, agent_proxy=agent_proxy, out=Path(out), run_profile=None,
        profile=dict(id='teacher_student/default', behaviour_scripts=True),
        agent=SimpleNamespace(editor_env=lambda: knowledge_env(knowledge, lambda: denied_paths('ars agent rollout'))),
        framework_bug=lambda stage, kind, reason, **fields: framework_bug(out, stage, kind, reason, **fields))


def checkout_identity():
    """(checkout root, HEAD commit) of the ARS checkout holding this package (not the caller's cwd); a rollout records
    the candidate commit, so like a pipeline run (driver/run.py checkout) it must start from a git checkout."""
    here = Path(__file__).resolve().parent
    out = subprocess.run(['git', '-C', str(here), 'rev-parse', '--show-toplevel', 'HEAD'], capture_output=True, text=True)
    if out.returncode:raise RuntimeError('ars agent rollout runs from an ARS git checkout')
    top, head = out.stdout.splitlines()
    return Path(top), head


async def collect(scene, task, *, roles, episodes, out, agent_proxy, ports, gpu=0):
    scene, out = Path(scene).resolve(), Path(out).resolve()
    # summary.json, rollouts.arsexec and episode-NNNN are this command's: another run's directory is never reused.
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'--out must be a new or empty directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    raw = read(task)
    text = raw.get('text') or raw['instructions'][raw.get('seed', 0) % len(raw['instructions'])]
    repo, candidate = checkout_identity()
    context = rollout_run(ports, candidate, f'cuda:{gpu}', repo, text, agent_proxy, out)
    plan_id = ports.read_scene_plan_id(scene)
    scene_id = hashlib.sha256(ports.canonical(ports.read_scene_manifest(scene))).hexdigest()
    results = []
    # A pipeline run's environment (driver/run.py run_settings): per-run artifact, data and cache roots, but the Warp
    # kernels and convex decompositions in the caller's shared caches, so a start does not compile every kernel again.
    settings = run_settings(out, repo)
    settings.update(ARS_CATALOGUE_ROOT=str(repo))
    with environment(settings):
        for index in range(episodes):
            root = out/f'episode-{index:04d}'
            root.mkdir()
            cwd = root/'workspace';cwd.mkdir()
            stage = Stage(root, 'episodes', ports)
            prepared = episode_task(dict(raw, seed=raw.get('seed', 0)+index), scene, text,
                                    budgets.section(stage.limits, 'episode'), plan_id=plan_id, scene_file_id=scene_id)
            prepared = collection_task(prepared)
            if roles == 'teacher':prepared['roles'] = [dict(role='teacher', tier=2)]
            async with open_editor(context, stage, scene, cwd, plan=scene) as editor:
                result = await editor.rollout(prepared, roles=roles, record=True)
            result['usage'] = stage.usage()
            results.append(result)
            flags = []
            if roles == 'teacher+student':  # a teacher alone corrects no student: nothing to review
                review = Stage(root, 'review', ports)
                report = cwd/'review.json'
                async with open_editor(context, review, scene, cwd, plan=scene, review_root=out) as editor:
                    session = await editor.start(1)
                    await editor.handoff(session,
                        'Review teacher interventions in '+result['run_dir']+'. Use ars_interventions and '
                        'ars_flag_intervention with that run_dir. Flag semantic leakage only; do not change the scene. '
                        'Write findings as JSON to '+str(report)+'.', report)
                for folder in (editor.directory/'agent').glob('session-*/persistence'):
                    store = ports.ProjectStore(folder)
                    for line in (folder/'records.jsonl').read_bytes().splitlines():
                        record = store.get_record(json.loads(line)['id'])
                        if record['type'] == 'ars.leak-flag.v1':flags.append(record['body'])
            write(Path(result['run_dir'])/'leak_flags.json', flags)
            print(json.dumps(dict(episode=index, outcome=result['outcome']['state'], reason=result['outcome']['reason'],
                                  attempts=len(result['attempts']), tokens=result['usage']['tokens'])), flush=True)
        won = sum(r['outcome']['state'] == 'succeeded' for r in results)
        print(f'{won} of {len(results)} episodes succeeded', file=sys.stderr, flush=True)
        packed = ports.pack_exec(scene, out/'rollouts.arsexec', run_dirs=[r['run_dir'] for r in results])
        summary = dict(episodes=results, **packed)
        write(out/'summary.json', summary)
        return summary


def run(scene, task, **options):
    return asyncio.run(collect(scene, task, **options))
