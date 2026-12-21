"""The teacher-student stages after a seal: the episodes on the sealed scene, the semantic review of each episode
and the execution file that packs them."""
import hashlib
import importlib.util
import json
from pathlib import Path

from ars.agent_workflows_verified.driver.editor import open_editor
from ars.agent_workflows_verified.driver import trial
from ars.agent_workflows_verified.driver.stage import read, write


async def episodes(run, stage):
    sealed = run.summary['stages']['seal']['result']
    recon = run.summary['stages']['recon']['result']
    results = []
    for index in range(run.episodes):
        marker = run.out/'episode-markers'/f'{index:04d}.json'
        task = trial.collection_task(trial.task(run, recon['task'], Path(sealed['scene']), plan_id=sealed['plan_id'],
                                                scene_file_id=sealed['scene_file_id']))
        task['seed'] = task.get('seed', 0)+index
        task_key = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
        if marker.exists():
            result = read(marker)
            if result.get('task_key') == task_key and result['outcome']['state'] == 'succeeded':
                results.append(result);stage.outcomes.append(result)
                continue
        cwd = stage.root/f'episode-{index:04d}'
        cwd.mkdir()
        async with open_editor(run, stage, sealed['scene'], cwd, plan=sealed['scene']) as editor:
            result = await editor.rollout(task)
        result['index'] = index
        result['task_key'] = task_key
        result['independent'] = result['outcome']['state']=='succeeded' and all(
            result['outcome']['usage'][key]==0 for key in ('teacher_messages', 'policy_writes'))
        if result['outcome']['state'] != 'succeeded':
            run.summary['failures'].append(dict(stage='episodes', episode=index, state=result['outcome']['state'],
                reason=result['outcome']['reason'], log_path=result['outcome_path']))
        write(marker, result)
        results.append(result)
    return dict(episodes=results, run_dirs=[r['run_dir'] for r in results])


async def review(run, stage):
    episodes = run.summary['stages']['episodes']['result']['episodes']
    if not {'ars_interventions', 'ars_flag_intervention'} <= set(run.ports.tools):
        return dict(stage_state='skipped', reason='intervention review tools unavailable', flags=None)
    recon = run.summary['stages']['recon']['result']
    runs = []
    for result in episodes:
        episode_id = result.get('episode_id', result['outcome']['episode_id'])
        report = Path(recon['cwd'])/('review-'+episode_id+'.json')
        async with open_editor(run, stage, recon['scene'], Path(recon['cwd']), review_root=run.out) as editor:
            session = await editor.start(1)
            sealed = run.summary['stages']['seal']['result']
            prompt = review_prompt(run, 'semantic-review', Path(recon['cwd'])/'agent', episode_id=episode_id,
                exec_ref=result['run_dir'], scene_file_id=sealed['scene_file_id'], plan_id=sealed['plan_id'])
            prompt += ('\nCall ars_interventions(run_dir='+json.dumps(result['run_dir'])+') and pass the same run_dir to ars_flag_intervention.')
            prompt += ('\nReview the closed episode '+str(result)+'. Persist flags with ars_flag_intervention; flag only. '
                'When finished write '+str(report)+' with the reviewed episode ID and findings, including an explicit empty list when none.')
            await editor.handoff(session, prompt, report)
            runs.append(str(editor.directory))
        flags = []
        for path in (editor.directory/'agent').glob('session-*/persistence'):
            store = run.ports.ProjectStore.open(path)
            for line in (path/'records.jsonl').read_text(encoding='utf-8').splitlines():
                record = store.get_record(json.loads(line)['id'])
                if record['type'] in {'ars.leak-flag.v1', 'ars.leak_flag.v1', 'leak_flag'}:flags.append(record['body'])
        write(Path(result['run_dir'])/'leak_flags.json', flags)
    return dict(run_dirs=runs)


async def assemble(run, stage):
    # F3: pack_exec(scene, out, *, run_dirs) consumes closed episode directories.
    if importlib.util.find_spec('ars.base.project.exec_file') is None:
        return dict(stage_state='skipped', reason='ars.base.project.exec_file unavailable', exec_file=None)
    sealed = run.summary['stages']['seal']['result']
    run_dirs = run.summary['stages']['episodes']['result']['run_dirs']
    out = stage.root/'run.arsexec'
    script = ('from ars.base.project.exec_file import pack_exec; import sys; '
              'pack_exec(sys.argv[1],sys.argv[2],run_dirs=sys.argv[3:])')
    await stage.command('-c', script, sealed['scene'], out, *run_dirs)
    return dict(exec_file=str(out))


def review_prompt(run, name, docs, **values):
    """A task prompt of the teacher_student flow (the semantic review), agent_workflows_verified; its record goes
    into `<docs>/../bundle.json`."""
    from ars.agent_workflows_verified import assemble
    return assemble.flow_session('teacher_student', 'default', name, values,
                                 bundle=Path(docs).parent/assemble.BUNDLE).text
