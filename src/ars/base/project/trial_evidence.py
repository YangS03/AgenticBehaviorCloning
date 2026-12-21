"""Bind a recording to its trial plan and the exact observations in its outcome."""
import hashlib
import json
from pathlib import Path
import shutil

from ars.base.project.plan import plan_id


def verify_files(directory, plan):
    if not plan:
        raise ValueError('sealed trial requires the plan used by the episode')
    task = json.loads((directory/'task.json').read_bytes())
    outcome = json.loads((directory/'outcome.json').read_bytes())
    expected = {'samples.npz': outcome['samples_sha256']}
    binding = plan.get('trial_binding')
    if binding:
        source_plan = binding['plan_id']
        expected.update({'task.json': binding['task_sha256'], 'outcome.json': binding['outcome_sha256']})
    else:
        source_plan = plan_id(plan)
        expected['task.json'] = outcome['task_sha256']
    if task['plan_id'] != source_plan or outcome['state'] != 'succeeded':
        raise ValueError('sealed trial must be the successful episode of the bound plan')
    for name, digest in expected.items():
        with (directory/name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('trial evidence hash mismatch: '+name)
    return task, outcome


def stage_trial(outcome_path, plan, directory):
    outcome_path = Path(outcome_path)
    prefix = outcome_path.name.removesuffix('-outcome.json')
    directory.mkdir()
    for name in ('task.json', 'outcome.json', 'samples.npz'):
        shutil.copyfile(outcome_path.with_name(prefix+'-'+name), directory/name)
    _, outcome = verify_files(directory, plan)
    revision = json.loads(outcome_path.with_name(prefix+'-scene.json').read_bytes())
    if revision['dirty'] is not False or revision['config_sha256'] != outcome['recording']['config_sha256']:
        raise ValueError('trial needs the clean scene revision used by the recorded worker')
    config = json.loads(outcome_path.with_name(revision['definition']).read_bytes())
    raw = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != revision['config_sha256']:
        raise ValueError('recorded scene definition hash mismatch')
    return revision['commit'], config
