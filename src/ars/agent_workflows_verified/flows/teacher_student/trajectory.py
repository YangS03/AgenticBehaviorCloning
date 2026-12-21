"""Write the trajectory contract from published samples and immutable F1 outcomes."""
import hashlib
import json
from pathlib import Path

from ars.base.contracts.recording.trajectory import trajectory_id, validate_trajectory
from ars.base.records.samples import write_samples


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(directory, name, samples, *, task, task_path, outcome, source, code_commit,
          control_dt_s, segment=None, events=()):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    states = [{k: v for k, v in sample.items() if k != 'usage'} for sample in samples]
    path = directory/(name+'.npz')
    write_samples(path, states)
    times = [s['time_s']-states[0]['time_s'] for s in states]
    header = dict(schema='ars.trajectory.v1', scene_file_id=task['scene_file_id'],
                  scene_sha256=task['scene_sha256'], task_sha256=digest(task_path),
                  plan_id=task.get('plan_id'), code_commit=code_commit, source=source,
                  outcome=dict(state=outcome['state'], reason=outcome['reason'],
                               step=outcome['coord']['step'], goal_results=outcome.get('goal_results', {})),
                  control_dt_s=control_dt_s, count=len(states), t_s=times,
                  max_gap_s=max((b-a for a,b in zip(times,times[1:])), default=0.),
                  samples=dict(file=path.name, sha256=digest(path)), segment=segment)
    if events:
        log = directory/(name+'-agent.jsonl')
        log.write_text(''.join(json.dumps(e)+'\n' for e in events), encoding='utf-8')
        header['agent_log'] = dict(file=log.name, sha256=digest(log))
    header['trajectory_id'] = trajectory_id(header)
    validate_trajectory(header, states, digest(path))
    target = directory/(name+'.json')
    target.write_text(json.dumps(header, indent=2)+'\n', encoding='utf-8')
    return dict(file=str(target), sha256=digest(target), header=header)
