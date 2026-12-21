"""Re-evaluate the exact worker observations bound to a sealed success."""
import json

from ars.app.evaluation.online import OnlineEvaluator
from ars.base.records.samples import read_samples
from ars.base.tasks.definition import Budgets, Goal


def reset_digest(state):
    """Hash physical coordinates in their published body order; session IDs and camera state can change."""
    from ars.base.project.bundle import canonical, sha
    keys = ('body_names', 'body_q', 'body_qd', 'joint_q', 'joint_qd', 'particle_q', 'particle_qd')
    return sha(canonical({k:state[k] for k in keys if k in state}))


def verify(directory):
    task = json.loads((directory/'task.json').read_bytes())
    outcome = json.loads((directory/'outcome.json').read_bytes())
    samples = read_samples(directory/'samples.npz')
    terminal = outcome['coord']
    first = terminal['step'] - outcome['usage']['sim_steps']
    if not samples or len(samples) != terminal['step'] - first + 1:
        raise ValueError('trial needs one observation per control step from episode start through the verdict')
    evaluator = OnlineEvaluator(Goal.parse(task['goal']), budgets=Budgets.parse(task['budgets']))
    prefix = 0
    for step, sample in enumerate(samples, first):
        if sample['step'] != step or not sample.get('health', {}).get('valid', True):
            raise ValueError(f'missing or invalid trial observation at step {step}')
        if (sample['worker_session_id'], sample['generation']) != (terminal['worker_session_id'], terminal['generation']):
            prefix = step - first + 1
    if prefix == len(samples):
        raise ValueError('no trial observations from the terminal worker generation')
    if prefix:
        evaluator.seed(samples[:prefix])  # same history as Trial.resume before the checkpoint continuation
    for sample in samples[prefix:]:
        usage = dict(sample['usage'])
        if outcome['agent_budgets']:
            usage.pop('wall_s', None)
        verdict = evaluator(sample, usage=usage)
    if outcome['state'] != 'succeeded' or not verdict['success'] or verdict['coord'] != terminal:
        raise ValueError(f'recorded terminal {terminal} differs from judged verdict {verdict}')
    return dict(samples=len(samples), verdict=verdict, reset_sha256=reset_digest(samples[0]), settings=outcome.get('recording'))


def verify_sealed(bundle, raw, directory):
    from ars.base.project.sealed_scene import read_scene_plan_id
    from ars.base.project.plan import plan_id
    from ars.base.project.store import PackReader
    from ars.base.project.trial_evidence import verify_files
    with PackReader(bundle) as reader:
        head = reader.head()
        plan_data = b''.join(reader.read_file(head, 'plan/plan.json'))
        plan = json.loads(plan_data)
        if plan_id(plan) != read_scene_plan_id(bundle):
            raise ValueError('sealed plan identity differs')
        if 'trial/samples.npz' not in reader.manifest(head)['entries']:
            raise ValueError('seal has no embedded trial observations')
        for name in ('task.json', 'outcome.json', 'samples.npz'):
            with (directory/name).open('wb') as target:
                for chunk in reader.read_file(head, 'trial/'+name):
                    target.write(chunk)
    task, _ = verify_files(directory, plan)
    if task['goal'] != raw['goal'] or any(task.get(k) != raw[k] for k in ('name','max_steps','seed') if k in raw):
        raise ValueError('task differs from recorded trial')
    return verify(directory)
