"""An episode trial judged inside the worker (the worker's `trial` kind, app.runtime.session.worker).

The worker observes each control step on its owner thread and stops the batch at the judged step. The
editor (front.editor.episode) pushes agent usage, asks for a revision stop and reads the verdict and events.
"""
from dataclasses import asdict
import math
from pathlib import Path
import time
import uuid

from ars.base.records.samples import SampleColumns, write_base_tracks, write_columns
from ars.app.evaluation.online import OnlineEvaluator
from ars.app.runtime.session.segments import SettledGoals
from ars.base.tasks.definition import Goal, load_task
from ars.base.tasks.goals import finite


def _coord(sample):
    return {key: sample[key] for key in ('worker_session_id', 'generation', 'step')}


def _fill_masks(sample, previous):
    # The bus drops an unchanged surface mask from a one-behind delta read; the editor refilled it from the previous
    # sample (mask last). The trial sees every publish, so it applies the same rule to keep the recorded bytes.
    rows = sample.get('surface_state')
    if rows is None or previous is None or previous['generation'] != sample['generation']:return sample
    before = previous.get('surface_state', {})
    return dict(sample, surface_state={
        name: {**{k: v for k, v in row.items() if k != 'mask'}, 'mask': before[name]['mask']}
        if name in before and row['revision'] == before[name]['revision'] else row
        for name, row in rows.items()})


def stop_reason(sample):
    """G-2: the simulation cannot go on from this sample: its run health counts non-finite state or a contact or
    constraint capacity overflow. The trial stops at this sample (the samples so far are kept); the seal's EFF-01 and
    PHY-09 warning cards report it to the agent, never a block."""
    health = sample.get('run_health')
    if not isinstance(health, dict):return None
    flags = [flag for flag, key in (('NONFINITE', 'nonfinite'), ('OVERFLOW', 'overflow_events')) if health.get(key)]
    return f"stopped at step {sample['step']}: {', '.join(flags)}" if flags else None


def _uses_contacts(goals):
    return any(goal.uses_contacts() for goal in goals)


def goal_leaves(goal):
    nodes = [('goal', goal)]
    while nodes:
        label, node = nodes.pop(0)
        if node.of:
            nodes.extend((f'{label}.{i}', child) for i,child in enumerate(node.of))
        else:
            yield label, node


class Trial:
    """payload: task (path), period_s, agents (bool: wall time is not a budget), usage (the editor's
    counts, tokens and turns), samples (npz path or None), plan_goals ({name: Goal} reported as plan.<name>), rollout
    (bool: report Goal and health changes), goal_evaluation (bool: the final sample's GoalEvaluation in the end
    record). A worker with boundary checkpoints also reports settled Goal labels, and a trial that resumes from a
    checkpoint (resume, then checkpoint_restore) continues from the source trial's samples up to the restored step."""

    def __init__(self, payload, control_hz):
        task = load_task(payload['task'])
        self.evaluator = OnlineEvaluator(task.goal, budgets=task.budgets)
        self.leaves = list(goal_leaves(task.goal))
        self.limit = task.max_steps
        self.period = payload['period_s']
        self.slice_steps = math.ceil(self.period * control_hz)
        self.agents = payload['agents']
        self.pushed = payload['usage']
        self.path = None if payload['samples'] is None else Path(payload['samples'])
        self.columns = SampleColumns() if self.path is not None else None
        self.contact_sampler = None
        self.contact_records = [] if self.path is not None else None
        self.plan = {name: OnlineEvaluator(Goal.parse(goal)) for name, goal in payload['plan_goals'].items()}
        # contact_force leaves read a contact sample the worker adds to every judged sample (contact_pairs).
        goals = [task.goal, *(e.evaluator.goal for e in self.plan.values())]
        self.contacts = _uses_contacts(goals)
        self.containers = {leaf.region[1] for goal in goals for *_,leaf in goal.references()
                           if leaf.region[:1]==('named',)}
        self.rollout = payload['rollout']
        self.goal_evaluation = payload['goal_evaluation']
        self.save_boundary = None
        self.settled = None
        self.goals = {}
        self.events = []
        self.revision = None
        self.verdict = None
        self.defer_judgment = False
        self.nonfinite = set()  # steps of the recorded samples finite() refuses, for judge_recording
        self.sample = None
        self.recorded = self.reported = None
        self.started = self.checked = None
        self.first_step = None
        self.resumed = None  # resume(): the evaluation and record to continue from once the restored generation publishes
        self.records_control = False  # the worker's control stack records this trial's applied control stream (trial_requests)
        self.control_prefix = self.control_since = None  # after a resume: the source's stream up to the restore, the generation after

    def start(self, sample):
        self.started = time.monotonic()
        self.first_step = sample['step']
        if (sample.get('checkpoints') or {}).get('mode') == 'boundaries':self.settled = SettledGoals()
        self.observe(sample)

    def usage(self):
        return dict(self.pushed, wall_s=time.monotonic()-self.started, sim_steps=self.sample['step']-self.first_step)

    def resume(self, samples, step, control=None):
        """Before a checkpoint_restore to `step` of a source trial: judge and record its `samples` (from its reset) up to
        that step in a new evaluation, off the owner thread. The first sample of another generation then continues it
        (OnlineEvaluator.seed), so the restored trial is judged and recorded as a replay of the prefix would be.
        control: the source's applied control stream (base.records.control_stream), continued the same way.
        samples None cancels a prepared resume (the restore was refused: the trial goes on as it was)."""
        if samples is None:
            self.resumed = None
            return
        prefix = [s for s in samples if s['step'] <= step]
        if not prefix:raise ValueError(f'the source samples hold no sample up to step {step}')
        evaluator = OnlineEvaluator(self.evaluator.evaluator.goal, budgets=self.evaluator.budgets)
        settled = SettledGoals() if self.settled is not None else None
        evaluator.seed(prefix,settled=settled)
        plan = {name: OnlineEvaluator(e.evaluator.goal) for name, e in self.plan.items()}
        for e in plan.values():e.seed(prefix,terminal=True)
        columns = None
        if self.columns is not None:
            columns = SampleColumns()
            for s in prefix:columns.append(s)
        if control is not None:
            from ars.base.records.control_stream import timeline
            control = timeline(control, before=step)
        nonfinite = {s['step'] for s in prefix if not finite(s)}
        self.resumed = dict(evaluator=evaluator, plan=plan, columns=columns, settled=settled, step=step, control=control,
                            nonfinite=nonfinite)

    def _continue(self, generation):
        r, self.resumed = self.resumed, None
        self.control_prefix, self.control_since = r['control'], generation
        self.evaluator, self.plan, self.recorded = r['evaluator'], r['plan'], r['step']
        if r['columns'] is not None:
            self.columns, self.nonfinite = r['columns'], r['nonfinite']
            if self.contact_records is not None:
                self.contact_records = [None] * self.columns.count
        self.goals = dict(self.evaluator.goal_results)
        self.settled = r["settled"]
        self.reported = None

    def observe(self, sample):
        if self.verdict is not None:return
        if self.resumed is not None and self.sample is not None and sample['generation'] != self.sample['generation']:
            if sample['step'] == self.resumed['step']:self._continue(sample['generation'])
            else:self.resumed = None  # another generation change than the restore it was prepared for
        self.sample = _fill_masks(sample, self.sample)
        self.check()
        if self.settled is not None and self.verdict is None:
            labels = self.settled.observe(sample, self.evaluator.goal_results)
            if labels:
                label = 'goal:'+','.join(labels)
                row = dict(label=label, requested_step=sample['step'])
                started = time.monotonic()
                try:
                    row.update(self.save_boundary(label, request_id='goal-'+uuid.uuid4().hex))
                except Exception as error:  # Capture refusal is trial evidence.
                    row['error'] = f'{type(error).__name__}: {error}'
                row['wall_s'] = time.monotonic()-started
                self._event('boundary', sample, label=label, generation=sample['generation'], receipt=row)

    def check(self):
        """Judge the latest sample with the current usage; also between publishes (wall time, pushed usage)."""
        if self.verdict is not None:return
        sample, usage = self.sample, self.usage()
        self.checked = time.monotonic()
        if self.columns is not None and self.recorded != sample['step']:
            self.columns.append(dict(sample, usage=usage))
            if self.contact_records is not None:
                rec = None
                if self.contact_sampler is not None:
                    try:
                        rec = self.contact_sampler()
                    except Exception:
                        rec = None
                self.contact_records.append(rec)
            if self.defer_judgment and not finite(sample):self.nonfinite.add(sample['step'])
            self.recorded = sample['step']
        if self.defer_judgment:
            return
        try:
            if not sample.get('health', {}).get('valid', True):
                verdict = dict(done=True, success=False, reason='physics fault', coord=_coord(sample))
            elif stop := stop_reason(sample):
                verdict = dict(done=True, success=False, reason=stop, coord=_coord(sample))
                self._event('stopped', sample, reason=stop)
            else:
                verdict = self.evaluator(sample, usage={k: v for k, v in usage.items() if k != 'wall_s' or not self.agents})
            if self.rollout:self._report(sample)
            if not verdict['done'] and usage['sim_steps'] >= self.limit:
                verdict.update(done=True, reason='budget:sim_steps')
            if not verdict['done'] and self.revision is not None:
                verdict.update(done=True, reason='recon revision requested: '+self.revision)
            if verdict['done']:
                state = 'succeeded' if verdict['success'] else 'budget' if verdict['reason'].startswith('budget:') else 'failed'
                self.verdict = dict(state=state, reason=verdict['reason'], coord=verdict['coord'], usage=usage)
        except Exception as exc:  # an evaluation error ends the trial with that error, as the editor's loop did
            self.verdict = dict(state='error', reason=f'{type(exc).__name__}: {exc}', coord=_coord(sample), usage=usage)

    def poll(self):
        """Between publishes (paused): judge the latest sample again for the wall time once per period."""
        if time.monotonic() - self.checked >= self.period:self.check()

    def _report(self, sample):
        if self.reported == sample['step']:return
        self.reported = sample['step']
        goals = dict(self.evaluator.goal_results)
        for name, evaluator in self.plan.items():
            goals['plan.'+name] = evaluator(sample)['success']
        for key, value in goals.items():
            if isinstance(value, bool) and self.goals.get(key) != value:
                self._event('goal', sample, evidence={key: value})
        self.goals = goals
        if not sample.get('health', {}).get('valid', True):self._event('health', sample, evidence=sample['health'])

    def defer(self):
        """Put the verdict off until judge_recording(); called right after start()."""
        self.defer_judgment, self.verdict = True, None
        if not finite(self.sample):self.nonfinite.add(self.sample['step'])

    def judge_recording(self, waits=()):
        """Judge the samples of an episode whose verdict was put off. waits: the [first, last) world steps, in order, that
        passed between the agent's calls; they are judged like the others but use no step budget."""
        if not self.defer_judgment:
            return
        self.defer_judgment = False
        self.declared_eval = True
        self.evaluator.reset()
        waits, waited = list(waits), 0
        # Particles are most of a recording: a Goal that does not read them is judged without decoding them.
        for sample in self.columns.samples(late=('particle_q', 'particle_qd')):
            while waits and sample['step'] >= waits[0][1]:
                first, last = waits.pop(0)
                waited += last - first
            waiting = max(0, sample['step'] - waits[0][0]) if waits else 0
            usage = dict(sample['usage'], sim_steps=sample['usage']['sim_steps'] - waited - waiting)
            # A restored prefix and its continuation form one logical episode.
            sample.update(worker_session_id=self.sample['worker_session_id'], generation=self.sample['generation'])
            verdict = self.evaluator(sample, usage=usage, is_finite=sample['step'] not in self.nonfinite)
            if not sample.get('health', {}).get('valid', True):
                verdict = dict(done=True, success=False, reason='physics fault', coord=_coord(sample))
            if verdict['done']:
                reason = verdict['reason']
                state = 'succeeded' if verdict['success'] else 'budget' if reason.startswith('budget:') else 'failed'
                self.verdict = dict(state=state, reason=reason, coord=verdict['coord'], usage=usage)
                return

    def evaluation(self):
        metrics = self.evaluator.goal_results
        leaves = []
        for label, leaf in self.leaves:
            parts = label.split('.')
            ancestors = ['.'.join(parts[:n]) for n in range(1, len(parts)+1)]
            row = dict(label=label, kind=leaf.kind, satisfied=bool(metrics.get(label)),
                       latched=any(metrics.get(path+'.latched') for path in ancestors),
                       held_s=max((metrics.get(path+'.held_s', 0.) for path in ancestors), default=0.))
            if label+'.value' in metrics:
                row['value'] = metrics[label+'.value']
            leaves.append(row)
        usage = self.usage()
        if self.verdict and self.verdict['state'] == 'succeeded' and getattr(self, 'declared_eval', False):
            usage.update(first_success_step=self.verdict['coord']['step'], first_success_wall_s=self.verdict['usage']['wall_s'])
        return dict(verdict=self.verdict, leaves=leaves, step=self.sample['step'], usage=usage)

    def goal_view(self):
        """The live Goal state from this trial's evaluator, the one that decides the verdict (the `goal` step watcher):
        {success, met, predicates, held_s, judged_step, unmet: [{label, kind, subject, value, lower, upper} of an interval
        leaf | {label, kind, subject, position_error?, angle_error?, position_tolerance, angle_tolerance} of a
        relative_pose]}."""
        results = self.evaluator.goal_results
        unmet = []
        for label, leaf in self.leaves:
            if results.get(label) is True:continue
            row = dict(label=label, kind=leaf.kind, subject=getattr(leaf, 'subject', None))
            for key in ('value', 'position_error', 'angle_error'):
                if f'{label}.{key}' in results:row[key] = results[f'{label}.{key}']
            if leaf.kind == 'relative_pose':  # a pose leaf has tolerances, not an interval
                row.update(position_tolerance=leaf.position_tolerance, angle_tolerance=leaf.angle_tolerance)
            elif leaf.lower is not None or leaf.upper is not None:
                row.update((k,v) for k,v in [('lower',leaf.lower),('upper',leaf.upper)] if v is not None)
            unmet.append(row)
        held = [v for k, v in results.items() if k.endswith('.held_s')]
        return dict(success=float(results.get('goal') is True), met=len(self.leaves) - len(unmet),
                    predicates=len(self.leaves), held_s=max(held, default=0.),
                    judged_step=-1 if self.sample is None else self.sample['step'], unmet=unmet)

    def _event(self, kind, sample, **fields):
        self.events.append(dict(kind=kind, step=sample['step'], t_s=sample.get('time_s'), **fields))

    def status(self, after):
        return dict(done=self.verdict is not None, verdict=self.verdict, step=self.sample['step'],
                    events=self.events[after:], next=len(self.events))

    def control(self, recorded):
        """The applied control stream of the judged samples (the ticks before the last one) from the stream recorded
        since start(); None without a recording, or after a resume from a source recorded without one."""
        if recorded is None or self.sample is None:
            return None
        from ars.base.records.control_stream import concatenate, timeline
        if self.control_since is not None:
            if self.control_prefix is None:
                return None
            recorded = concatenate([self.control_prefix, timeline(recorded, since=self.control_since)])
        return timeline(recorded, before=self.sample['step'])

    def end(self, control=None):
        """The trial's final record (called once, off the owner thread, after the worker detached the trial). control:
        the stream recorded during the trial (control())."""
        result = dict(verdict=self.verdict, sample=self.sample, goal_results=self.evaluator.goal_results,
                      goal_evaluation=None, base_tracks=[], control=None)
        if self.columns is not None:
            import hashlib
            from ars.base.records.control_stream import summary
            control = self.control(control)
            result['control'] = summary(control)
            write_columns(self.path, self.columns, control)
            with self.path.open('rb') as stream:
                result['samples_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            if self.contact_records is not None and any(r is not None for r in self.contact_records):
                import json
                cpath = self.path.with_name(self.path.name.replace('-samples.npz', '-contacts.json'))
                cpath.write_text(json.dumps(self.contact_records, separators=(',', ':')), encoding='utf-8')
                result['contacts_path'] = str(cpath)
            result['base_tracks'] = write_base_tracks(self.path.parent, self.path.stem,
                                                      self.columns.samples(('model_robots', 'time_s')))
        if self.goal_evaluation:result['goal_evaluation'] = asdict(self.evaluator.evaluator(self.sample))
        return result
