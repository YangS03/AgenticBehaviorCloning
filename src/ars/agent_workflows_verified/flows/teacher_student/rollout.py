"""Continuous-clock teacher demonstrations and curated teacher/student episodes."""
import asyncio
import base64
from contextlib import suppress
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
import signal
import time
import uuid

from ars.agent_workflows_verified.driver.trial import STEP_LIMIT
from ars.base.contracts.agent import budgets
from .curation import Curation, agent_log
from .trajectory import write as write_trajectory

# Attempts per episode (ars_attempt_reset refuses more); the teacher's text states it.
MAX_ATTEMPTS = 8

@dataclass(frozen=True)
class NoticeLimits:
    tcp_m: float = .01
    actions: int = 8
    still_s: float = 10.  # simulated time: a slow grasp makes eight small calls within one or two seconds
    idle_s: float = 60.


class Rollout:
    def __init__(self, editor, task, roles, record, notice_limits=NoticeLimits()):
        self.editor, self.task, self.roles, self.record = editor, task, roles, record
        self.ports = editor.pipeline.ports
        self.episode = editor.startup.episode
        self.id = uuid.uuid4().hex
        self.attempts = []
        self.current = None
        self.teacher = self.student = None
        self.closed = False
        self.request = None
        self.notices = asyncio.Queue()
        self.curation = Curation(editor.directory)
        self.rows = []
        self.started = time.monotonic()
        self.last_activity = self.started
        self.idle_notified = False
        self.marks = set()
        # progress: teacher acts, robot movement and Goal changes. A teacher turn that ends with none since the last is silent.
        self.progress = self.teacher_progress = self.stalled = 0
        self.silent = None  # (time, motion calls without movement) when the last silent teacher turn ended
        self.success = False
        self.final_turn = False
        self.teacher_ended = False  # the teacher ended a turn after it was told that the attempt ended
        self.student_budget = None
        self.close_reason = None
        self.baseline_usage = editor.stage.usage()
        self.notice_limits = notice_limits

    def usage(self):
        return dict({k: v-self.baseline_usage[k] for k,v in self.editor.stage.usage().items()},
                    wall_s=time.monotonic()-self.started)

    def notice(self, kind, **fields):
        self.notices.put_nowait(dict(event=kind, **fields))

    def row(self, kind, *, step=None, t_s=None, **fields):
        sample = self.episode.sample or {}
        row = dict(seq=len(self.rows)+1, attempt_id=self.current['id'], kind=kind,
                   step=sample.get('step', 0) if step is None else step,
                   t_s=sample.get('time_s') if step is None else t_s, **fields)
        self.rows.append(row)
        return row

    def event(self, event):
        if self.current is None or (event['kind'] == 'done' and event.get('status') == 'failed'):return
        session, kind = event.get('session'), event['kind']
        if kind == 'input' and event.get('origin') == 'teacher' and event.get('state') == 'committed':
            self.progress += 1
            self.current['hints'].append(self.row('hint', event_seq=event['seq'], client_id=event['client_id']))
        if session == self.student:
            self.last_activity = time.monotonic()
            self.idle_notified = False
            if kind == 'message' and event.get('final', True) and 'delta' not in event:
                row = self.row('message', event_seq=event['seq'], characters=len(event.get('text', '')))
                self.current['events'].append(dict(row, message=event))
            if kind == 'done' and event.get('status') != 'interrupted' and self.episode.active:
                self.notice('student_turn_ended', session=session, seq=event['seq'])
        if session == self.teacher and kind == 'done' and event.get('status') != 'interrupted':
            self.teacher_ended = True
            self.stalled = self.stalled+1 if self.progress == self.teacher_progress else 0
            self.teacher_progress = self.progress
            now = time.monotonic()
            self.silent = (now, self.current['still']) if self.stalled else None
            student = self.editor.service.sessions.get(self.student)
            if student is None or not self.editor.service.busy(student):
                # Nobody acts now: the idle notice comes again, so a teacher that stays silent is closed by its second turn.
                self.last_activity, self.idle_notified = now, False
            if self.final_turn or self.stalled >= 2:
                self.close_reason = 'success' if self.final_turn else 'stalled: two teacher turns without progress'
                self.closed = True

    def tool(self, access, name, arguments, result, failed, before, after):
        actor = self.student if self.student is not None else self.teacher
        if self.current is None or access.session != actor:return
        position = after or before or self.episode.coord()
        row = self.row('tool', step=position['step'], tool=name, arguments=json.dumps(arguments)[:300],
                       status='refused' if failed else 'completed')
        self.current['events'].append(dict(row, arguments=arguments, result=result))
        if name in {'ars_camera_capture', 'ars_view_capture', 'ars_view_render'}:
            session = self.editor.service.sessions[access.session]
            for identity, image in session.images.items():
                if identity in self.current['images']:continue
                self.current['images'].add(identity)
                self.current['events'].append(dict(kind='image', id=identity,
                    sha256=hashlib.sha256(base64.b64decode(image['data'])).hexdigest(),
                    camera=image.get('camera'), step=image.get('step', position['step'])))
        if name in {'ars_act', 'ars_actuators', 'ars_tcp_target'}:
            self.last_activity = time.monotonic()
            self.idle_notified = False
            if not failed:
                self.current['actions'].append(row)
                state = self.episode.sample
                positions = [self.ports.compose_pose(state['body_q'][r['body_index']], r['local_pose'])[:3]
                             for r in self.editor.service.tools.bridge.manifest()['robots']]
                self.moved(positions)
            else:
                self.current['still'] += 1
            self.current['refused'] = self.current['refused']+1 if failed else 0
            if self.current['refused'] == 3:self.notice('stall', fact='three consecutive refused actions')

    def moved(self, positions):
        """One applied motion call: movement is progress once a TCP is tcp_m from where it last counted as moved. The notice
        comes once per standstill."""
        attempt, limits = self.current, self.notice_limits
        anchor = attempt['anchor']
        if anchor is None or any(sum((x-y)**2 for x,y in zip(a,b)) >= limits.tcp_m**2 for a,b in zip(anchor,positions)):
            if anchor is not None:self.progress += 1
            attempt.update(anchor=positions, still=1, applied=1, still_since=self.episode.sample['time_s'], still_told=False)
            return
        attempt['still'] += 1
        attempt['applied'] += 1
        still_s = self.episode.sample['time_s']-attempt['still_since']
        if positions and not attempt['still_told'] and attempt['applied'] >= limits.actions and still_s >= limits.still_s:
            attempt['still_told'] = True
            self.notice('stall', fact='TCP displacement below threshold', metres=limits.tcp_m, actions=attempt['applied'],
                        time_s=round(still_s, 2))

    def stuck(self):
        """The actor kept calling motion tools without any progress after a silent teacher turn. The time limit leaves room
        for a slow grasp, which makes many small calls at one place."""
        if self.silent is None or self.progress != self.teacher_progress:return False
        since, still = self.silent
        return (self.current['still']-still >= self.notice_limits.actions
                and time.monotonic()-since >= self.notice_limits.idle_s)

    def report(self, event):
        """A Goal (plan steps included) or health change the worker's trial reported (app.evaluation.trial)."""
        if self.current is None:return
        if event['kind'] == 'goal':self.progress += 1
        self.row(event['kind'], step=event['step'], t_s=event['t_s'], evidence=event['evidence'])

    async def contacts(self):
        sample = self.episode.sample
        if self.current['contact_step'] == sample['step']:return
        self.current['contact_step'] = sample['step']
        bridge = self.editor.service.tools.bridge
        receipt = await bridge.read('command', self.ports.worker_command(sample['generation'], 'contact_forces',
                                                                         {'max_contacts': 4096}))
        if receipt['status'] != 'APPLIED':raise RuntimeError(str(receipt))
        data = receipt['data']
        if not data['sample_valid'] or not data['complete']:return
        pairs = {tuple(sorted(s['body'] for s in contact['shapes'])) for contact in data['contacts']
                 if contact['constraint_active']}
        previous = self.current['contacts']
        for pair in sorted(previous ^ pairs):
            self.row('contact', step=data['step'], evidence=dict(bodies=pair, active=pair in pairs))
        self.current['contacts'] = pairs

    def reset(self, reason, start='start'):
        if start != 'start':raise ValueError('S1 can reset only to start')
        if self.closed or self.success or (self.episode.outcome or {}).get('state') == 'succeeded':
            raise ValueError('success ends the episode; reset requires a new episode')
        if len(self.attempts) >= MAX_ATTEMPTS:raise ValueError(f'at most {MAX_ATTEMPTS} attempts per episode')
        self._reason(reason)
        self.request = ('reset', reason)
        self.progress += 1
        return dict(status='requested', episode_id=self.id, start_origin='cold', student='fresh')

    @staticmethod
    def _reason(reason):
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
            raise ValueError('reason must contain 1-500 characters')

    def end(self, reason):
        self._reason(reason)
        self.request = ('end', reason)
        return dict(status='requested', episode_id=self.id)

    def trace(self, since=0, limit=200):
        if not isinstance(limit, int) or not 1 <= limit <= 200:raise ValueError('limit must be 1-200')
        rows = [r for r in self.rows if r['seq'] > since][:limit]
        hints = self.ports.interventions(self.editor.directory)
        rows = [dict(r, intervention_ids=[h['intervention_id'] for h in hints if h['client_id'] == r['client_id']])
                if r['kind'] == 'hint' else r for r in rows]
        return dict(episode_id=self.id, attempts=[self.public(a) for a in self.attempts],
                    rows=rows, next=rows[-1]['seq'] if rows else since)

    def public(self, attempt):
        result = {k: v for k, v in attempt.items() if k in {
            'id', 'index', 'start_origin', 'scene_file_id', 'student', 'outcome', 'trace_trajectory_id'}}
        states = attempt['samples']
        if self.record and attempt is self.current and attempt['outcome'] is None:
            # The worker records the running attempt; its samples are read when it ends.
            result['step_range'] = [self.episode.first_step, self.episode.evaluated_step]
        else:result['step_range'] = [states[0]['step'], states[-1]['step']] if states else None
        return result

    def put(self, access, **arguments):
        identity = arguments.pop('attempt_id')
        attempt = next((a for a in self.attempts if a['id'] == identity), None)
        if attempt is None:raise ValueError('unknown attempt')
        backend = self.editor.service.sessions[access.session].backend
        call = self.row('segment_put', segment_id=arguments['segment_id'], curator_session=access.session)
        curator = dict(session=access.session, tier=access.tier, role=access.role,
                       model=getattr(backend, 'info', {}).get('model', getattr(backend, 'model', None)),
                       tool_call_seq=call['seq'])
        result = self.curation.put(attempt, curator=curator, **arguments)
        self.progress += 1
        return result

    async def begin(self):
        editor, episode = self.editor, self.episode
        if self.attempts:
            if self.student is not None:await editor.service.stop(self.student)
            bridge = editor.service.tools.bridge
            state = await bridge.state()
            receipt = await bridge.control(self.ports.worker_command(state['generation'], 'reset', {}))
            if receipt is None or receipt['status'] != 'APPLIED':raise RuntimeError(str(receipt))
        if self.roles == 'teacher+student':
            self.student = await editor.start(3)
            student = editor.service.sessions[self.student]
            # One student budget across the episode's attempts, with the run's `session` limits.
            student.budget = self.student_budget or type(student.budget)(budgets.section(editor.stage.limits, 'session'))
            self.student_budget = student.budget
        preserved = (self.teacher,) if self.student is None else (self.teacher, self.student)
        plan = editor.service.tools.selected_plan()
        await episode.start(self.task, preserve_sessions=preserved, record_samples=self.record,
                            plan_goals={step['id']: step['done_when'] for step in plan['steps']} if plan is not None else None)
        self.current = dict(id=episode.id, index=len(self.attempts)+1, start_origin=dict(kind='cold', ref=None),
                            scene_file_id=self.task['scene_file_id'], student=dict(session=self.student, fresh=True),
                            outcome=None, samples=[], actions=[], events=[], hints=[], refused=0,
                            anchor=None, still=0, applied=0, contacts=set(), contact_step=None, images=set())
        self.attempts.append(self.current)
        self.progress += 1
        self.last_activity = time.monotonic()
        if self.student is not None:
            student = editor.service.sessions[self.student]
            student.task = student.task_text = self.task['text'] + (
                '\nThe scene was reset by the teacher.' if len(self.attempts) > 1 else '')

    async def task_to_student(self):
        """Start the turn a new policy applies from: an idle student gets its task again, so it needs no teacher message
        (a hint). A turn a hint starts has the task from the session (Session.task_due)."""
        editor, student = self.editor, self.editor.service.sessions.get(self.student)
        # A held input lock is a hint on its way to start that turn.
        if (self.episode.active and student is not None and student.policy_pending is not None
                and not editor.service.busy(student) and not student.queued and not student.input_lock.locked()):
            await editor.send(self.student, student.task)

    async def finish_attempt(self):
        await asyncio.shield(self.episode.runner)
        self.current['outcome'] = json.loads((self.editor.directory/f'episode-{self.episode.id}-outcome.json').read_bytes())
        finalization_bug(self.editor, self.current['outcome'], self.episode.id)
        if self.record:
            from ars.base.records.samples import read_samples
            path = self.editor.directory/f'episode-{self.episode.id}-samples.npz'
            if self.current['outcome']['state'] == 'error' and not path.is_file():
                owner = getattr(self.editor.startup, 'owner', None)
                self.current['worker_exit'] = worker_exit(getattr(owner, 'worker', None))
            else:
                self.current['samples'] = read_samples(path)
        if self.current['outcome']['state'] != 'error':
            self.editor.stage.infra_retries = 0
        self.success = self.current['outcome']['state'] == 'succeeded'
        outcome = self.current['outcome']
        if self.student is not None and outcome['state'] in {'budget', 'error'}:
            reason = outcome['reason'].split(':', 2)[:2] if outcome['state'] == 'budget' else ['error']
            step = (outcome.get('coord') or {}).get('step')
            await self.editor.send(self.student, json.dumps(dict(event='attempt_ended', state=outcome['state'],
                                   reason=':'.join(reason), step=step)), terminal=True)
        self.notice('attempt_ended', attempt_id=self.current['id'], outcome=self.current['outcome'])

    async def run(self):
        editor, episode = self.editor, self.episode
        episode.rollout = self
        self.teacher = await editor.start(2)
        editor.service.log.listeners.add(self.event)
        try:
            await self.begin()
            # The teacher's opening text: agent_workflows_verified flows/teacher_student, session teacher or teacher-alone.
            from ars.agent_workflows_verified import assemble
            prompt = assemble.flow_session('teacher_student', 'default', 'teacher' if self.student is not None else 'teacher-alone',
                                           dict(task_text=self.task['text'], attempts=MAX_ATTEMPTS),
                                           bundle=editor.directory/'bundle.json').text
            await editor.send(self.teacher, prompt)
            while not self.closed:
                editor.stage.check()
                if editor.events:await editor.recover()
                if time.monotonic()-self.started >= budgets.section(editor.stage.limits, 'rollout')['wall_s']:
                    self.request = ('budget', 'budget:wall_s: limit '+budgets.where(editor.stage.limits, 'rollout.wall_s'))
                usage = self.usage()
                for mark in (.5, .8):
                    if mark not in self.marks and usage['tokens'] >= mark*editor.stage.caps['tokens']:
                        self.marks.add(mark);self.notice('budget', fraction=mark, tokens=usage['tokens'])
                if episode.active and not self.idle_notified and time.monotonic()-self.last_activity > self.notice_limits.idle_s:
                    self.idle_notified = True
                    self.notice('stall', fact='actor idle', wall_s=self.notice_limits.idle_s)
                if episode.active and self.stuck():
                    self.close_reason = 'stalled: no movement or goal change after a silent teacher turn'
                    self.closed = True
                if episode.active:await self.contacts()
                await self.task_to_student()
                if self.request is not None:
                    action, reason = self.request;self.request = None
                    if episode.active:
                        state = 'budget' if action == 'budget' else 'failed'
                        prefix = {'reset': 'teacher reset: ', 'end': 'episode end: ', 'budget': ''}[action]
                        await episode.finish(state, prefix+reason, episode.coord(), episode.usage())
                    if self.current['outcome'] is None:await self.finish_attempt()
                    if action in ('end', 'budget') or self.success:
                        self.close_reason = reason
                        self.closed = True
                    else:
                        await self.begin()
                        self.notice('attempt_started', attempt_id=self.current['id'], student='fresh')
                if not episode.active and self.current['outcome'] is None:
                    await self.finish_attempt()
                    outcome = self.current['outcome']
                    # The step limit ends the attempt only; the other limits are the episode's (wall time, tokens, messages).
                    if outcome['state'] == 'error' or outcome['state'] == 'budget' and outcome['reason'] != STEP_LIMIT:
                        self.closed = True
                    elif self.success:self.final_turn = True
                if (self.teacher_ended and not self.success and not episode.active and self.request is None
                        and self.current['outcome'] is not None and self.notices.empty()):
                    # Nothing would start another attempt.
                    self.close_reason = 'the teacher started no further attempt'
                    self.closed = True
                if not self.notices.empty() and not self.closed:
                    notice = await self.notices.get()
                    if notice['event'] == 'attempt_ended':self.teacher_ended = False
                    await editor.send(self.teacher, json.dumps(notice))
                await asyncio.sleep(.05)
            if episode.active:
                await episode.finish('failed', self.close_reason or 'episode closed', episode.coord(), episode.usage())
            if self.current['outcome'] is None:await self.finish_attempt()
        except Exception as exc:
            if episode.active:
                from ars.agent_workflows_verified.driver.stage import BudgetLimit
                await episode.finish('budget' if isinstance(exc, BudgetLimit) else 'error', str(exc),
                                     episode.coord(), episode.usage())
            else:
                raise
        finally:
            if episode.active:
                await episode.finish('error', 'rollout interrupted', episode.coord(), episode.usage())
            if self.current is not None and self.current['outcome'] is None:await self.finish_attempt()
            self.materialize()
            editor.service.log.listeners.discard(self.event)
            episode.rollout = None
            for session in list(editor.service.running()):
                # Only a session in a turn has something to interrupt (the CLI refuses an idle one).
                await editor.service.interrupt(session.number, if_running=True)
                await editor.service.stop(session.number)
        outcome_path = editor.directory/f"episode-{self.current['id']}-outcome.json"
        result = dict(outcome=self.current['outcome'], outcome_path=str(outcome_path), run_dir=str(editor.directory),
                      task_path=str(editor.directory/f"episode-{self.current['id']}-task.json"),
                      attempts=[self.public(a) for a in self.attempts], episode_id=self.id)
        if 'worker_exit' in self.current:
            result['worker_exit'] = self.current['worker_exit']
        elif self.record:
            result['samples_path'] = str(editor.directory/f"episode-{self.current['id']}-samples.npz")
            result['base_tracks'] = self.current['outcome'].get('base_tracks', [])
        editor.stage.outcomes.append(result)
        return result

    def materialize(self):
        segments = []
        hints = self.ports.interventions(self.editor.directory)
        for attempt in self.attempts:
            # A trajectory needs a positive range: an attempt reset before its first step has one sample.
            if not self.record or len(attempt['samples']) < 2:continue
            samples = attempt['samples']
            source = dict(kind='agent', tier=3 if self.roles=='teacher+student' else 2,
                          role='student' if self.roles=='teacher+student' else 'teacher',
                          usage=attempt['outcome']['usage'], episode_id=self.id,
                          session=attempt['student']['session'] or self.teacher)
            common = dict(task=self.task, task_path=self.editor.directory/f"episode-{attempt['id']}-task.json",
                          outcome=attempt['outcome'], source=source, code_commit=self.editor.pipeline.candidate,
                          control_dt_s=self.editor.service.tools.bridge.manifest()['control_dt_s'])
            provenance = dict(kind='trace', source=dict(episode_id=self.id, attempt_id=attempt['id'],
                              attempt_index=attempt['index'], trace_trajectory_id=None, trace_sha256=None),
                              start_origin=attempt['start_origin'], student=attempt['student'],
                              range=dict(step_start=samples[0]['step'], step_end=samples[-1]['step'],
                                         sample_start=0, sample_end=len(samples)-1,
                                         t_start_s=samples[0]['time_s'], t_end_s=samples[-1]['time_s']))
            trace = write_trajectory(self.editor.directory/'trajectories', 'trace-'+attempt['id'], samples,
                                     segment=provenance, events=attempt['events'], **common)
            attempt['trace_trajectory_id'] = trace['header']['trajectory_id']
            segments.append(trace)
            for row in self.curation.segments.values():
                if not row['accepted'] or row['attempt_id'] != attempt['id']:continue
                chosen = [(i,s) for i,s in enumerate(samples) if row['step_start'] <= s['step'] <= row['step_end']]
                first, last = chosen[0], chosen[-1]
                inside = [h for h in attempt['hints'] if row['step_start'] <= h['step'] <= row['step_end']]
                before = [h for h in attempt['hints'] if h['step'] < row['step_start']]
                clients = {h['client_id'] for h in inside+before}
                segment = dict(provenance, kind='full', source=dict(provenance['source'],
                               trace_trajectory_id=trace['header']['trajectory_id'], trace_sha256=trace['sha256']),
                               range=dict(step_start=row['step_start'], step_end=row['step_end'],
                                          sample_start=first[0], sample_end=last[0],
                                          t_start_s=first[1]['time_s'], t_end_s=last[1]['time_s']),
                               curator=row['curator'], label=row['label'], reason=row['reason'],
                               end_evidence=dict(kind='goal', predicate_sha256=None, satisfied_step=row['step_end']),
                               hints=dict(before_start=len(before), inside=len(inside), hint_free=not before and not inside,
                                          intervention_ids=[h['intervention_id'] for h in hints if h['client_id'] in clients]))
                segments.append(write_trajectory(self.editor.directory/'trajectories', 'segment-'+str(len(segments)),
                                [s for _,s in chosen], segment=segment,
                                events=agent_log(attempt['events'], row['step_start'], row['step_end']), **common))
        budgets = self.usage()
        for key in ('teacher_messages', 'teacher_characters', 'policy_writes', 'sim_steps'):
            budgets[key] = sum(a['outcome']['usage'].get(key, 0) for a in self.attempts)
        manifest = dict(schema='ars.rollout.v1', episode_id=self.id, roles=self.roles,
                        attempts=[self.public(a) for a in self.attempts],
                        trajectories=[dict(file='trajectories/'+Path(s['file']).name,
                                           sha256=s['sha256'], header=s['header']) for s in segments],
                        budgets_used=budgets)
        rows = [dict(r, intervention_ids=[h['intervention_id'] for h in hints if h['client_id'] == r['client_id']])
                if r['kind'] == 'hint' else r for r in self.rows]
        (self.editor.directory/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        (self.editor.directory/'rollout.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')


class MisnamedRequests:
    """Revision requests written in `folder` during a trial under a name the driver does not read. Files present at
    the start are snapshotted (name, mtime_ns, size), so a new or rewritten file is found without comparing its mtime
    to the wall clock (ext4 mtimes come from the coarse clock, up to a tick behind time.time()). A file is reported
    once seen unchanged for `settled_s` (a temporary file of an atomic write is renamed within that time).
    mobile-med-1128 trial 0 ran 64 min past a request the agent had named trial-<id>-revision-request.json."""
    def __init__(self, folder, settled_s=2.):
        self.folder, self.settled_s = folder, settled_s
        self.before, self.seen = self.scan(), {}

    def scan(self):
        found = {}
        for path in self.folder.glob('*revision*request*.json'):
            if path.stem.endswith('.rejected'):continue
            with suppress(FileNotFoundError):
                stat = path.stat()
                found[path] = (stat.st_mtime_ns, stat.st_size)
        return found

    def settled(self, expected, now=None):
        """The settled misnamed requests; `expected` is the name the driver reads."""
        now = time.monotonic() if now is None else now
        current, ready = self.scan(), []
        for path, key in current.items():
            if path == expected or self.before.get(path) == key:continue
            if self.seen.get(path, (None,))[0] != key:self.seen[path] = (key, now)
            elif now-self.seen[path][1] >= self.settled_s:ready.append(path)
        self.seen = {path: value for path, value in self.seen.items() if path in current}
        return sorted(ready)


def finalization_bug(editor, outcome, episode_id):
    """A kept success whose finalisation failed (trial end, agent stop): the framework's, in framework-bugs.jsonl."""
    if outcome.get('finalization_errors'):
        editor.pipeline.framework_bug(editor.stage, 'trial finalization', '; '.join(outcome['finalization_errors']),
                                      episode_id=episode_id)


def worker_exit(worker):
    """The simulation worker's exit for a trial record: returncode (None while the process still runs), the signal
    name for a POSIX signal death, the NTSTATUS hex for a Windows crash code, and the worker's stderr log."""
    process = getattr(worker, 'process', None)
    code = None if process is None else process.poll()
    row = dict(returncode=code, stderr=str(getattr(worker, 'stderr_path', None)))
    if code is not None and code < 0:
        with suppress(ValueError):
            row['signal'] = signal.Signals(-code).name
    elif code is not None and code >= 0xC0000000:
        row['ntstatus'] = f'0x{code:08X}'
    return row


async def rollout(editor, task, *, roles='teacher+student', record=True, trial_prompt=None, session=None,
                  notice_limits=NoticeLimits(), before_prompt=None):
    if roles == 'recon':
        return await recon_rollout(editor, task, trial_prompt=trial_prompt, session=session, before_prompt=before_prompt)
    if roles not in {'teacher', 'teacher+student'}:raise ValueError('unknown rollout roles')
    return await Rollout(editor, task, roles, record, notice_limits).run()


async def recon_rollout(self, task, *, trial_prompt=None, session=None, before_prompt=None):
    """One recon trial. `before_prompt()`, when given, runs once the episode has started and before the agent's
    prompt (the driver's segment replay, agent_workflows_verified/driver/segment.py); its text ends the prompt. None means the driver
    ran the whole trial (the confirmation replay) and has ended the episode: the agent gets no prompt."""
    from ars.agent_workflows_verified.driver.editor import start_episode
    from ars.agent_workflows_verified.driver.stage import read, read_request, reject
    from ars.base.records.samples import read_samples
    episode = self.startup.episode
    if trial_prompt is None:
        teacher = await self.start(2)
        student = await self.start(3)
    else:
        teacher = session if session is not None else await self.start(1)
        student = None
    misnamed = MisnamedRequests(self.cwd)  # requests already in the cwd belong to earlier trials
    if session is None:
        await start_episode(episode, task)
    else:
        self.stage.check()
        remaining = int(self.stage.caps["tokens"] - self.stage.usage()["tokens"])
        task = dict(task, budgets={**task["budgets"], "tokens": min(task["budgets"]["tokens"], remaining)})
        plan = self.service.tools.selected_plan() if task.get('plan_id') else None
        options = dict(plan_goals={s['id']: s['done_when'] for s in plan['steps'] if s.get('done_when')}) if plan else {}
        await episode.start(task, preserve_sessions=(session,), **options)
    # In the agent cwd: the sandbox's only writable root (the run directory is outside it).
    revision_request = self.cwd/f'episode-{episode.id}-revision-request.json'
    prompt = trial_prompt(episode.id) if trial_prompt else (
        'Teach the student this task: '+task['text']+'\nRead ars_plan_read for the privileged plan. '
        'Write the student policy for all scene robots and guide the student using only student-visible terms. '
        'The environment ends the episode; do not treat a self-reported completion as success.')
    if session is not None:
        prompt += ('\nTo end an unsuccessful attempt for revision, atomically write '+str(revision_request)+
            ' as {"episode_id":'+json.dumps(episode.id)+',"reason":"<reason>"} using a temporary file and rename; '
            f'the reason has 1-{episode.REVISION_REASON_CHARS} characters. After termination, the candidate ready file selects the next start. Finish your turn and wait. Only the driver writes the Outcome; do not edit the scene until it confirms termination.')
    extra = '' if before_prompt is None else await before_prompt()
    if episode.active and extra is not None:
        await self.send(teacher, prompt+extra)
    if episode.active and student is not None:await self.send(student, task['text'])
    scanned = time.monotonic()
    while episode.active:
        self.stage.check()
        if session is not None and revision_request.is_file():
            try:
                request = read_request(revision_request, ('episode_id', 'reason'))
                episode.request_revision(request['episode_id'], request['reason'])
            except ValueError as error:
                await self.send(teacher, reject(revision_request, error)+' The trial is still running.')
        if session is not None and time.monotonic() >= scanned+1:
            scanned = time.monotonic()
            for path in misnamed.settled(revision_request):
                with suppress(FileNotFoundError):
                    text = reject(path, f'the driver reads a revision request only from {revision_request}')
                    await self.send(teacher, text+' The trial is still running.')
        if self.events:await self.recover()
        if teacher in self.completed and getattr(episode, 'revision_reason', None) is None:
            self.completed.discard(teacher)
            await self.send(teacher, 'Continue: the environment has not ended the episode. Check progress and act or guide the student.'+
                            ('' if session is None else f' A revision request is read only from {revision_request}.'))
        await asyncio.sleep(.05)
    await asyncio.shield(episode.runner)
    if self.events:await self.recover()
    if session is not None:
        backend = self.service.sessions[session].backend
        while getattr(backend, 'turn', None) is not None:
            self.stage.check()
            if self.events:await self.recover()
            await asyncio.sleep(.05)
        if self.events:await self.recover()
    outcome_path = self.directory/f'episode-{episode.id}-outcome.json'
    result = dict(outcome=read(outcome_path), outcome_path=str(outcome_path), run_dir=str(self.directory),
        task_path=str(self.directory/f'episode-{episode.id}-task.json'))
    finalization_bug(self, result['outcome'], episode.id)
    if session is not None:
        samples = self.directory/f'episode-{episode.id}-samples.npz'
        result['base_tracks'] = result['outcome'].get('base_tracks', [])
        result['marks'] = list(episode.marks)
        if result['outcome']['state'] == 'error' and not samples.is_file():
            # The worker died before the samples were written: a failed trial
            # for the agent, with the worker's exit recorded for us; never a FileNotFoundError that ends the stage.
            result['worker_exit'] = worker_exit(getattr(self.startup.owner, 'worker', None))
        else:
            result['samples_path'] = str(samples)
            result['health'] = self.pipeline.ports.grade_records(read_samples(samples))
    self.stage.outcomes.append(result)
    return result
