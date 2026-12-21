"""Run profile: where the wall time of one pipeline run (human2sim or real2sim) went, for code optimisation.

`Recorder` listens to the editor's agent event stream (ars.agent-event.v1) and keeps only small in-memory rows (one per
tool call and per turn, no per-step data). When the run ends, with any outcome and also after a crash, `Recorder.write`
adds what the run directory already holds (the stage records, episode outcomes, the driver's commands.log, and the
editor workers' manifest.json counters and startup-*.json phases) and writes profile.json (ars.run-profile.v1,
aggregates only, a few tens of KB) and profile.md next to summary.json. `ars profile show|diff` read profile.json.
ARS_RUN_PROFILE=0 turns it off (base.contracts.agent.run_profile). Developers read it; agents never see it.

Wall split (`wall`): at each instant of the run the time is `tool` when any agent tool call runs, else `model` when any
agent turn is open (the model is thinking or streaming), else `driver` (no agent turn: checks the driver runs, worker
starts and reloads, trials, seal). The three add up to the run's wall time.

A tool call cannot outlive its turn: a call with no result when its turn ends (Codex reports none for the call in flight
when a turn is interrupted, nor for an MCP call that returned an error) is `abandoned`. An abandoned ars/* call lasts as
long as its tools.jsonl row says (the server's own record of the call), 0 s without one; any other lasts to the end of
its turn."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from ars.base.contracts.agent.log_codec import records
from ars.base.contracts.agent.run_profile import SCHEMA, enabled  # noqa: F401 - enabled: Pipeline's switch

TOP = 10  # rows in each top-N list
ARGS = 160  # characters of a call's arguments kept in a top-N row
CLIP = 65536  # session.events.TEXT_LIMIT: tool output in the event stream is cut to this many characters
# The kind of an agent shell command, first match wins; `ars` keeps its subcommand.
GIT = 'git'  # the kind name below, not a git argv
SHELL = (('checks', re.compile(r'\b(recon_agent|agent_workflows_verified(?:\.driver)?)\.checks\b')),
         ('rec', re.compile(r'\bscene_tools\.rec\b')),
         ('render', re.compile(r'\bscene_tools\.(render|view|video|final_video)\b|\brender-final\b')),
         ('module', re.compile(r'-m ars\.agent_workflows(?:_verified)?\.(?:flows\.\w+\.)?(\w+\.\w+)')),
         ('ars', re.compile(r'(?:-m ars|(?:^|[\s;&|(])ars)\s+([a-z][\w-]*)')),
         ('blender', re.compile(r'\bblender\b')),
         (GIT, re.compile(r'(?:^|[;&|]\s*)git\s')),
         ('write', re.compile(r'^\s*(?:mkdir\b[^\n]*\n)?\s*(?:cat\s*>|tee\b)')),
         ('python', re.compile(r'\bpython[\d.]*(?:\.exe)?\b|\$ARS_PYTHON\b')),
         ('read', re.compile(r'^\s*(?:cd [^;&]+(?:&&|;)\s*)?(cat|sed|head|tail|ls|rg|grep|find|nl|wc|jq|stat|du|tree|awk)\b')))
WRAPPER = re.compile(r"^\S*(?:bash|sh|zsh|pwsh|powershell)(?:\.exe)?\s+(?:-\w+\s+)*?-(?:l?c|Command)\s+", re.I)


def _error_line(line):
    """`Name: message` from a traceback's last line or from the `{"status": "FAIL", "error": ...}` line the ars CLI
    prints before it exits 2; None for any other line."""
    if line.startswith('{') and '"error"' in line:
        try:
            error = json.loads(line).get('error')
        except (ValueError, AttributeError):
            return None
        return ' '.join(error.split()) if isinstance(error, str) and error else None
    return line if re.match(r'[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b', line) else None


def last_error(log):
    """The last exception line (`Name: message`, as a traceback ends) in the tail of a commands.log, else
    'no error line': Stage.command puts it first in its error, so a seal report names the cause."""
    try:
        with open(log, 'rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            lines = stream.read().decode('utf-8', 'replace').splitlines()
    except OSError:
        return 'no error line'
    found = [line for line in map(_error_line, lines) if line]
    return found[-1][:300] if found else 'no error line'


def shell_kind(command):
    inner = WRAPPER.sub('', command or '').strip().strip('\'"')
    for name, pattern in SHELL:
        match = pattern.search(inner)
        if match:
            return f'ars {match.group(1)}' if name == 'ars' else match.group(1) if name == 'module' else name
    return 'other'


def union(intervals):
    """Total length covered by (start, end) intervals."""
    total, end = 0., None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def merged(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def stats(values):
    """count, total, p50, p95 and max (nearest rank) of a list of seconds or token counts."""
    values = sorted(values)
    if not values:
        return dict(n=0, total=0)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return dict(n=len(values), total=r(sum(values)), p50=r(pick(.5)), p95=r(pick(.95)), max=r(values[-1]))


def r(value):
    return round(value, 3) if isinstance(value, float) else value


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class Recorder:
    """In-memory counters of one pipeline run's agent events; `listener(service)` is an EventLog listener."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.t0 = clock()
        self.calls = []  # [session, tool, title, start, end, failed, output chars, output digest]
        self.running = {}  # tool call id -> [session, tool, title, start] of a call that has not finished
        self.abandoned = []  # [session, tool, title, start, turn end] of calls with no result when their turn ended
        self.busy = {}  # session -> start of its open turn
        self.turns = []  # [session, start, end, status, tool calls, output tokens, input tokens]
        self.turn_calls = {}  # session -> tool calls in its open turn
        self.turn_usage = {}  # session -> usage totals at the end of its last turn
        self.last_usage = {}  # session -> usage totals at the last model-call sample
        self.model_tokens = []  # (input, cached, output) per model call, sampled at tool starts and turn ends
        self.approvals = {}  # approval id -> start
        self.counts = dict(events=0, compactions=0, reconnects=0, reconnect_wait_s=0., driver_messages=0,
                           file_changes=0, approval_wait_s=0., assistant_chars=0, reasoning_chars=0)
        self.errors = {}  # error code -> count
        self.overhead_s = 0.

    def listener(self, service):
        """The EventLog listener of one editor's agent service (its sessions' Codex usage is read at tool starts)."""
        def listen(event):
            started = time.perf_counter()
            self.event(event, service)
            self.overhead_s += time.perf_counter() - started
        return listen

    def sample(self, service, number):
        session = service.sessions.get(number)
        usage = getattr(getattr(session, 'backend', None), 'usage', None)
        if not usage:
            return
        now = (usage.get('input') or 0, usage.get('cached_input') or 0, usage.get('output') or 0)
        last = self.last_usage.get(number, (0, 0, 0))
        if now != last:
            self.last_usage[number] = now
            fresh = any(a < b for a, b in zip(now, last))  # a fresh thread restarts the totals
            self.model_tokens.append(now if fresh else tuple(a - b for a, b in zip(now, last)))

    def event(self, event, service=None):
        counts = self.counts
        counts['events'] += 1
        if 'delta' in event:
            return
        kind, t, session = event['kind'], event['t'], event.get('session')
        if kind == 'tool_call':
            if not event.get('final'):
                self.running.setdefault(event['id'], [session, event.get('tool'), event.get('title') or '', t])
                if service is not None:
                    self.sample(service, session)
                return
            if event.get('status') == 'abandoned':
                self.abandon(event['id'], t)
                return
            start = self.running.pop(event['id'], [t] * 4)[3]
            failed = event.get('status') != 'completed' or event.get('exit_code') not in (None, 0)
            output = event.get('output') or ''
            self.calls.append([session, event.get('tool'), event.get('title') or '', start, t, failed, len(output),
                               hashlib.blake2b(output.encode('utf-8', 'replace'), digest_size=8).digest()])
            self.turn_calls[session] = self.turn_calls.get(session, 0) + 1
        elif kind == 'session':
            state = event.get('state')
            if state == 'busy':
                self.busy.setdefault(session, t)
            elif state == 'reconnecting':
                counts['reconnects'] += 1
                counts['reconnect_wait_s'] += event.get('delay_s') or 0
        elif kind == 'done':
            for key in [key for key, row in self.running.items() if row[0] == session]:
                self.abandon(key, t)
            usage = event.get('usage') or {}
            now = (usage.get('input') or 0, usage.get('output') or 0)
            last = self.turn_usage.get(session, (0, 0))
            self.turn_usage[session] = now
            delta = now if any(a < b for a, b in zip(now, last)) else tuple(a - b for a, b in zip(now, last))
            self.turns.append([session, self.busy.pop(session, t), t, event.get('status'),
                               self.turn_calls.pop(session, 0), delta[1], delta[0]])
            if service is not None:
                self.sample(service, session)
        elif kind == 'message' and event.get('final'):
            role = event.get('role')
            if role in ('assistant', 'reasoning'):
                counts[role + '_chars'] += len(event.get('text') or '')
        elif kind == 'input' and event.get('state') == 'requested' and event.get('origin') == 'user':
            counts['driver_messages'] += 1
        elif kind == 'compaction':
            counts['compactions'] += 1
        elif kind == 'file_change' and event.get('final'):
            counts['file_changes'] += 1
        elif kind == 'error':
            code = event.get('code') or 'error'
            self.errors[code] = self.errors.get(code, 0) + 1
        elif kind == 'approval_request':
            self.approvals[event['id']] = t
        elif kind == 'approval_resolved' and event['id'] in self.approvals:
            counts['approval_wait_s'] += t - self.approvals.pop(event['id'])

    def abandon(self, key, t):
        row = self.running.pop(key, None)
        if row is not None:
            self.abandoned.append([*row, t])
            self.turn_calls[row[0]] = self.turn_calls.get(row[0], 0) + 1

    def agent(self, end, rows=()):
        """The agent part of the profile from the in-memory rows; open turns and calls end at `end`. Abandoned
        ars/* calls take their duration from `rows`, the run's tools.jsonl rows (tool_rows)."""
        # A call or turn still open at the end (the budget stop) ends there; an open turn's tokens are the last usage
        # sample minus the totals at the previous turn end.
        lost = [[*call[:4], abandoned_end(call, rows)] for call in self.abandoned]
        calls = (self.calls + [[*row, False, 0, None] for row in lost]
                 + [[*row, end, False, 0, None] for row in self.running.values()])
        turns = list(self.turns)
        for s, start in self.busy.items():
            (input_, _, output), (done_input, done_output) = self.last_usage.get(s, (0, 0, 0)), self.turn_usage.get(s, (0, 0))
            turns.append([s, start, end, 'open', self.turn_calls.get(s, 0), max(0, output - done_output), max(0, input_ - done_input)])
        # Repeated: the same tool and arguments again in the session. Of those, same result: the output equals the
        # previous identical call's, so the agent asked for an answer it already had (state-changing calls in between
        # give a new output and do not count there).
        tools, kinds, repeated, last = {}, {}, {}, {}
        for session, tool, title, start, stop, failed, chars, digest in calls:
            row = tools.setdefault(tool, dict(seconds=[], failed=0, failed_s=0., out_chars=0, out_max=0, clipped=0))
            seconds = stop - start
            row['seconds'].append(seconds)
            row['failed'] += failed
            row['failed_s'] += seconds if failed else 0.
            row['out_chars'] += chars
            row['out_max'] = max(row['out_max'], chars)
            row['clipped'] += chars > CLIP
            if tool == 'shell':
                kinds.setdefault(shell_kind(title), []).append(seconds)
            key = (session, tool, title)
            if key in last:
                entry = repeated.setdefault(key, [0, 0., 0, 0.])
                entry[0] += 1
                entry[1] += seconds
                if digest is not None and digest == last[key]:
                    entry[2] += 1
                    entry[3] += seconds
            last[key] = digest
        by_session = {}
        for call in calls:
            by_session.setdefault(call[0], []).append((call[3], call[4]))
        gaps = []  # model segments: turn start or a tool's end to the next tool's start or the turn's end
        for session, start, stop, *_ in turns:
            cursor = start
            for a, b in merged((max(a, start), min(b, stop)) for a, b in by_session.get(session, ()) if a < stop and b > start):
                if a - cursor > 1e-3:
                    gaps.append(a - cursor)
                cursor = max(cursor, b)
            if stop - cursor > 1e-3:
                gaps.append(stop - cursor)
        tool_iv = [(c[3], c[4]) for c in calls]
        busy = union(tool_iv + [(t[1], t[2]) for t in turns])
        tool_s = union(tool_iv)
        wall = end - self.t0
        tool_rows = {name: dict(stats(row.pop('seconds')), **{k: r(v) for k, v in row.items()}) for name, row in tools.items()}
        slow = sorted(calls, key=lambda c: c[3] - c[4])[:TOP]
        waste = sorted(repeated.items(), key=lambda item: -item[1][1])
        failed = [c for c in calls if c[5]]
        tokens = list(zip(*self.model_tokens)) or [(), (), ()]
        return dict(
            wall=dict(total_s=r(wall), model_s=r(busy - tool_s), tool_s=r(tool_s), driver_s=r(wall - busy),
                      **{f'{k}_pct': round(100 * v / wall, 1) if wall > 0 else 0. for k, v in
                         (('model', busy - tool_s), ('tool', tool_s), ('driver', wall - busy))},
                      tool_union_s={kind: r(union([(c[3], c[4]) for c in calls if cls(c[1]) == kind]))
                                    for kind in sorted({cls(c[1]) for c in calls})}),
            agent=dict(sessions=len({t[0] for t in turns}), turns=len(turns),
                       turn_s=stats([t[2] - t[1] for t in turns]), model_calls=stats(gaps),
                       tool_calls_per_turn=stats([t[4] for t in turns]),
                       **{k: r(v) for k, v in self.counts.items()}, errors=self.errors,
                       turn_states={s: sum(t[3] == s for t in turns) for s in {t[3] for t in turns}}),
            tokens=dict(per_turn_output=stats([t[5] for t in turns]), per_turn_input=stats([t[6] for t in turns]),
                        per_model_call_input=stats(list(tokens[0])), per_model_call_cached=stats(list(tokens[1])),
                        per_model_call_output=stats(list(tokens[2]))),
            tools=dict(sorted(tool_rows.items(), key=lambda item: -item[1].get('total', 0))),
            shell=dict(sorted(((k, stats(v)) for k, v in kinds.items()), key=lambda item: -item[1]['total'])),
            slowest=[dict(tool=c[1], s=r(c[4] - c[3]), at_s=r(c[3] - self.t0), session=c[0], failed=c[5],
                          args=c[2][:ARGS]) for c in slow],
            waste=dict(repeated_calls=sum(v[0] for _, v in waste), repeated_s=r(sum(v[1] for _, v in waste)),
                       same_result_calls=sum(v[2] for _, v in waste), same_result_s=r(sum(v[3] for _, v in waste)),
                       repeated_top=[dict(tool=k[1], n=v[0], s=r(v[1]), same_result=v[2], same_result_s=r(v[3]),
                                          args=k[2][:ARGS]) for k, v in waste[:TOP]],
                       failed_calls=len(failed), failed_call_s=r(sum(c[4] - c[3] for c in failed))),
            abandoned=dict(n=len(lost), calls=[dict(tool=c[1], s=r(c[4] - c[3]), at_s=r(c[3] - self.t0), session=c[0],
                                                    args=c[2][:ARGS]) for c in lost[:TOP]]))

    def write(self, pipeline):
        """profile.json and profile.md in the run directory (pipeline.out), from this recorder and the run's files."""
        started = time.perf_counter()
        end = self.clock()
        out = Path(pipeline.out)
        summary = pipeline.summary
        profile = dict(schema=SCHEMA, run=str(out), profile=summary.get('profile'), agent_id=summary.get('agent'),
                       state=summary.get('state'), started_at=r(self.t0), ended_at=r(end),
                       stages={name: dict(state=s.get('state'), wall_s=r(s['finished_at'] - s['started_at']),
                                          **{k: s.get('usage', {}).get(k) for k in ('tokens', 'turns', 'input', 'cached_input', 'output')})
                               for name, s in summary.get('stages', {}).items() if s.get('finished_at') and s.get('started_at')},
                       **self.agent(end, tool_rows(out, self.abandoned)))
        for name, s in summary.get('stages', {}).items():  # human2sim's recon phases (pipeline.phase_records)
            for phase, row in (s.get('phases') or {}).items():
                usage = row.get('usage') or {}
                profile['stages'][f'{name}/{phase}'] = dict(state=row.get('state', s.get('state')), wall_s=r(usage.get('wall_s', 0)),
                    **{k: usage.get(k) for k in ('tokens', 'turns', 'input', 'cached_input', 'output')})
        profile['episodes'] = episodes(out, self.t0)
        profile['driver_commands'] = driver_commands(out)
        profile['sim'] = workers(out)
        profile['memory'] = memory()
        profile['overhead'] = dict(listener_s=r(self.overhead_s), events=self.counts['events'],
                                   write_s=r(time.perf_counter() - started),
                                   fraction=float(f'{(self.overhead_s + time.perf_counter() - started) / max(end - self.t0, 1e-9):.3g}'))
        text = json.dumps(profile, ensure_ascii=False, separators=(',', ':'))
        (out / 'profile.json').write_text(text + '\n', encoding='utf-8')
        (out / 'profile.md').write_text(markdown(profile), encoding='utf-8')
        return profile


def cls(tool):
    return 'shell' if tool == 'shell' else 'ars' if (tool or '').startswith('ars/') else 'other'


def tool_rows(out, calls):
    """The rows of the run's tools.jsonl logs (one per ARS tool call the server ran, written when it ended) for the
    sessions and tools of the ars/* `calls`, oldest first."""
    wanted = {(call[0], call[1]) for call in calls if cls(call[1]) == 'ars'}
    rows = [row for path in (out.glob('*/*/data/runs/pipeline/*/agent/*/tools.jsonl') if wanted else ())
            for row in records(path, metadata_only=True) if (row['session'], 'ars/' + row['tool']) in wanted]
    return sorted(rows, key=lambda row: row['t'])


def abandoned_end(call, rows):
    """When an abandoned call ended. An ars/* call: after the duration of its tools.jsonl row (same session, tool and
    arguments, the first one written after the call started), at its start without a row, never after its turn's
    end. Any other call (a shell command runs until the turn is interrupted): at its turn's end."""
    session, tool, title, start, stop = call
    if cls(tool) != 'ars':
        return stop
    for row in rows:
        if (row['t'] >= start and (row['session'], 'ars/' + row['tool']) == (session, tool)
                and event_title(row['arguments']) == title):
            return min(stop, start + row['duration'])
    return start


def event_title(arguments):
    """The title a tool_call event gives these arguments (backend.codex: their JSON, the last 2000 characters)."""
    text = json.dumps(arguments, ensure_ascii=False)
    return text if len(text) <= 2000 else '…' + text[-2000:]


def episodes(out, t0):
    """Trials and episodes (every episode outcome of the run): count, states, wall, sim steps, time lost to failures."""
    rows = []
    for path in sorted(out.glob('*/*/data/runs/pipeline/*/episode-*-outcome.json')):
        outcome = read(path)
        usage = outcome.get('usage') or {}
        rows.append((path.relative_to(out).parts[0], outcome.get('state'), usage.get('wall_s') or 0.,
                     usage.get('sim_steps') or 0, path.stat().st_mtime - t0))
    ok = [row for row in rows if row[1] == 'succeeded']
    return dict(n=len(rows), states={s: sum(row[1] == s for row in rows) for s in sorted({row[1] for row in rows})},
                by_stage={s: sum(row[0] == s for row in rows) for s in sorted({row[0] for row in rows})},
                wall=stats([row[2] for row in rows]), sim_steps=sum(row[3] for row in rows),
                failed_wall_s=r(sum(row[2] for row in rows if row[1] != 'succeeded')),
                first_success_at_s=r(min(row[4] for row in ok)) if ok else None)


COMMAND = re.compile(r'^== \S+ (start|end): (.*)$')


def driver_commands(out):
    """The driver's own subprocesses (Stage.command, commands.log in each stage attempt), by module and phase."""
    groups = {}
    for path in out.glob('*/*/commands.log'):
        label = None
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            match = COMMAND.match(line)
            if not match:
                continue
            if match.group(1) == 'start':
                args = match.group(2).split()
                module = args[args.index('-m') + 1] if '-m' in args[:-1] else ' '.join(args[:2])
                phase = args[args.index('--phase') + 1] if '--phase' in args[:-1] else ''
                label = (re.sub(r'^ars\.agent_workflows(?:_verified)?\.', '', module) + ' ' + phase).strip()
            elif label is not None:
                seconds = re.search(r'after ([\d.]+) s', match.group(2))
                groups.setdefault(label, []).append(float(seconds.group(1)) if seconds else 0.)
                label = None
    return dict(sorted(((k, stats(v)) for k, v in groups.items()), key=lambda item: -item[1]['total']))


def workers(out):
    """Editor workers of the run: startup phases (startup-*.json, every worker start or scene reload) and the counters
    each worker adds to its manifest.json (app.runtime.session.worker): steps, step wall, per-command time, Warp compiles, memory."""
    phases, starts, commands = {}, [], {}
    total = dict(workers=0, without_counters=0, steps=0, step_s=0., sim_s=0., warp_compiles=0, warp_compile_s=0.,
                 warp_cached=0, peak_rss_mb=0., vram_high_mb=0.)
    for folder in sorted(out.glob('*/*/data/runs/worker/*')):
        total['workers'] += 1
        events = sorted((read(p) for p in folder.glob('startup-*.json')), key=lambda e: e['sequence'])
        for a, b in zip(events, events[1:]):
            phases[a['stage']] = phases.get(a['stage'], 0.) + b['elapsed_s'] - a['elapsed_s']
        if events:
            starts.append(events[-1]['elapsed_s'])
        record = next((read(p) for p in (folder / 'manifest.json', folder / 'failure.json') if p.is_file()), {})
        counters = record.get('profile')
        if not counters:
            total['without_counters'] += 1
            continue
        for key in ('steps', 'step_s', 'warp_compiles', 'warp_compile_s', 'warp_cached'):
            total[key] += counters.get(key, 0)
        total['sim_s'] += counters['steps'] / counters['control_hz'] if counters.get('control_hz') else 0.
        total['peak_rss_mb'] = max(total['peak_rss_mb'], (counters.get('peak_rss_bytes') or 0) / 2**20)
        total['vram_high_mb'] = max(total['vram_high_mb'], (counters.get('vram_high_bytes') or 0) / 2**20)
        for name, row in counters['commands'].items():
            mine = commands.setdefault(name, dict(n=0, total=0., max=0., status={}))
            mine['n'] += row['n']
            mine['total'] += row['s']
            mine['max'] = max(mine['max'], row['max_s'])
            for status, n in row['status'].items():
                mine['status'][status] = mine['status'].get(status, 0) + n
    total = {k: r(v) for k, v in total.items()}
    total['rtf'] = r(total['sim_s'] / total['step_s']) if total['step_s'] else None
    total['startup'] = dict(stats(starts), phases_s=dict(sorted(((k, r(v)) for k, v in phases.items()), key=lambda i: -i[1])))
    total['commands'] = dict(sorted(((k, {**v, 'total': r(v['total']), 'max': r(v['max'])}) for k, v in commands.items()),
                                    key=lambda item: -item[1]['total']))
    return total


def memory():
    """Peak resident memory of the pipeline process (editor server, agent driver) and its largest waited child."""
    if os.name == 'nt':
        return None
    import resource
    scale = 1 if sys.platform == 'darwin' else 1024
    return dict(pipeline_peak_rss_mb=r(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20),
                child_peak_rss_mb=r(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 2**20))


def table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header),
                      *('| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows)]) + '\n'


def markdown(p):
    """The short human summary of a profile (profile.md and `ars profile show`)."""
    w, sim, ag = p['wall'], p['sim'], p['agent']
    lines = [f"# Run profile: {Path(p['run']).name}\n",
             f"{p.get('agent_id')} on {p.get('profile')}, state {p.get('state')}, wall {w['total_s']:.0f} s, "
             f"{ag['turns']} turns, {ag['model_calls']['n']} model calls, "
             f"{sum(t['n'] for t in p['tools'].values())} tool calls. Profiler overhead "
             f"{100 * p['overhead']['fraction']:.4f}% of wall.\n",
             '## Wall time\n',
             table(('part', 's', '%'), [(k, f"{w[k + '_s']:.0f}", w[k + '_pct']) for k in ('model', 'tool', 'driver')]),
             table(('stage', 'state', 'wall s', 'output tokens'),
                   [(k, v['state'], f"{v['wall_s']:.0f}", v.get('output')) for k, v in p['stages'].items()]),
             '## Agent tools (by total time)\n',
             table(('tool', 'n', 'total s', 'p50', 'p95', 'max', 'failed', 'out KB'),
                   [(k, v['n'], f"{v['total']:.1f}", v.get('p50'), v.get('p95'), v.get('max'), v['failed'],
                     round(v['out_chars'] / 1024)) for k, v in list(p['tools'].items())[:TOP]])]
    if p['shell']:
        lines += ['## Shell commands by kind\n', table(('kind', 'n', 'total s', 'p50', 'max'),
                  [(k, v['n'], f"{v['total']:.1f}", v.get('p50'), v.get('max')) for k, v in p['shell'].items()])]
    lines += ['## Simulation (editor workers)\n',
              f"{sim['workers']} worker starts ({sim['startup'].get('total', 0):.0f} s, p50 {sim['startup'].get('p50')} s), "
              f"{sim['steps']} steps = {sim['sim_s']:.1f} sim s in {sim['step_s']:.1f} s (RTF {sim['rtf']}), "
              f"Warp compiles {sim['warp_compiles']} ({sim['warp_compile_s']:.1f} s, {sim['warp_cached']} cached), peak RSS {sim['peak_rss_mb']:.0f} MB, "
              f"VRAM high {sim['vram_high_mb']:.0f} MB.\n",
              table(('startup phase', 's'), list(sim['startup']['phases_s'].items())[:6]),
              table(('worker command', 'n', 'total s', 'max'),
                    [(k, v['n'], f"{v['total']:.1f}", v['max']) for k, v in list(sim['commands'].items())[:TOP]])]
    if p['driver_commands']:
        lines += ['## Driver commands\n', table(('command', 'n', 'total s', 'max'),
                  [(k, v['n'], f"{v['total']:.1f}", v.get('max')) for k, v in list(p['driver_commands'].items())[:TOP]])]
    e, t, x = p['episodes'], p['tokens'], p['waste']
    lines += ['## Trials and episodes\n',
              f"{e['n']} runs {e['states']}, wall {e['wall']['total']} s, failed {e['failed_wall_s']} s, "
              f"first success at {e['first_success_at_s']} s.\n",
              '## Tokens\n',
              f"Per turn output p50 {t['per_turn_output'].get('p50')} max {t['per_turn_output'].get('max')}; per model "
              f"call input p50 {t['per_model_call_input'].get('p50')} max {t['per_model_call_input'].get('max')}, "
              f"output p50 {t['per_model_call_output'].get('p50')}; compactions {ag['compactions']}.\n",
              '## Waste\n',
              f"Repeated identical calls {x['repeated_calls']} ({x['repeated_s']} s), of them with the previous identical "
              f"call's result {x.get('same_result_calls', '?')} ({x.get('same_result_s', '?')} s); failed calls {x['failed_calls']} "
              f"({x['failed_call_s']} s); reconnects {ag['reconnects']} ({ag['reconnect_wait_s']} s waiting); "
              f"abandoned calls (no result when their turn ended) {p.get('abandoned', {}).get('n', '?')}.\n",
              '## Slowest calls\n',
              table(('tool', 's', 'at s', 'args'), [(c['tool'], c['s'], c['at_s'], ' '.join(c['args'].split())[:80].replace('|', '/'))
                                                    for c in p['slowest']])]
    return '\n'.join(lines)


def load(path):
    path = Path(path)
    return read(path / 'profile.json' if path.is_dir() else path)


HEADLINE = (('wall s', ('wall', 'total_s')), ('model s', ('wall', 'model_s')), ('tool s', ('wall', 'tool_s')),
            ('driver s', ('wall', 'driver_s')), ('turns', ('agent', 'turns')), ('model calls', ('agent', 'model_calls', 'n')),
            ('model call p50 s', ('agent', 'model_calls', 'p50')), ('tool calls', None),
            ('worker starts', ('sim', 'workers')), ('worker start s', ('sim', 'startup', 'total')),
            ('steps', ('sim', 'steps')), ('step s', ('sim', 'step_s')), ('RTF', ('sim', 'rtf')),
            ('warp compile s', ('sim', 'warp_compile_s')), ('episodes', ('episodes', 'n')),
            ('failed episode s', ('episodes', 'failed_wall_s')), ('repeated call s', ('waste', 'repeated_s')),
            ('same-result repeat s', ('waste', 'same_result_s')),
            ('failed call s', ('waste', 'failed_call_s')), ('abandoned calls', ('abandoned', 'n')))


def dig(profile, keys):
    if keys is None:
        return sum(t['n'] for t in profile['tools'].values())
    for key in keys:
        profile = (profile or {}).get(key)
    return profile


def diff(a, b):
    """A markdown comparison of two profiles: headline metrics, then tools and shell kinds by total time."""
    def row(name, x, y):
        delta = r(y - x) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else ''
        ratio = f'{y / x:.2f}' if delta != '' and x else ''
        return (name, x, y, delta, ratio)
    lines = [f"# Profile diff: {Path(a['run']).name} -> {Path(b['run']).name}\n",
             table(('metric', 'a', 'b', 'b-a', 'b/a'), [row(n, dig(a, k), dig(b, k)) for n, k in HEADLINE])]
    for section, title in (('tools', 'tool'), ('shell', 'shell kind'), ('driver_commands', 'driver command')):
        names = sorted(set(a[section]) | set(b[section]),
                       key=lambda n: -max(a[section].get(n, {}).get('total', 0), b[section].get(n, {}).get('total', 0)))
        lines.append(table((title, 'a total s', 'b total s', 'b-a', 'b/a'),
                           [row(n, a[section].get(n, {}).get('total', 0), b[section].get(n, {}).get('total', 0))
                            for n in names[:TOP]]))
    return '\n'.join(lines)
