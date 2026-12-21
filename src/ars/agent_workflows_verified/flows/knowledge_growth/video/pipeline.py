"""Automatic video-labelling pipeline: source folders in, knowledge-tree growth out, with no human step.

Steps where the model changes are driven here; everything a model decides for itself is in its prompt.
  discover   adapters.py on the frame host: recordings, licences, dataset annotations (no model)
  pick       recordings for the run's footage budget, spread over sources and tasks (no model)
  triage     leaf worker, one request per metadata group: whole-frame scan sheets of each recording, annotations after
             the frames; keep/drop, windows, priority, near-duplicates
  rounds     until the kept windows or the budget run out:
    select   leaf worker: the round's clips for diversity, under per-source quotas set from each source's growth so far
    analyse  sol with the vf frame tools (tools.py), one clip per request chain, coarse-first and zooms decided by
             the agent, output schema ars.video-analysis.v2, QC (qc.py) afterwards, one automatic retry
    cluster  leaf worker: the round's cards into one rule per cluster
    judge    leaf worker: new / refines / exists per cluster against its proposed parent's path, children and search hits
    attach   leaf worker with the kx tools (expand/kx.py, run on the tree host over ssh, writes under its OS lock):
             top-down placement of the new and refining clusters
    cite     every node a cluster went to (written, refined or already there) cites the clip's source card and the
             evidence time range (treeops.py; kx_refine without text)
  judge-queue  with config `judge_queue`: the judge pass over the tree's queued proposals (text/passes.py judge)
Every Codex call records tokens, credits and wall time; manifest.json holds the whole run.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.video.pipeline --run DIR [--config C] [--hours H] [--clips N]
       [--per-round N] [--rounds N] [--only SRC ...] [--resume]"""
import argparse
import base64
import collections
import datetime
import hashlib
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import queue
import random
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx, kx_service, session
from ars.agent_workflows_verified.flows.knowledge_growth.video import frame_service, frames, label_io, labels, ledger, qc, schema, tools, transport
from ars.base.contracts.agent import codex_backend

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / 'prompts'
SRC = str(HERE.parents[4])
_SLOT = re.compile(r'\{\{(\w+)\}\}')
_LOCK = threading.Lock()
_IMG = re.compile(r'"data":"([A-Za-z0-9+/=]{200,})"')


_TRANSIENT = re.compile(r'\b(5\d\d|429)\b|Service Unavailable|stream disconnected|Transport error|connection (reset|refused|closed)'
                        r'|error decoding response body|timed out', re.I)


# The language of a card's example follows the tree's leaf_language (expand/config.json), with cases in it.
_CARD_EXAMPLE = {'zh': {'example_language': 'Chinese', 'example_cases': '"给离心管贴标签", "用角磨机切钢管"'},
                 'en': {'example_language': 'English',
                        'example_cases': '"labelling a centrifuge tube", "cutting a steel pipe with an angle grinder"'}}


def render(name, prompts=PROMPTS, **values):
    """<prompts>/<name>.md with every placeholder filled; the card-example slots default to the leaf_language's.
    `prompts` is this folder's prompts/ unless a pipeline built on these steps has its own (trace/prompts)."""
    text = (Path(prompts) / f'{name}.md').read_text(encoding='utf-8')
    slots = set(_SLOT.findall(text))
    for k, v in _CARD_EXAMPLE[session.leaf_language()].items():
        if k in slots:
            values.setdefault(k, v)
    if slots != set(values):
        raise KeyError(f'{name}: missing {sorted(slots - set(values))}, unknown {sorted(set(values) - slots)}')
    if values.get('hierarchies') == '':
        text = ''.join(line for line in text.splitlines(keepends=True) if '{{hierarchies}}' not in line)
    return _SLOT.sub(lambda m: str(values[m.group(1)]), text)


def _stop(p):
    if os.name == 'nt':  # codex.exe and its MCP server children
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)
    else:
        p.kill()
    p.wait()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


class Run:
    prompts = PROMPTS  # cluster, judge and attach read their templates here
    label_only = False
    from_labels = False
    ledger_cursor = None

    def __init__(self, folder, cfg):
        self.dir = Path(folder).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.host = cfg['frame_host']
        self.ledger_host = self.host
        connections = 6 if self.host == 'local' else self.host.get('max_connections', 6)
        if connections < 2:
            raise ValueError('max_connections must leave one slot alongside the persistent frame worker')
        self.ssh_slots = threading.BoundedSemaphore(connections)
        self.frame_worker = None
        self.tree = cfg['tree']
        self.hdir = f"{cfg['host_run_root']}/{self.dir.name}"
        if self.host == 'local':
            self.sha = subprocess.run(['git', '-C', SRC, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                      text=True).stdout.strip() or 'unknown'
        else:
            self.sha = self.ssh(f"git -C {shlex.quote(self.host['repo'])} rev-parse --short HEAD").strip() or 'unknown'
        mpath = self.dir / 'manifest.json'
        started = now()
        self.m = json.loads(mpath.read_text(encoding='utf-8')) if mpath.exists() else dict(
            schema='ars.video-pipeline-run.v1', run=self.dir.name, started=started, code_sha=self.sha, config=cfg, launches=[],
            steps=[], rounds=[], clips={}, interventions=[], fetch_requests=[])
        if 'launches' not in self.m:
            cfg0 = self.m['config']
            self.m['launches'] = [dict(started=self.m['started'], code_sha=self.m['code_sha'], config=cfg0,
                                       tree_root=cfg0['tree']['root'], stages=None)]
        self.backend = codex_backend.Backend(cfg.get('codex_backend'),
                                             fallback_s=cfg.get('codex_api_fallback_s', codex_backend.FALLBACK_S))
        self.launch = dict(started=started, code_sha=self.sha, config=cfg, tree_root=self.tree['root'], stages=[])
        if self.backend.name == codex_backend.API:
            self.launch.update(codex_backend=codex_backend.API, backend_switches=[])
        self.m['launches'].append(self.launch)
        self.save()
        self.schemas = schema.write(self.dir / 'schemas')

    # -- bookkeeping --
    def save(self):
        with _LOCK:
            tmp = self.dir / 'manifest.json.tmp'
            tmp.write_text(json.dumps(self.m, ensure_ascii=False, indent=1), encoding='utf-8')
            os.replace(tmp, self.dir / 'manifest.json')

    def stage(self, name):
        with _LOCK:
            if name in self.launch['stages']:
                return
            self.launch['stages'].append(name)
        self.save()

    def event(self, **e):
        e['t'] = now()
        with _LOCK, open(self.dir / 'events.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
        print(json.dumps(e, ensure_ascii=False)[:300], flush=True)

    def credits(self, model, u):
        p = self.cfg['credits_per_mtok'][model]
        fresh = max(0, u.get('input_tokens', 0) - u.get('cached_input_tokens', 0))
        return round((fresh * p[0] + u.get('cached_input_tokens', 0) * p[1] + u.get('output_tokens', 0) * p[2]) / 1e6, 3)

    # -- hosts --
    def ssh(self, cmd, data=None, timeout=3600):
        with self.ssh_slots:
            r = transport.ssh(self.host['ssh'], cmd, self.event, data=data, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f'ssh {cmd[:120]}: ' + r.stderr.decode('utf-8', 'replace')[-1500:])
        return r.stdout.decode('utf-8', 'replace')

    def py(self, module, args, data=None, timeout=3600):
        cmd = transport.module_command(self.host, module, args)
        return self.ssh(cmd, data=data, timeout=timeout)

    def window_ledger(self, records=None):
        since = self.ledger_cursor or 0
        tree = self.tree['root'] if records is None and self.ledger_cursor is None else None
        with self.ssh_slots:
            return ledger.request(self.ledger_host, self.cfg['derived'], records, tree, since, self.event)

    def load_labelled(self, allow_relabel):
        if allow_relabel:
            self.labelled = None
            self.ledger_cursor = None
            return
        if self.ledger_cursor is None:
            self.labelled = ledger.WindowIndex()
        self.ledger_cursor, rows = self.window_ledger()
        self.labelled.update(rows)

    def treeops(self, cmd, req=None, extra=(), index='treeops'):
        self.stage(cmd)
        args = [cmd, '--root', self.tree['root'], '--index', f'{self.hdir}/idx/{index}.sqlite', *extra]
        out = self.py('treeops', args, data=json.dumps(req).encode('utf-8') if req is not None else None)
        return json.loads(out)

    def save_labels(self, **payload):
        self.py('labels', ['write', '--labels', self.cfg['sources'] + '/labels', '--derived', self.cfg['derived']],
                data=json.dumps(payload).encode('utf-8'))

    def fetch(self, remote_dir, names, local):
        """Copy files of a host folder into a local folder (tar over ssh)."""
        local.mkdir(parents=True, exist_ok=True)
        if not names:
            return
        cmd = f"tar cf - -C {shlex.quote(remote_dir)} " + ' '.join(shlex.quote(n) for n in names)
        with self.ssh_slots:
            r = transport.ssh(self.host['ssh'], cmd, self.event, timeout=900)
        if r.returncode:
            raise RuntimeError('fetch: ' + r.stderr.decode('utf-8', 'replace')[-800:])
        subprocess.run(['tar', 'xf', '-', '-C', str(local)], input=r.stdout, check=True)

    def codex(self, step, workdir, prompt, model, schema_name, images=(), mcp=None, resume=None, timeout=1800):
        """One `codex exec` (or `exec resume`) request chain; the reply is the schema JSON. Returns a call record.
        A request the service dropped (5xx, a cut stream: `transient`) is sent again after a growing wait. On the api
        backend (config `codex_backend`) a service-side failure is retried for `codex_api_fallback_s`, then the run
        switches to the account (base/contracts/agent/codex_backend.py) and the request is sent again there; on a host without an
        account the call ends there as "api unavailable" (no reply, like any failed call)."""
        if not model:
            raise ValueError(f'Set the {step} model in the pipeline configuration')
        waits = self.cfg.get('transport_waits_s', [30, 60, 120, 300, 600, 900])
        lost, i = [], 0
        while True:
            rec, out = self._codex_once(step, workdir, prompt, model, schema_name, images, mcp, resume, timeout)
            api = rec.get('backend') == codex_backend.API
            if api and out is None and rec['rc'] != 'timeout' and rec['error']:
                switch = rec.pop('switch', None)  # the watched launch already gave up the api
                wait, switch = (None, switch) if switch else self.backend.failed(
                    rec['error'], call=step, dir=str(workdir), thread=rec['thread'])
                if switch:
                    self.launch['backend_switches'].append(switch)
                    self.event(step='backend-switch' if switch['to'] == codex_backend.ACCOUNT else 'api-unavailable',
                               **switch)
                    if switch['to'] != codex_backend.ACCOUNT:
                        rec['error'] = f"api unavailable after {switch['after_s']} s: {rec['error']}"[:300]
                        break
            else:
                if api:
                    self.backend.ok()
                if out is not None or not rec.get('transient') or i == len(waits):
                    break
                wait, i = waits[i], i + 1
            error = rec['transient'] or rec.get('error', '')
            lost.append(dict(n=rec['n'], s=rec['s'], credits=rec['credits'], backend=rec.get('backend'), error=error))
            if wait is not None:
                self.event(step='transport-retry', call=step, dir=str(workdir), wait_s=wait, backend=rec.get('backend'),
                           error=error[:160])
                time.sleep(wait)
        if lost:
            rec.update(transport_retries=lost, s=round(rec['s'] + sum(x['s'] for x in lost), 1),
                       credits=round(rec['credits'] + sum(x['credits'] for x in lost), 4))
        return rec, out

    def _codex_once(self, step, workdir, prompt, model, schema_name, images, mcp, resume, timeout):
        self.stage(step.split('-')[0])
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        n = len(list(workdir.glob('ev_*.jsonl')))
        ev, reply = workdir / f'ev_{n:02d}.jsonl', workdir / f'reply_{n:02d}.json'
        (workdir / f'msg_{n:02d}.md').write_text(prompt, encoding='utf-8')
        c = self.cfg
        common = ['--json', '--skip-git-repo-check', '-m', model, '-c', f'model_reasoning_effort="{c["effort"][step.split("-")[0]]}"',
                  '-c', 'features.apps=false', '-c', 'web_search="disabled"',
                  '--output-schema', str(self.schemas[schema_name]), '-o', str(reply)]
        if schema_name == 'analysis':
            if 'codex_exec_yield_ms' in c:
                common += ['-c', 'features.code_mode.enabled=true',
                           '-c', f"features.code_mode.default_exec_yield_time_ms={c['codex_exec_yield_ms']}"]
            for feature in c.get('codex_features_off', []):
                common.extend(['-c', f'features.{feature}=false'])
        common += [f'--image={p}' for p in images]
        for name, argv in (mcp or {}).items():
            common += session.mcp_flags(name, argv, tool_timeout=900)
        exe, extra, env = self.backend.launch(c['codex'], session.codex_env(os.environ, c['proxy']))
        common += extra
        if resume:
            cmd = [exe, 'exec', 'resume', resume] + common + ['-c', 'sandbox_mode="read-only"',
                                                                     '-c', 'approval_policy=never', '-']
        else:
            cmd = [exe, 'exec'] + common + ['--sandbox', 'read-only', '-c', 'approval_policy=never',
                                                   '-C', str(workdir), '-']
        t0 = time.time()
        rc, switch = None, None
        with open(ev, 'w', encoding='utf-8') as fo, open(workdir / f'err_{n:02d}.txt', 'w', encoding='utf-8') as fe:
            try:
                uses_ssh = (mcp or {}).get('kx', [])[:4] == [sys.executable, '-I', '-B', transport.__file__]
                with self.ssh_slots if uses_ssh else nullcontext():
                    if extra:
                        rc, switch = self._api_exec(cmd, env, prompt, fo, fe, workdir, timeout, ev, step)
                    else:
                        rc = subprocess.run(cmd, input=prompt.encode('utf-8'), stdout=fo, stderr=fe, cwd=str(workdir),
                                            env=env, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        use = collections.Counter()
        tid, tools, transient, error = resume, collections.Counter(), '', ''
        lines = open(ev, encoding='utf-8', errors='replace').read().splitlines()
        # tool images are base64 in the event log; the sheets are saved as files (vf --save), so keep only their size
        ev.write_text('\n'.join(_IMG.sub(lambda m: f'"data":"<{len(m.group(1))} b64 chars>"', x) for x in lines) + '\n',
                      encoding='utf-8')
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get('type') == 'thread.started':
                tid = d.get('thread_id', tid)
            elif d.get('type') in ('error', 'turn.failed'):
                msg = str(d.get('message') or (d.get('error') or {}).get('message') or '')
                if _TRANSIENT.search(msg):
                    transient = msg
                error = codex_backend.failure(msg) or error
            elif d.get('type') == 'turn.completed':
                use.update({k: v for k, v in (d.get('usage') or {}).items() if isinstance(v, int)})
            elif d.get('type') == 'item.completed':
                it = d.get('item') or {}
                if it.get('type') == 'mcp_tool_call':
                    tools[it.get('tool') or '?'] += 1
                elif it.get('type') == 'command_execution':
                    tools['shell'] += 1
        out = None
        try:
            out = json.loads(reply.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        if out is None and not error and rc not in (0, 'timeout'):  # Codex ended before any event (e.g. no connection)
            error = codex_backend.failure((workdir / f'err_{n:02d}.txt').read_text(encoding='utf-8', errors='replace')[-2000:])
        rec = dict(step=step, model=model, n=n, thread=tid, rc=rc, s=round(time.time() - t0, 1), usage=dict(use),
                   credits=self.credits(model, use), tools=dict(tools), images=len(images), reply_ok=out is not None,
                   resumed=bool(resume), transient=transient if out is None and rc != 'timeout' else '',
                   backend=codex_backend.API if extra else codex_backend.ACCOUNT,
                   error=error if out is None else '', **({'switch': switch} if switch else {}))
        return rec, out

    def _api_exec(self, cmd, env, prompt, fo, fe, workdir, timeout, ev, step):
        """(exit code, switch record) of a `codex exec` on the api, watched: its service-failure events go to the backend,
        and once those have lasted the fallback window the call is stopped (exit 'api-fallback') to be sent again on the
        account, or given up without one. Codex itself keeps waiting for an unreachable service ("Reconnecting...")."""
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fo, stderr=fe, cwd=str(workdir), env=env)
        p.stdin.write(prompt.encode('utf-8'))
        p.stdin.close()
        t0, rest = time.time(), ''
        with open(ev, encoding='utf-8', errors='replace') as tail:
            while True:
                try:
                    return p.wait(timeout=5), None
                except subprocess.TimeoutExpired:
                    pass
                if time.time() - t0 > timeout:
                    _stop(p)
                    return 'timeout', None
                *lines, rest = (rest + tail.read()).split('\n')
                for line in lines:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    kind = d.get('type')
                    if kind == 'error' and codex_backend.failure(str(d.get('message') or '')):
                        wait, switch = self.backend.failed(str(d['message']), call=step, dir=str(workdir))
                        if wait is None:
                            _stop(p)
                            return 'api-fallback', switch
                    elif kind in ('item.started', 'item.completed', 'turn.completed') and (d.get('item') or {}).get('type') != 'error':
                        self.backend.ok()

    def frame_service(self):
        if self.frame_worker is None:
            self.frame_worker = frame_service.FrameService(self.host, self.ssh_slots, self.event)
        return self.frame_worker

    def kx_server(self, sess, budget):
        """argv of a kx MCP server for one attach session, on the tree host over ssh (session.kx_command), or
        through the kx_service tunnel when frame_host has "kx_route": "tunnel" (with "kx_port")."""
        t, h = self.tree, self.host
        argv = session.kx_command(h['python'], root=t['root'], index=f'{self.hdir}/idx/{sess}.sqlite',
                                  log=f'{self.hdir}/kxlog/{sess}.jsonl', session=sess, prompt_sha=self.sha,
                                  budget=budget)
        argv[argv.index(kx.SRC)] = h['src']
        if h.get('kx_route', 'ssh') == 'tunnel':
            return kx_service.client_argv(kx_service.kx_args(argv), h['kx_port'])
        return [sys.executable, '-I', '-B', transport.__file__, h['ssh'], *argv]


# ---------------------------------------------------------------- discover, pick, triage

def discover(run):
    run.stage('discover')
    out = f'{run.hdir}/cands.jsonl'
    run.ssh(f'mkdir -p {run.hdir}/idx {run.hdir}/kxlog {run.hdir}/triage')
    t0 = time.time()
    args = ['discover', '--sources', run.cfg['sources'], '--derived', run.cfg['derived'], '--out', out,
            '--exclude', *run.cfg['exclude_sources']]
    if run.cfg.get('only_sources'):
        args += ['--only', *run.cfg['only_sources']]
    summary = json.loads(run.py('adapters', args, timeout=7200))
    run.fetch(run.hdir, ['cands.jsonl'], run.dir)
    run.m['steps'].append(dict(step='discover', s=round(time.time() - t0, 1), sources=summary))
    run.save()
    return [json.loads(x) for x in open(run.dir / 'cands.jsonl', encoding='utf-8')]


def _group_key(c):
    note = c['annotation'].split('\n', 1)[0].lower()
    m = re.search(r'task[:_ ]+\s*([a-z_ ]+)', note)
    return m.group(1).strip() if m else ''


def already_labelled(run, candidate, span, *, whole=False):
    index = getattr(run, 'labelled', None)
    return index is not None and index.matches(candidate, span, whole=whole)


def pick(run, cands, hours, seed=7):
    """Recordings for a footage budget: water-filling over sources, round-robin over task groups inside a source."""
    rnd = random.Random(seed)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in cands:
        if already_labelled(run, c, [0, c['duration_s']], whole=c['duration_s'] > run.cfg['clip']['min_s']):
            continue
        by[c['source']][_group_key(c)].append(c)
    order = {}
    for s, groups in by.items():
        for g in groups.values():
            rnd.shuffle(g)
        seq, gs = [], list(groups.values())
        rnd.shuffle(gs)
        while any(gs):
            for g in gs:
                if g:
                    seq.append(g.pop())
        order[s] = seq
    budget, chosen, used = hours * 3600, [], set()
    active = set(order)
    while budget > 1 and active:
        share = budget / len(active)
        took = False
        for s in sorted(active, key=lambda x: rnd.random()):
            got = 0.0
            while got < share:  # the next recordings in this source's order that fit its share of the budget
                room = share * (3 if s not in used else 1.5)  # a source's first recording may be longer
                fit = [c for c in order[s] if c['duration_s'] <= min(run.cfg['pick']['max_recording_s'],
                                                                     max(room, 60) - got, budget)]
                if not fit:
                    break
                order[s].remove(fit[0])
                chosen.append(fit[0])
                used.add(s)
                got += fit[0]['duration_s']
            budget -= got
            took |= got > 0
            if not any(c['duration_s'] <= run.cfg['pick']['max_recording_s'] for c in order[s]):
                active.discard(s)
        if not took:
            break
    return chosen


def _cand_text(c, sheet_names, info):
    return (f"### Candidate {c['id']}\nsource: {c['source']} ({c['licence']}); recording {c['name']}; duration "
            f"{c['duration_s']:.0f} s; scan: {info.get('frames')} tiles every {info.get('interval')} s at "
            f"{info.get('width')} px; images: {', '.join(sheet_names)}\n")


def triage(run, picked):
    tc = run.cfg['triage']
    done = {}
    tpath = run.dir / 'triage.json'
    if tpath.exists():
        done = json.loads(tpath.read_text(encoding='utf-8'))
    todo = [c for c in picked if c['id'] not in done or done[c['id']].get('reason') == 'triage failed']
    groups = collections.defaultdict(list)
    for c in todo:
        groups[(c['source'], _group_key(c))].append(c)
    batches = []
    for (src, g), cs in sorted(groups.items()):
        prefix = f"{re.sub(r'[^a-z0-9]+', '', src)[:20]}-{re.sub(r'[^a-z0-9]+', '', g)[:12]}"
        group, chars, index = [], 0, 0
        for c in cs:
            size = len(c['annotation'])
            if group and (len(group) == tc['group_max'] or chars + size > tc.get('group_annotation_chars', 12000)):
                batches.append((f'{prefix}-{index}', group))
                group, chars, index = [], 0, index + 1
            group.append(c)
            chars += size
        if group:
            batches.append((f'{prefix}-{index}', group))
    if not batches:
        return done
    run.stage('triage')
    ids = [c['id'] for c in todo]
    t0 = time.time()
    info = json.loads(run.py('adapters', ['sheets', '--cands', f'{run.hdir}/cands.jsonl', '--out',
                                          f'{run.hdir}/triage', '--short-s', tc['short_s'], '--short-tiles',
                                          tc['short_tiles'], '--short-width', tc['short_width'], '--scan-interval',
                                          tc['scan_interval_s'], '--scan-max-tiles', tc['scan_max_tiles'],
                                          '--scan-width', tc['scan_width'], '--jobs', run.host['parallel'],
                                          '--ids', *ids], timeout=7200))
    names = [x for x in run.ssh(f'ls {run.hdir}/triage').split() if x.split('_')[0] in ids or
             any(x.startswith(i) for i in ids)]
    run.fetch(f'{run.hdir}/triage', names, run.dir / 'triage' / 'sheets')
    run.event(step='triage-sheets', recordings=len(ids), s=round(time.time() - t0, 1),
              errors=[x for x in info if x.get('error')])
    labelled = '; '.join(sorted({v.get('activity', '') for v in done.values() if v.get('decision') == 'keep'}))[:3000]

    def one(gid, cs):
        imgs, text = [], ''
        for c in cs:
            meta_p = run.dir / 'triage' / 'sheets' / f"{c['id']}.json"
            inf = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            sh = [s[0] for s in inf.get('sheets', [])]
            imgs += [run.dir / 'triage' / 'sheets' / s for s in sh]
            text += _cand_text(c, sh, inf)
        text += '\n## Secondary context, after the frames: what the datasets say (often poor)\n'
        for c in cs:
            text += f"### {c['id']}\n{c['annotation'] or '(nothing)'}\n"
        ctx = (f"## Group {gid}\n{text}\n## Recordings already kept in this run (activities)\n{labelled or '(none)'}\n"
               f"\n## Knowledge-tree outline\n```\n{run.outline}\n```\n")
        rec, out = run.codex('triage', run.dir / 'triage' / gid, render('triage', max_windows=tc['max_windows'],
                                                                        context=ctx),
                             run.cfg['models']['triage'], 'triage', images=imgs, timeout=run.cfg['timeouts']['triage'])
        rec.update(group=gid, candidates=[c['id'] for c in cs])
        return rec, out

    results = _parallel(batches, lambda b: one(*b), run.cfg['workers']['triage'])
    for (gid, cs), (rec, out) in zip(batches, results):
        if not out:
            rec2, out = one(gid, cs)
            rec['retry'] = rec2
        run.m['steps'].append(dict(rec, step='triage'))
        for x in (out or {}).get('candidates', []):
            if x.get('id') in {c['id'] for c in cs}:
                done[x['id']] = x
        for c in cs:
            done.setdefault(c['id'], dict(id=c['id'], decision='drop', reason='triage failed', windows=[]))
    tpath.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding='utf-8')
    run.save()
    return done


def _parallel(items, fn, workers):
    out = [None] * len(items)
    q = queue.Queue()
    for i, x in enumerate(items):
        q.put((i, x))

    def work():
        while True:
            try:
                i, x = q.get_nowait()
            except queue.Empty:
                return
            try:
                out[i] = fn(x)
            except Exception as e:  # recorded, the run goes on
                out[i] = (dict(error=repr(e)[:800]), None)

    ts = [threading.Thread(target=work) for _ in range(max(1, workers))]
    for t in ts:
        t.start()
        time.sleep(2)
    for t in ts:
        t.join()
    return out


# ---------------------------------------------------------------- rounds

def _windows(run, cands, tri):
    """Kept, not yet labelled windows as (cand, k, [a, b]) clipped to the clip length limits."""
    lo, hi = run.cfg['clip']['min_s'], run.cfg['clip']['max_s']
    used = {re.sub(r'(-w\d+)-[0-9a-f]{12}$', r'\1', clip) for clip in run.m['clips']}
    out = []
    for cid, x in tri.items():
        c = cands.get(cid)
        if not c or x.get('decision') != 'keep':
            continue
        duration = c['duration_s']
        if duration < lo:
            if f'{cid}-w0' not in used:
                out.append((c, 0, [0.0, duration], x))
            continue
        for k, w in enumerate(x.get('windows') or []):
            a, b = sorted(float(v) for v in (w.get('t') or [0, 0])[:2])
            a, b = max(0.0, a), min(duration, b)
            if b - a > hi:
                b = a + hi
            if b - a < lo:
                a = min(max(0.0, (a + b - lo) / 2), duration - lo)
                b = a + lo
            clip = f'{cid}-w{k}'
            if clip not in used:
                out.append((c, k, [round(a, 2), round(b, 2)], x))
    return [w for w in out if not already_labelled(run, w[0], w[2])]


def quotas(run, open_by_source, n):
    """Per-source clip quotas: equal shares, cut for sources whose recent clips added few nodes."""
    sc = run.cfg['saturation']
    growth = source_growth(run)
    weight = {}
    for s in open_by_source:
        g = growth.get(s)
        if g and g['clips'] >= sc['min_clips'] and g['recent_nodes_per_clip'] < sc['nodes_per_clip']:
            weight[s] = sc['saturated_weight']
        else:
            weight[s] = 1.0
    tot = sum(weight.values()) or 1
    return {s: max(1, min(open_by_source[s], math.ceil(n * w / tot))) for s, w in weight.items()}


def source_growth(run):
    """Per source: clips labelled, nodes credited (fractional over the sources of a node's clusters), recent rate."""
    g = collections.defaultdict(lambda: dict(clips=0, nodes=0.0, cited=0.0, recent=[]))
    for r in run.m['rounds']:
        per = collections.Counter()
        for clip, rec in run.m['clips'].items():
            if rec.get('round') == r['round'] and rec.get('status') in ('final', 'skipped'):
                g[rec['source']]['clips'] += 1
                per[rec['source']] += 1
        for s, v in (r.get('nodes_by_source') or {}).items():
            g[s]['nodes'] += v
        for s, k in per.items():
            g[s]['recent'].append((k, (r.get('nodes_by_source') or {}).get(s, 0.0)))
    out = {}
    for s, v in g.items():
        last = v['recent'][-2:]
        clips = sum(k for k, _ in last) or 1
        out[s] = dict(clips=v['clips'], nodes=round(v['nodes'], 2),
                      recent_nodes_per_clip=round(sum(x for _, x in last) / clips, 3))
    return out


EXPLORE = 'exploration: '  # the why of an exploration clip starts with this


def select(run, rnd, cands, tri, n, wins=None, q=None, focus='', name='select'):
    wins = _windows(run, cands, tri) if wins is None else wins
    if not wins or n <= 0:
        return []
    open_by = collections.Counter(c['source'] for c, _, _, _ in wins)
    q = quotas(run, open_by, n) if q is None else q
    lines = []
    seen = set()
    for c, k, t, x in sorted(wins, key=lambda w: (-int(w[3].get('priority') or 0), w[0]['id'], w[1])):
        if c['id'] not in seen:
            seen.add(c['id'])
            lines.append(f"- {c['id']} [{c['source']}] priority {x.get('priority')}: {x.get('activity')}; materials "
                         f"{', '.join(m.get('what', '') + '/' + m.get('cls', '') for m in x.get('materials') or [])}; "
                         f"hands {x.get('hand_organisation')}; tool {x.get('tool_use')}; setting {x.get('setting')}; "
                         f"region {x.get('region')}; view {x.get('view')}; skill {x.get('skill')}; density "
                         f"{x.get('manipulation_density')}; new knowledge: {'; '.join(x.get('expected_new_knowledge') or [])}; "
                         f"near-duplicate of {x.get('near_duplicate_of') or 'none'}")
        lines.append(f"    window w{k} {t}: {(x.get('windows') or [{}])[k].get('why', '')}")
    labelled = '\n'.join(f"- {cl} [{r['source']}]: {r.get('activity', '')}" for cl, r in run.m['clips'].items()
                         if r.get('status') == 'final') or '(none)'
    prompt = render('select', n=n, quotas='\n'.join(f'- {s}: {v}' for s, v in sorted(q.items())),
                    labelled=labelled[:12000], triage='\n'.join(lines)[:60000], focus=focus)
    rec, out = run.codex(name, run.dir / 'rounds' / f'r{rnd:02d}' / name, prompt, run.cfg['models']['select'],
                         'selection', timeout=run.cfg['timeouts']['select'])
    run.m['steps'].append(dict(rec, round=rnd, quotas=q))
    by = {f"{c['id']}-w{k}": (c, t) for c, k, t, _ in wins}
    chosen, used = [], collections.Counter()
    for s in (out or {}).get('selected', []):
        clip = s.get('clip')
        if clip not in by:
            m = [k for k in by if k.startswith(str(s.get('cand')) + '-w')]
            clip = m[0] if m else None
        if not clip or clip in [x[0] for x in chosen]:
            continue
        c, t = by[clip]
        if used[c['source']] >= q.get(c['source'], 0):
            continue
        a, b = sorted(float(v) for v in (s.get('t') or t)[:2])
        a, b = max(0.0, t[0] - 5, a), min(c['duration_s'], b)
        if not run.cfg['clip']['min_s'] <= b - a <= run.cfg['clip']['max_s']:
            span = t
        else:
            span = [round(a, 2), round(b, 2)]
        if already_labelled(run, c, span):
            span = t
        used[c['source']] += 1
        chosen.append((clip, c, span, s.get('why', '')))
    if not chosen:  # the model step failed: highest priority first, round-robin over sources
        rr = collections.defaultdict(list)
        for c, k, t, x in sorted(wins, key=lambda w: -int(w[3].get('priority') or 0)):
            rr[c['source']].append((f"{c['id']}-w{k}", c, t, 'fallback: priority'))
        while len(chosen) < n and any(rr.values()):
            for s in sorted(rr):
                if rr[s] and len(chosen) < n:
                    chosen.append(rr[s].pop(0))
        run.event(step=name, round=rnd, fallback=True)
    (run.dir / 'rounds' / f'r{rnd:02d}' / ('selection.json' if name == 'select' else f'{name}.json')).write_text(
        json.dumps(dict(selected=[x[0] for x in chosen], reply=out), ensure_ascii=False, indent=1), encoding='utf-8')
    return chosen


def excluded(run):
    """Sources out of the pool: dropped by a swap and not returned since (run.m['swaps'], run.m['returns'])."""
    ev = sorted([(x['t'], 1, s) for x in run.m.get('swaps', []) for s in x['out_sources']] +
                [(x['t'], 0, x['source']) for x in run.m.get('returns', [])])
    out = set()
    for _, dropped, s in ev:
        (out.add if dropped else out.discard)(s)
    return out


def explore_select(run, rnd, cands, tri, k):
    """The exploration share: k clips from excluded sources, one per source, the sources with the fewest exploration
    clips first; the select model takes, per source, the window most unlike what is already labelled."""
    excl = excluded(run)
    wins = _windows(run, cands, {i: x for i, x in tri.items() if (cands.get(i) or {}).get('source') in excl})
    if not wins or k <= 0:
        return []
    seen = collections.Counter(r['source'] for r in run.m['clips'].values() if r.get('explore'))
    srcs = sorted({c['source'] for c, _, _, _ in wins}, key=lambda s: (seen[s], s))[:k]
    wins = [w for w in wins if w[0]['source'] in srcs]
    focus = ('## Exploration share\nThese recordings come from sources left out of the pool because their recent clips '
             'added few new nodes. Take one window per source, the one most unlike every clip already labelled '
             '(activity, materials, hand organisation, setting): only knowledge the tree lacks counts.\n')
    chosen = select(run, rnd, cands, None, len(srcs), wins=wins, q={s: 1 for s in srcs}, focus=focus, name='select-explore')
    chosen = [(clip, c, t, EXPLORE + why) for clip, c, t, why in chosen]
    rec = dict(round=rnd, clips=[x[0] for x in chosen], sources=srcs, earlier={s: seen[s] for s in srcs})
    run.m.setdefault('explorations', []).append(rec)
    run.event(step='explore', **rec)
    return chosen


def explore_returns(run, by, tri, picked_ids):
    """An excluded source returns to the pool when its exploration clips of its last few rounds (config
    explore.rounds, at least explore.min_rounds) added more new nodes per clip than the run median of the pool
    sources; its kept triaged recordings come back. Returns whether the pool changed."""
    ec, sc = run.cfg.get('explore', {}), run.cfg['saturation']
    excl = excluded(run)
    if not excl:
        return False
    growth = source_growth(run)
    rates = sorted(g['recent_nodes_per_clip'] for s, g in growth.items() if g['clips'] >= sc['min_clips'] and s not in excl)
    median = rates[len(rates) // 2] if rates else 0.0
    done = {R['round'] for R in run.m['rounds']}
    changed = False
    for s in sorted(excl):
        recs = [r for r in run.m['clips'].values() if r.get('explore') and r['source'] == s and r['round'] in done
                and r.get('status') in ('final', 'skipped')]
        rounds = sorted({r['round'] for r in recs})[-ec.get('rounds', 3):]
        if len(rounds) < ec.get('min_rounds', 2):
            continue
        xs = [r.get('nodes') or 0.0 for r in recs if r['round'] in rounds]
        rate = round(sum(xs) / len(xs), 3)
        if rate <= median:
            continue
        back = [i for i, c in by.items() if c['source'] == s and i not in picked_ids and
                (tri.get(i) or {}).get('decision') == 'keep']
        picked_ids += back
        rec = dict(t=now(), source=s, explore_nodes_per_clip=rate, explore_clips=len(xs), rounds=rounds,
                   median_nodes_per_clip=median, restored=len(back),
                   restored_hours=round(sum(by[i]['duration_s'] for i in back) / 3600, 2))
        run.m.setdefault('returns', []).append(rec)
        run.event(step='return', **rec)
        changed = True
    return changed


def clip_annotation(c, t):
    """The candidate's annotation for one window: header lines, then the timed lines inside it, in clip time."""
    head, lines = [], []
    for line in c['annotation'].splitlines():
        m = re.match(r'(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) (.*)', line)
        if not m:
            head.append(line)
            continue
        a, b = float(m.group(1)), float(m.group(2))
        if b >= t[0] and a <= t[1]:
            lines.append(f'{max(0.0, a - t[0]):.1f}-{min(t[1] - t[0], b - t[0]):.1f} {m.group(3)}')
    return '\n'.join(head + (['Timed lines (clip time s):'] + lines if lines else []))


def prefetch_overview(service, clip, source, config):
    half = source['duration_s'] / 2
    interval = max(0.4, half / max(1, config['max_frames_per_call'] - 1))
    spans = [dict(origin=source['origin'], t0=i * half, t1=(i + 1) * half, interval=interval, width=192,
                  max_frames=config['max_frames_per_call'], prefix=f'overview_{i}') for i in range(2)]
    if service is None:
        return dict(spans=[frames.run(source['video'], rotate=source['rotate'], **span) for span in spans],
                    transfer_s=None)
    return service.call(dict(op='render', clip=clip, source=source, spans=spans))


def save_overview(results, clip, folder):
    folder = folder / 'sheets'
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for span in results['spans']:
        for sheet in span['sheets']:
            path = folder / f"{clip}__{sheet['name']}"
            path.write_bytes(base64.b64decode(sheet['b64']))
            images.append(path)
    metrics = tools.frame_metrics(results['spans'], results['transfer_s'])
    with (folder.parent / 'vf.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(dict(tool='overview', clip=clip, transfer_basis='local' if results['transfer_s'] is None else 'response_body',
                                  incomplete_transfers=results.get('incomplete_transfers', []), **metrics)) + '\n')
    return images


def analyse(run, rnd, chosen, triage):
    rdir = run.dir / 'rounds' / f'r{rnd:02d}'
    clips = {}
    for clip, c, t, why in chosen:
        clips[clip] = dict(video=c['video'], origin=c.get('origin', 0.0) + t[0], duration_s=round(t[1] - t[0], 2),
                           rotate=c.get('rotate', 0), annotation=clip_annotation(c, t))
        if (run.m['clips'].get(clip) or {}).get('status') not in ('final', 'skipped'):
            run.m['clips'][clip] = dict(round=rnd, cand=c['id'], source=c['source'], licence=c['licence'], url=c['url'],
                                        name=c['name'], video_key=label_io.video_key(c['video'], c['source']),
                                        t=t, why=why, status='queued', calls=[],
                                        explore=why.startswith(EXPLORE))
    (rdir / 'clips.json').write_text(json.dumps(clips, ensure_ascii=False, indent=1), encoding='utf-8')
    cfgp = rdir / 'vf-config.json'
    run.save()
    boot = ('import sys; sys.path.insert(0, sys.argv.pop(1)); '
            'from ars.agent_workflows_verified.flows.knowledge_growth.video.tools import main; sys.exit(main(sys.argv[1:]))')
    f = run.cfg['frames']
    instructions = render('analysis', widths=', '.join(map(str, f['widths'])), max_frames=f['max_frames_per_call'],
                          outline=run.outline)
    model = run.cfg['models']['analysis']
    candidates = {clip: c for clip, c, _, _ in chosen}

    def save_label(clip, analysis):
        c, rec = candidates[clip], run.m['clips'][clip]
        if run.label_only:
            rec.update(video=c['url'], domain=c['domain'], window_s=rec['t'])
            run.save()
            run.label_checkpoint()
            if rec['status'] == 'final':
                run.window_ledger([ledger.entry(c['url'], c['source'], rec['t'], str(run.dir))])
            return
        row = labels.record(clip, c, clips[clip], triage[c['id']], analysis, run.dir.name,
                            rec.get('code_sha', run.m['code_sha']), rec['status'])
        rec['window_s'] = row['window_s']
        run.save()
        run.save_labels(records=[row])

    selected = []
    for clip in candidates:
        rec = run.m['clips'][clip]
        if rec['status'] == 'queued':
            selected.append(clip)
        elif not run.label_only:
            save_label(clip, labels.read(Path(rec['analysis'])))

    if not selected:
        return
    service = None if run.host == 'local' else run.frame_service()
    config = dict(frames=f, frame_host=run.host)
    if service is not None:
        config['endpoint'] = service.endpoint
    cfgp.write_text(json.dumps(config), encoding='utf-8')

    def labelled_list():
        with _LOCK:
            return '; '.join(f"{k}: {v.get('activity', '')[:100]}" for k, v in run.m['clips'].items()
                             if v.get('status') == 'final')[:6000] or '(none yet)'

    def message(clip, first):
        r = run.m['clips'][clip]
        m = (instructions + '\n\n# This request\n') if first else 'Next clip in this session; the instructions above apply unchanged.\n'
        m += (f"Clip `{clip}`: {clips[clip]['duration_s']} s, window {r['t']} s of recording {r['name']} "
              f"(source {r['source']}). Inspect the two attached overview sheets first, then read the annotation below as a hint. "
              f"Reply with the analysis JSON.\nClips already labelled in this run: {labelled_list()}\n")
        if 'codex_exec_yield_ms' in run.cfg:
            m += (f"If a frame request yields a code-mode cell ID, use wait with "
                  f"yield_time_ms={run.cfg['codex_exec_yield_ms']}.\n")
        return m + "\nDataset annotation (secondary context):\n" + (clips[clip]["annotation"] or "(none)")

    pending = iter(selected)
    ready = queue.Queue()
    schedule_lock = threading.Lock()

    def schedule():
        with schedule_lock:
            clip = next(pending, None)
            if clip is not None:
                ready.put((clip, fetchers.submit(prefetch_overview, service, clip, clips[clip], f)))

    def worker(wi):
        tid, k = None, 0
        while True:
            try:
                clip, overview = ready.get_nowait()
            except queue.Empty:
                return
            rec = run.m['clips'][clip]
            first = tid is None
            if first:
                k += 1
            sdir = rdir / 'analysis' / f'w{wi}-s{k}'
            vf = [sys.executable, '-I', '-B', '-c', boot, SRC, '--clips', str(rdir / 'clips.json'), '--config',
                  str(cfgp), '--log', str(sdir / 'vf.jsonl'), '--save', str(sdir / 'sheets')]
            rec.update(status='running', code_sha=run.sha, session=sdir.name, continued=not first)
            try:
                images = save_overview(overview.result(), clip, sdir)
                call, A = run.codex('analysis', sdir, message(clip, first), model, 'analysis', images=images, mcp={'vf': vf},
                                    resume=tid, timeout=run.cfg['timeouts']['analysis'])
                call['clip'] = clip
                rec['calls'].append(call)
                tid = call['thread'] if call['rc'] == 0 else None
                ck = qc.check(A, clips[clip]['duration_s'], clips[clip]['annotation']) if A else dict(
                    errors=[f"no reply (rc {call['rc']})"], warnings=[])
                if ck['errors']:  # the one automatic retry: same session when it exists
                    fix = ('The automatic checks found errors in your last reply. Reply with the corrected complete '
                           'analysis JSON for clip ' + clip + ': ' + json.dumps(ck['errors'][:40], ensure_ascii=False))
                    call2, A2 = run.codex('analysis-retry', sdir, fix if tid else message(clip, True), model, 'analysis',
                                          images=() if tid else images, mcp={'vf': vf}, resume=tid, timeout=run.cfg['timeouts']['analysis'])
                    call2['clip'] = clip
                    rec['calls'].append(call2)
                    tid = call2['thread'] if call2['rc'] == 0 else None
                    if A2:
                        A, ck = A2, qc.check(A2, clips[clip]['duration_s'], clips[clip]['annotation'])
                    rec['retried'] = True
            finally:
                if service is not None:
                    service.call(dict(op='release', clip=clip))
                schedule()
            ok = A is not None and not ck['errors']
            if A is not None:
                (sdir / f'{clip}.analysis.json').write_text(json.dumps(A, ensure_ascii=False, indent=1), encoding='utf-8')
            sd = (A or {}).get('session_decision') or {}
            rec.update(status=(A.get('status') if ok else 'failed'), qc=dict(errors=ck['errors'], warnings=ck['warnings'],
                       counts=ck.get('counts'), restatement=ck.get('restatement')),
                       cards=len((A or {}).get('cards') or []), activity=((A or {}).get('hierarchy') or {}).get('activity', ''),
                       session_decision=sd, analysis=str(sdir / f'{clip}.analysis.json'),
                       credits=round(sum(x['credits'] for x in rec['calls']), 3),
                       s=round(sum(x['s'] for x in rec['calls']), 1),
                       tokens={key: sum(x['usage'].get(key, 0) for x in rec['calls']) for key in
                               ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')},
                       frames_calls=sum(x['tools'].get('frames', 0) for x in rec['calls']),
                       image_tokens=_vf_tokens(sdir / 'vf.jsonl', clip))
            if A is not None:
                save_label(clip, A)
            else:
                run.save()
            run.event(step='analysis', clip=clip, status=rec['status'], credits=rec['credits'], s=rec['s'],
                      cards=rec['cards'], errors=len(ck['errors']), next=sd.get('next'))
            if not (ok and sd.get('next') == 'continue'):
                tid = None

    workers = run.cfg['workers']['analysis']
    with ThreadPoolExecutor(max_workers=workers) as fetchers, ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(min(len(selected), workers + 1)):
            schedule()
        futures = []
        for i in range(workers):
            futures.append(pool.submit(worker, i))
        for future in futures:
            future.result()


def _vf_tokens(path, clip):
    n = 0
    if path.exists():
        for line in open(path, encoding='utf-8'):
            d = json.loads(line)
            if d.get('clip') == clip:
                n += d.get('image_tokens', 0)
    return n


def round_cards(run, rnd):
    cards = []
    for clip, r in run.m['clips'].items():
        if r.get('round') != rnd or r.get('status') != 'final':
            continue
        A = json.loads(Path(r['analysis']).read_text(encoding='utf-8'))
        for c in A.get('cards') or []:
            if c['id'] in r.get('prior_cards', []):
                continue
            if run.from_labels:
                c = dict(c, hierarchy=A['hierarchy'])
            cards.append(dict(c, uid=f"{clip}:{c.get('id')}", clip=clip))
    return cards


def hierarchy_text(cards):
    clips = collections.defaultdict(dict)
    for card in cards:
        if 'hierarchy' in card:
            clips[card['clip']][card['uid']] = card
    blocks = []
    for clip, members in clips.items():
        evidence = {uid: card['evidence'] for uid, card in members.items()}
        hierarchy = next(iter(members.values()))['hierarchy']
        blocks.append(f"Clip action hierarchy for {clip} (cards {', '.join(members)})\n"
                      + "Card evidence: " + json.dumps(evidence, ensure_ascii=False) + '\n'
                      + json.dumps(hierarchy, ensure_ascii=False))
    return '\n' + '\n\n'.join(blocks) if blocks else ''


def tries(run):
    """Requests per cluster/judge chunk in a grow run (config `retries.reply`): the label cards (clusters) a reply
    did not account for are sent again, since every label card must be accounted for."""
    return 1 + int(run.cfg.get('retries', {}).get('reply', 2))


def retry_note(what, missing):
    return (f"\n\nYour previous reply to this request was incomplete. It left out these {what}s: {', '.join(missing)}."
            f" Reply again with every {what} of this request exactly once.")


CLUSTER_FIELDS = ('title', 'statement', 'example', 'depends_on', 'mechanism', 'applies_when', 'branch', 'level',
                  'proposed_parent')


def cluster(run, rnd, cards):
    """Clusters of the round's cards, requested in chunks of whole branches. In a grow run every label card ends in
    exactly one cluster or in `unclustered`: a reply keeps the cards it placed exactly once, and the cards it left out
    or listed more than once are sent again on their own, up to `tries` requests per chunk. A card still not placed
    after that becomes a one-card cluster of its own text, so judge sees it. Only a request without a reply stops the
    run."""
    rdir = run.dir / 'rounds' / f'r{rnd:02d}' / 'cluster'
    clusters, k, first_step = [], 0, len(run.m['steps'])
    by_branch = collections.defaultdict(list)
    for c in cards:
        by_branch[c.get('branch')].append(c)
    chunks, cur = [], []
    for b in sorted(by_branch, key=str):  # chunks of whole branches, so one rule stays in one request
        if cur and len(cur) + len(by_branch[b]) > run.cfg['cluster']['max_cards']:
            chunks.append(cur)
            cur = []
        cur += by_branch[b]
    if cur:
        chunks.append(cur)
    for i, todo in enumerate(chunks):
        for attempt in range(1, tries(run) + 1):
            text = '\n'.join(f"- {c['uid']} [branch {c.get('branch')}, parent {c.get('proposed_parent')}, {c.get('level')}] "
                             f"{c.get('title')}: {c.get('statement')} Example: {c.get('example', '')} Depends on: {c.get('depends_on')} Mechanism: "
                             f"{c.get('mechanism')} Applies when: {c.get('applies_when')}" for c in todo)
            prompt = render('cluster', prompts=run.prompts, outline=run.outline, cards=text, hierarchies=hierarchy_text(todo))
            rec, out = run.codex('cluster', rdir / f'c{i}', prompt, run.cfg['models']['cluster'], 'clusters',
                                 timeout=run.cfg['timeouts']['cluster'])
            run.m['steps'].append(dict(rec, round=rnd, cards=len(todo)))
            uids = {c['uid'] for c in todo}
            listed = collections.Counter(u for group in (out or {}).get('clusters', []) for u in group.get('cards', []))
            once = {u for u, n in listed.items() if n == 1} & uids if run.from_labels else uids
            for cl in (out or {}).get('clusters', []):
                members = [u for u in cl.get('cards', []) if u in once]
                if members:
                    k += 1
                    clusters.append(dict(cl, id=f'r{rnd}C{k}', cards=members))
            if not run.from_labels:
                break
            placed = once | {item.get('card') for item in (out or {}).get('unclustered', [])} & (uids - set(listed))
            todo = [c for c in todo if c['uid'] not in placed]
            if not todo:
                break
            run.event(step='cluster-retry', round=rnd, chunk=i, attempt=attempt, missing=len(uids - set(listed) - placed),
                      repeated=sum(1 for u in listed if u in uids and u not in placed))
        else:
            if out is None:
                raise RuntimeError(f'round {rnd}: cluster request c{i} got no reply ({attempt} tries); rerun to redo the round')
            for c in todo:
                k += 1
                clusters.append(dict({f: c.get(f, '') for f in CLUSTER_FIELDS}, id=f'r{rnd}C{k}', cards=[c['uid']]))
            run.event(step='cluster-own', round=rnd, chunk=i, cards=len(todo))
    if chunks and not any(s.get('reply_ok') for s in run.m['steps'][first_step:]):
        raise RuntimeError(f'round {rnd}: every cluster request failed (rounds/r{rnd:02d}/cluster); rerun to redo the round')
    return clusters


def judge(run, rnd, clusters):
    rdir = run.dir / 'rounds' / f'r{rnd:02d}' / 'judge'
    parents = sorted({c['proposed_parent'] for c in clusters})
    ctx = run.treeops('context', [dict(id=p) for p in parents] +
                      [dict(search=' '.join(qc.words(c['title'])[:3])) for c in clusters], index=f'judge-r{rnd}')
    verdicts = {}
    n = run.cfg['judge']['per_request']
    for i in range(0, len(clusters), n):
        part = clusters[i:i + n]
        text = ''
        for c in part:
            text += (f"## Cluster {c['id']} (branch {c['branch']}, proposed parent {c['proposed_parent']}, {c['level']})\n"
                     f"{c['title']}: {c['statement']}\nExample: {c.get('example', '')}\nDepends on: {c['depends_on']}\nMechanism: {c['mechanism']}\n"
                     f"Applies when: {c['applies_when']}\n\n### Proposed parent {c['proposed_parent']}\n"
                     f"{ctx.get(c['proposed_parent'], '(unknown node)')[:6000]}\n### Search hits for "
                     f"'{' '.join(qc.words(c['title'])[:3])}'\n{ctx.get('search:' + ' '.join(qc.words(c['title'])[:3]), '')[:2500]}\n\n")
            if run.from_labels:
                text += 'Member cards: ' + ', '.join(c['cards']) + '\n'
        hierarchy = hierarchy_text(run.grow_cards[u] for c in part for u in c['cards']) if run.from_labels else ''
        prompt = render('judge', prompts=run.prompts, clusters=text, hierarchies=hierarchy, leaf_rules=session.leaf_rules())
        for attempt in range(1, tries(run) + 1):
            rec, out = run.codex('judge', rdir / f'j{i // n}', prompt, run.cfg['models']['judge'], 'judge',
                                 timeout=run.cfg['timeouts']['judge'])
            run.m['steps'].append(dict(rec, round=rnd, clusters=len(part)))
            for v in (out or {}).get('verdicts', []):
                verdicts[v.get('cluster')] = v
            missing = [c['id'] for c in part if c['id'] not in verdicts]
            if not run.from_labels or not missing or attempt == tries(run):
                break  # a cluster still without a verdict stops the round in finish_round
            run.event(step='judge-retry', round=rnd, request=i // n, attempt=attempt, missing=len(missing))
            prompt += retry_note('cluster', missing)
    if clusters and not verdicts:
        raise RuntimeError(f'round {rnd}: every judge request failed (rounds/r{rnd:02d}/judge); rerun to redo the round')
    return verdicts


def register_sources(run, clips):
    """One source card per labelled clip (the clip file and its window); sections = its cards' evidence ranges."""
    cards = []
    for clip in clips:
        r = run.m['clips'][clip]
        A = json.loads(Path(r['analysis']).read_text(encoding='utf-8'))
        secs, seen = [], set()
        for c in A.get('cards') or []:
            for e in c.get('evidence') or []:
                loc = _locator(e.get('t'))
                if loc and loc not in seen and e.get('what'):
                    seen.add(loc)
                    secs.append(dict(locator=loc, gist=' '.join(str(e['what']).split())[:300]))
        if secs:
            window = r.get('window_s', r['t'])
            cards.append(dict(id=f'vid-{clip}', title=f"{r['source']}: {r['name']}, window {window[0]:.1f}-{window[1]:.1f} s "
                              f"({A.get('hierarchy', {}).get('activity', '')[:80]})", url=r['url'], read_depth='full',
                              sections=secs, licence=r['licence'], file=r.get('video_key', r['name']), window_s=window))
    return run.treeops('register', cards) if cards else {}


def _locator(t):
    if not (isinstance(t, list) and len(t) == 2):
        return ''
    return f'clip {float(t[0]):.1f}-{float(t[1]):.1f} s'


def cite_requests(cl, written, nodes, items):
    """treeops cite requests of one cluster's evidence `items`: nodes the attach wrote go as one `among` request (the
    tree host cites the written leaf closest to the cluster, treeops.cite_targets), else one request per node."""
    if written:
        return [dict(e, among=list(written), title=cl.get('title', ''), statement=cl.get('statement', '')) for e in items]
    return [dict(e, node=n) for n in nodes or [] for e in items]


def evidence(run, cl, cards_by_uid, limit):
    out = []
    for u in cl['cards']:
        c = cards_by_uid.get(u)
        for e in (c or {}).get('evidence') or []:
            if _locator(e.get('t')) and e.get('what'):
                out.append(dict(source=f"vid-{c['clip']}", locator=_locator(e['t']),
                                gist=' '.join(str(e['what']).split())[:300]))
                break
    return out[:limit]


def attach(run, rnd, clusters, verdicts, cards_by_uid):
    rdir = run.dir / 'rounds' / f'r{rnd:02d}' / 'attach'
    ac = run.cfg['attach']
    todo = [c for c in clusters if (verdicts.get(c['id']) or {}).get('verdict') in ('new', 'refines')]
    todo.sort(key=lambda c: ((verdicts[c['id']].get('parent') or c['proposed_parent']), c['id']))
    batches = [todo[i:i + ac['clusters_per_session']] for i in range(0, len(todo), ac['clusters_per_session'])]

    def one(arg):
        i, part = arg
        sess = f'{run.dir.name}-r{rnd}-a{i}'
        text = ''
        for c in part:
            v = verdicts[c['id']]
            text += (f"### {c['id']}: {v['verdict']} (judged parent {v.get('parent') or c['proposed_parent']}; "
                     f"nodes {', '.join(v.get('nodes') or []) or 'none'}; judge: {v.get('reason', '')})\n"
                     f"branch {c['branch']}, level {c['level']}. {c['title']}: {c['statement']} Example: {c.get('example', '')} Depends on: "
                     f"{c['depends_on']} Mechanism: {c['mechanism']} Applies when: {c['applies_when']}\n\n")
            if any('hierarchy' in cards_by_uid.get(u, {}) for u in c.get('cards', [])):
                text += 'Member cards: ' + ', '.join(c['cards']) + '\n'
        hierarchy = hierarchy_text(cards_by_uid[u] for c in part for u in c.get('cards', []) if u in cards_by_uid)
        prompt = '\n'.join([session.render('common', interface=session.render('interface-tools')),
                            render('attach', prompts=run.prompts, budget=ac['budget_per_session'], clusters=text, hierarchies=hierarchy)])
        for k in range(2):  # a session whose kx server never came up (no kx log) is sent once more
            rec, out = run.codex('attach', rdir / (f'a{i}' if not k else f'a{i}-retry'), prompt,
                                 run.cfg['models']['attach'], 'attach',
                                 mcp={'kx': run.kx_server(sess, ac['budget_per_session'])},
                                 timeout=run.cfg['timeouts']['attach'])
            try:
                if run.ssh(f'test -s {run.hdir}/kxlog/{sess}.jsonl && echo y || echo n').strip() == 'y':
                    break
            except RuntimeError:
                break  # the check itself failed: keep the session's reply
            run.event(step='kx-unavailable', session=sess, attempt=k + 1)
            time.sleep(30)
        else:  # the clusters stay queued for a later pass instead of counting as rejected
            for x in (out or {}).get('results', []):
                x.update(outcome='kx_unavailable', nodes=[])
        rec['session'] = sess
        return rec, out

    results = _parallel(list(enumerate(batches)), one, run.cfg['workers']['attach'])
    written, refined, review = {}, {}, []
    run.attach_outcomes = []
    for (i, part), (rec, out) in zip(enumerate(batches), results):
        run.attach_outcomes += [dict(cluster=x.get('cluster'), outcome=x.get('outcome'), nodes=x.get('nodes'),
                                     note=x.get('note')) for x in (out or {}).get('results', [])]
        run.m['steps'].append(dict(rec, round=rnd, clusters=[c['id'] for c in part]))
        sess = rec.get('session') or f'{run.dir.name}-r{rnd}-a{i}'
        log = []
        try:
            log = [json.loads(x) for x in run.ssh(f'cat {run.hdir}/kxlog/{sess}.jsonl 2>/dev/null || true').splitlines()
                   if x.strip()]
        except RuntimeError:
            pass
        (rdir / f'a{i}').mkdir(parents=True, exist_ok=True)
        (rdir / f'a{i}' / 'kxlog.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in log),
                                                    encoding='utf-8')
        ok_ids, ref_ids = set(), set()
        for e in log:
            r = e.get('result') or {}
            if e.get('tool') == 'kx_submit' and r.get('ok'):
                (review.extend(r['ids']) if r.get('review') else ok_ids.update(r['ids']))
            if e.get('tool') == 'kx_refine' and r.get('ok') and r.get('fields'):
                ref_ids.add(r.get('node'))
        for x in (out or {}).get('results', []):
            ids = [n for n in x.get('nodes') or [] if n in ok_ids]
            if ids:
                written[x.get('cluster')] = ids
            rids = [n for n in x.get('nodes') or [] if n in ref_ids]
            if rids:
                refined[x.get('cluster')] = rids
        claimed = {n for x in (out or {}).get('results', []) for n in x.get('nodes') or []}
        for n in ok_ids - claimed:  # written but not attributed in the reply: credit the session's first cluster
            written.setdefault(part[0]['id'], []).append(n)
    return written, refined, review


def do_round(run, rnd, cands, tri, n, explore_tri=None):
    t0 = time.time()
    prev = [(k, r) for k, r in run.m['clips'].items() if r.get('round') == rnd]
    if prev:  # an interrupted round resumes with its clips; finished analyses are kept
        chosen = []
        for k, r in prev:
            c = cands[r['cand']]
            if r['status'] in ('queued', 'running', 'failed') and already_labelled(run, c, r['t']):
                r['status'] = 'already_labelled'
            if r['status'] != 'already_labelled':
                chosen.append((k, c, r['t'], r['why']))
        run.event(step='round-resume', round=rnd, clips=len(prev),
                  done=sum(1 for _, r in prev if r.get('status') in ('final', 'skipped')))
    else:
        if not _windows(run, cands, tri):  # the pool is labelled through: exploration alone does not go on
            return None
        k = min(max(1, round(run.cfg.get('explore', {}).get('share', 0.1) * n)), n - 1) if explore_tri else 0
        ex = explore_select(run, rnd, cands, explore_tri, k) if k else []
        chosen = select(run, rnd, cands, tri, n - len(ex)) + ex
        # Different runs can assign w0 to different spans. Keep their durable labels distinct.
        tag = hashlib.sha256(f"{run.dir}/{run.m['started']}".encode()).hexdigest()[:12]
        chosen = [(f'{clip}-{tag}', c, t, why) for clip, c, t, why in chosen]
    if not chosen:
        return finish_round(run, rnd, [], t0) if prev else None
    analyse(run, rnd, chosen, {**(explore_tri or {}), **tri})
    return finish_round(run, rnd, [x[0] for x in chosen], t0)


def finish_round(run, rnd, clips, t0):
    """Cluster, judge, attach and cite the round's final analyses; appends the round record."""
    cards = round_cards(run, rnd)
    cards_by_uid = {c['uid']: c for c in cards}
    if run.from_labels:
        run.grow_cards = cards_by_uid
    R = dict(round=rnd, clips=list(clips), cards=len(cards))
    clusters = cluster(run, rnd, cards) if cards else []
    verdicts = judge(run, rnd, clusters) if clusters else {}
    (run.dir / 'rounds' / f'r{rnd:02d}' / 'clusters.json').write_text(
        json.dumps(dict(clusters=clusters, verdicts=verdicts), ensure_ascii=False, indent=1), encoding='utf-8')
    final = [c for c in clips if run.m['clips'][c].get('status') == 'final']
    if run.from_labels:
        if set(verdicts) != {c['id'] for c in clusters}:
            raise RuntimeError('missing cluster verdicts')
        if attach_paused(run):
            raise RuntimeError('tree writes paused')
        run.treeops('label-ledger', dict(action='attaching', owner=str(run.dir), keys=run.grow_keys))
    reg = register_sources(run, final)
    run.attach_outcomes = []
    paused = attach_paused(run)
    if paused:
        run.attach_outcomes = [dict(cluster=c['id'], outcome='paused', nodes=[], note='tree writes paused')
                               for c in clusters if (verdicts.get(c['id']) or {}).get('verdict') in ('new', 'refines', 'exists')]
        written, refined, review = {}, {}, []
        run.event(step='attach-paused', round=rnd, clusters=len(run.attach_outcomes))
    else:
        written, refined, review = attach(run, rnd, clusters, verdicts, cards_by_uid) if clusters else ({}, {}, [])
    cites = []
    for cl in clusters:
        v = verdicts.get(cl['id']) or {}
        nodes = refined.get(cl['id']) or (v.get('nodes') if v.get('verdict') == 'exists' and not paused else [])
        cites += cite_requests(cl, written.get(cl['id']), nodes,
                               evidence(run, cl, cards_by_uid, run.cfg['attach']['citations_per_node']))
    cite_res = run.treeops('cite', cites, extra=['--log', f'{run.hdir}/kxlog/{run.dir.name}-r{rnd}-cite.jsonl',
                                                 '--session', f'{run.dir.name}-r{rnd}-cite', '--prompt-sha', run.sha],
                           index=f'cite-r{rnd}') if cites else []
    nodes_by_source = collections.Counter()
    for cl in clusters:
        ids = written.get(cl['id']) or []
        srcs = [run.m['clips'][cards_by_uid[u]['clip']]['source'] for u in cl['cards'] if u in cards_by_uid]
        for s in srcs:
            nodes_by_source[s] += len(ids) / max(1, len(srcs))
    for clip in R['clips']:
        rec = run.m['clips'][clip]
        rec['nodes'] = sum(len(written.get(cl['id']) or []) / max(1, len(cl['cards']))
                           for cl in clusters for u in cl['cards'] if u.startswith(clip + ':'))
    R.update(clusters=len(clusters), verdicts=dict(collections.Counter((verdicts.get(c['id']) or {}).get('verdict', 'none')
                                                                       for c in clusters)),
             written=sorted({n for v in written.values() for n in v}), refined=sorted({n for v in refined.values() for n in v}),
             review=review, sources_registered=reg, attach_outcomes=run.attach_outcomes, paused=paused, citations=dict(total=len(cites), ok=sum(1 for c in cite_res if c['ok'])),
             nodes_by_source={k: round(v, 3) for k, v in nodes_by_source.items()}, s=round(time.time() - t0, 1),
             cluster_detail=[dict(id=c['id'], branch=c['branch'], level=c['level'], parent=c['proposed_parent'],
                                  title=c['title'], cards=c['cards'], verdict=(verdicts.get(c['id']) or {}).get('verdict'),
                                  judged_parent=(verdicts.get(c['id']) or {}).get('parent'),
                                  written=written.get(c['id'], []), refined=refined.get(c['id'], []))
                             for c in clusters])
    if not run.from_labels:
        run.save_labels(links=labels.assignments(R['cluster_detail']))
    run.m['rounds'].append(R)
    run.m['rounds'].sort(key=lambda x: x['round'])
    R['tree'] = run.treeops('stats', extra=['--prefix', 'vid-'], index='stats')
    if not run.from_labels:
        check_saturation(run)
    run.save()
    run.event(step='round', round=rnd, clips=len(R['clips']), cards=len(cards), clusters=len(clusters),
              written=len(R['written']), refined=len(R['refined']), s=R['s'])
    return R


QUEUED = ('no_fitting_parent', 'budget', 'paused', 'rejected', 'kx_unavailable')  # attach outcomes kept for a later pass


def attach_paused(run):
    """Tree writes (attach, cite) wait while the file ATTACH_PAUSED sits next to the run dirs (a restructure of the
    sandbox is running); the round's clusters are queued for a re-attach pass."""
    return (run.dir.parent / 'ATTACH_PAUSED').exists()


def round_clusters(src, rnd):
    """Clusters and verdicts of a past round: clusters.json, or rebuilt from the cluster and judge replies the same
    way cluster() and judge() numbered them."""
    rdir = src.dir / 'rounds' / f'r{rnd:02d}'
    if (rdir / 'clusters.json').exists():
        d = json.loads((rdir / 'clusters.json').read_text(encoding='utf-8'))
        return d['clusters'], d['verdicts']
    uids = {c['uid'] for c in round_cards(src, rnd)}
    clusters, verdicts, k = [], {}, 0
    num = lambda p: int(re.sub(r'\D', '', p.name) or 0)
    for d in sorted((rdir / 'cluster').glob('c*'), key=num):
        out = json.loads((d / 'reply_00.json').read_text(encoding='utf-8')) if (d / 'reply_00.json').exists() else {}
        for cl in out.get('clusters', []):
            members = [u for u in cl.get('cards', []) if u in uids]
            if members:
                k += 1
                clusters.append(dict(cl, id=f'r{rnd}C{k}', cards=members))
    for d in sorted((rdir / 'judge').glob('j*'), key=num):
        out = json.loads((d / 'reply_00.json').read_text(encoding='utf-8')) if (d / 'reply_00.json').exists() else {}
        for v in out.get('verdicts', []):
            verdicts[v.get('cluster')] = v
    return clusters, verdicts


def retried(outcome, retry=(), only=()):
    """Whether a pass into a pass dir takes a cluster queued in its source run, given the cluster's last outcome in
    that pass dir (None: not tried there yet): yes unless an earlier pass placed it (an outcome outside QUEUED and
    `retry`); with `only`, just those whose last outcome is one of `only`."""
    if only:
        return outcome in only
    return outcome is None or outcome in QUEUED + tuple(retry)


def reattach(run, sources, retry=(), only=()):
    """Attach again every queued cluster (outcome in QUEUED) of the source runs; one record in run.m['rounds'].
    Clusters whose last outcome in this pass dir is in `retry` (e.g. review, once the tree has a graded ladder) are
    tried again too. `only` keeps just the clusters whose last outcome in this pass dir is one of those (e.g.
    kx_unavailable after a session that never had its tools)."""
    t0 = time.time()
    clusters, verdicts, cards_by_uid, origin = [], {}, {}, {}
    last = {x['cluster']: x.get('outcome') for R in run.m['rounds'] for x in R.get('attach_outcomes', [])}
    for folder in sources:
        src = type('Src', (), {})()
        src.dir = Path(folder).resolve()
        src.m = json.loads((src.dir / 'manifest.json').read_text(encoding='utf-8'))
        src.from_labels = src.m.get('mode') == 'grow'
        for R in src.m['rounds']:
            if R.get('kind') == 'reattach':
                continue
            queued = {x['cluster'] for x in R.get('attach_outcomes', []) if x.get('outcome') in QUEUED}
            if not queued:
                continue
            cls, vs = round_clusters(src, R['round'])
            for c in round_cards(src, R['round']):
                cards_by_uid[c['uid']] = c
            for c in cls:
                cid = f"{src.dir.name}-{c['id']}"
                if c['id'] in queued and c['id'] in vs and retried(last.get(cid), retry, only):
                    clusters.append(dict(c, id=cid))
                    verdicts[cid] = vs[c['id']]
                    origin[cid] = dict(run=src.dir.name, round=R['round'], cluster=c['id'], from_labels=src.from_labels)
        chosen = {uid.rsplit(':', 1)[0] for c in clusters if origin[c['id']]['run'] == src.dir.name
                  for uid in c['cards']}
        if chosen and not src.from_labels:
            records, missing = labels.recover(src.dir, {k: src.m['clips'][k] for k in chosen}, src.m['code_sha'])
            if missing:
                raise ValueError(f'missing analyses for reattach: {missing}')
            previous = labels.assignments(c for r in src.m['rounds'] for c in r.get('cluster_detail', []))
            run.save_labels(records=records, links={r['source']: previous.get(r['source'], {}) for r in records},
                            seed=True)
    rnd = len(run.m['rounds']) + 1
    run.event(step='reattach-start', round=rnd, clusters=len(clusters), sources=[str(x) for x in sources])
    if attach_paused(run):
        raise SystemExit('tree writes are paused (ATTACH_PAUSED); re-attach later')
    run.attach_outcomes = []
    written, refined, review = attach(run, rnd, clusters, verdicts, cards_by_uid) if clusters else ({}, {}, [])
    cites = []
    for cl in clusters:
        v = verdicts[cl['id']]
        nodes = refined.get(cl['id']) or (v.get('nodes') or [] if v.get('verdict') == 'exists' else [])  # paused 'exists': cite only
        cites += cite_requests(cl, written.get(cl['id']), nodes,
                               evidence(run, cl, cards_by_uid, run.cfg['attach']['citations_per_node']))
    cite_res = run.treeops('cite', cites, extra=['--log', f'{run.hdir}/kxlog/{run.dir.name}-r{rnd}-cite.jsonl',
                                                 '--session', f'{run.dir.name}-r{rnd}-cite', '--prompt-sha', run.sha],
                           index=f'cite-r{rnd}') if cites else []
    details = [dict(id=origin[c['id']]['cluster'], cards=c['cards'], written=written.get(c['id'], []),
                    refined=refined.get(c['id'], [])) for c in clusters]
    legacy = [d for d, c in zip(details, clusters) if not origin[c['id']]['from_labels']]
    if legacy:
        run.save_labels(links=labels.assignments(legacy))
    R = dict(round=rnd, kind='reattach', clips=[], cards=0, clusters=len(clusters), origin=origin,
             written=sorted({n for v in written.values() for n in v}), refined=sorted({n for v in refined.values() for n in v}),
             review=review, attach_outcomes=run.attach_outcomes,
             citations=dict(total=len(cites), ok=sum(1 for c in cite_res if c['ok'])), s=round(time.time() - t0, 1),
             verdicts=dict(collections.Counter(v.get('verdict') for v in verdicts.values())))
    run.m['rounds'].append(R)
    R['tree'] = run.treeops('stats', extra=['--prefix', 'vid-'], index='stats')
    run.save()
    run.event(step='round', round=rnd, kind='reattach', clusters=len(clusters), written=len(R['written']),
              refined=len(R['refined']), s=R['s'])
    return R


def swap_saturated(run, by, picked_ids):
    """The selection pool keeps about its hours: the recordings of saturated sources, and of sources whose recent
    new nodes per clip are clearly below the run median (config saturation.low_growth_factor), leave it (their
    labelled clips stay) and the same hours are picked from the fresh recordings (run.m['fresh']). Returns whether
    the pool changed."""
    sc = run.cfg['saturation']
    growth = source_growth(run)
    rates = sorted(g['recent_nodes_per_clip'] for g in growth.values() if g['clips'] >= sc['min_clips'])
    median = rates[len(rates) // 2] if rates else 0.0
    sat = {r['source'] for r in run.m['fetch_requests']} - {x['source'] for x in run.m.get('returns', [])}
    low = {s for s, g in growth.items() if g['clips'] >= sc['min_clips'] and
           g['recent_nodes_per_clip'] < sc.get('low_growth_factor', 0.5) * median} - sat
    used = {r['cand'] for r in run.m['clips'].values()}
    out = [i for i in picked_ids if by[i]['source'] in sat | low]
    if not out:
        return False
    hours = sum(by[i]['duration_s'] for i in out) / 3600
    add = pick(run, [by[i] for i in run.m.get('fresh', []) if i in by and i not in picked_ids
                     and by[i]['source'] not in sat | low], hours)  # new files of a dropped source stay out
    picked_ids[:] = [i for i in picked_ids if i not in out] + [c['id'] for c in add]
    srcs = sorted({by[i]['source'] for i in out})
    rec = dict(t=now(), out=len(out), out_labelled_from=sum(1 for i in out if i in used), out_hours=round(hours, 2),
               out_sources=srcs,
               why={s: dict(growth.get(s, {}), reason='saturated' if s in sat else 'below half the median')
                    for s in srcs}, median_nodes_per_clip=median,
               added=len(add), added_hours=round(sum(c['duration_s'] for c in add) / 3600, 2),
               added_by_source=dict(collections.Counter(c['source'] for c in add)))
    run.m.setdefault('swaps', []).append(rec)
    run.event(step='swap', **rec)
    return True


def check_saturation(run):
    """Saturated sources (recent growth per clip under the threshold) go to the fetch queue as a request once."""
    sc = run.cfg['saturation']
    for s, g in source_growth(run).items():
        if g['clips'] >= sc['min_clips'] and g['recent_nodes_per_clip'] < sc['nodes_per_clip'] and \
                s not in [x['source'] for x in run.m['fetch_requests']]:
            req = dict(t=now(), source=s, growth=g, ask=f'more in-the-wild video unlike {s}: other activities, '
                       f'materials, settings or regions than this source covers')
            run.m['fetch_requests'].append(req)
            fq = Path(sc['fetch_queue'])
            if fq.exists():
                text = fq.read_text(encoding='utf-8')
                head = '## requests from video pipeline'
                if head not in text:
                    text = text.rstrip() + f'\n\n{head}\n'
                text = text.rstrip() + (f"\n- {req['t']} run {run.dir.name}: source `{s}` saturated "
                                        f"({g['recent_nodes_per_clip']} new nodes per clip over its last rounds, "
                                        f"{g['clips']} clips). Wanted: {req['ask']}.\n")
                fq.write_text(text, encoding='utf-8')
            run.event(step='saturation', source=s, growth=g)


def judge_queue(run):
    """The judge pass over the tree's queued proposals (text/passes.py judge) at the end of a run, when the config has
    `judge_queue` {max_credits, parallel}: the ladder queues first splits of empty level-3 categories and other high
    changes, and continuous growth is otherwise never judged. It uses this run's tree host, tree and Codex settings
    (<run>/judge/run.json), costs nothing when the queue is empty, and is one manifest step with its credits; a
    failure is an event, never the end of the run."""
    jq = run.cfg.get('judge_queue')
    if not jq or run.host == 'local':
        return None
    from ars.agent_workflows_verified.flows.knowledge_growth.text import common as text_common, passes
    local = run.dir / 'judge'
    local.mkdir(parents=True, exist_ok=True)
    spec = dict(host=run.host['ssh'], python=run.host['python'], src=run.host['src'], root=run.tree['root'], units='',
                work=f'{run.hdir}/judge', codex=run.cfg['codex'], proxy=run.cfg.get('proxy'), local=str(local),
                codex_backend=run.cfg.get('codex_backend'),
                codex_api_fallback_s=run.cfg.get('codex_api_fallback_s', codex_backend.FALLBACK_S))
    (local / 'run.json').write_text(json.dumps(spec, indent=1) + '\n', encoding='utf-8')
    run.stage('judge-queue')
    t0 = time.time()
    try:
        out = passes.judge(text_common.Run(local / 'run.json'), text_common.load_config(),
                           max_credits=jq['max_credits'], parallel=jq.get('parallel', 3))
    except Exception as e:  # keep the run's result; the next run judges the queue again
        run.event(step='judge-queue', error=repr(e)[-600:])
        return None
    rec = dict(step='judge-queue', credits=out['credits'], sessions=out['sessions'], queued=out['queued'],
               status=out['status'], wall_s=round(time.time() - t0, 1))
    with _LOCK:
        run.m['steps'].append(rec)
    run.save()
    run.event(**rec)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (['label'], ['grow'], ['clips']):
        from ars.agent_workflows_verified.flows.knowledge_growth.video import stages
        return stages.main(argv, Run, analyse, finish_round)
    p = argparse.ArgumentParser(prog='video-pipeline', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    p.add_argument('--config', default=os.environ.get('ARS_KNOWLEDGE_VIDEO_CONFIG', str(HERE / 'config.json')))
    p.add_argument('--hours', type=float, help='footage budget (recordings triaged)')
    p.add_argument('--clips', type=int, help='stop after this many clips')
    p.add_argument('--per-round', type=int)
    p.add_argument('--rounds', type=int, default=99)
    p.add_argument('--only', nargs='*')
    p.add_argument('--allow-relabel', action='store_true', help='include previously labelled windows')
    p.add_argument('--replace-saturated', action='store_true',
                   help='swap the unlabelled recordings of saturated sources for as many hours of recordings that are '
                        'new on the source disk since the first discovery')
    p.add_argument('--max-recording-s', type=float, help='longest recording a pick may take (config pick.max_recording_s)')
    p.add_argument('--reattach', nargs='+', metavar='SOURCE_RUN',
                   help='attach again the queued clusters (crowded parent, spent budget) of these runs, into --run')
    p.add_argument('--retry', nargs='*', default=[], choices=['review'],
                   help='with --reattach: also the clusters this pass dir last sent to review')
    p.add_argument('--only-outcome', nargs='+', default=[], choices=list(QUEUED),
                   help='with --reattach: only the clusters whose last outcome in this pass dir is one of these')
    a = p.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))
    if a.only:
        cfg['only_sources'] = a.only
    if a.max_recording_s:
        cfg['pick']['max_recording_s'] = a.max_recording_s
    run = Run(a.run, cfg)
    try:
        return run_pipeline(a, run)
    finally:
        if run.frame_worker is not None:
            run.frame_worker.close()


def run_pipeline(a, run):
    cfg = run.cfg
    if a.reattach:
        run.stage('reattach')
        reattach(run, a.reattach, a.retry, a.only_outcome)
        judge_queue(run)
        run.m['finished'] = now()
        run.save()
        return 0
    run.outline = run.treeops('outline', extra=['--depth', str(cfg['outline_depth'])], index='outline')
    if (run.dir / 'cands.jsonl').exists():
        with (run.dir / 'cands.jsonl').open(encoding='utf-8') as f:
            cands = [json.loads(x) for x in f]
    else:
        cands = discover(run)
    ppath = run.dir / 'picked.json'
    run.load_labelled(a.allow_relabel)
    if ppath.exists():
        picked_ids = json.loads(ppath.read_text(encoding='utf-8'))
    else:
        run.stage('pick')
        picked_ids = [c['id'] for c in pick(run, cands, a.hours or cfg['pick']['hours'])]
        ppath.write_text(json.dumps(picked_ids), encoding='utf-8')
    if a.replace_saturated and 'fresh' not in run.m:  # recordings fetched since the first discovery
        old = {c['id'] for c in cands}
        cands = discover(run)
        run.m['fresh'] = [c['id'] for c in cands if c['id'] not in old]
    by = {c['id']: c for c in cands}
    picked = [by[i] for i in picked_ids if i in by]
    run.m['picked'] = dict(recordings=len(picked), hours=round(sum(c['duration_s'] for c in picked) / 3600, 2),
                           by_source=dict(collections.Counter(c['source'] for c in picked)))
    run.save()
    (run.dir / 'STOP').unlink(missing_ok=True)
    tri = triage(run, picked)
    for R in list(run.m['rounds']):  # a round recorded while its cluster requests all failed is done again
        cl = [s for s in run.m['steps'] if s.get('round') == R['round'] and s['step'] == 'cluster']
        if R.get('cards') and cl and not any(s.get('reply_ok') for s in cl):
            run.m['rounds'].remove(R)
            run.event(step='round-redo', round=R['round'], reason='every cluster request had failed')
            finish_round(run, R['round'], R['clips'], time.time())
    recorded = {r['round'] for r in run.m['rounds']}
    pending = collections.defaultdict(dict)
    for clip, rec in run.m['clips'].items():
        if rec['round'] not in recorded:
            pending[rec['round']][clip] = rec
    for rnd, clips in sorted(pending.items()):
        if any(r['status'] in ('queued', 'running') for r in clips.values()):
            do_round(run, rnd, by, tri, len(clips))
            continue
        # A worker may have checkpointed the analysis just before its label write failed.
        saved = {k: r for k, r in clips.items() if r['status'] != 'already_labelled'
                 and (r['status'] in ('final', 'skipped') or Path(r['analysis']).is_file())}
        records, missing = labels.recover(run.dir, saved, run.m['code_sha'])
        if missing:
            raise ValueError(f'missing analyses for round {rnd}: {missing}')
        run.save_labels(records=records)
        for row in records:
            clips[row['source'].removeprefix('vid-')]['window_s'] = row['window_s']
        run.event(step='round-resume', round=rnd, clips=len(clips))
        finish_round(run, rnd, clips, time.time())
    per = a.per_round or cfg['rounds']['clips_per_round']
    rnd = len(run.m['rounds'])
    while rnd < a.rounds:
        run.load_labelled(a.allow_relabel)
        if a.replace_saturated and (explore_returns(run, by, tri, picked_ids) | swap_saturated(run, by, picked_ids)):
            ppath.write_text(json.dumps(picked_ids), encoding='utf-8')
            picked = [by[i] for i in picked_ids]
            run.m['picked'].update(recordings=len(picked), hours=round(sum(c['duration_s'] for c in picked) / 3600, 2),
                                   by_source=dict(collections.Counter(c['source'] for c in picked)))
            tri = triage(run, picked)
        if (run.dir / 'STOP').exists():  # a clean stop between rounds (the file is removed on the next start)
            run.event(step='stop', after_round=rnd)
            break
        done = sum(1 for r in run.m['clips'].values() if r.get('status') in ('final', 'skipped', 'failed'))
        if a.clips and done >= a.clips:
            break
        rnd += 1
        n = min(per, a.clips - done) if a.clips else per
        pool = set(picked_ids)
        if do_round(run, rnd, by, {k: v for k, v in tri.items() if k in pool}, n,
                    explore_tri={k: v for k, v in tri.items() if k not in pool} if a.replace_saturated else None) is None:
            break
    if not (run.dir / 'STOP').exists():
        judge_queue(run)
    run.m['finished'] = now()
    run.save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
