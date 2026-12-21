"""Shared pieces of the text pipeline drivers: the run settings, prompts, `codex exec` and its token accounting, and
commands on the host that holds the tree. Drivers run where Codex runs; the tree, the source store
and the kx server stay on the tree host and are reached over ssh. Python 3.9 compatible."""
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.expand import session
from ars.base.contracts.agent import codex_backend

HERE = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get('ARS_KNOWLEDGE_TEXT_CONFIG', HERE / 'config.json'))
PROMPTS = HERE / 'prompts'
_SLOT = re.compile(r'\{\{(\w+)\}\}')
CAPPED = -3  # exit code of a session stopped at its credit cap
POLL_S = 5  # how often a running session's spend is read


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


WEB = {False: 'Web search is off in this run.',
       True: 'Web search is on in this session; use it as the role below says.'}


def render(name, **values):
    """prompts/<name>.md with every {{placeholder}} filled; a missing or unknown value is an error."""
    text = (PROMPTS / f'{name}.md').read_text(encoding='utf-8')
    slots = set(_SLOT.findall(text))
    if slots != set(values):
        raise KeyError(f'{name}: missing {sorted(slots - set(values))}, unknown {sorted(set(values) - slots)}')
    return _SLOT.sub(lambda m: str(values[m.group(1)]), text)


class Run:
    """Host settings of one run (a JSON file outside the repo):
    {"host": ssh alias of the tree host, "python": its interpreter, "src": the checkout's src/ there,
     "root": the tree root there, "units": the docs.py output dir there, "work": the remote run dir,
     "codex": local codex executable, "proxy": proxy for the codex child only (or null), "local": local run dir,
     optional "kx_route": "ssh" (default: one ssh per session's kx server) or "tunnel" (the kx_service on the tree
     host, reached through a forwarded "kx_port"; expand/kx_service.py), optional "codex_backend": "account" (default)
     or "api" with "codex_api_fallback_s" (base/contracts/agent/codex_backend.py)}"""

    def __init__(self, path):
        self.path = Path(path)
        self.__dict__.update(json.loads(self.path.read_text(encoding='utf-8')))
        self.local = Path(self.local)
        self.kx_route = self.__dict__.get('kx_route') or 'ssh'
        if self.kx_route not in ('ssh', 'tunnel'):
            raise ValueError(f'kx_route is ssh or tunnel, not {self.kx_route!r}')
        self.ssh = shutil.which('ssh') or 'ssh'
        self.backend = codex_backend.Backend(self.__dict__.get('codex_backend'),
                                             fallback_s=self.__dict__.get('codex_api_fallback_s', codex_backend.FALLBACK_S))

    def remote_argv(self, argv, env='CUDA_VISIBLE_DEVICES='):
        """argv of an ssh call that runs `argv` on the tree host (CPU only, src/ on the import path)."""
        line = ' '.join(shlex.quote(str(x)) for x in argv)
        return [self.ssh, '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', self.host,
                f'cd {shlex.quote(self.src)} && env {env} PYTHONPATH={shlex.quote(self.src)} {line}']

    def py(self, module, *args, timeout=300, stdin=None):
        """Run `python -m module args` on the tree host; returns stdout (raises on a non-zero exit)."""
        argv = self.remote_argv([self.python, '-B', '-m', module, *args])
        r = subprocess.run(argv, input=stdin, capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=timeout)
        if r.returncode:
            raise RuntimeError(f'{module} {args[:2]}: exit {r.returncode}: {(r.stderr or r.stdout)[-1500:]}')
        return r.stdout


class Budget:
    """A credit ceiling for parallel sessions: a session starts only while what is spent plus a high estimate of
    every session in flight and of the new one (the 90th percentile of the costs so far, seeded from earlier sessions
    of the same kind) stays within the cap, so sessions in flight, an expensive one among them, cannot carry the total
    past it. (The median let a 4.9-credit session among ~2-credit ones overshoot a cap of 8 by 2.4.)"""

    def __init__(self, cap, spent=0.0, seed=()):
        self.cap, self.spent, self.inflight = cap, float(spent), 0
        self.costs = [c for c in seed if c]
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self.cap is not None:
                expect = p90(self.costs)
                if self.spent >= self.cap or self.spent + (self.inflight + 1) * expect > self.cap:
                    return False
            self.inflight += 1
            return True

    def finish(self, credits):
        with self._lock:
            self.inflight -= 1
            self.spent += credits or 0
            if credits:
                self.costs.append(credits)


def p90(costs):
    """The 90th percentile (linear, inclusive) of `costs`; the one cost when there is one, 0 when none."""
    if len(costs) < 2:
        return float(costs[0]) if costs else 0.0
    return statistics.quantiles(costs, n=10, method='inclusive')[-1]


def placed(r):
    """Whether an attach or reattach session record counts as done: it exited 0, or was stopped at its credit cap
    (its writes stand; a rerun would spend the cap again), and called a kx tool (a session that never had its tools
    ends normally too, having placed nothing)."""
    return r.get('exit') in (0, CAPPED) and any(k.startswith('kx_') for k in r.get('calls') or {})


def codex_argv(run, model, workdir, *, effort, codex_cfg, server=None):
    """`codex exec` for one session, reading the prompt from stdin, JSON events; the per-session sandbox, network
    and web-search settings, the reasoning effort, and the kx MCP server when given (an argv)."""
    if not model:
        raise ValueError('Set the model in the knowledge text configuration')
    argv = [run.codex] + (['--search'] if codex_cfg['web_search'] == 'live' else []) + [
        'exec', '-m', model, '--sandbox', codex_cfg['sandbox'], '--skip-git-repo-check', '--json', '-C', str(workdir),
        '-c', 'features.apps=false', '-c', f'web_search={json.dumps(codex_cfg["web_search"])}',
        '-c', f'sandbox_workspace_write.network_access={json.dumps(bool(codex_cfg["network_access"]))}',
        '-c', f'model_reasoning_effort={json.dumps(effort)}']
    if server:
        argv += session.mcp_flags('kx', server)
    return argv + ['-']


def rollout_usage(thread, codex_home=None):
    """The running total token usage Codex has recorded for a thread in its rollout file (`codex_home`, else
    CODEX_HOME, default ~/.codex, under sessions/), or None before its first model call. `codex exec --json` reports
    usage only at the end of the turn, so a running session's spend is read here."""
    home = Path(codex_home or os.environ.get('CODEX_HOME') or Path.home() / '.codex') / 'sessions'
    last = None
    for f in home.glob(f'*/*/*/rollout-*-{thread}.jsonl'):
        for line in f.read_text(encoding='utf-8', errors='replace').splitlines():
            if '"token_count"' in line:
                try:
                    last = json.loads(line)['payload']['info']['total_token_usage']
                except (ValueError, KeyError, TypeError):
                    pass
    return last


def _kill(p):
    if os.name == 'nt':  # codex.exe and its MCP server children
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)
    else:
        p.kill()


def run_codex(run, argv, prompt, cwd, timeout, *, cap=None, price=None):
    """(events text, stderr, exit code, wall seconds); the proxy is set on the codex child only. With `cap` and
    `price` (token usage -> credits), the session is stopped once its running usage prices above `cap`: exit CAPPED,
    stderr ending 'credit cap', and that usage appended to the events as a `turn.stopped` line, so usage() counts it.
    On the api backend (Run `codex_backend`) the session runs on the api; a service-side failure is retried until
    failures have lasted the fallback window, then the session runs again on the account (Codex itself keeps waiting
    for an unreachable service), or, on a host without an account, ends as "api unavailable" (stderr says so). The
    events then end with an `ars.backend` line: the backend that answered, every attempt and the switch."""
    backend = getattr(run, 'backend', None)
    if not isinstance(backend, codex_backend.Backend) or backend.name != codex_backend.API:
        return _run_once(run, argv, prompt, cwd, timeout, cap, price)
    attempts, switch, t0 = [], None, time.time()
    while True:
        exe, extra, env = backend.launch(argv[0], _child_env(run))
        seen, state = [0], {}

        def watch(out):  # failure events of a running api session; True stops it to relaunch on the account
            lines, seen[0] = out[seen[0]:], len(out)
            for e in map(_event, lines):
                if e.get('type') == 'error' and codex_backend.failure(str(e.get('message') or '')):
                    wait, state['switch'] = backend.failed(str(e['message']), dir=str(cwd))
                    if wait is None:
                        return True
                elif e.get('type') in ('item.started', 'item.completed', 'turn.completed') and \
                        (e.get('item') or {}).get('type') != 'error':
                    backend.ok()
            return False

        events, err, code, wall = _run_once(run, [exe] + argv[1:-1] + extra + argv[-1:], prompt, cwd, timeout, cap,
                                            price, watch if extra else None, env)
        error = '' if code in (0, -1, CAPPED) else _service_failure(events, err)
        attempts.append({'backend': codex_backend.API if extra else codex_backend.ACCOUNT, 'exit': code,
                         'wall_s': round(wall, 1), 'error': error})
        if not extra or not error:
            break
        # the watch already gave the api up, else this ended launch counts as one more failure
        wait, made = (None, state['switch']) if state.get('switch') else backend.failed(error, dir=str(cwd))
        switch = made or switch
        if made and made['to'] != codex_backend.ACCOUNT:
            err = f"api unavailable after {made['after_s']} s: {error}\n{err}"
            break
        if wait:
            time.sleep(wait)
    line = {'type': 'ars.backend', 'backend': attempts[-1]['backend'], 'attempts': attempts}
    if switch:
        line['switch'] = switch
    return events + json.dumps(line) + '\n', codex_backend.redact(err), code, time.time() - t0


def _service_failure(events, err):
    """The last service-side failure an ended session reports (its error events, else its stderr), or ''."""
    for e in map(_event, reversed(events.splitlines())):
        if e.get('type') in ('error', 'turn.failed'):
            found = codex_backend.failure(str(e.get('message') or (e.get('error') or {}).get('message') or ''))
            if found:
                return found
    return codex_backend.failure(err[-2000:])


def _child_env(run):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if run.proxy:
        env.update(HTTPS_PROXY=run.proxy, HTTP_PROXY=run.proxy, ALL_PROXY='')
    return env


def _run_once(run, argv, prompt, cwd, timeout, cap, price, watch=None, env=None):
    env = env or _child_env(run)
    t0 = time.time()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding='utf-8', errors='replace', env=env, cwd=str(cwd))
    out, err = [], []
    readers = [threading.Thread(target=lambda s, b: b.extend(s), args=a, daemon=True)
               for a in ((p.stdout, out), (p.stderr, err))]
    for r in readers:
        r.start()
    p.stdin.write(prompt)
    p.stdin.close()
    thread, stop, used = None, None, None
    while stop is None:
        try:
            p.wait(timeout=POLL_S)
            break
        except subprocess.TimeoutExpired:
            pass
        if time.time() - t0 > timeout:
            stop = 'timeout'
        elif watch is not None and watch(list(out)):
            stop = 'api fallback'
        elif cap is not None:
            if thread is None:
                started = [e for e in map(_event, list(out)) if e.get('type') == 'thread.started']
                thread = started[0].get('thread_id') if started else None
            used = rollout_usage(thread, env.get('CODEX_HOME')) if thread else None
            if used and (price(used) or 0) > cap:
                stop = 'credit cap'
    if stop:
        _kill(p)
        p.wait()
    for r in readers:
        r.join()
    p.stdout.close()
    p.stderr.close()
    if stop == 'credit cap':
        out.append(json.dumps({'type': 'turn.stopped', 'reason': stop, 'usage': used}) + '\n')
    code = {'timeout': -1, 'credit cap': CAPPED}.get(stop, p.returncode)
    return ''.join(out), ''.join(err) + (f'\n{stop}' if stop else ''), code, time.time() - t0


def _event(line):
    try:
        e = json.loads(line)
    except ValueError:
        return {}
    return e if isinstance(e, dict) else {}


def usage(events):
    """(summed token usage, last agent message, tool-call counts) of a --json event stream."""
    total, reply, calls = {}, '', {}
    for line in events.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict):
            continue
        u = e.get('usage')
        if isinstance(u, dict):
            for k, v in u.items():
                if isinstance(v, int):
                    total[k] = total.get(k, 0) + v
        item = e.get('item')
        if isinstance(item, dict) and e.get('type') == 'item.completed':
            if item.get('type') in ('agent_message', 'assistant_message') and item.get('text'):
                reply = item['text']
            name = item.get('tool') or item.get('name') or item.get('type')
            calls[name] = calls.get(name, 0) + 1
    return total, reply, calls


def credits(model, tokens, config):
    """Credits of one session from its token usage (uncached input, cached input, output)."""
    rate = config['credits_per_million'].get(model)
    if not rate:
        return None
    cached = tokens.get('cached_input_tokens', 0)
    fresh = max(tokens.get('input_tokens', 0) - cached, 0)
    return round((fresh * rate[0] + cached * rate[1] + tokens.get('output_tokens', 0) * rate[2]) / 1e6, 4)
