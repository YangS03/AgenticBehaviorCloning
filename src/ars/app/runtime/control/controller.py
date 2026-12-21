"""Worker command `controller_run` (agent tool ars_run_controller): an agent's controller module in a child process.

The module (controller_child.py runs it) defines `init(ctx)` (optional; a returned dict starts `mem`) and
`step(obs, mem) -> (cmd | None, stop_reason | None)`. Every `every` control steps the worker reads the `observe`
specs (the step-watch readers: body_pose, relative_pose, contact, joint, actuator, tcp), asks the child, and applies
`cmd` through the same validated path as the `actuators` / `tcp_target` commands; the command is held until the next
one. With `own_robot` (an evaluated agent's run) a command may leave out its instance, and `tcp` is a pose in that robot's
base frame. With `arms` (an evaluated agent with several arms) `cmd` is {arm: such a command}. The run ends at `max_steps`, at the controller's stop reason, a watcher's stop rule, an interrupt or pause, an
exception or a step past `step_timeout_s` in the child, a refused command, or past `wall_s`. Steps go through the
owner's motion runner (like a gripper ramp), so a replay of the journal row re-runs the same source to the same step.
While physics plays, the run keeps the play pace; a `require_running` run (a session without sim-time) refuses to
start on paused physics."""
import json
import math
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from ars.base.contracts.protocol.commands import Command
from ars.base.contracts.validate import number
from ars.base.contracts.world_frame import compose_pose, normalized
from . import controller_sandbox
from ars.world.physics.probes.step_watch import Watcher

CHILD = Path(__file__).with_name('controller_child.py')
ROWS = 1024          # trajectory rows kept per observation (then every other row, kept_every doubles)
MEM_CHARS = 8000     # JSON characters of `mem` returned
TEXT_CHARS = 4000    # traceback and log tail


class Child:
    """The controller process; `ask` sends one message and waits for its reply line (TimeoutError past `timeout`)."""

    def __init__(self, restricted=False, source=''):
        self.directory = None
        argv = [sys.executable, '-I', '-B', str(CHILD)]
        if restricted:
            self.directory = tempfile.TemporaryDirectory(prefix='ars-controller-')
            path = Path(self.directory.name)
            (path / 'controller.py').write_text(source, encoding='utf-8')
            argv = controller_sandbox.argv(CHILD, path)
        self.proc = subprocess.Popen(argv, env={} if restricted else None, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
        self.replies = queue.Queue(maxsize=2 if restricted else 0)
        self.log = deque(maxlen=200)
        self.stdout_reader = threading.Thread(target=self._replies, args=(restricted,), daemon=True)
        self.stderr_reader = threading.Thread(target=self._logs, daemon=True)
        self.stdout_reader.start()
        self.stderr_reader.start()

    def _replies(self, restricted):
        for line in iter(lambda: self.proc.stdout.readline(1 << 20 if restricted else -1), ''):
            try:
                if restricted and not line.endswith('\n'):
                    break
                self.replies.put_nowait(line)
            except queue.Full:
                break
        else:
            self.replies.put(None)
            return
        self.proc.kill()

    def _logs(self):
        for line in iter(lambda: self.proc.stderr.readline(TEXT_CHARS), ''):
            self.log.append(line)

    def ask(self, message, timeout):
        self.proc.stdin.write(json.dumps(message, allow_nan=True) + '\n')
        self.proc.stdin.flush()
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if line is None:
            raise EOFError('controller process exited')
        return json.loads(line)

    def close(self):
        """`mem` from a still answering child (None otherwise); the process is ended either way."""
        mem = None
        try:
            if self.proc.poll() is None:
                mem = self.ask(dict(op='end'), 2.).get('mem')
        except (TimeoutError, EOFError, OSError, ValueError):
            pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.stderr_reader.join(timeout=1.)
        if self.directory is not None:
            self.directory.cleanup()
        return mem

    def log_tail(self):
        return ''.join(line for line in self.log if line is not None)[-TEXT_CHARS:]


def _stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(mean=round(statistics.fmean(values), 4), p50=round(ordered[len(ordered) // 2], 4),
                p95=round(ordered[min(len(ordered) - 1, int(len(ordered) * .95))], 4), max=round(ordered[-1], 4))


def _commands(cmd):
    """[(name, payload)] of one controller answer: {actuators: {...}} and/or {tcp: {...}}, each a dict or a list."""
    if cmd is None:
        return []
    if not isinstance(cmd, dict) or not cmd or set(cmd) - {'actuators', 'tcp'}:
        raise ValueError("cmd must be None or {'actuators': {instance, values}} and/or {'tcp': {instance, position, quaternion, tcp?}}")
    out = []
    for key, name in (('actuators', 'actuators'), ('tcp', 'tcp_target')):
        for payload in ([] if key not in cmd else cmd[key] if isinstance(cmd[key], list) else [cmd[key]]):
            if not isinstance(payload, dict):
                raise ValueError(f'cmd {key} must be an object')
            out.append((name, payload))
    return out


def _own_robot(name, payload, instance, own):
    """A command of a session with one robot: its instance filled in, a base-frame TCP pose moved to the world."""
    payload = {'instance': instance, **payload}
    if name == 'actuators':
        if set(payload) != {'instance', 'values'}:
            raise ValueError("actuators takes {'values': {actuator: target}}")
        return payload
    if set(payload) - {'tcp'} != {'instance', 'position', 'quaternion'}:
        raise ValueError("tcp takes {'position': [x, y, z], 'quaternion': [x, y, z, w]} in the robot base frame")
    position, quaternion = ([number(v, f'tcp {k}') for v in payload[k]] for k in ('position', 'quaternion'))
    if len(position) != 3 or len(quaternion) != 4 or abs(math.hypot(*quaternion) - 1) > .05:
        raise ValueError(f'tcp needs 3 position values and a unit quaternion [x, y, z, w]; got {position} and {quaternion}')
    pose = compose_pose(own['base_pose'], [*position, *normalized(quaternion)])
    return dict(tcp=own['tcp'], **{k: v for k, v in payload.items() if k == 'instance'}, position=list(pose[:3]),
                quaternion=normalized(pose[3:])) | ({'tcp': payload['tcp']} if 'tcp' in payload else {})


def _arm_commands(cmd, arms):
    """[(name, payload)] of {arm: {actuators, tcp}}: every arm drives its own actuators and TCP, all at the same step."""
    if cmd is None:
        return []
    if not isinstance(cmd, dict) or not cmd or set(cmd) - set(arms):
        raise ValueError(f"cmd must be None or an object with commands for {list(arms)}, e.g. "
                         f"{{'{next(iter(arms))}': {{'actuators': {{'values': {{actuator: target}}}}}}}}")
    out = []
    for name, own in arms.items():
        try:
            for key, payload in _commands(cmd.get(name)):
                extra = set(payload) - ({'values'} if key == 'actuators' else {'position', 'quaternion'})
                if extra:
                    raise ValueError(f'{"actuators" if key == "actuators" else "tcp"} does not take {sorted(extra)}')
                payload = _own_robot(key, payload, own['instance'], own)
                if key == 'actuators':
                    unknown = sorted(set(payload['values']) - set(own['actuators'])) if isinstance(payload['values'], dict) else []
                    if unknown:
                        raise ValueError(f'actuators {unknown} are not on this arm')
                    if own['shared']:
                        payload['tcp'] = own['tcp']
                out.append((key, payload))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{name}: {exc}') from None
    return out


def run_controller(service, command):
    e, p = service.execution, command.payload
    if service.checkpoints:
        raise ValueError('a controller run requires non-checkpoint physics')
    if service.motion_runner is None:
        raise ValueError('a controller run requires the worker owner scheduler')
    if p.get('require_running') and not service.running:
        raise ValueError('physics is paused: this session runs a controller only while physics plays')
    allowed = p.get('robots')
    observers = {}
    for spec in p.get('observe', []):
        if not isinstance(spec, dict) or not isinstance(spec.get('name'), str) or spec['name'] in observers \
                or spec['name'] in ('step', 'time_s') or 'stop' in spec or 'every' in spec:
            raise ValueError('observe entries need a unique name (not step/time_s) and a kind; no every or stop')
        try:
            fields, read = service.watch.reader(spec)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"observe {spec['name']!r}: missing or invalid {exc}") from None
        except ValueError as exc:
            raise ValueError(f"observe {spec['name']!r}: {exc}") from None
        observers[spec['name']] = Watcher(spec, fields, read, rows=ROWS)
    every, hz = p.get('every', 1), e.config.control_hz
    robots = {b.instance: dict(actuators=list(b.ranges), ranges={k: list(v) if v else None for k, v in b.ranges.items()})
              for b in e.model_bindings if allowed is None or b.instance in allowed}
    ctx = dict(params=p.get('params', {}), control_hz=hz, every=every, max_steps=p['max_steps'], robots=robots,
               observe={name: w.fields for name, w in observers.items()}, step=e.step_count)
    service.interrupt_history('controller');service.history.boundary('controller')
    arms = p.get('arms')
    if arms:
        ranges = {b.instance: b.ranges for b in e.model_bindings}
        ctx.pop('robots')
        ctx['arms'] = {name: dict(actuators=arm['actuators'], ranges={a: list(r) if (r := ranges[arm['instance']][a]) else None
                                                                      for a in arm['actuators']}) for name, arm in arms.items()}
    child = Child(p.get('restricted', False), p['source'])
    timing = dict(obs_ms=[], controller_ms=[], child_ms=[], apply_ms=[])
    state = dict(error=None, by=None, calls=0, applied=0, last=None)
    started = time.perf_counter()
    paced = service.running and service.step_runner is None   # play pace kept by hand when the runner does not pace
    period = 1 / (hz * service.speed) if service.running else 0.

    def fail(by, text, error=None):
        state.update(by=by, error=error)
        return f'controller {by}: {text}'

    def before_step(i):
        now = time.perf_counter()
        if now - started > p.get('wall_s', 120):
            return fail('wall', f"wall cap {p.get('wall_s', 120)} s")
        if paced and now < started + i * period:
            time.sleep(started + i * period - now)
        if i % every:
            return None
        t0 = time.perf_counter()
        obs, cache = dict(step=e.step_count, time_s=round(e.step_count / hz, 6)), {}
        with e.read_state() as snapshot:
            for name, w in observers.items():
                values = w.read(snapshot, cache)
                w.record(e.step_count, values, cache.get('error') if values is None else None)
                obs[name] = None if values is None else dict(zip(w.fields, w.last[1:]))
        t1 = time.perf_counter()
        try:
            reply = child.ask(dict(op='step', obs=obs), p.get('step_timeout_s', 1.))
        except TimeoutError:
            return fail('timeout', f"step() took longer than {p.get('step_timeout_s', 1.)} s at step {e.step_count}")
        except EOFError as exc:
            return fail('error', str(exc), child.log_tail())
        t2 = time.perf_counter()
        state['calls'] += 1
        if 'error' in reply:
            return fail('error', reply['error'].strip().splitlines()[-1][:300], reply['error'][-TEXT_CHARS:])
        try:
            for name, payload in _arm_commands(reply['cmd'], arms) if arms else _commands(reply['cmd']):
                if 'own_robot' in p:
                    payload = _own_robot(name, payload, allowed[0], p['own_robot'])
                if allowed is not None and payload.get('instance') not in allowed:
                    raise ValueError(f"robot {payload.get('instance')!r} is not this session's to command")
                if name == 'tcp_target':
                    payload = {k: v for k, v in payload.items() if k in ('instance', 'position', 'quaternion', 'tcp')}
                checked = Command.from_dict(dict(schema='ars.command.v1', request_id=f'{command.request_id}-c{state["calls"]}',
                                                 generation=e.generation, name=name, payload=payload))
                service._apply_control(name, checked.payload, command.request_id)
                state['applied'] += 1
        except (ValueError, TypeError) as exc:
            return fail('refused', f'command refused at step {e.step_count}: {exc}')
        if reply['cmd'] is not None:
            state['last'] = reply['cmd']
        timing['obs_ms'].append((t1 - t0) * 1e3)
        timing['controller_ms'].append((t2 - t1) * 1e3)
        timing['child_ms'].append(reply.get('child_ms') or 0.)
        timing['apply_ms'].append((time.perf_counter() - t2) * 1e3)
        if reply['stop'] is not None:
            state['by'] = 'controller'
            return 'controller: ' + reply['stop'][:500]
        return None

    first = e.step_count
    try:
        try:
            reply = child.ask(dict(op='init', source=p['source'], path='controller.py' if p.get('restricted') else p.get('path', 'controller.py'), ctx=ctx),
                              max(5., p.get('step_timeout_s', 1.)))
        except (TimeoutError, EOFError) as exc:
            reply = dict(error=f'init: {type(exc).__name__} {exc}'.strip() + '\n' + child.log_tail())
        if 'error' in reply:
            state.update(by='error', error=reply['error'][-TEXT_CHARS:])
            reason = 'controller error: ' + reply['error'].strip().splitlines()[-1][:300]
        else:
            reason = service.motion_runner(p['max_steps'], before_step=before_step)
    finally:
        mem = child.close()
        if service.running:
            service._next_tick = time.perf_counter()
    wall = time.perf_counter() - started
    if reason is not None and state['by'] is None:
        state['by'] = 'watch' if reason.startswith('watch ') else 'interrupt'
    text = json.dumps(mem, default=repr, allow_nan=True)
    data = dict(steps_advanced=e.step_count - first, reason=reason, stopped_by=state['by'] or 'max_steps',
                code_sha256=p['sha256'], path=p.get('path'), calls=state['calls'], commands_applied=state['applied'],
                last_command=state['last'],
                trajectories={name: dict(fields=['step', *w.fields], rows=w.rows, sampled=w.sampled, kept_every=w.stride,
                                         **({'error': w.error} if w.error else {})) for name, w in observers.items()},
                mem=json.loads(text) if len(text) <= MEM_CHARS else None,
                timing=dict(wall_s=round(wall, 4), **{k: _stats(v) for k, v in timing.items()}),
                log=child.log_tail() or None)
    if len(text) > MEM_CHARS:
        data['mem_note'] = f'mem is {len(text)} JSON characters (> {MEM_CHARS}); not returned'
    if state['error']:
        data['error'] = state['error']
    return data
