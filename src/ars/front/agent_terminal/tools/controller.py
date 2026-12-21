"""ars_run_controller: the agent's own controller module run by the physics worker (app/runtime/control/controller.py).

The tool reads the module from the agent's workspace (or .agent/), sends its text and sha256 as one recorded
`controller_run` command, and returns the run: steps, why it stopped, the observation series (thinned like watcher
series), `mem`, the code hash and per-step timing. Observations follow the ars_watch tier rules; a tier 3 session
commands only its policy robot; the worker owns stepping for the duration of a controller run."""
import hashlib
import re
from pathlib import Path

from ars.base.contracts.agent.policy import robots

from ..backend.tags import WRITE_FIELDS
from ..session.common import CALL_ACCESS, ArgumentError, ToolError, obj
from ..session.workspace import Workspace
from .watch import WATCH_SPEC, thin

SOURCE_BYTES = 65536
SERIES_CHARS = 12000
DESCRIPTION = (
    'Run your Python module next to physics in its own process: init(ctx), then step(obs, mem) -> (cmd|None, stop|None) '
    'every `every` steps. obs: `observe` (ars_watch kinds), step, time_s. cmd {actuators:{instance,values}} or '
    '{tcp:{instance,position,quaternion}}, checked like ars_actuators/ars_tcp_target. Returns series, mem, sha256, timing.')
SCHEMA = obj({'path': {'type': 'string', 'maxLength': 512},
              'max_steps': {'type': 'integer', 'minimum': 1, 'maximum': 100000},
              'observe': {'type': 'array', 'maxItems': 16, 'items': WATCH_SPEC},
              'params': {'type': 'object'}, 'every': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
              'step_timeout_s': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 30},
              'wall_s': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 540}}, ('path', 'max_steps'))
FIELDS = {**{k: WRITE_FIELDS[k] for k in ('status', 'error', 'history_version')}, 'steps_advanced': 'meta',
          'reason': 'proprio', 'stopped_by': 'meta', 'code_sha256': 'meta', 'path': 'meta', 'calls': 'meta',
          'commands_applied': 'meta', 'last_command': 'proprio', 'trajectories': 'meta', 'trajectories.proprio': 'proprio',
          'trajectories.world': 'world', 'mem': 'proprio', 'mem_note': 'meta', 'timing': 'meta', 'log': 'proprio',
          'traceback': 'proprio'}
CONTROLLER_TOOLS = {'ars_run_controller': (DESCRIPTION, SCHEMA, 'robot-write', FIELDS)}
HOST_PATH = re.compile(r'(?<![\w.])/(?!runner\.py|workspace\b|usr/lib/python)[\w.-]+/[^\s\'",:)]*')
PATH_RULE = 'path is a .py file in the workspace or under .agent/ (forward slashes), at most 64 KiB'


class ControllerTools:
    """ArsTools' ars_run_controller (with WatchTools for the observation tier rules and series grouping)."""

    def _controller_source(self, path):
        workspace = getattr(self.bridge, 'workspace', None)
        access = CALL_ACCESS.get()
        if workspace is not None and access is not None and access.evaluation:   # untrusted files: no links
            if not path.endswith('.py'):
                raise ArgumentError(f'path must be a .py file in your workspace, at most {SOURCE_BYTES >> 10} KiB; got {path[:100]!r}')
            return self._text(Workspace(workspace).read(path, SOURCE_BYTES) or b' ', path)
        if not isinstance(path, str) or not path.endswith('.py') or '\\' in path:
            raise ToolError(PATH_RULE)
        if workspace is not None:
            agent = workspace/'.agent'
        else:
            try:
                agent = self._agent_dir(self._repo()).resolve()
            except ToolError:   # an editor without a scene repository has no .agent/ folder
                agent = None
            config = getattr(self.peer, 'config', None)
            workspace = Path(config.cwd).resolve() if config is not None else agent
        roots = [root for root in (workspace, agent) if root is not None]
        rel = Path(path)
        if rel.parts and rel.parts[0] == '.agent':
            file = agent / Path(*rel.parts[1:]) if agent is not None and len(rel.parts) > 1 else None
        else:
            file = rel if rel.is_absolute() else workspace / rel if workspace is not None else None
        file = file.resolve() if file is not None else None
        if file is None or not any(file.is_relative_to(root) for root in roots) or not file.is_file():
            raise ToolError(f'{PATH_RULE}; {path} is not such a file')
        return self._text(file.read_bytes(), path)

    @staticmethod
    def _text(raw, path):
        if not raw or len(raw) > SOURCE_BYTES:
            raise ToolError(PATH_RULE)
        try:
            return raw.decode('utf-8')
        except UnicodeDecodeError:
            raise ArgumentError(f'{path} is not UTF-8 text') from None

    async def ars_run_controller(self, path, max_steps, observe=None, params=None, every=None, step_timeout_s=None, wall_s=None):
        access = CALL_ACCESS.get()
        for spec in observe or []:
            refused = self._watch_allowed(spec, access)
            if refused or 'every' in spec:
                raise ToolError((refused or f"observe {spec['name']!r}: no every here; the controller's `every` applies").replace('watcher', 'observe'))
        source = self._controller_source(path)
        payload = dict(source=source, sha256=hashlib.sha256(source.encode()).hexdigest(), path=path, max_steps=max_steps,
                       observe=list(observe or []), **{k: v for k, v in dict(params=params, every=every, step_timeout_s=step_timeout_s,
                                                                                 wall_s=wall_s).items() if v is not None})
        if access.tier != 1:
            payload['restricted'] = True
        if access.tier == 3 and access.policy is not None:
            payload['robots'] = robots(access.policy)
        if access.evaluation and 'arms' in access.policy:
            payload['arms'] = self.controller_arms(access)
        elif access.evaluation:   # its TCP commands are base-frame poses, as in ars_act
            tcp = access.policy['eef']['tcp']
            site = next((r for r in self.bridge.manifest().get('robots') or [] if r['instance'] == access.policy['robot'] and r['tcp'] == tcp), None)
            if site is not None:
                payload['own_robot'] = dict(tcp=tcp, base_pose=[float(v) for v in site['mount_pose']])
        if 'sim-time' not in access.classes and not access.evaluation:  # eval episodes: tick-driven, may run paused
            payload['require_running'] = True
        result = await self._send('ars_run_controller', 'controller_run', payload, f'Controller {path} (≤{max_steps} steps)')
        data = dict(result.get('data') or {})
        out = {k: result.get(k) for k in ('status', 'history_version') if result.get(k) is not None}
        series = data.pop('trajectories', {}) or {}
        specs = {s['name']: s for s in observe or []}
        grouped = {'proprio': {}, 'world': {}}
        for name, value in series.items():
            grouped['proprio' if self.proprio_watch(specs[name]) else 'world'][name] = thin(value, SERIES_CHARS // max(1, len(series)))
        if str(data.get('reason') or '').startswith('watch '):
            data.pop('reason')   # a watcher's stop: stop_reason / stopped_at come with the watcher series
        if access.evaluation:   # the module saw only the sandbox, so its own texts are safe; host paths are not
            for key in ('reason', 'error', 'log'):
                if isinstance(data.get(key), str):
                    data[key] = HOST_PATH.sub('<path>', data[key])
        if 'error' in data:
            data['traceback'] = data.pop('error')
        out.update(data, trajectories={**{k: v for k, v in grouped.items() if v}, 'note': 'rows are [step, *fields]'})
        return out
