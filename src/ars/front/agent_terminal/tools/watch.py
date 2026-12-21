"""ars_watch: named watchers the physics worker samples while physics advances (ars.world.physics.probes.step_watch).

A session's watchers live in the worker (CommandService.watch, keyed by the agent session number); this module keeps
their specs so they are installed again in a new worker session (a scene reload) and removed when the agent session
ends. After an advancing tool (WATCH_RESULT_TOOLS) of a session with watchers, one `watch` read collects the rows the
worker kept, decimated here to fit the result, and adds them as `watch` (plus `stopped_at` / `stop_reason` when a
stop rule ended the call). Nothing is sampled per step while no watcher exists."""
import json
import math

from ars.base.contracts.agent.policy import robots
from ars.base.contracts.robots.motor_state import FIELDS, HIDDEN

from ..session.common import CALL_ACCESS, ArgumentError, ToolError, obj

LIMIT = 16                 # watchers per session
WATCH_CHARS = 16000        # JSON characters of all series in one result (RESULT_LIMIT is 24000)
# Tools whose result carries the series: the ones that advance physics or end/observe continuous play.
WATCH_RESULT_TOOLS = frozenset({'ars_step', 'ars_tcp_target', 'ars_play', 'ars_pause', 'ars_act', 'ars_robot_motion',
                                'ars_robot_waypoints', 'ars_base_move', 'ars_actuators', 'ars_run_controller'})
WATCH_SPEC = {'type': 'object', 'properties': {'name': {'type': 'string', 'minLength': 1, 'maxLength': 64}},
              'required': ['name']}
WATCH_TOOLS = {
    'ars_watch': (
        'Advancing tools return series of watchers {name,kind,every? control steps,...}: '
        'body_pose{body} relative_pose{body,frame} contact{a,b?} joint{entity,joints?,values?} '
        'actuator{instance,actuators?,values?} tcp{instance,tcp?,frame?} goal{}.',
        obj({'action': {'enum': ['add', 'remove', 'list', 'read']},
             'watchers': {'type': 'array', 'maxItems': LIMIT, 'items': WATCH_SPEC},
             'names': {'type': 'array', 'items': {'type': 'string'}}, 'stop': {'type': 'object'}}, ('action',))),
}
WATCH_GATED = {'stop': ('sim-time', '`stop` {name:{any|all:[{field,op,value}]}} ends the call there.')}
# Robot-own series are proprio, the rest world; the series head is meta.
WATCH_FIELDS = {'watch': 'meta', 'watch.proprio': 'proprio', 'watch.world': 'world', 'stopped_at': 'meta', 'stop_reason': 'world'}
WATCH_TAGS = {'ars_watch': ('robot-read', {'action': 'meta', 'watchers': 'meta', 'removed': 'meta', 'dropped': 'meta',
                                           'note': 'meta', **WATCH_FIELDS})}
NOTE = ('rows are [step, *fields]; kept_every k: every k-th sample kept (k > 1 when thinned to fit the result); the '
        'stop row and the last row are always kept')


def thin(series, budget):
    """`series` with rows thinned to about `budget` JSON characters: every k-th row, the last row and the stop row."""
    rows = series['rows']
    size = len(json.dumps(rows, separators=(',', ':')))
    if size <= budget or len(rows) < 3:
        return series
    k = math.ceil(size / budget)
    stop = series.get('stopped_at')
    kept = [row for i, row in enumerate(rows) if i % k == 0 or i == len(rows) - 1 or row[0] == stop]
    return dict(series, rows=kept, kept_every=series['kept_every'] * k)


class WatchTools:
    """ArsTools' ars_watch and the series attached to advancing tools. self.watches: session -> its state."""

    def _watch_state(self, session):
        return self.__dict__.setdefault('watches', {}).get(session)

    def proprio_watch(self, spec):
        """Whether a watcher reads only its robot's own state (proprio), not the rest of the scene."""
        robots = {r['instance'] for r in self.bridge.manifest().get('robots') or []}
        kind = spec.get('kind')
        return (kind in ('actuator', 'motor') or kind == 'tcp' and spec.get('frame', 'base') == 'base'
                or kind == 'joint' and spec.get('entity') in robots)

    async def _watch_send(self, session, payload):
        from .core import command
        state = await self.bridge.state()
        result = await self.bridge.read('command', command(state['generation'], 'watch', dict(session=session, **payload)))
        if result is None or result.get('status') != 'APPLIED':
            raise ToolError(f"watch: {(result or {}).get('error') or (result or {}).get('status')}", 'structure')
        return result.get('data') or {}

    async def _watch_set(self, session, entry):
        """Install `entry`'s watchers in the current worker session; a watcher the worker refuses is dropped and named."""
        while True:
            specs = [dict(s, **({'stop': entry['stop'][s['name']]} if s['name'] in entry['stop'] else {}))
                     for s in entry['specs']]
            try:
                entry['fields'] = await self._watch_send(session, dict(action='set', watchers=specs))
            except ToolError as exc:
                text = str(exc)
                bad = next((s['name'] for s in entry['specs'] if f"watcher {s['name']!r}" in text), None)
                if bad is None or not entry['reinstall']:
                    raise
                entry['specs'] = [s for s in entry['specs'] if s['name'] != bad]
                entry['stop'].pop(bad, None)
                entry['dropped'].append(dict(name=bad, reason=text))
                continue
            entry['worker'] = self.bridge.scene_key()[0]
            return entry['fields']

    async def watch_install(self, name, session):
        """Before an advancing tool: the session's watchers again after a scene reload (a new worker session)."""
        entry = self._watch_state(session)
        if name in WATCH_RESULT_TOOLS and entry and entry['specs'] and entry['worker'] != self.bridge.scene_key()[0]:
            entry['reinstall'] = True
            try:
                await self._watch_set(session, entry)
            finally:
                entry['reinstall'] = False

    async def watch_attach(self, name, session, result):
        """`result` of an advancing tool plus the session's watcher series since the last read."""
        entry = self._watch_state(session)
        if name not in WATCH_RESULT_TOOLS or not entry or not entry['specs'] or not isinstance(result, dict):
            return result
        return dict(result, **await self._watch_drain(session, entry))

    async def _watch_drain(self, session, entry):
        data = await self._watch_send(session, dict(action='read'))
        stop = data.get('stop')
        series = data.get('watchers') or {}
        budget = WATCH_CHARS // max(1, len(series))
        out = {'proprio': {}, 'world': {}}
        specs = {s['name']: s for s in entry['specs']}
        for watcher, value in series.items():
            if stop is not None and stop['stop_reason'].startswith(f'watch {watcher}:'):
                value = dict(value, stopped_at=stop['stopped_at'])
            group = 'proprio' if self.proprio_watch(specs.get(watcher, {})) else 'world'
            out[group][watcher] = thin(value, budget)
        watch = {k: v for k, v in out.items() if v}
        watch['note'] = NOTE
        if entry['dropped']:
            watch['dropped'], entry['dropped'] = entry['dropped'], []
        extra = dict(watch=watch)
        if stop is not None:
            extra.update(stop)
        return extra

    async def watch_forget(self, session):
        """The agent session ended: its watchers leave the worker (best effort; a closed worker has none)."""
        entry = self.__dict__.setdefault('watches', {}).pop(session, None)
        if entry and entry['specs'] and entry['worker'] == self.bridge.scene_key()[0]:
            try:
                await self._watch_send(session, dict(action='set', watchers=[]))
            except (ToolError, OSError, ValueError, RuntimeError):
                pass

    def _watch_allowed(self, spec, access):
        """Refusal text for a watcher this session's tier may not read, else None."""
        if not isinstance(spec, dict) or not isinstance(spec.get('name'), str) or not 0 < len(spec['name']) <= 64:
            return 'every watcher needs a name (1..64 characters) and a kind'
        if 'stop' in spec:
            return f"watcher {spec['name']!r}: give stop rules in the `stop` argument, keyed by watcher name"
        if access.tier == 1:
            return None
        if not self.proprio_watch(spec) and 'scene-read' not in access.classes:
            return f"watcher {spec['name']!r}: kind {spec.get('kind')!r} reads the scene beyond your robot; not available to this tier"
        hidden = [v for v in spec.get('values', ()) if spec.get('kind') == 'motor' and v in FIELDS and FIELDS[v][2] == HIDDEN]
        if hidden and 'scene-read' not in access.classes:
            return f"watcher {spec['name']!r}: the real robot does not report {hidden}; not available to this tier"
        if access.tier == 3 and access.policy is not None:
            own = robots(access.policy)
            target = 'entity' if spec.get('kind') == 'joint' else 'instance'
            if spec.get(target) not in own:
                return f"watcher {spec['name']!r}: only the policy robot {', '.join(map(repr, own))} can be watched"
        return None

    async def ars_watch(self, action, watchers=None, names=None, stop=None):
        access = CALL_ACCESS.get()
        session = access.session
        watches = self.__dict__.setdefault('watches', {})
        entry = watches.get(session) or dict(specs=[], stop={}, fields={}, worker=None, dropped=[], reinstall=False)
        if action == 'read':
            if not entry['specs']:
                return dict(action=action, watchers={}, note='no watchers')
            await self.watch_install('ars_step', session)
            return dict(action=action, **await self._watch_drain(session, entry))
        if action == 'list':
            return dict(action=action, watchers={s['name']: dict(spec=s, stop=entry['stop'].get(s['name']),
                                                                 fields=entry['fields'].get(s['name'], {}).get('fields'))
                                                 for s in entry['specs']})
        if action == 'remove':
            gone = set(names) if names is not None else {s['name'] for s in entry['specs']}
            specs = [s for s in entry['specs'] if s['name'] not in gone]
            stops = {k: v for k, v in entry['stop'].items() if k not in gone}
        elif action == 'add':
            if not watchers and not stop:
                raise ArgumentError('add needs `watchers` (and optionally `stop`)')
            for spec in watchers or []:
                refused = self._watch_allowed(spec, access)
                if refused:
                    raise ToolError(refused)
            new = {s['name']: s for s in watchers or []}
            specs = [s for s in entry['specs'] if s['name'] not in new] + list(new.values())
            stops = {**entry['stop'], **(stop or {})}
            unknown = set(stops) - {s['name'] for s in specs}
            if unknown:
                raise ToolError(f'stop names unknown watchers {sorted(unknown)}')
            if len(specs) > LIMIT:
                raise ArgumentError(f'at most {LIMIT} watchers per session; remove some first')
        else:
            raise ToolError('action must be add, remove, list or read')
        candidate = dict(entry, specs=specs, stop=stops, dropped=[])
        await self._watch_set(session, candidate)   # the worker checks every spec; nothing changes on a refusal
        candidate['dropped'] = entry['dropped']
        if specs:
            watches[session] = candidate
        else:
            watches.pop(session, None)
        out = dict(action=action, watchers={n: dict(v, stop=stops.get(n)) for n, v in candidate['fields'].items()})
        if action == 'remove':
            out['removed'] = sorted(gone & {s['name'] for s in entry['specs']})
        return out
