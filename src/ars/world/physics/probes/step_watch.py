"""Named per-session watchers sampled by the physics owner after control steps (the agent tool ars_watch).

A watcher reads one kind of value every `every` control steps (step_count % every == 0) and keeps the rows until its
session drains them; its optional stop rule ends the advancing command at that step (CommandService.advance_steps).
Nothing runs per step while no watcher exists. Poses are metres/xyzw (ars.base.contracts.world_frame); `dpos` / `drot`
are the distance and rotation angle from the value at the start of the current advancing command (begin()). A `goal`
watcher reads the running trial's own Goal evaluation (app.evaluation.trial.Trial.goal_view, the verdict's code path)
through goal_source, so what it shows and how the episode ends can never disagree."""
import math
import operator

import numpy as np

from ars.base.contracts.robots import motor_state
from ars.base.contracts.robots.actuation import position_law
from ars.base.contracts.scene.rules import body_index
from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base
from ars.base.sim.solvers import mujoco_solver

KINDS = ('body_pose', 'relative_pose', 'contact', 'joint', 'actuator', 'tcp', 'goal', 'motor')
POSE = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'dpos', 'drot']
# success 0/1, predicates met / total, the longest hold_for streak, the trial step these were judged at
GOAL = ['success', 'met', 'predicates', 'held_s', 'judged_step']
OPS = {'>': operator.gt, '>=': operator.ge, '<': operator.lt, '<=': operator.le}
ROWS = 4096  # rows kept per watcher; past it every other row is dropped and kept_every doubles
KEYS = dict(body_pose={'body'}, relative_pose={'body', 'frame'}, contact={'a', 'b'}, joint={'entity', 'joints', 'values'},
            actuator={'instance', 'actuators', 'values'}, tcp={'instance', 'tcp', 'frame'}, goal=set(),
            motor={'instance', 'joints', 'values'})
VALUES = dict(joint=('q', 'qd', 'tau'), actuator=('ctrl', 'error', 'force'), motor=tuple(motor_state.FIELDS))


def _match(label, name):
    return label == name or label.startswith(name + '/')


class Watcher:
    def __init__(self, spec, fields, read, rows=None):
        self.spec, self.fields, self.read, self.max_rows = spec, fields, read, rows
        self.every = spec.get('every', 1)
        self.rows, self.stride, self.sampled = [], 1, 0
        self.reference, self.error, self.last = None, None, None
        stop = spec.get('stop')
        self.stop = None
        if stop is not None:
            mode, = stop
            if mode not in ('any', 'all'):raise ValueError("stop takes one key, 'any' or 'all'")
            terms = [(t['field'], t['op'], float(t['value'])) for t in stop[mode]]
            for field, op, _ in terms:
                if field not in fields:raise ValueError(f"stop field {field!r} is not one of {fields}")
                if op not in OPS:raise ValueError(f'stop op must be one of {list(OPS)}')
            self.stop = (all if mode == 'all' else any, terms)

    def record(self, step, values, error=None):
        """Keep one sample; the stop reason if the stop rule holds (or cannot be read), else None."""
        if error is not None:
            # An unreadable sample is kept as a row of nulls and never fires the stop rule.
            self.sampled += 1
            self.error = str(error)
            self.last = [step, *[None]*len(self.fields)]
            self.rows.append(self.last)
            return None
        if self.reference is None and 'dpos' in self.fields:
            self.reference = values[:7]
        if 'dpos' in self.fields:
            ref = self.reference
            dot = abs(sum(a*b for a, b in zip(values[3:7], ref[3:7])))
            values = [*values[:7], math.dist(values[:3], ref[:3]), 2*math.acos(min(1., dot))]
        row = self.last = [step, *(round(float(v), 6) for v in values)]
        self.sampled += 1
        reason = None
        if self.stop is not None:
            combine, terms = self.stop
            named = dict(zip(self.fields, row[1:]))
            if combine(OPS[op](named[f], v) for f, op, v in terms):
                reason = ' and '.join(f'{f} {op} {v:g} ({named[f]:g})' for f, op, v in terms if OPS[op](named[f], v))
        if reason is not None or (self.sampled - 1) % self.stride == 0:
            self.rows.append(row)
            if len(self.rows) > (self.max_rows or ROWS):
                self.rows, self.stride = self.rows[::2], self.stride * 2
        return reason


class StepWatch:
    def __init__(self, execution):
        self.execution = execution
        self.sessions = {}   # session number -> {name: Watcher}
        self.stops = {}      # session number -> its last stop since it drained
        self.contacts = None
        self.fired = None    # the stop of the current advancing command
        self.goal_source = None  # () -> the running trial's goal_view(), or None without a trial (the worker sets it)

    @property
    def active(self):
        return any(self.sessions.values())

    # ---------- watcher set ----------
    def set(self, session, specs):
        """Replace a session's watchers (ValueError names the bad one; nothing changes then). An unchanged spec keeps its rows."""
        old = self.sessions.get(session, {})
        new = {}
        for spec in specs:
            name = spec['name']
            if name in new:raise ValueError(f'duplicate watcher {name!r}')
            if name in old and old[name].spec == spec:
                new[name] = old[name]
                continue
            try:
                new[name] = Watcher(spec, *self.reader(spec))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'watcher {name!r}: {exc}') from None
        if new:self.sessions[session] = new
        else:self.sessions.pop(session, None)
        self.fired = None
        return {name: dict(kind=w.spec['kind'], every=w.every, fields=w.fields) for name, w in new.items()}

    def drain(self, session):
        """{watchers: {name: {kind, every, fields, rows, sampled, kept_every}}, stop?}; rows are cleared."""
        out = {}
        for name, w in self.sessions.get(session, {}).items():
            out[name] = dict(kind=w.spec['kind'], every=w.every, fields=['step', *w.fields], rows=w.rows,
                             sampled=w.sampled, kept_every=w.stride)
            if w.error is not None:out[name]['error'] = w.error
            if w.spec['kind'] == 'goal':
                view = self.goal_source() if self.goal_source is not None else None
                if view is not None:out[name]['unmet'] = view['unmet']
            w.rows, w.stride, w.sampled, w.error = [], 1, 0, None
        result = dict(watchers=out)
        stop = self.stops.pop(session, None)
        if stop is not None:result['stop'] = stop
        return result

    # ---------- stepping ----------
    @staticmethod
    def advances(name, payload):
        """Whether command `name` advances physics (its watcher series then start afresh with begin())."""
        return (name in {'step', 'play', 'robot_motion', 'base_move', 'controller_run'} or name == 'tcp_target' and 'steps' in payload
                or name == 'actuators' and ('release_steps' in payload or 'ramp_steps' in payload or 'target_force' in payload))

    def command(self, payload):
        """The worker command `watch{session, action=set|read, watchers?}`."""
        if payload['action'] == 'set':
            return self.set(payload['session'], payload['watchers'])
        return self.drain(payload['session'])

    def begin(self):
        """Start of an advancing command: pose references are re-read at the first sample, the last stop is cleared."""
        self.fired = None
        for watchers in self.sessions.values():
            for w in watchers.values():
                w.reference = None
        if any('dpos' in w.fields for watchers in self.sessions.values() for w in watchers.values()):
            self._sample(begin=True)

    def steps_to_due(self):
        """Control steps until the next step at which any watcher samples (>= 1)."""
        step = self.execution.step_count
        return min(w.every - step % w.every for watchers in self.sessions.values() for w in watchers.values())

    def after_step(self):
        """Sample the watchers due at this step; the stop reason if a stop rule fired, else None."""
        return self._sample(begin=False)

    def _sample(self, begin):
        e = self.execution
        step = e.step_count
        due = [(s, n, w) for s, watchers in self.sessions.items() for n, w in watchers.items()
               if ('dpos' in w.fields if begin else step % w.every == 0)]
        if not due:return None
        cache = {}
        with e.read_state() as state:
            for session, name, w in due:
                values = w.read(state, cache)
                if begin:
                    w.reference = values[:7] if values is not None else None
                    continue
                reason = w.record(step, values, cache.get('error') if values is None else None)
                if reason is not None and self.fired is None:
                    self.fired = dict(step=step, session=session, watcher=name, reason=f'watch {name}: {reason}')
                    self.stops[session] = dict(stopped_at=step, stop_reason=self.fired['reason'])
        return self.fired['reason'] if self.fired is not None and self.fired['step'] == step else None

    # ---------- readers ----------
    def _body(self, name):
        return body_index(self.execution.model.body_label, name)

    def _binding(self, instance):
        binding = next((b for b in self.execution.model_bindings if b.instance == instance), None)
        if binding is None:raise ValueError('unknown robot instance: ' + instance)
        return binding

    def _rigid(self):
        rigid = mujoco_solver(self.execution.solver)
        if rigid is None or self.execution.model.world_count > 1:raise ValueError('this kind needs a single-world MuJoCo solver')
        return rigid

    def reader(self, spec):
        """(fields, read(state, cache) -> values, or None with cache['error'] set) of one watcher spec."""
        kind = spec['kind']
        if kind not in KINDS:raise ValueError(f'kind must be one of {list(KINDS)}')
        extra = set(spec) - KEYS[kind] - {'name', 'kind', 'every', 'stop'}
        if extra:raise ValueError(f'unknown keys {sorted(extra)} for kind {kind}')
        every = spec.get('every', 1)
        if type(every) is not int or not 1 <= every <= 10000:raise ValueError('every must be an integer 1..10000')
        if kind in VALUES and not set(spec.get('values', [])) <= set(VALUES[kind]):
            raise ValueError(f'values must be among {list(VALUES[kind])}')
        if kind == 'body_pose':
            index = self._body(spec['body'])
            return POSE, lambda state, cache: [float(v) for v in _poses(state, cache)[index]]
        if kind == 'relative_pose':
            index, frame = self._body(spec['body']), self._body(spec['frame'])
            def read(state, cache):
                poses = _poses(state, cache)
                return tcp_pose_in_base(poses[frame].tolist(), poses[index].tolist())
            return POSE, read
        if kind == 'tcp':
            return POSE, self._tcp(spec)
        if kind == 'contact':
            return ['force_N', 'count'], self._contact(spec)
        if kind == 'goal':
            def read(state, cache):
                view = self.goal_source() if self.goal_source is not None else None
                if view is None:
                    cache['error'] = 'no trial is running'
                    return None
                return [view[f] for f in GOAL]
            return GOAL, read
        if kind == 'joint':
            return self._joint(spec)
        if kind == 'motor':
            return self._motor(spec)
        return self._actuator(spec)

    def _tcp(self, spec):
        binding = self._binding(spec['instance'])
        semantics = binding.semantics or {}
        frames = dict(semantics.get('tcp_frames') or {})
        if 'tcp' in semantics:frames.setdefault('default', {'site': 'ars_tcp', **semantics['tcp']})   # a body+offset TCP is the generated ars_tcp site
        tcp = spec.get('tcp', 'default')
        site = (frames.get(tcp) or {}).get('site')
        if site not in binding.sites:raise ValueError(f'unknown TCP {tcp!r}; TCPs: {sorted(frames)}')
        model = self.execution.model
        shape = binding.sites[site]
        body, local = int(model.shape_body.numpy()[shape]), model.shape_transform.numpy()[shape].tolist()
        world = spec.get('frame', 'base') == 'world'
        def read(state, cache):
            poses = _poses(state, cache)
            pose = compose_pose(poses[body].tolist(), local)
            if world:return pose
            base = list(binding.mount_pose) if binding.base_body is None else poses[binding.base_body].tolist()
            return tcp_pose_in_base(base, pose)
        return read

    def _contact(self, spec):
        from ars.world.physics.probes.contact_forces import ContactSample
        e = self.execution
        self._rigid()
        if self.contacts is None:self.contacts = ContactSample(e)
        labels = [str(v) for v in e.model.body_label]
        shape_body = e.model.shape_body.numpy()
        shapes = [str(v) for v in e.model.shape_label]
        def mask(name):
            m = np.array([_match(s, name) or (b >= 0 and _match(labels[b], name)) for s, b in zip(shapes, shape_body)], dtype=bool)
            if not m.any():
                try:
                    body = body_index(labels, name)  # `<instance>/<leaf>` of a nested label
                except ValueError as error:
                    raise ValueError(str(error).replace('unknown body or entity', 'unknown body, entity or geom', 1)) from None
                m = shape_body == body
            return m
        a = mask(spec['a'])
        b = mask(spec['b']) if 'b' in spec else ~a
        contacts = self.contacts
        def read(state, cache):
            if 'contacts' not in cache:
                cache['contacts'], cache['error'] = contacts.read()
            if cache['contacts'] is None:return None
            pairs, magnitudes = cache['contacts']
            if not len(pairs):return [0., 0]
            first, second = pairs.T
            hit = (a[first] & b[second]) | (a[second] & b[first])
            return [float(magnitudes[hit].sum()), int(hit.sum())]
        return read

    def _joint(self, spec):
        e = self.execution
        model = e.model
        values = spec.get('values', ['q', 'qd', 'tau'])
        entity = spec['entity']
        binding = next((b for b in e.model_bindings if b.instance == entity), None)
        if binding is not None:
            coords = dict(binding.coordinates)
            dofs = dict(binding.dofs)
        else:
            q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
            coords, dofs = {}, {}
            for j, label in enumerate(str(v) for v in model.joint_label):
                if label.startswith(entity + '/') and q_start[j+1] - q_start[j] == 1:
                    coords[label[len(entity)+1:]], dofs[label[len(entity)+1:]] = int(q_start[j]), int(qd_start[j])
            if not coords:raise ValueError('unknown entity or no single-coordinate joints: ' + entity)
        joints = spec.get('joints') or list(coords)
        unknown = [j for j in joints if j not in coords]
        if unknown:raise ValueError(f'unknown joints {unknown}; joints: {list(coords)}')
        mj = None
        if 'tau' in values:
            rigid = self._rigid()
            dof_map = rigid.mjc_dof_to_newton_dof.numpy()[0]
            to_mj = {int(n): i for i, n in enumerate(dof_map) if int(n) >= 0}
            mj = [to_mj[int(dofs[j])] for j in joints]
        q, qd = [coords[j] for j in joints], [dofs[j] for j in joints]
        fields = [f'{j}.{v}' for j in joints for v in values]
        def read(state, cache):
            columns = {}
            if 'q' in values:columns['q'] = _array(state, cache, 'joint_q')[q]
            if 'qd' in values:columns['qd'] = _array(state, cache, 'joint_qd')[qd]
            if 'tau' in values:columns['tau'] = self._solver(cache)['qfrc'][mj]
            return [float(columns[v][i]) for i in range(len(joints)) for v in values]
        return fields, read

    def _actuator(self, spec):
        rigid = self._rigid()
        m = rigid.mj_model
        binding = self._binding(spec['instance'])
        values = spec.get('values', ['ctrl', 'error'])
        source, target = rigid.mjc_actuator_ctrl_source.numpy(), rigid.mjc_actuator_to_newton_idx.numpy()
        by_ctrl = {int(target[a]): a for a in range(m.nu) if int(source[a]) == 1}
        names = spec.get('actuators') or [n for n, i in binding.actuators.items() if int(i) in by_ctrl]
        rows = []
        for name in names:
            if name not in binding.actuators or int(binding.actuators[name]) not in by_ctrl:
                raise ValueError(f'unknown actuator {name!r}; actuators: {sorted(binding.actuators)}')
            a = by_ctrl[int(binding.actuators[name])]
            servo = position_law(m.actuator_gaintype[a], m.actuator_biastype[a], m.actuator_gainprm[a], m.actuator_biasprm[a], m.actuator_ctrlspec[a])
            if 'error' in values and servo is None:raise ValueError(f'actuator {name!r} is not a position servo (no error)')
            rows.append((a, *(servo or (0., 0., -1.))))
        fields = [f'{n}.{v}' for n in names for v in values]
        def read(state, cache):
            arrays = self._solver(cache)
            out = []
            for a, g, b0, b1 in rows:
                c = float(arrays['ctrl'][a])
                row = dict(ctrl=c, force=float(arrays['force'][a]))
                if 'error' in values:row['error'] = (g*c + b0) / -b1 - float(arrays['length'][a])
                out.extend(row[v] for v in values)
            return out
        return fields, read

    def _motor(self, spec):
        """The simulated motors (motor_state.FIELDS); a flag reads 0 or 1."""
        instance = spec['instance']
        stack = next((e for e in self.execution.effects if hasattr(e, 'motor_state')), None)   # the control stack
        model = None if stack is None else stack.motor_spec(instance)
        if model is None:raise ValueError(f'{instance!r} has no motor model')
        known, joints = list(model.joints), spec.get('joints') or list(model.joints)
        unknown = [j for j in joints if j not in known]
        if unknown:raise ValueError(f'unknown joints {unknown}; motors: {known}')
        at, values = [known.index(j) for j in joints], spec.get('values', ['current_a', 'chip_temperature_c'])
        def read(state, cache):
            if ('motors', instance) not in cache:cache['motors', instance] = stack.motor_state(instance)
            return [float(cache['motors', instance][v][i]) for i in at for v in values]
        return [f'{j}.{v}' for j in joints for v in values], read

    def _solver(self, cache):
        if 'solver' not in cache:
            from ars.world.physics.probes.joint_torques import _arrays
            rigid = mujoco_solver(self.execution.solver)
            qfrc, force, length, ctrl = _arrays(rigid)
            m = rigid.mj_model
            if m.ngravcomp:
                gravcomp = rigid.mj_data.qfrc_gravcomp if rigid.use_mujoco_cpu else rigid.mjw_data.qfrc_gravcomp.numpy()[0]
                passive = (m.jnt_actgravcomp[m.dof_jntid] == 0) & (gravcomp != 0)
                qfrc = qfrc.copy()
                qfrc[passive] += gravcomp[passive]
            cache['solver'] = dict(qfrc=np.asarray(qfrc), force=force, length=length, ctrl=ctrl)
        return cache['solver']


def _poses(state, cache):
    return _array(state, cache, 'body_q')


def _array(state, cache, name):
    if name not in cache:cache[name] = getattr(state, name).numpy()
    return cache[name]
