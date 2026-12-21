"""Evaluation sessions whose policy names several arms (`arms`: two robots, or two TCP frames of one robot): the same
tools as with one arm, where the agent names the arm, and one timed call that moves every named arm at once."""
import copy
import json

from ars.app.runtime.control import policy as policy_actions
from ars.base.contracts.agent.policy import by_arm
from ..tools.core import ArsTools
from .arguments import check
from .common import EVAL_CALL, ArgumentError
from .eval_answers import state_answer
from .eval_motors import ENABLE_TOOL

ONE_ARM = ('ars_fk', 'ars_ik', 'ars_robot_model', 'ars_base_state', ENABLE_TOOL)   # these need `arm`
EACH_ARM = ('ars_robot_state', 'ars_policy_spec')                     # these answer for every arm, or only for `arm`
# What the texts of a one-arm session (eval_actions.py) say with several arms.
TEXTS = {
    'ars_base_state': ('Velocity of the robot base in its own frame', "Velocity of the base of `arm`'s robot in its own frame"),
    'ars_fk': ('TCP pose [x, y, z, qx, qy, qz, qw] in the robot base frame',
               'TCP pose [x, y, z, qx, qy, qz, qw] of `arm` in the base frame of its robot'),
    'ars_ik': ('Find arm joints for a TCP pose [x, y, z, qx, qy, qz, qw] in the robot base frame',
               'Find joints of `arm` for a TCP pose [x, y, z, qx, qy, qz, qw] in the base frame of its robot'),
    'ars_policy_spec': ('Read how you may act:', 'Read how you may act, for each arm or only for `arm`:'),
    'ars_robot_state': ('Read your robot:', 'Read your arms, or only `arm`:'),
    'ars_robot_model': ("Read your robot's model:", "Read the model of `arm`'s robot:"),
    'ars_watch': ('Record your robot during timed calls:', 'Record your arms during timed calls, one `arm` per watcher:')}


class named:
    """Argument errors raised inside start with the arm's name."""
    def __init__(self, arm):
        self.arm = arm

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, trace):
        if isinstance(exc, ArgumentError):
            raise ArgumentError(f'{self.arm}: {exc}', exc.tag) from None


class ArmActions:
    """The part of EvalActions for several arms. `eval_arms`: {arm: what eval_setup read about it}."""

    # ---------- setup ----------
    @staticmethod
    def own_info(info, policy, data):
        """`info` of the arm's robot without what belongs to another arm of the same robot."""
        own = {*info['arm'], *(a for names in info['effectors'].values() for a in names)}
        info = dict(info, own=own, speeds={a: v for a, v in info['speeds'].items() if a in own})
        if policy['arm']['shared']:
            rows = data['robots'][policy['robot']]['actuators']
            joints = {j for a in own for j in (rows.get(a) or {}).get('joints') or ()}
            info.update(actuators=[a for a in info['actuators'] if a in own], q={j: v for j, v in info['q'].items() if j in joints},
                        joint_of={a: j for a, j in info['joint_of'].items() if a in own})
        return info

    def check_arms(self, policy):
        owner = {}
        for arm, own in by_arm(policy).items():
            for actuator in () if arm is None else self.eval_arms[arm]['own']:
                other = owner.setdefault((own['robot'], actuator), arm)
                if other != arm:
                    raise ValueError(f'policy arms {other!r} and {arm!r} both drive actuator {actuator!r} of {own["robot"]!r}')

    @staticmethod
    def arm_access(access):
        """{arm: the access of a one-arm session of it}."""
        return {arm: access._replace(policy=policy) for arm, policy in by_arm(access.policy).items()} if access.policy else {}

    # ---------- the catalogue ----------
    def arms_catalogue(self, access):
        arms = self.arm_access(access)
        rows = {arm: {row['name']: row for row in self._catalogue(own)} for arm, own in arms.items()}
        which = {'type': 'string', 'enum': list(arms)}
        out = []
        for name, row in copy.deepcopy(next(iter(rows.values()))).items():
            schema = row['inputSchema']
            schema['properties'].pop('robot', None)
            if name in TEXTS:
                row['description'] = row['description'].replace(*TEXTS[name])
            if name in ONE_ARM or name in EACH_ARM:
                schema['properties'] = {'arm': which, **schema['properties']}
                if name in ONE_ARM:
                    schema['required'] = ['arm', *schema.get('required', ())]
            elif name == 'ars_act_for':
                self._act_arms_tool(row, rows, arms)
            elif name in ('ars_watch', 'ars_run_controller'):
                watcher = schema['properties']['watchers' if name == 'ars_watch' else 'observe']['items']
                watcher['properties'] = {'arm': which, **watcher['properties']}
                watcher['required'] = ['arm', *watcher['required']]
                if name == 'ars_run_controller':
                    self._controller_arms_text(row, arms)
            out.append(row)
        return out

    def _act_arms_tool(self, row, rows, arms):
        from .eval_actions import REACH_TEXT
        hz, maximum = self._limits(next(iter(arms.values())))
        targets, said = {}, {}
        for arm, own in arms.items():
            schema = rows[arm]['ars_act_for']['inputSchema']
            targets[arm] = dict(schema, required=[], properties={k: v for k, v in schema['properties'].items() if k not in ('robot', 'duration_s')})
            said[arm] = [*self._act_fields(copy.deepcopy(targets[arm]['properties']), own), self._speed_text(self._info(own)).strip()]
        shared = [text for text in next(iter(said.values())) if text and all(text in other for other in said.values())]
        text = [f'Move one arm, or several at the same time, to targets within `duration_s` of simulated time (whole control ticks of '
                f'1/{hz:g} s, at most {maximum:g} s), then read their state. Give the targets of each arm under its name: '
                f'{", ".join(f"`{arm}`" for arm in arms)}. An arm you leave out keeps its last target.', *shared]
        for arm, texts in said.items():
            own = [t for t in texts if t and t not in shared]
            if own:
                text += [f'For `{arm}`:', *own]
        row['description'] = ' '.join([*text, REACH_TEXT])
        row['inputSchema']['properties'] = {**targets, 'duration_s': row['inputSchema']['properties']['duration_s']}

    def _controller_arms_text(self, row, arms):
        arm, info = next(iter(arms)), self._info(next(iter(arms.values())))
        actuator, joint = next(iter((info.get('joint_of') or {'actuator1': 'joint1'}).items()))
        pairs = [
            ('Control the robot from', 'Control your arms from'),
            ('every and robots.', 'every and arms (the actuators and ranges of each arm).'),
            ("cmd is {'actuators'", f"cmd has one entry per arm to command, all in the same tick: {{'{arm}': entry, ...}}. An entry is {{'actuators'"),
            ('in the robot base frame.', "in the base frame of that arm's robot."),
            ('observe [{"name"', f'observe [{{"arm": "{arm}", "name"'),
            (f"return {{'actuators': {{'values': {{'{actuator}': mem['goal']}}}}}}, None",
             f"return {{'{arm}': {{'actuators': {{'values': {{'{actuator}': mem['goal']}}}}}}}}, None")]
        direct = [other for other, own in arms.items() if not self._info(own).get('driven', True)]
        if 0 < len(direct) < len(arms):
            only = f'Joints move there at their speed limits, but targets of {", ".join(direct)} go straight to the motors, so move them a little per step'
            pairs += [('Joints move there at their speed limits;', only + ';'),
                      ('Targets go straight to the motors, so move them a little per step;', only + ';')]
        for old, new in pairs:
            row['description'] = row['description'].replace(old, new, 1)

    # ---------- arguments ----------
    @staticmethod
    def own_watch(row, info, policy):
        """A watcher row of one arm: by default it records the arm's own frame, joints and actuators."""
        if 'arm' not in row:
            return row
        row = {k: v for k, v in row.items() if k != 'arm'}
        if row['kind'] == 'tcp':
            row.setdefault('tcp', policy['eef']['tcp'])
        elif policy['arm']['shared'] and row['kind'] == 'joint':
            row.setdefault('joints', list(info['q']))
        elif policy['arm']['shared'] and row['kind'] == 'actuator':
            row.setdefault('actuators', list(info['actuators']))
        return row

    def controller_arms(self, access):
        """What the worker needs to bind a controller's commands to the arms (controller.py)."""
        out = {}
        for arm, policy in by_arm(access.policy).items():
            tcp = policy['eef']['tcp']
            site = next((r for r in self.bridge.manifest()['robots'] if r['instance'] == policy['robot'] and r['tcp'] == tcp), None)
            pose = [0., 0., 0., 0., 0., 0., 1.] if site is None else [float(v) for v in site['mount_pose']]
            out[arm] = dict(instance=policy['robot'], tcp=tcp, base_pose=pose, shared=policy['arm']['shared'],
                            actuators=list(self.eval_arms[arm]['actuators']))
        return out

    # ---------- calls ----------
    async def arms_call(self, name, arguments, schema, access):
        arms = self.arm_access(access)
        if name == 'ars_act_for':
            return await self._timed(name, self._act_arguments(arguments, schema, arms), access)
        if name not in ONE_ARM and name not in EACH_ARM:
            return await self._answer(name, self._eval_arguments(name, arguments, schema, access), access)
        check({**schema, 'additionalProperties': False}, arguments)
        args = dict(arguments)
        arm = args.pop('arm', None)
        if name in EACH_ARM:
            return await self.view_arms(name, access, only=arm)
        plain = dict(schema, properties={k: v for k, v in schema['properties'].items() if k != 'arm'},
                     required=[k for k in schema['required'] if k != 'arm'])
        with named(arm):
            answer, failed = await self._answer(name, self._eval_arguments(name, args, plain, arms[arm]), arms[arm])
        return f'{arm}: {answer}' if failed and isinstance(answer, str) else answer, failed

    def _act_arguments(self, arguments, schema, arms):
        fields = schema['properties']
        outer = {k: {'type': 'object'} if k in arms else v for k, v in fields.items()}
        check({**schema, 'properties': outer, 'additionalProperties': False}, arguments)
        out = {'duration_s': arguments['duration_s']}
        for arm, own in arms.items():
            if arm in arguments:
                with named(arm):
                    out[arm] = self._eval_arguments('ars_act_for', arguments[arm], fields[arm], own)
        if len(out) == 1:
            arm = next(iter(arms))
            still = (f'give {arm}: {{"delta_position": [0, 0, 0]}}' if 'delta_position' in fields[arm]['properties'] else 'repeat your last target')
            raise ArgumentError(f'give a target for at least one arm: {list(arms)}; to let time pass without moving, {still}')
        return out

    async def act_arms(self, args, call, access):
        """Command every arm in `args`; no time passes here. All are checked first, so a refused call moves nothing."""
        arms = {arm: own for arm, own in self.arm_access(access).items() if arm in args}
        state, data = await self._torques()
        for arm, own in arms.items():
            try:
                policy_actions.plan(own.policy, args[arm], self.bridge.manifest()['robots'], state, self.robot_spec(own.policy, data, state),
                                    saturate=True, aliases=policy_actions.joint_actuators(data, own.policy['robot']))
            except ValueError as exc:
                raise ArgumentError(f'{arm}: {exc}') from exc
        out, call['arms'] = {}, {}
        for arm, own in arms.items():
            call['arms'][arm] = dict(within_s=call['within_s'])
            token = EVAL_CALL.set(call['arms'][arm])
            try:
                text, failed = await ArsTools.call(self, 'ars_act', args[arm], own)
            finally:
                EVAL_CALL.reset(token)
            if failed:
                return f'{arm}: {text}', True
            out[arm] = {k: v for k, v in json.loads(text).items() if k not in ('robot_state', 'waited_steps', 'playback', 'history_version')}
        return json.dumps(dict(arms=out)), False

    async def arms_state(self, access):
        """The full reading of every arm; the joints of a robot with several arms that belong to none of them (a waist,
        legs) are in `other_joints`."""
        arms, rows, out = self.arm_access(access), {}, {}
        for arm, own in arms.items():
            info, robot = self.eval_arms[arm], own.policy['robot']
            row = await self._own_state(own)
            out.update(step=row['step'], time_s=row['time_s'])
            proprio = row['proprio']
            if own.policy['arm']['shared']:
                driven = {j for other, o in arms.items() if o.policy['robot'] == robot for j in self.eval_arms[other]['q']}
                rest = {j: round(v['q'], 4) for j, v in proprio['joints'].items() if j not in driven}
                if rest:
                    out.setdefault('other_joints', {})[robot] = rest
                proprio = dict(proprio, joints={j: v for j, v in proprio['joints'].items() if j in info['q']},
                               actuators={a: v for a, v in proprio['actuators'].items() if a in info['actuators']},
                               tcp=[r for r in proprio['tcp'] if r['tcp'] == own.policy['eef']['tcp']])
            rows[arm] = dict(proprio=proprio)
        return dict(out, arms=rows)

    async def view_arms(self, name, access, only=None):
        """ars_robot_state or ars_policy_spec under `arms`, for every arm or `only` one."""
        if name == 'ars_robot_state':
            state = await self.arms_state(access)
            state['arms'] = {arm: dict(state_answer(row['proprio'], self.eval_arms[arm]),
                                       **await self.motors_now(self.arm_access(access)[arm]))
                             for arm, row in state['arms'].items() if only in (None, arm)}
            return json.dumps(state, separators=(',', ':')), False
        rows = {}
        for arm, own in self.arm_access(access).items():
            if only in (None, arm):
                text, failed = await self._answer(name, {}, own)
                if failed:
                    return f'{arm}: {text}', True
                rows[arm] = json.loads(text)
        return json.dumps(dict(arms=rows)), False
