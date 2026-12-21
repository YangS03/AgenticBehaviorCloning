"""Clock, catalogue and argument handling of a tier-3 evaluation session: the texts and schemas are written for the
session's own robot, wrong arguments are answered in words, and a timed action moves as far as its duration allows."""
import asyncio
import copy
import json
import math
import tempfile
from pathlib import Path

from ars.app.runtime.control import controller_sandbox as sandbox, policy as policy_actions
from ars.base.contracts.agent.policy import by_arm
from ars.base.contracts.protocol.commands import CONTROLLER_PARAMS_BYTES
from ars.base.contracts.robots.control import ACCEL_RAMP_S
from ars.base.contracts.validate import json_params
from ..tools.core import ArsTools
from . import eval_answers, eval_command, eval_motors
from .arguments import check, unit_quaternion
from .eval_arms import ArmActions
from .common import CALL_ACCESS, EVAL_CALL, ArgumentError, ToolError, obj, unexpected_error
from .workspace import Workspace, parts


HIDDEN = {'ars_play', 'ars_pause', 'ars_base_move', 'ars_eval_status'}
DECLARATIONS = {'ars_finish': 'Declare the task complete.', 'ars_give_up': 'End this attempt without claiming completion.'}
JOINT_TOLERANCE, POSITION_TOLERANCE, ROTATION_TOLERANCE = .01, .001, .01   # rad, m, rad: a target counts as reached
TCP_FIELDS = {'delta_position', 'delta_rotation', 'position', 'quaternion'}
REACH_TEXT = (f'In T seconds a joint covers about its limit x (T - {ACCEL_RAMP_S:g}). If the target is '
              'farther, the robot moves towards it at full speed for that time, and the next call continues unless it gives a '
              'new target. `warning` says what was missed and by how much.')
CLOCK_RUNS_TEXT = ('The simulation does not wait for you: time goes on while you think, between calls and while commands run, and the '
                   'robot holds its last targets. An image or state shows the moment it was taken. '
                   "This waiting does not use up the episode's step limit.")
WATCH_VALUES = dict(joint=['q', 'qd', 'tau'], actuator=['ctrl', 'error', 'force'])


def duration_ticks(seconds, hz, maximum):
    if type(seconds) not in (int, float) or not 0 < seconds <= maximum:
        raise ArgumentError(f'`duration_s` must be more than 0 and at most {maximum:g} s; got {seconds!r}')
    ticks = round(seconds*hz)
    if not 1 <= ticks <= 10000 or abs(seconds*hz - ticks) > .02:   # room for rounded decimals
        near = min(max(ticks, 1), 10000, math.floor(maximum*hz + 1e-6))
        raise ArgumentError(f'`duration_s` must be a whole number of control ticks of 1/{hz:g} s; {seconds:g} s is '
                            f'{seconds*hz:.4g} ticks, the nearest valid value is {near/hz:.6g}')
    return ticks


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else round(value, 5) if isinstance(value, float) else value


def compact(value):
    return json.dumps(value, separators=(',', ':'))


def _amount(value, unit):
    return f'{value*1000:.1f} mm' if unit == 'm' else f'{value:.3f} rad'


def shortfall(call, feedback, tcp, seconds):
    """What a timed action did not reach, as sentences: `call` holds the commands sent (EVAL_CALL) and the requested TCP
    `target`; only the TCP and the joints commanded in this call count."""
    proprio, missed = feedback['proprio'], []
    target = call.get('target')
    row = next((r for r in proprio['tcp'] if r['tcp'] == tcp), None)
    if target and row is not None:
        reached = row['achieved']
        gap = math.dist(target['position'], reached[:3])
        turn = 2*math.acos(min(1., abs(sum(a*b for a, b in zip(target['quaternion'], reached[3:])))))
        if gap > POSITION_TOLERANCE or turn > ROTATION_TOLERANCE:
            missed.append(f'TCP {_amount(gap, "m")} and {_amount(turn, "rad")} from its target '
                          f'(reached {[round(v, 4) for v in reached[:3]]}, target {[round(v, 4) for v in target["position"]]})')
    joints = []
    for name, value in (call.get('actuators') or {}).get('values', {}).items():
        row = proprio['actuators'].get(name)
        if row is None or 'error' not in row:
            continue
        own = row.get('joints') or ()
        unit = 'm' if any(proprio['joints'].get(j, {}).get('unit') == 'N' for j in own) else 'rad'
        tolerance = POSITION_TOLERANCE if unit == 'm' else JOINT_TOLERANCE
        direct = abs(row['setpoint'] - row['ctrl']) < 1e-4   # the input is the joint position itself
        gap = value - row['length'] if direct else row['error']
        if abs(gap) > tolerance or not direct and abs(value - row['ctrl']) > 1e-3*max(1., abs(value)):
            label = own[0] if len(own) == 1 else name
            text = f'{label} short by {_amount(abs(gap), unit)}'
            text += f' (reached {row["length"]:.3f}, target {value:.3f})' if direct else f' (input {row["ctrl"]:.4g}, target {value:.4g})'
            joints.append((abs(gap)/tolerance, text + (', force at its limit' if row.get('force_saturated') else '')))
    joints = [text for _, text in sorted(joints, reverse=True)]
    missed += joints[:8] + ([f'and {len(joints) - 8} more joints'] if len(joints) > 8 else [])
    for name, label in (('tcp_target', 'arm'), ('actuators', 'joint')):
        needed = (call.get(name) or {}).get('needed_s', 0.)
        if missed and needed > seconds and (name == 'actuators' or call.get('target')):
            missed.append(f'at full speed the {label} motion takes about {needed:.2f} s')
    return missed


class EvalActions(ArmActions, eval_motors.MotorActions):
    clock_runs = False   # whether simulated time also passes between the calls (hold)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.waits = []   # [first, last) world steps that passed between the calls; the step limit leaves them out

    @property
    def waited(self):
        return sum(last - first for first, last in self.waits)

    def declare(self):
        self.env._trial('eval_declare', **(dict(waits=self.waits) if self.waits else {}))

    async def eval_setup(self, access):
        """Read what the catalogue says about this session's robot, and start the command sandbox if the host has one."""
        self.shell = await eval_command.start()
        if access.policy is None:
            return
        state, data = await self._torques()
        for arm, policy in by_arm(access.policy).items():
            info = await self._robot_info(policy, data, state)
            if arm is None:
                self.eval_info = info
            else:
                self.eval_arms[arm] = self.own_info(info, policy, data)
        self.check_arms(access.policy)

    async def _robot_info(self, policy, data, state):
        spec = self.robot_spec(policy, data, state)
        reading = data['robots'].get(policy['robot'], {})
        actuators, joints = reading.get('actuators') or {}, reading.get('joints') or {}
        hands, grippers = spec['channels'].get('hand', {}), spec['channels'].get('gripper', {})
        same = {name: hand for name, row in grippers.items() for hand, other in hands.items() if row['actuators'] == other['actuators']}
        effectors = {name: row for name, row in {**grippers, **hands}.items() if name not in same or name in hands}
        owned = {a for row in effectors.values() for a in row['actuators']}
        control = (await asyncio.to_thread(self.env._command, 'eval_speed', dict(instance=policy['robot'])))['data']
        row = next((r for r in state.get('model_robots') or () if r['instance'] == policy['robot']), {})
        return dict(
            moving_base=row.get('base_mode', 'fixed') != 'fixed',
            cameras=bool(policy['cameras'] or self.bridge.manifest().get('designated_cameras')),
            joint_order=spec['joint_order'], tcp_frames=spec['tcp_frames'], speeds=control['speeds'], driven=control['driven'], same=same, hands=set(hands),
            effectors={name: row['actuators'] for name, row in effectors.items()},
            ranges={a: r for row in effectors.values() for a, r in row['ranges'].items()},
            arm=[a for a in spec['arm_actuators'] if a not in owned],
            q={name: row.get('q') for name, row in joints.items()}, actuators=list(actuators),
            forces={name: max(abs(v) for v in row['forcerange']) for name, row in actuators.items() if row.get('forcerange')},
            joint_of={name: row['joints'][0] for name, row in actuators.items() if len(row.get('joints') or ()) == 1},
            **await self._motor_spec(policy['robot']))

    def _info(self, access):
        """What eval_setup read about the robot of `access`, a session's own or that of one of its arms."""
        arm = (access.policy or {}).get('arm')
        return self.eval_arms[arm['name']] if arm else self.eval_info

    # ---------- the catalogue ----------
    def _limits(self, access):
        """(control rate, longest duration) of this session."""
        return self.env.task.scene.control_hz, (access.policy or {}).get('max_duration_s', 5.)

    @staticmethod
    def _speed_text(info):
        speeds, out = info.get('speeds') or {}, []
        for label, names in (('arm', info.get('arm') or []), *(info.get('effectors') or {}).items()):
            values = sorted({round(speeds[a], 3) for a in names if a in speeds})
            if values:
                out.append(f'{label} {values[0]:g}' + (f' to {values[-1]:g}' if len(values) > 1 else ''))
        return 'Speed limits per joint (rad/s; a gripper: input units/s): ' + ', '.join(out) + '. ' if out else ''

    @staticmethod
    def _effector_example(info, channel):
        """{joint: target} for two joints of this hand, near where they are now."""
        out = {}
        names = [a for a in info['effectors'][channel] if a in info['joint_of']]
        for actuator in names[::max(1, len(names)//2)][:2]:
            joint = info['joint_of'][actuator]
            low, high = info['ranges'].get(actuator) or (-1., 1.)
            out[joint] = round(min(high, max(low, (info['q'].get(joint) or 0.) + .3)), 2)
        return out

    def _act_tool(self, row, access, duration):
        hz, maximum = self._limits(access)
        fields = row['inputSchema']['properties']
        text = [f'Move your robot to a target within `duration_s` of simulated time (whole control ticks of 1/{hz:g} s, '
                f'at most {maximum:g} s), then read its state.', *self._act_fields(fields, access),
                self._speed_text(self._info(access)) + REACH_TEXT]
        row['inputSchema']['required'] = ['duration_s']
        fields['duration_s'] = duration
        row.update(name='ars_act_for', description=' '.join(text))

    def _act_fields(self, fields, access):
        """What the target `fields` of one arm mean, as sentences; the fields are fitted to its hand or gripper."""
        policy, info, text = access.policy, self._info(access), []
        if policy['action_space'] == 'eef' and info and policy['eef']['tcp'] not in info['tcp_frames']:   # a hand without an arm
            for key in TCP_FIELDS:
                fields.pop(key, None)
        elif policy['action_space'] == 'eef':
            eef = policy['eef']
            text.append(f'`delta_position` (m) and `delta_rotation` (rotation vector, rad) are in the {eef["frame"]} frame and '
                        'add to the last commanded TCP target.' if eef['mode'] == 'delta' else
                        '`position` (m) and `quaternion` are the TCP target in the robot base frame.')
            text.append('The arm joints move straight to the IK solution, so the TCP path of a long move is curved; use '
                        'short moves near objects.')
        else:
            text.append('`actuators` maps arm actuators to '
                        + ('changes from their last targets' if policy['joint']['mode'] == 'delta' else 'targets') + ' (rad).')
        effectors = info.get('effectors') or {}
        shapes = {}
        for channel, names in effectors.items():
            full = {'type': 'array', 'items': {'type': 'number'}, 'minItems': len(names), 'maxItems': len(names)}
            named = {'type': 'object', 'additionalProperties': {'type': 'number'}}
            if channel in info['hands']:
                shapes[channel] = {'anyOf': [full, named]}
                example = json.dumps({channel: self._effector_example(info, channel)})
                text.append(f'`end_effector.{channel}` is all {len(names)} joint targets (rad) in the order of ars_policy_spec, or an '
                            f'object with some joints by name, e.g. {example}; the other joints keep their targets.')
            else:
                shapes[channel] = {'anyOf': [full, named, {'type': 'number'}]}
                text.append(f'`end_effector.{channel}` or `gripper` sets the gripper input, in the range ars_policy_spec gives.')
        if shapes:
            fields['end_effector'] = {'type': 'object', 'properties': shapes, 'additionalProperties': False}
        if info and (info['hands'] or not shapes):
            fields.pop('gripper', None)
        if info and not shapes:
            fields.pop('end_effector', None)
        return text

    @staticmethod
    def _watch_schema(sampled):
        names = {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1}
        fields = {'name': {'type': 'string', 'minLength': 1, 'maxLength': 64}, 'kind': {'enum': ['joint', 'actuator', 'tcp']},
                  'joints': names, 'actuators': names, 'tcp': {'type': 'string'},
                  'values': {'type': 'array', 'items': {'enum': [v for row in WATCH_VALUES.values() for v in row]}, 'minItems': 1}}
        if sampled:
            fields['every'] = {'type': 'integer', 'minimum': 1, 'maximum': 10000, 'description': 'control ticks between samples'}
        return {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': obj(fields, ('name', 'kind'))}

    def _controller_tool(self, row, duration, access):
        fields = row['inputSchema']['properties']
        fields.pop('max_steps', None)
        fields.update(duration_s=duration, observe=self._watch_schema(False))
        fields['every'] = dict(fields['every'], description='control ticks between steps, default 1')
        fields['params'] = dict(fields['params'], description=f'at most {CONTROLLER_PARAMS_BYTES >> 10} KiB')
        row['inputSchema']['required'] = ['path', 'duration_s']
        actuator, joint = next(iter((self._info(access).get('joint_of') or {'actuator1': 'joint1'}).items()))
        where = ('a .py file in /workspace, written with ars_run_command' if self.shell else 'a .py file in your workspace')
        row['description'] = (
            f'Control the robot from your own code, faster than one call per motion: runs your Python module `path` ({where}) for '
            '`duration_s` of simulated time. init(ctx) is optional and returns the dict `mem`; ctx has params, control_hz, every '
            'and robots. step(obs, mem) runs every `every` control ticks and returns (cmd or None, stop reason or None). obs has '
            'step, time_s and one dict per `observe` entry (kinds as in ars_watch). '
            "cmd is {'actuators': {'values': {actuator: target}}} and/or {'tcp': {'position': [x, y, z], 'quaternion': "
            f"[x, y, z, w]}}}} in the robot base frame. {'Joints move there at their speed limits' if self._info(access).get('driven', True) else 'Targets go straight to the motors, so move them a little per step'}; "
            'the last target is held, also after an early stop. The module has the standard library only, no files and no network. Returns the observations, mem, and the '
            'traceback if it failed. Example with observe [{"name": "arm", "kind": "joint"}] and params {"goal": 0.1}:\n'
            "def init(ctx):\n    return {'goal': ctx['params']['goal']}\n"
            f"def step(obs, mem):\n    if abs(mem['goal'] - obs['arm']['{joint}.q']) < 0.01:\n        return None, 'reached'\n"
            f"    return {{'actuators': {{'values': {{'{actuator}': mem['goal']}}}}}}, None")

    def eval_catalogue(self, access):
        rows = self.arms_catalogue(access) if 'arms' in (access.policy or {}) else self._catalogue(access)
        arms = self.arm_access(access)
        moving = [arm for arm, own in arms.items() if self._info(own).get('moving_base', True)]
        if arms and not moving:
            return [row for row in rows if row['name'] != 'ars_base_state']
        for row in rows:
            if row['name'] == 'ars_base_state' and 'arm' in row['inputSchema']['properties']:
                row['inputSchema']['properties']['arm'] = {'type': 'string', 'enum': moving}
        return rows

    def _catalogue(self, access):
        tools = []
        duration = dict(type='number', exclusiveMinimum=0, maximum=self._limits(access)[1], description='simulated time, s')
        texts = {
            'ars_base_state': 'Velocity of the robot base in its own frame: linear vx, vy, vz (m/s) and angular wx, wy, wz (rad/s).',
            'ars_lidar_scan': "Scan with your robot's LiDAR (`lidars`: only some of them): range statistics, the nearest return per "
                              '45 deg sector, and a top-down image.',
            'ars_fk': 'TCP pose [x, y, z, qx, qy, qz, qw] in the robot base frame for arm joints `q`, in joint_order of ars_policy_spec; '
                      'moves nothing.',
            'ars_ik': 'Find arm joints for a TCP pose [x, y, z, qx, qy, qz, qw] in the robot base frame, with the remaining error; '
                      'moves nothing. `seed`: joints to start from, in joint_order of ars_policy_spec.',
            'ars_policy_spec': 'Read how you may act: action space, speed and range limits, and the names and order of the actuators, '
                               'joints and TCP frames.',
            'ars_robot_state': 'Read your robot: joint q, qd and tau; actuator target, force and error; the TCP poses in the '
                               'base frame and the last commanded TCP goal. Lists are in the order of `reading` in ars_policy_spec.',
            'ars_robot_model': "Read your robot's model: joint tree, drives, TCP and site frames, collision shapes, cameras. "
                               '`section` gives one part in full, `name` one row of it.',
            'ars_watch': 'Record your robot during timed calls: ars_act_for and ars_run_controller then also return a time series per '
                         'watcher. Kinds: joint (values q, qd, tau; choose `joints`), actuator (ctrl, error, force; choose '
                         '`actuators`), tcp (pose in the base frame; choose the frame with `tcp`).',
            'ars_camera_capture': 'See the scene: one image from each of your cameras.'}
        if self.has_motors:
            texts['ars_robot_state'] += eval_motors.STATE_TEXT
        for row in copy.deepcopy(ArsTools.catalogue(access)):
            name, fields = row['name'], row['inputSchema']['properties']
            if (name in HIDDEN or name == 'ars_lidar_scan' and not (access.policy or {}).get('lidars')
                    or name == 'ars_camera_capture' and not self._info(access).get('cameras', True)):
                continue
            row['description'] = texts.get(name, row['description'])
            if name == 'ars_act':
                self._act_tool(row, access, duration)
            elif name == 'ars_run_controller':
                self._controller_tool(row, duration, access)
            elif name == 'ars_watch':
                row['inputSchema'] = obj({'action': {'enum': ['add', 'remove', 'list', 'read']}, 'watchers': self._watch_schema(True),
                                          'names': {'type': 'array', 'items': {'type': 'string'},
                                                    'description': 'watchers to remove, default all'}}, ('action',))
            elif name == 'ars_camera_capture' and self.shell:
                fields['save_to'] = {'type': 'string', 'description': 'folder in /workspace that also gets the images, unscaled, '
                                                                      'e.g. "views"'}
            elif name == 'ars_robot_model' and self.shell:
                row['description'] += (' `save_to` writes the model as files instead, for your own kinematics and planning: robot.xml '
                                       '(MJCF, the exact model: trust this one), robot.urdf (its header lists what URDF cannot express) '
                                       'and their collision meshes.')
                fields['save_to'] = {'type': 'string', 'description': 'folder in /workspace for the files, e.g. "robot"; give it alone'}
            tools.append(row)
        if self.shell:
            tools.append(eval_command.tool(self.clock_runs))
        if self.has_motors:
            tools.append(eval_motors.enable_tool())
        for name, description in DECLARATIONS.items():
            tools.append(dict(name=name, description=description, inputSchema=dict(type='object', properties={}, additionalProperties=False)))
        return tools

    # ---------- arguments ----------
    @staticmethod
    def _known(given, known, what):
        unknown = [name for name in given if name not in known]
        if unknown:
            raise ArgumentError(f'unknown {what} {unknown}; your robot has {list(known)}')

    def _watchers(self, rows, where, access):
        """The worker's watch specs of the agent's `rows`, bound to its own robot, or to that of the row's `arm`."""
        arms, out = self.arm_access(access), []
        takes = dict(joint={'joints', 'values'}, actuator={'actuators', 'values'}, tcp={'tcp'})
        for row in rows:
            own = arms[row['arm']] if 'arm' in row else access
            info, robot = self._info(own), (own.policy or {}).get('robot')
            row = self.own_watch(row, info, own.policy)
            kind, label = row['kind'], f'{where} {row["name"]!r}'
            extra = set(row) - {'name', 'kind', 'every'} - takes[kind]
            if extra:
                raise ArgumentError(f'{label}: kind {kind} takes {sorted(takes[kind])}, not {sorted(extra)}')
            if set(row.get('values', ())) - set(WATCH_VALUES.get(kind, ())):
                raise ArgumentError(f'{label}: the values of kind {kind} are {WATCH_VALUES[kind]}; got {row["values"]}')
            if info:
                self._known(row.get('joints', ()), info['q'], 'joints')
                self._known(row.get('actuators', ()), info['actuators'], 'actuators')
                self._known([row['tcp']] if 'tcp' in row else (), info['tcp_frames'], 'TCP frame')
            out.append({**row, 'entity' if kind == 'joint' else 'instance': robot})
        return out

    @staticmethod
    def _controller_arguments(args):
        try:
            json_params(args.get('params', {}), '`params`', limit=CONTROLLER_PARAMS_BYTES)
        except ValueError as exc:
            raise ArgumentError(str(exc)) from None
        names = [row['name'] for row in args.get('observe') or ()]
        for name in names:
            if name in ('step', 'time_s') or names.count(name) > 1:
                raise ArgumentError(f'observe: {name!r} ' + ('is given twice' if names.count(name) > 1 else 'is a name `obs` has already')
                                    + '; give each entry a name of its own')

    def _eval_arguments(self, name, arguments, schema, access):
        """`arguments` checked against the session's own schema and completed for the tool behind it."""
        if not isinstance(arguments, dict):
            raise ArgumentError('the arguments must be an object')
        args = copy.deepcopy(arguments)
        info, robot = self._info(access), (access.policy or {}).get('robot')
        if 'robot' in args and robot is not None:
            if args['robot'] != robot:
                raise ArgumentError(f'`robot` must be {robot!r}, your policy robot; leave it out')
            if 'robot' not in schema['properties']:
                args.pop('robot')
        if name == 'ars_act_for' and isinstance(args.get('end_effector'), dict):   # recordings name a hand's channel twice
            for channel, hand in (info.get('same') or {}).items():
                if channel in args['end_effector']:
                    value = args['end_effector'].pop(channel)
                    args['end_effector'].setdefault(hand, value)
        key = dict(ars_watch='watchers', ars_run_controller='observe').get(name)
        for row in args.get(key) if isinstance(args.get(key), list) else ():
            for owner in ('entity', 'instance'):
                if robot is not None and isinstance(row, dict) and row.get(owner) == robot:
                    row.pop(owner)
        check({**schema, 'additionalProperties': False}, args)
        if args.get(key):
            args[key] = self._watchers(args[key], 'watcher' if key == 'watchers' else 'observe', access)
        if name == 'ars_run_controller':   # what the worker would refuse; its receipts are not shown
            self._controller_arguments(args)
        if name == 'ars_act_for' and 'quaternion' in args:
            args['quaternion'] = unit_quaternion(args['quaternion'], 'quaternion')
        if name == 'ars_ik':
            pose = args['target_pose_in_base']
            args['target_pose_in_base'] = [*pose[:3], *unit_quaternion(pose[3:], 'target_pose_in_base[3:7]')]
        if name == 'ars_act_for' and not set(args) - {'duration_s', 'robot'}:
            still = ('give delta_position [0, 0, 0]' if 'delta_position' in schema['properties'] else 'repeat your last target')
            raise ArgumentError(f'give at least one target: {sorted(set(schema["properties"]) - {"duration_s", "robot"})}; '
                                f'to let time pass without moving, {still}')
        order = info.get('joint_order')
        joints = args.get(dict(ars_fk='q', ars_ik='seed').get(name))
        if joints is not None and order and len(joints) != len(order) and args.get('tcp') in (None, 'default'):
            raise ArgumentError(f'`{"q" if name == "ars_fk" else "seed"}` must have {len(order)} values, for {order}; got {len(joints)}')
        return args

    # ---------- calls ----------
    async def eval_call(self, name, arguments, access):
        async with self.eval_lock:
            tool = None if self.declaration else next((t for t in self.eval_catalogue(access) if t['name'] == name), None)
            if tool is None:
                return 'Tool unavailable (eval_restricted)', True
            if name in DECLARATIONS:
                if arguments:
                    return 'Declaration takes no arguments', True
                self.declaration = name
                await asyncio.to_thread(self.declare)
                return 'Episode ended.', False
            token = EVAL_CALL.set({})
            try:
                if 'arms' in (access.policy or {}):
                    return await self.arms_call(name, arguments, tool['inputSchema'], access)
                return await self._answer(name, self._eval_arguments(name, arguments, tool['inputSchema'], access), access)
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                return unexpected_error(name, exc, access), True
            finally:
                EVAL_CALL.reset(token)

    async def _answer(self, name, args, access):
        """Run one tool with checked arguments; `access` is the session's, or that of one of its arms."""
        if name in ('ars_act_for', 'ars_run_controller'):
            return await self._timed(name, args, access)
        if name == 'ars_run_command':
            return json.dumps(await eval_command.run(self.shell, self.bridge.workspace, **args)), False
        if name == 'ars_base_state':
            result = await asyncio.to_thread(self.env._command, 'base_velocity', dict(instance=access.policy['robot']))
            return json.dumps(result['data']), False
        if name == 'ars_camera_capture':
            return await self._capture(args, access)
        if name == 'ars_robot_model' and 'save_to' in args:
            return json.dumps(await self._robot_files(args, access)), False
        if name == 'ars_robot_model' and args.get('section') in (None, 'cameras'):
            return await self._model_with_cameras(args, access)
        if name == eval_motors.ENABLE_TOOL:
            return compact(await self.enable_motors(args, access)), False
        answer, failed = await ArsTools.call(self, name, args, access)
        if name == 'ars_policy_spec' and not failed:
            answer = json.dumps(self._policy_view(json.loads(answer), access))
        elif name == 'ars_robot_state' and not failed:
            data = await self._full_state(json.loads(answer), access)
            answer = compact(dict(step=data['step'], time_s=data['time_s'], **eval_answers.state_answer(data['proprio'], self._info(access)),
                                  **await self.motors_now(access)))
        return answer, failed

    async def _timed(self, name, args, access):
        several, (hz, maximum) = 'arms' in access.policy, self._limits(access)
        ticks = duration_ticks(args.pop('duration_s'), hz, maximum)
        start, limit = (await self.bridge.state())['step'], self.env.task.max_steps
        used = start - self.waited
        if limit is not None and used + ticks > limit:
            raise ArgumentError(f'Duration exceeds remaining simulation budget: {max(0, limit-used)/hz:.6g} s left')
        call = EVAL_CALL.get()
        call['within_s'] = ticks/hz
        # The watchers' rows are read once, after the last tick of the call.
        watches = self.__dict__.setdefault('watches', {})
        watching = watches.pop(access.session, None)
        try:
            if name == 'ars_run_controller':
                text, failed = await ArsTools.call(self, name, dict(args, max_steps=ticks), access)
            elif several:
                text, failed = await self.act_arms(args, call, access)
            else:
                text, failed = await ArsTools.call(self, 'ars_act', args, access)
        finally:
            if watching is not None:
                watches[access.session] = watching
        if failed:
            return text, True
        data = json.loads(text)
        if data.get('stopped_by') in ('error', 'refused', 'timeout', 'wall'):
            shown = ('stopped_by', 'reason', 'traceback', 'log', 'steps_advanced', 'mem')
            return json.dumps({k: data[k] for k in shown if data.get(k) is not None}), True
        remaining = ticks - data.get('steps_advanced', 0)
        if remaining:
            await asyncio.to_thread(self.env._command, 'step', dict(count=remaining))
        if several:
            end = await self.arms_state(access)
        else:
            end = await self._own_state(access)
        if end['step'] != start + ticks:
            raise ToolError('timed command interrupted')
        if watching is not None and watching['specs']:
            CALL_ACCESS.set(access)
            data.update(await self._watch_drain(access.session, watching))
        for key in ('code_sha256', 'timing', 'status', 'path', 'last_command'):   # of the harness, or known to the agent
            data.pop(key, None)
        if data.get('stopped_by') == 'max_steps':
            data['stopped_by'] = 'duration'
        if name == 'ars_act_for':
            missed = []
            for arm, policy in by_arm(access.policy).items():
                if arm is not None and arm not in args:
                    continue
                given, sent, row, reached = ((args, call, data, end) if arm is None else
                                             (args[arm], call['arms'][arm], data['arms'][arm], end['arms'][arm]))
                moves = policy['action_space'] == 'eef' and set(given) & TCP_FIELDS   # a hand-only action commands no TCP
                short = shortfall(dict(sent, target=row.get('target') if moves else None), reached, policy['eef']['tcp'], ticks/hz)
                missed += [text if arm is None else f'{arm}: {text}' for text in [*(row.pop('limited', None) or []), *short]]
            if missed:
                data['warning'] = 'limited: ' + '; '.join(missed)
        acted, moved = name == 'ars_act_for', {}
        for arm, policy in by_arm(access.policy).items():
            done = None if not acted else data if arm is None else data['arms'].get(arm)
            proprio = (end if arm is None else end['arms'][arm])['proprio']
            moved[arm] = eval_answers.motion_answer(proprio, self.eval_info if arm is None else self.eval_arms[arm], policy, done)
            moved[arm].update(await self.motors_now(access if arm is None else access._replace(policy=policy)))
        kept = {k: v for k, v in data.items() if v not in (None, '', {}) and (not acted or k in ('warning', 'watch'))}
        return compact(dict(step=end['step'], time_s=end['time_s'], **dict(kept, duration_s=ticks/hz, steps_advanced=ticks),
                            **(dict(arms=moved) if several else moved[None]))), False

    async def hold(self, ticks, access):
        """Let `ticks` control ticks pass between two calls, with the last targets held, and return how many did. Watchers record
        the timed calls only, so what they sampled here is dropped."""
        start = (await self.bridge.state())['step']
        await asyncio.to_thread(self.env._command, 'step', dict(count=ticks))
        end = (await self.bridge.state())['step']
        self.waits.append([start, end])
        watching = self.__dict__.get('watches', {}).get(access.session)
        if watching is not None and watching['specs']:
            CALL_ACCESS.set(access)
            await self._watch_send(access.session, dict(action='read'))
        return end - start

    async def _capture(self, args, access):
        save_to = args.pop('save_to', None)
        folder = None if save_to is None else '/'.join(parts(save_to, 'save_to'))
        content, failed = await ArsTools.call(self, 'ars_camera_capture', args, access)
        if failed or folder is None:
            return content, failed
        workspace, files = Workspace(self.bridge.workspace), {}
        for row in EVAL_CALL.get()['rows']:
            path = f'{folder}/{row["camera"]}.{"jpg" if row["mime"] == "image/jpeg" else "png"}'
            await asyncio.to_thread(workspace.write, path, row['raw'], 'save_to')
            files[row['camera']] = '/workspace/' + path
        for block in content:
            if block['type'] == 'text':
                value = json.loads(block['text'])
                camera = (value.get('camera') or {}).get('id')
                if camera in files:
                    block['text'] = json.dumps({**value, 'file': files[camera]})
        return content, False

    async def _model_with_cameras(self, args, access):
        """The compact robot model, or its section `cameras`, with the cameras this session sees (they are in the scene's rig,
        not in the robot's own model)."""
        full, name, robot = args.get('section') == 'cameras', args.get('name'), access.policy['robot']
        asked = {k: v for k, v in args.items() if k not in ('section', 'name')} if full else args
        text, failed = await ArsTools.call(self, 'ars_robot_model', dict(asked, section='sites') if full else asked, access)
        model = None if failed else json.loads(text)
        if failed or model.get('unchanged'):
            return text, failed
        if full:
            sites = model['data']
        else:
            text, failed = await ArsTools.call(self, 'ars_robot_model', dict(robot=robot, section='sites'), access)
            if failed:
                return text, True
            sites = json.loads(text)['data']
        manifest, seen = self.bridge.manifest(), access.policy['cameras']
        base = next((r['mount_pose'] for r in manifest['robots'] if r['instance'] == robot), [0., 0., 0., 0., 0., 0., 1.])
        rows = eval_answers.camera_rows([c for c in manifest.get('cameras') or [] if not seen or c['id'] in seen], sites, robot, base)
        if not full:
            model.pop('cameras', None)
            if rows:
                model['cameras'] = [f"{r['name']} {'@' + r['link'] if 'link' in r else 'fixed, in the base frame,'} "
                                    f"{r['position']} {r['width']}x{r['height']}" for r in rows]
            return json.dumps(model), False
        if name is not None:
            names = [r['name'] for r in rows]
            rows = [r for r in rows if r['name'] == name]
            if not rows:
                raise ArgumentError(f'no cameras row named {name!r}; names: {names}')
            model['name'] = name
        return json.dumps(dict(model, section='cameras', units=eval_answers.CAMERA_UNITS, data=rows)), False

    async def _robot_files(self, args, access):
        extra = sorted(set(args) - {'save_to', 'robot'})
        if extra:
            raise ArgumentError(f'`save_to` writes the whole model; leave out {extra}')
        folder = '/'.join(parts(args['save_to'], 'save_to'))
        workspace = Workspace(self.bridge.workspace)
        held, folders, _ = await asyncio.to_thread(workspace.contents, sandbox.FILES, sandbox.FILE_BYTES)
        with tempfile.TemporaryDirectory(prefix='ars-robot-files-') as made:
            result = await asyncio.to_thread(self.env._command, 'robot_files', dict(instance=access.policy['robot'], folder=made))
            sizes, out = result['data']['files'], {}
            written = {f'{folder}/{path}' for path in sizes}
            kept = {path: len(data) for path, data in held.items() if path not in written}
            count = len(kept) + len(folders) + len(sizes) + len(folder.split('/')) + 1
            size = sum(kept.values()) + sum(sizes.values())
            if count > sandbox.FILES or size > sandbox.FILE_BYTES:
                meshes = [n for path, n in sizes.items() if path.startswith('meshes/')]
                out['not_saved'] = (f'the {len(meshes)} files of meshes/ ({sum(meshes)/2**20:.1f} MiB): /workspace would hold {count} '
                                    f'files and {size/2**20:.1f} MiB, its limits are {sandbox.FILES} files and '
                                    f'{sandbox.FILE_BYTES >> 20} MiB. robot.xml and robot.urdf still name them')
                sizes = {path: n for path, n in sizes.items() if not path.startswith('meshes/')}
            for path in sizes:
                await asyncio.to_thread(workspace.write, f'{folder}/{path}', (Path(made)/path).read_bytes(), 'save_to')
        return dict(folder='/workspace/' + folder, files_bytes=sizes, **out, urdf=result['data']['urdf'])

    def _policy_view(self, data, access):
        """ars_policy_spec as the timed actions work: speed and time limits instead of per-action caps, each hand once."""
        hz, maximum = self._limits(access)
        info, policy, robot = self._info(access), data['policy'], data['robot']
        policy.pop('wait_steps', None)
        policy.pop('arm', None)
        policy.pop('eef' if policy['action_space'] == 'joint' else 'joint', None)
        for key in ('max_translation_m', 'max_rotation_rad'):
            policy.get('eef', {}).pop(key, None)
        policy.get('joint', {}).pop('max_delta_rad', None)
        if info:
            grippers = robot['channels'].get('gripper', {})
            for channel in info['same']:
                grippers.pop(channel, None)
            if not grippers:
                robot['channels'].pop('gripper', None)
            for channel in (c for group in robot['channels'].values() for c in group.values()):
                channel['joints'] = [info['joint_of'].get(a) for a in channel['actuators']]
            robot['arm_actuators'] = {a: r for a, r in robot['arm_actuators'].items() if a in info['arm']}
            if info['hands']:
                for key in ('gripper_actuators', 'gripper_range'):
                    robot.pop(key, None)
                if not grippers:
                    policy.pop('gripper', None)
        if 'motors' in (info or {}):
            data['motors'] = eval_motors.rule(info['motors'])
        data['limits'] = dict(control_tick_s=round(1/hz, 6), max_duration_s=maximum, acceleration_time_s=ACCEL_RAMP_S,
                              max_speed={a: round(v, 4) for a, v in (info.get('speeds') or {}).items()},
                              speed_unit='rad/s; a gripper: input units/s', **(dict(clock=CLOCK_RUNS_TEXT) if self.clock_runs else {}))
        if info:
            data['reading'] = {**eval_answers.reading_order(info), 'units': eval_answers.READING}
        return _rounded(data)

    async def _own_state(self, access):
        answer, failed = await ArsTools.call(self, 'ars_robot_state', {'robot': access.policy['robot']}, access)
        if failed:
            raise ToolError(answer)
        return await self._full_state(json.loads(answer), access)

    async def _full_state(self, data, access):
        """The reading behind the answers; before the first tick the solver has not seen the held inputs, so they come from the state."""
        if data.get('step') == 0:
            inputs = policy_actions.robot_reading(await self.bridge.state(), access.policy['robot'])['inputs']
            for name, row in data['proprio']['actuators'].items():
                if name in inputs and 'length' in row:
                    row['ctrl'] = round(inputs[name], 5)
                    if 'setpoint' in row and name in self._info(access).get('joint_of', ()):
                        row.update(setpoint=row['ctrl'], error=round(row['ctrl'] - row['length'], 5))
        return data
