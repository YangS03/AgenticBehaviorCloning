"""What an evaluated agent reads about the motors of its robot (base.contracts.robots.motor_state): the temperature limits once,
in ars_policy_spec; the motors that are limited or off, in ars_robot_state and after timed calls; and ars_enable_motors. Only
signals the real device reports are used. A session without a motor model has none of these texts, fields and tools."""
import asyncio

from ars.base.contracts.robots.motor_state import ENABLE_FATAL, ENABLE_FAULT_ACTIVE, FIELDS, REPORTED
from .common import ArgumentError, obj

ENABLE_TOOL = 'ars_enable_motors'
STATE_TEXT = ' `motors`: those that are limited or off.'
ENABLE_TEXT = 'Switch motors on again that have switched off; they move to their present targets at once.'
REASONS = {ENABLE_FAULT_ACTIVE: 'its error is still present', ENABLE_FATAL: 'it needs a power cycle'}


def view(motors, joints):
    """The reported part of the worker's reading: {joint: {field: value}} for those of `joints` that have a motor."""
    fields = [f for f in motors['spec']['reported'] if FIELDS[f][2] == REPORTED]
    return {j: {f: motors['state'][f][i] for f in fields} for i, j in enumerate(motors['spec']['joints']) if j in joints}


def lines(rows, spec):
    """{joint: its state in words} for the motors that are limited or off."""
    out, codes = {}, {c['code']: c for c in spec['codes']}
    for joint, row in rows.items():
        error, heat = row.get('error_code') or 0, row.get('chip_temperature_c')
        code = codes.get(error, dict(name='unknown error', severity='stop') if error else None)
        stopped = code is not None and code['severity'] in ('stop', 'fatal')
        if stopped or not row.get('enabled', True):
            text = ['off', code['name'] if stopped else f'ready for {ENABLE_TOOL}']
        elif heat is not None and heat > spec['derating_c'][0]:
            text = ['current limit lowered']
        elif row.get('current_limit_active'):
            text = ['at its current limit']
        else:
            continue
        out[joint] = ', '.join([*text, *([] if heat is None else [f'{heat:.1f} degC'])])
    return out


def rule(spec):
    """`motors` of ars_policy_spec."""
    start, end = spec['derating_c']
    return (f'From {start:g} to {end:g} degC the current limit of a motor falls to {spec["derated_current_a"]:g} A. Above '
            f'{spec["fault_c"]:g} degC the motor switches off; below {spec["fault_clear_c"]:g} degC {ENABLE_TOOL} switches it on again.')


def enable_tool():
    names = {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'description': 'default all that are off'}
    return dict(name=ENABLE_TOOL, description=ENABLE_TEXT, inputSchema=obj({'joints': names}))


class MotorActions:
    """The part of EvalActions for robots with a motor model; `info['motors']` of an arm is the constant spec."""

    @property
    def has_motors(self):
        return any('motors' in info for info in (getattr(self, 'eval_info', None) or {}, *(getattr(self, 'eval_arms', None) or {}).values()))

    async def _motors(self, robot):
        return (await asyncio.to_thread(self.env._command, 'motors', dict(instance=robot)))['data']

    async def _motor_spec(self, robot):
        """{'motors': the spec} of a robot whose scene entry has a motor model, else nothing."""
        modelled = any(r.name == robot and getattr(r, 'motor_model', None) is not None for r in self.env.task.scene.model_robots)
        return dict(motors=(await self._motors(robot))['spec']) if modelled else {}

    async def motors_now(self, access):
        """{'motors': the motors of this arm that are limited or off}, or nothing."""
        info = self._info(access)
        if 'motors' not in info:
            return {}
        found = lines(view(await self._motors(access.policy['robot']), info['q']), info['motors'])
        return dict(motors=found) if found else {}

    async def enable_motors(self, args, access):
        info, robot = self._info(access), access.policy['robot']
        if 'motors' not in info:
            raise ArgumentError(f'{robot} has no motors that switch off')
        rows = view(await self._motors(robot), info['q'])
        self._known(args.get('joints', ()), rows, 'motors')
        asked = args.get('joints') or [j for j, text in lines(rows, info['motors']).items() if text.startswith('off')]
        reasons = {} if not asked else (await asyncio.to_thread(
            self.env._command, 'enable_motors', dict(instance=robot, joints=asked)))['data']
        refused = {j: REASONS.get(why, why) for j, why in reasons.items() if why}
        return dict(enabled=[j for j in asked if not reasons[j]], **(dict(refused=refused) if refused else {}))
