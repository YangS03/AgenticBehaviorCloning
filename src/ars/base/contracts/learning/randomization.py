# SPDX-License-Identifier: Apache-2.0
"""Training randomisation of an ars.rl-task.v3 (``task.randomization``, default absent = nominal model).

Model parameters are drawn once per world when the env is built (uniform in the given range, seeded), the way
motion tracking does it: thousands of worlds cover the range and no per-episode solver update is paid. Per-step parts
(gravity feedforward error, action delay, observation noise) run on the device in the env step.

``robot`` (the rl-task's ``action.robot``); a scale is [low, high] for every listed item, or {name: [low, high]}:
  gravity_comp_scale    {joint: [low, high]}: the controller's gravity feedforward on that joint is scale * g(q); the
                        model's own compensation is exact (scale 1), the difference is applied as a joint force
  joint_friction_scale, joint_damping_scale, joint_armature_scale     per joint of the robot
  kp_scale, kd_scale, force_limit_scale                               per position actuator of the robot
  link_mass_scale       per body (inertia scales with it; the gravity compensation follows the new mass)
  link_com_m            radius of a uniform offset of each body's centre of mass
  payload               {body, mass_kg: [low, high]}: mass added at that body's centre of mass that the gravity
                        compensation does not know (its gravcomp drops to m0 / (m0 + payload))
``objects``: mass_scale (free bodies outside the robot), friction_scale (one factor per world on every shape),
  shape_friction        [{shapes: regex, mu: [low, high]}, ...]: one sliding friction per group and world for the
                        shapes whose label (``<object>/<shape>``) the regex finds (re.search), replacing the scaled
                        value; e.g. both sides of a printed fit, so MuJoCo's larger-of-the-two gives the pair that value
``observation``: joint_position_lsb_rad (joints.q of the actor rounded to that step), noise {field: std} (actor only),
  joint_position_offset_rad   {joint: max}: a fixed encoder zero error per world, uniform in +-max, added to the actor's
                        joints.q; with an ee_delta arm the actor's tcp.pose moves with it (first order, as forward
                        kinematics of the read angles would)
``action``: delay_control_steps [low, high] (the new target reaches the actuators that many control steps late),
            redraw 'episode' | 'step'
``render``: camera image randomisation, base.contracts.learning.render_randomization
"""
import re

from ars.base.contracts.validate import object_fields

ROBOT = {'gravity_comp_scale', 'joint_friction_scale', 'joint_damping_scale', 'joint_armature_scale', 'kp_scale', 'kd_scale',
         'force_limit_scale', 'link_mass_scale', 'link_com_m', 'payload'}
BY_NAME = ('joint_friction_scale', 'joint_damping_scale', 'joint_armature_scale', 'kp_scale', 'kd_scale', 'force_limit_scale',
           'link_mass_scale')


def _range(value, name, *, positive=True):
    if (not isinstance(value, list) or len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
            or value[0] > value[1] or (positive and value[0] <= 0)):
        raise ValueError(f'{name}: [low, high] with low <= high' + (' and low > 0' if positive else ''))
    return [float(value[0]), float(value[1])]


def _scale(value, name):
    if isinstance(value, dict):
        if not value:
            raise ValueError(f'{name}: at least one name')
        return {str(k): _range(v, f'{name}.{k}') for k, v in value.items()}
    return _range(value, name)


def _shape_friction(groups):
    name = 'task.randomization.objects.shape_friction'
    if not isinstance(groups, list) or not groups:
        raise ValueError(f'{name}: a list of {{shapes: regex, mu: [low, high]}}')
    out = []
    for k, group in enumerate(groups):
        object_fields(group, {'shapes', 'mu'}, f'{name}[{k}]')
        if not isinstance(group.get('shapes'), str) or not group['shapes']:
            raise ValueError(f'{name}[{k}].shapes: a regex on shape labels')
        try:
            re.compile(group['shapes'])
        except re.error as error:
            raise ValueError(f'{name}[{k}].shapes: {error}') from None
        out.append({'shapes': group['shapes'], 'mu': _range(group.get('mu'), f'{name}[{k}].mu')})
    return out


def validate(value):
    """The checked ``task.randomization`` block (rl_task contract)."""
    object_fields(value, {'robot', 'objects', 'observation', 'action', 'render'}, 'task.randomization')
    out = {}
    if 'render' in value:   # camera images: base.contracts.learning.render_randomization
        from ars.base.contracts.learning.render_randomization import validate as validate_render
        out['render'] = validate_render(value['render'])
    if 'robot' in value:
        robot = value['robot']
        object_fields(robot, ROBOT, 'task.randomization.robot')
        item = {k: _scale(robot[k], 'task.randomization.robot.' + k) for k in BY_NAME if k in robot}
        if 'gravity_comp_scale' in robot:
            if not isinstance(robot['gravity_comp_scale'], dict):
                raise ValueError('task.randomization.robot.gravity_comp_scale: {joint: [low, high]}')
            item['gravity_comp_scale'] = _scale(robot['gravity_comp_scale'], 'task.randomization.robot.gravity_comp_scale')
        if 'link_com_m' in robot:
            radius = robot['link_com_m']
            if isinstance(radius, bool) or not isinstance(radius, (int, float)) or radius < 0:
                raise ValueError('task.randomization.robot.link_com_m: a radius in metres')
            item['link_com_m'] = float(radius)
        if 'payload' in robot:
            payload = robot['payload']
            object_fields(payload, {'body', 'mass_kg'}, 'task.randomization.robot.payload')
            if not isinstance(payload.get('body'), str) or not payload['body']:
                raise ValueError('task.randomization.robot.payload.body: a body name of the robot')
            item['payload'] = {'body': payload['body'],
                               'mass_kg': _range(payload.get('mass_kg'), 'task.randomization.robot.payload.mass_kg', positive=False)}
            if item['payload']['mass_kg'][0] < 0:
                raise ValueError('task.randomization.robot.payload.mass_kg: not negative')
        out['robot'] = item
    if 'objects' in value:
        object_fields(value['objects'], {'mass_scale', 'friction_scale', 'shape_friction'}, 'task.randomization.objects')
        out['objects'] = {k: _range(v, 'task.randomization.objects.' + k) for k, v in value['objects'].items() if k != 'shape_friction'}
        if 'shape_friction' in value['objects']:
            out['objects']['shape_friction'] = _shape_friction(value['objects']['shape_friction'])
    if 'observation' in value:
        observation = value['observation']
        object_fields(observation, {'joint_position_lsb_rad', 'joint_position_offset_rad', 'noise'}, 'task.randomization.observation')
        item = {}
        if 'joint_position_offset_rad' in observation:
            offset = observation['joint_position_offset_rad']
            if (not isinstance(offset, dict) or not offset
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in offset.values())):
                raise ValueError('task.randomization.observation.joint_position_offset_rad: {joint: largest offset}')
            item['joint_position_offset_rad'] = {str(k): float(v) for k, v in offset.items()}
        if 'joint_position_lsb_rad' in observation:
            step = observation['joint_position_lsb_rad']
            if isinstance(step, bool) or not isinstance(step, (int, float)) or step <= 0:
                raise ValueError('task.randomization.observation.joint_position_lsb_rad: a positive step')
            item['joint_position_lsb_rad'] = float(step)
        noise = observation.get('noise', {})
        if not isinstance(noise, dict) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in noise.values()):
            raise ValueError('task.randomization.observation.noise: {field: standard deviation}')
        if noise:
            item['noise'] = {str(k): float(v) for k, v in noise.items()}
        out['observation'] = item
    if 'action' in value:
        action = value['action']
        object_fields(action, {'delay_control_steps', 'redraw'}, 'task.randomization.action')
        delay = action.get('delay_control_steps')
        if (not isinstance(delay, list) or len(delay) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in delay)
                or not 0 <= delay[0] <= delay[1]):
            raise ValueError('task.randomization.action.delay_control_steps: [low, high] whole control steps, 0 <= low <= high')
        if action.get('redraw', 'episode') not in ('episode', 'step'):
            raise ValueError("task.randomization.action.redraw: 'episode' or 'step'")
        out['action'] = {'delay_control_steps': list(delay), 'redraw': action.get('redraw', 'episode')}
    return out
