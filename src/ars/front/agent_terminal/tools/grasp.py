"""Dexterous-hand reads: ars_grasp_synthesize (optional grasp synthesis, scene-read) and ars_hand_ik (multi-fingertip
IK, robot-read)."""
from ..session.common import ToolError, obj

GRASP_FIELDS = {
    'robot': 'meta',
    'hand_channel': 'robot-spec',
    'palm_site': 'robot-spec',
    'object': 'meta',
    'fingers_used': 'robot-spec',
    'cache_hit': 'debug',
    'cache_key': 'debug',
    'elapsed_ms': 'debug',
    'candidates': 'world',
    'search': 'debug',
    'reason': 'meta',
    'note': 'meta',
}

# core.ToolSpec fields: write, description, schema, session_allowable, auto_approve, cls, fields, gated.
GRASP_TOOLS = {
    'ars_grasp_synthesize': (
        False,
        'Optional grasp synthesis for any dexterous hand and scene object: ranked sim-checked wrist poses, '
        'joint/fingertip targets, contacts and quality.',
        {
            'type': 'object',
            'properties': {
                'object': {'type': 'string'},
                'robot': {'type': 'string'},
                'hand': {'type': 'string'},
                'fingers': {'type': 'array', 'items': {'type': 'string'}},
                'approach_direction': {'type': 'array', 'items': {'type': 'number'}},
                'keep_out': {'type': 'array', 'items': {'type': 'object'}},
                'max_force': {'type': 'number'},
                'num_candidates': {'type': 'integer', 'minimum': 1, 'maximum': 20},
                'sim_verify': {'type': 'boolean'},
                'use_cache': {'type': 'boolean'},
            },
            'required': ['object'],
        },
        True,
        None,
        'scene-read',
        GRASP_FIELDS,
        None,
    ),
    'ars_hand_ik': (
        False, 'Multi-fingertip (+ optional wrist) IK handling tendon/coupled joints; returns actuators, joints, per-tip '
        'residuals and collisions.',
        obj({'robot': {'type': 'string'}, 'targets': {'type': 'object'}, 'wrist': {'type': ['array', 'object']},
             'frame': {'type': 'string', 'enum': ['base', 'world']}, 'seed': {'type': 'object'},
             'max_joint_delta': {'type': ['number', 'object']}, 'scene_avoidance': {'type': 'boolean'},
             'ignore_bodies': {'type': 'array', 'items': {'type': 'string'}}}, ('targets',)),
        True, None, 'robot-read',
        {'robot': 'meta', 'frame': 'meta', 'within_tolerance': 'proprio', 'max_position_error_m': 'proprio',
         'per_tip': 'proprio', 'wrist': 'proprio', 'joints': 'proprio', 'actuators': 'proprio', 'coupled_joints': 'proprio',
         'collision_free': 'proprio', 'self_collisions': 'proprio', 'scene_collisions': 'world', 'time_ms': 'debug'},
        {'scene_avoidance': ('scene-read', ''), 'ignore_bodies': ('scene-read', '')}, False),
}


class GraspTools:
    async def ars_grasp_synthesize(
        self,
        object,
        robot=None,
        hand=None,
        fingers=None,
        approach_direction=None,
        keep_out=None,
        max_force=None,
        num_candidates=5,
        sim_verify=True,
        use_cache=True,
    ):
        from .core import command

        state = await self.bridge.state()
        payload = {
            'object': object,
            'num_candidates': num_candidates,
            'sim_verify': sim_verify,
            'use_cache': use_cache,
        }
        if robot is not None:
            payload['robot'] = robot
        if hand is not None:
            payload['hand'] = hand
        if fingers is not None:
            payload['fingers'] = fingers
        if approach_direction is not None:
            payload['approach_direction'] = approach_direction
        if keep_out is not None:
            payload['keep_out'] = keep_out
        if max_force is not None:
            payload['max_force'] = max_force
        result = await self.bridge.read('command', command(state['generation'], 'grasp_synthesize', payload))
        if result.get('status') != 'APPLIED':
            raise ToolError('grasp_synthesize: ' + str(result.get('error') or result.get('status')))
        return result['data']

    async def ars_hand_ik(self, targets, robot=None, wrist=None, frame='base', seed=None, max_joint_delta=None,
                          scene_avoidance=False, ignore_bodies=None):
        from .core import command
        instance = self.resolve_robot(robot)
        state = await self.bridge.state()
        payload = {'instance': instance, 'targets': targets, 'frame': frame}
        if wrist is not None:payload['wrist'] = wrist
        if seed is not None:payload['seed'] = seed
        if max_joint_delta is not None:payload['max_joint_delta'] = max_joint_delta
        if scene_avoidance:payload['scene_avoidance'] = True
        if ignore_bodies is not None:payload['ignore_bodies'] = ignore_bodies
        result = await self.bridge.read('command', command(state['generation'], 'hand_ik', payload))
        if result.get('status') != 'APPLIED':
            raise ToolError('hand_ik: ' + str(result.get('error') or result.get('status')))
        return result['data']
