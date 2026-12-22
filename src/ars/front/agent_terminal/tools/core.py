"""ARS tools for agent CLIs (vendor-neutral): generic reads of the running scene and approved writes through the editor.

Nothing here imports physics. Reads use this module's own worker connection (no control lease): the worker's latest
published state (`display`, the same push the pages get; nothing is recorded or stepped) and the articulation
description (`articulation_info`, read once per worker session). Writes are ars.command.v1 commands sent through the
page that holds the control lease, under the same gate as page commands; the worker wraps the reversible ones into
history transactions, so the editor's undo/redo and journal cover them. Every write needs one approval in the panel
(service.ask) unless the session's approval policy is `never` or the call form is auto-approved (ToolSpec.auto_approve). The vision reads (ars_view_capture / ars_view_render)
are rendered by the editor page (vision.py) and answer an image plus text.

The tool set and each tool's arguments are generic: entity, body, joint, actuator and TCP names come from the scene
(ars_scene / ars_articulations), never from this file."""
import asyncio
import base64
import hashlib
from pathlib import Path
import json
import math
import os
import sys
import time
import uuid
from typing import NamedTuple, Optional
from ars.base.contracts.protocol.motion import OBSERVE, STOP_IF
from ars.world.robots.description import SECTIONS as ROBOT_SECTIONS, robot_view
from ars.world.robots.joint_profile import deviation
from ars.world.robots.validation import channel_kind

from ..session.session_log import CALL_RECORD, MCP_META, MCP_REQUEST, coord, worker_result
from ars.base.contracts.world_frame import tcp_pose_in_base, compose_pose
from ars.world.robots.tcp import jaw_opening
from .geometry import compose, qaxis, qmul, qrot, shape_box, world_box

from ars.app.runtime.control import policy as policy_actions
from ..backend import tags
from .route import ROUTE_SCHEMA, ROUTE_FIELDS, RouteTools, route_config
from ..backend.tags import WRITE_FIELDS
from .robot import GRASP_TOOLS, LIDAR_TOOLS, ROBOT_FIELDS, ROBOT_SCENE_WRITES, ROBOT_TOOLS, SENSOR_FIELDS, RobotTools
from .plan import PLAN_FIELDS, PLAN_SCHEMA, PlanTools
from .contacts import CONTACT_TOOLS, ContactTools
from .policy import POLICY_TOOLS, POLICY_TAGS, TRIAL_TOOLS, TRIAL_TAGS, PolicyTools

# Shared with scene_tools; re-exported here (the established import path).
from ..session.common import CALL_ACCESS, CALL_ARGUMENTS, EVAL_CALL, LEASE_TEXT, QUAT, REFUSED, VEC3, ArgumentError, ToolError, normalized, obj, rounded, unexpected_error  # noqa: F401

SERVER_NAME = 'ars'
RESULT_LIMIT = 24000
# The rules line for sessions offered ars_robot_model; the human2sim and recon AGENT files open with the same sentence.
ROBOT_MODEL_RULE = ('Read ars_robot_model before planning motion or judging reach and contacts: compact view first, '
                    'a section for full rows; later reads pass if_changed=<hash>.')
# Appended once to a non-empty `deviation`: where to look next, for sessions offered that tool.
CONTACT_HINT = ' ars_contact_forces shows what the arm is touching.'
def contact_hint():
    """CONTACT_HINT when the calling session is offered ars_contact_forces (no session: build tier), else ''."""
    access, spec = CALL_ACCESS.get() or tags.FULL, TOOLS['ars_contact_forces']
    return CONTACT_HINT if spec.cls in access.classes and offered(spec, access) else ''
def lead(out, line):
    """`out` with `deviation` right after `status`, where the agent reads first; unchanged without one."""
    return {'status': out.get('status'), 'deviation': line + contact_hint(), **out} if line else out


class McpContent(list):
    """A tool result given as MCP content blocks (e.g. an image plus its text) instead of one JSON text."""


class ToolSpec(NamedTuple):
    """One registry entry. Writes are the only tools that ask for approval. `session_allowable` says whether the panel
    may offer Always allow this tool in this session for a write (one allowance per tool name, until the session ends); a tool whose
    calls must each be approved sets it False. Scene-repository edits use `auto_approve` to skip approval. `cls` is the tool's
    capability class and `fields` its result-field detail tags (tags.py; docs/specs/agent-tiers.md, "Tag schema"): every
    tool must have both (TOOL_TAGS below, or set on the entry itself). `gated` names arguments that need one more class:
    argument -> (class, sentence added to the description); a session without that class does not see the argument in
    the schema or description, and a call that passes it is refused."""
    write: bool
    description: str
    schema: dict
    session_allowable: bool = True
    # arguments -> bool: a call form that runs without an approval dialog (None: every call asks).
    auto_approve: object = None
    cls: Optional[str] = None
    fields: Optional[dict] = None
    gated: Optional[dict] = None
    # True: for a session with a tier 3 policy (its robot and action space); a tier 3 session still waiting for its
    # policy gets only those that are not arm tools (ARM_CLASSES). False: never for a policy session or tier 3 (tier 3
    # acts only through ars_act / ars_robot_state). None: any session.
    policy: Optional[bool] = None
    needs_policy_robot: bool = False
    policy_switch: Optional[str] = None


# The arm tools' classes: a tier 3 session waiting for its policy lists none of them. Codex reads an MCP server's tool
# list once per thread, so the session gets them on a fresh thread when its policy is applied (service.send, surface).
ARM_CLASSES = frozenset({'robot-read', 'robot-write'})


def offered(spec, access):
    """Whether a session with `access` gets this tool at all (its class aside), by ToolSpec.policy."""
    if access.evaluation and sys.platform != 'linux' and spec is TOOLS['ars_run_controller']:
        return False
    if access.tier == 3 and spec.policy_switch and not (access.policy or {}).get(spec.policy_switch, True):
        return False
    if spec.needs_policy_robot and access.tier == 3 and access.policy is None:
        return False
    if spec.policy is None:
        return True
    if spec.policy is False:
        return access.policy is None and access.tier != 3
    return access.policy is not None or (access.tier == 3 and spec.cls not in ARM_CLASSES)


# ars_act's action fields per action space (and eef mode); the catalogue lists only the session's own, so a policy
# change of action space or mode changes the tool list (a fresh thread, surface()).
from ars.app.runtime.control.policy import act_fields


def stepped(arguments):
    """The combined move-and-advance form of ars_tcp_target: auto-approved."""
    return isinstance(arguments, dict) and 'steps' in arguments


# name -> ToolSpec (plain (write, description, input schema) tuples are normalised below). A description says what the
# tool does and its key limits in one or two sentences; usage, result fields and caveats are in docs/specs/agent-tools.md,
# which the tool's capability-tree node (TOOL_NODES) links. tests/unit/test_tool_schema_budget.py caps the bytes.
TOOLS = {
    'ars_route_select': ToolSpec(True, 'Choose one allowed reconstruction profile once, then follow its prompt.',
        ROUTE_SCHEMA, auto_approve=lambda arguments: True, cls='route', fields=ROUTE_FIELDS),
    'ars_scene': (False, 'Scene summary: entities, joints, robots with TCPs and grippers, free bodies, poses, AABBs, '
                  'timing.', obj()),
    'ars_state': (False, 'Current state: step, time, playback, joints, robot TCP poses, actuator inputs; `entity` narrows '
                  'it.',
                  obj({'entity': {'type': 'string'}})),
    'ars_articulations': (False, 'Bodies, joints, limits, frames, actuators and equality constraints of one entity or all.', obj({'entity': {'type': 'string'}})),
    'ars_joint_pose': (False, 'Pose of a joint\'s child body at value `q` (clamped), other joints as now; changes nothing.',
                       obj({'entity': {'type': 'string'}, 'joint': {'type': 'string'}, 'q': {'type': 'number'}},
                           ('entity', 'joint', 'q'))),
    'ars_history': (False, 'The editor operation history: records, cursor, can_undo/can_redo.', obj()),
    'ars_surface_state': ToolSpec(False, 'Remaining contamination per surface and region (polish surfaces: polished fraction, mean gloss, friction), optionally as a PNG mask.',
                                 obj({'surface':{'type':'string'},'mask':{'type':'boolean'}}), policy=False),
    # Robot proprioception: one worker `joint_torques` read (MuJoCo solver data of the last physics substep, read time).
    'ars_joint_torques': ToolSpec(False, 'One robot\'s joints (q, qd, tau, limits), actuators (ctrl, force, saturation) and TCP goal vs '
                          'achieved.', obj({'instance': {'type': 'string'}}, ('instance',)),
                          policy=False),
    'ars_tcp_target': ToolSpec(True, 'Set a TCP target (absolute or relative) by arm-only IK, returning the verdict; servos track it '
                       'while physics runs.',
                       obj({'instance': {'type': 'string'}, 'tcp': {'type': 'string'}, 'position': VEC3, 'quaternion': QUAT,
                            'stop_if':STOP_IF, 'observe':OBSERVE,
                            'delta_position': VEC3, 'delta_rotation': {**VEC3, 'description': 'axis-angle vector, rad'},
                            'frame': {'type': 'string', 'enum': ['world', 'tcp']},
                            'max_residual_m': {'type': 'number', 'exclusiveMinimum': 0},
                            'max_joint_delta': {'type':'object','additionalProperties':{'type':'number','exclusiveMinimum':0}},
                            'settle': {'type':'boolean'},
                            'steps': {'type': 'integer', 'minimum': 1, 'maximum': 10000}}, ('instance',)), auto_approve=stepped, policy=False,
                       # The steps form advances time (BRIEF 7d): only sessions that may step the simulation get it.
                       gated={'observe':('sim-time', ''), 'stop_if':('sim-time', ''),
                              'steps': ('sim-time', '`steps` then advances paused physics (no approval); `deviation` names joints far from their command.')}),
    'ars_robot_motion': ToolSpec(True, 'Interpolate robot joints/groups to `targets` over `steps` (paused); supports multi-group/per-finger targets and `target_force`.',
                      obj({'settle':{'type':'boolean'}, 'instance': {'type':'string'}, 'tcp': {'type':'string'},
                           'targets': {'type':'object'},
                           'steps': {'type':'integer','minimum':1,'maximum':10000},
                           'max_step_delta': {'type':['number','object']},
                           'target_force': {'type':['number','object']},
                           'stop_if':STOP_IF,'observe':OBSERVE},
                          ('instance','targets','steps','max_step_delta')), auto_approve=lambda _: True, policy=False),
    'ars_actuators': ToolSpec(True, 'Set actuator inputs (flat or per-finger); grippers/hands accept scalar or per-finger `target_force` and `ramp_steps`/`release_steps`.',
                      obj({'instance': {'type': 'string'}, 'values': {'type': 'object'},
                           'target_force':{'type':['number','object']},
                           'ramp_steps':{'type':'integer','minimum':1,'maximum':10000},
                           'release_steps':{'type':'integer','minimum':1,'maximum':10000}}, ('instance', 'values')),
                      gated={'ramp_steps':('sim-time', ''), 'release_steps':('sim-time', '')}, policy=False),
    'ars_play': ToolSpec(True, 'Start paused physics at its current speed; refused while it runs.',
                         obj({'speed': {'type': 'number'}}),
                         gated={'speed': ('sim-time', '`speed` (0.1..4 x real time) also sets it.')}),
    'ars_pause': (True, 'Pause continuous physics.', obj()),
    'ars_step': (True, 'Advance paused physics by `count` control steps (1..10000); returns each robot\'s state; `deviation` names joints far from their command.',
                 obj({'count': {'type': 'integer'}}, ('count',))),
    'ars_undo': (True, 'Undo the last history record: restores the control target, not physics.', obj()),
    'ars_redo': (True, 'Redo the next history record.', obj()),
    'ars_explore_snapshot': ToolSpec(True, 'Live single-world editor without scene checkpoints: save, restore (exact), list or drop a labelled whole-scene snapshot '
                                     '(max 4, in memory); refused in a trial, and a restore needs a reset before the next one.',
                                     obj({'action': {'enum': ['save', 'restore', 'list', 'drop']}, 'label': {'type': 'string'}},
                                         ('action',)), policy=False),
    'ars_set_state': ToolSpec(True, 'Live single-world editor without scene checkpoints. Debug only, no physics. For building/debugging scenes. Never use in RL data collection, BC data, '
                              'or h2s/r2s trials: it produces no control commands and the result is not physically reachable. Sets the '
                              'instance joints and base pose (world) and/or free-body poses; zero velocity, controllers restarted. Refused past 1 mm new overlap; the next trial needs a reset.',
                              obj({'instance': {'type': 'string'}, 'joints': {'type': 'object', 'additionalProperties': {'type': 'number'}},
                                   'base': obj({k: {'type': 'number'} for k in ('x', 'y', 'yaw_deg')}, ('x', 'y', 'yaw_deg')),
                                   'bodies': {'type': 'object', 'additionalProperties': obj(
                                       {'position': {'type': 'array', 'items': {'type': 'number'}},
                                        'quaternion': {'type': 'array', 'items': {'type': 'number'}}},
                                       ('position', 'quaternion'))}}), policy=False),
    'ars_view_capture': (False, 'One JPEG of the user\'s editor view, with camera pose, step and time.',
                         obj({'max_side': {'type': 'integer', 'minimum': 64, 'maximum': 2048},
                              'quality': {'type': 'integer', 'minimum': 30, 'maximum': 95}})),
    # Tier 3 policy tools (docs/specs/agent-tiers.md, "tier 3 session configuration"): the session's robot and action space come from its policy.
    'ars_fk': ToolSpec(False, 'TCP pose in the robot base frame for joints `q` (joint_order of ars_policy_spec); moves nothing.',
                       obj({'robot': {'type': 'string'}, 'tcp': {'type': 'string'}, 'q': {'type': 'array', 'items': {'type': 'number'}},
                            'base': obj({k: {'type': 'number'} for k in ('x','y','yaw_deg')}, ('x','y','yaw_deg'))}, ('q',)),
                       gated={'base': ('scene-read', '`base` evaluates it at a world chassis pose.')}),
    'ars_ik': ToolSpec(False, 'Joints and residual for a base-frame TCP pose [x,y,z,qx,qy,qz,qw], with the scene collisions '
                       'of the solution and its path; moves nothing.',
                       obj({'robot': {'type': 'string'}, 'tcp': {'type': 'string'}, 'target_pose_in_base': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 7, 'maxItems': 7},
                            'seed': {'type': 'array', 'items': {'type': 'number'}}, 'scene_avoidance': {'type':'boolean'},
                            'max_joint_delta': {'type':'object','additionalProperties':{'type':'number','exclusiveMinimum':0}}}, ('target_pose_in_base',)),
                       gated={'scene_avoidance': ('scene-read', ''), 'max_joint_delta': ('scene-read', '')}),
    'ars_policy_spec': ToolSpec(False, 'This session\'s policy (robot, action space, limits) and the robot\'s actuators, joints '
                                'and TCP frames.', obj({'robot': {'type': 'string'}}), policy=True),
    'ars_base_move': ToolSpec(True, 'Planar target via collision-checked waypoints; policy: base frame. on_contact=report drives on. Ends reached/blocked/stalled/timeout_s.',
                              obj({'robot': {'type':'string'}, 'target':obj({k:{'type':'number'} for k in ('x','y','yaw_deg')},('x','y','yaw_deg')),
                                   'via':{'type':'array','items':obj({k:{'type':'number'} for k in ('x','y','yaw_deg')},('x','y','yaw_deg'))},
                                   'frame':{'enum':['base','world']}, 'on_contact':{'enum':['stop','report']},
                                   'speed':obj({k:{'type':'number','exclusiveMinimum':0} for k in ('lin_m_s','ang_deg_s')}),
                                   'accel':obj({k:{'type':'number','exclusiveMinimum':0} for k in ('lin_m_s2','ang_deg_s2')}),
                                   'tolerance':obj({k:{'type':'number','exclusiveMinimum':0} for k in ('pos_m','yaw_deg')}),
                                   **{k:{'type':'number','exclusiveMinimum':0} for k in ('stall_window_s','timeout_s')}},('target',)), needs_policy_robot=True),
    'ars_base_state': ToolSpec(False, 'Chassis pose, twist and mode; a policy reads its episode-relative odometry.', obj({'robot': {'type': 'string'}}), needs_policy_robot=True),
    'ars_robot_model': ToolSpec(False, 'The scene robot\'s compiled model, compact: joint tree, drives, TCP and site frames, '
                                'collision per body, cameras, base, hash. section: full rows (name: one row). '
                                'if_changed=<hash>: only {unchanged, hash} if unchanged.',
                                obj({'robot': {'type': 'string'}, 'section': {'enum': list(ROBOT_SECTIONS)}, 'name': {'type': 'string'},
                                     'if_changed': {'type': 'string'}}), policy_switch='allow_robot_model'),
    'ars_robot_state': ToolSpec(False, 'Proprioception of `robot` (needed with several robots), TCP in its base frame: joint q, qd, tau, limits; actuator ctrl, '
                                'force, servo error; TCP goal vs achieved.', obj({'robot': {'type': 'string'}}), policy=True),
    'ars_camera_capture': ToolSpec(False, 'Images from the designated fixed and wrist cameras (all, or the policy\'s `cameras`), '
                                   'without the editor page.',
                                   obj({'max_side': {'type': 'integer', 'minimum': 64, 'maximum': 2048},
                                        'quality': {'type': 'integer', 'minimum': 30, 'maximum': 95}})),
    'ars_act': ToolSpec(True, 'Execute one action in this session\'s action space (ars_policy_spec): eef delta_position (m) / '
                        'delta_rotation (axis-angle, rad), in the policy\'s frame (base or tcp), added to the last commanded '
                        'TCP target, eef absolute position / quaternion (base frame), or joint '
                        '`actuators`; `gripper` is one value in its range, `end_effector` maps hand channels to values. An '
                        'action beyond a limit is refused, never clipped. It sets targets only: the robot moves while '
                        'physics runs.',
                        obj({'robot': {'type': 'string'}, 'delta_position': VEC3, 'delta_rotation': {**VEC3, 'description': 'axis-angle vector, rad'},
                             'position': VEC3, 'quaternion': QUAT,
                             'actuators': {'type': 'object', 'additionalProperties': {'type': 'number'}},
                             'gripper': {'type': 'number'},
                             'end_effector': {'type': 'object', 'additionalProperties': {'oneOf': [
                                 {'type': 'number'}, {'type': 'array', 'items': {'type': 'number'}}]}}}),
                        # Within the policy's limits, enforced here; like the move form of ars_tcp_target, no dialog.
                        auto_approve=lambda arguments: True, policy=True),
    # Peer tools (class `peer`, teacher sessions only; docs/specs/agent-tiers.md, "peer tools"). They expose what the teacher can do
    # and its limits, not a teaching procedure. Not writes: a teacher's message needs no approval; the
    # student's own writes are approved by the user in the student's session as always.
    'ars_student_send': (False, 'Send one user message to the student: it steers a running turn or starts one; unaccepted steering '
                         'waits for the next turn. Text and labels are leak-checked. Annotations draw on a student camera image '
                         'in pixels: label [x,y]; arrow, box or circle [x1,y1,x2,y2].',
                         obj({'text': {'type': 'string', 'minLength': 1, 'maxLength': 32768},
                              'annotations': obj({'image_id': {'type': 'string'},
                                  'shapes': {'type': 'array', 'items': obj({
                                      'kind': {'type': 'string', 'enum': ['arrow', 'box', 'circle', 'label']},
                                      'coords': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 4},
                                      'text': {'type': 'string'}}, ('kind', 'coords'))}}, ('image_id', 'shapes'))}, ('text',))),
    'ars_student_wait': (False, 'Wait until the student\'s turn ends; returns its status, turn result, last reply and '
                         'the simulation step. TIMEOUT gives a reply only once.',
                         obj({'timeout_s': {'type': 'number', 'minimum': 1, 'maximum': 600, 'default': 60}})),
    'ars_interventions': (False, 'Teacher interventions of this run or a closed episode\'s run_dir, with blocked attempts and '
                          'rule hits.',
                          obj({'episode': {'type': ['integer', 'string']}, 'run_dir': {'type': 'string'}})),
    'ars_flag_intervention': ToolSpec(True, 'Append a semantic leak flag to an intervention; it never blocks or changes it.', obj({
        'intervention_id': {'type': 'string'}, 'reason': {'type': 'string'},
        'severity': {'type': 'string', 'enum': ['info', 'warning', 'leak'], 'default': 'warning'},
        'run_dir': {'type': 'string'}},
        ('intervention_id', 'reason')), auto_approve=lambda _: True),
    'ars_plan_read': (False, 'Read the scene plan, or one step of it; images only when selected.', PLAN_SCHEMA),
    'ars_student_read': (False, 'Read the student\'s events after `since` (at most 50 per call; `next` continues, `more` are left) and the list of '
                         'its images, newest first (index 0). Image content comes only for image_count (newest N), image_range '
                         '[first, last] or image_ids; each image costs about 1,200 tokens at 1024 px.',
                         obj({'since': {'type': 'integer', 'minimum': 0},
                              'kinds': {'type': 'array', 'items': {'type': 'string', 'enum': ['message', 'tool_call', 'approval', 'done', 'error']}},
                              'image_count': {'type': 'integer', 'minimum': 1},
                              'image_range': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}, 'minItems': 2, 'maxItems': 2},
                              'image_ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
                              'text_only': {'type': 'boolean'}})),
    'ars_student_interrupt': (False, 'Interrupt the student\'s current turn.', obj()),
    'ars_student_policy_write': (False, 'Write the student\'s control spec (ars.agent-policy.v1; ars_student_read `policy` has a '
                                 'prefilled draft). It is checked against the schema, the scene robots and the hard caps (eef '
                                 'max_translation_m <= 0.05, max_rotation_rad <= 0.3, joint max_delta_rad <= 0.2); a refused one '
                                 'changes nothing. It applies from the student\'s next turn.',
                                 obj({'policy': {'type': 'object'}}, ('policy',))),
    'ars_view_render': (False, 'Framing image from any pose, step, time; newton_warp ignores scene lighting and '
                        'looks: judge lighting with ars_recording_render stills.',
                        obj({'position': VEC3, 'target': VEC3, 'up': VEC3, 'fov': {'type': 'number', 'minimum': 5, 'maximum': 150},
                             'width': {'type': 'integer', 'minimum': 16, 'maximum': 2048},
                             'height': {'type': 'integer', 'minimum': 16, 'maximum': 2048},
                             'max_side': {'type': 'integer', 'minimum': 64, 'maximum': 2048},
                             'quality': {'type': 'integer', 'minimum': 30, 'maximum': 95}}, ('position', 'target'))),
}

_positive = {'type':'number','exclusiveMinimum':0}
TOOLS['ars_robot_waypoints'] = ToolSpec(True, 'Run world TCP poses (paused, scene-avoiding); `speed` caps step delta; `deviation` flags lag.',
    obj({'instance':{'type':'string'}, 'tcp':{'type':'string'}, 'scene_avoidance':{'type':'boolean'},
         'waypoints':{'type':'array','minItems':1,'maxItems':32,'items':obj({
             'pose':{'type':'array','minItems':7,'maxItems':7,'items':{'type':'number'}},
             'allow_contacts':{'type':'array','description':'Exact [link, body] pairs allowed during this segment.',
                               'items':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'string'}}},
             'speed':_positive,'gripper':{'type':['number','object']},'hand':{'type':['number','object']},'target_force':{'type':['number','object']},'tolerance_m':_positive,'tolerance_rad':_positive},('pose',))},
         'keyframes':{'type':'integer','minimum':0,'maximum':4},
         'settle':{'type':'boolean'}, 'stop_if':STOP_IF,'observe':OBSERVE},('instance','waypoints')),
    auto_approve=lambda _: True, policy=False, cls='sim-time', gated={'keyframes':('view-any', '')},
    fields={'stop':'world','substeps_advanced':'world','observed':'world','contact_summary':'world','waypoints':'world','stopped_at':'world','reason':'world','joint_velocity':'proprio','settled':'proprio',
            'tracking_error':'proprio','deviation':'proprio',tags.IMAGE:'image-any'})

_base_ik_fields = {'include_base': {'type':'boolean'}, 'base_weight': {'type':'number','minimum':0},
                   'base_bounds':obj({k:{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
                                      for k in ('x','y','yaw_deg')},('x','y','yaw_deg'))}
for _name in ('ars_ik','ars_robot_waypoints'):
    _tool = TOOLS[_name]
    _schema = dict(_tool.schema,properties={**_tool.schema['properties'], **_base_ik_fields})
    TOOLS[_name] = _tool._replace(schema=_schema,gated={**(_tool.gated or {}),
                        'include_base': ('scene-read', '`include_base` also solves the planar base.'),
                        'base_weight': ('scene-read', ''), 'base_bounds': ('scene-read', '')})

# name -> (capability class, result field tags). Tools may instead set `cls` / `fields` on their ToolSpec.
VIEW_FIELDS = {tags.IMAGE: 'image-any', 'camera': 'image-any', 'view': 'meta', 'step': 'meta', 'time_s': 'meta',
               'renderer': 'meta', 'width': 'meta', 'height': 'meta', 'latency_ms': 'debug', 'server_frame_step': 'debug',
               'note': 'debug'}
# The IK verdict's scene checks read the live scene (other entities' poses and names): world; a tier 3 session keeps the
# collision indication only.
SCENE_COLLISION_FIELDS = {'ik.scene_collision_free': 'world', 'ik.scene_collisions': 'world', 'ik.path_scene_collision': 'world',
                          'ik.warnings[].pairs': 'world'}
TOOL_TAGS = {
    'ars_interventions': ('leak-review', {'interventions': 'world'}),
    'ars_flag_intervention': ('leak-review', {'schema': 'meta', 'flag': 'world'}),
    'ars_plan_read': ('plan', PLAN_FIELDS),
    # ars_scene lists every robot, so `robots` is scene structure, not one robot's spec.
    'ars_scene': ('scene-read', {'schema': 'meta', 'units': 'meta', 'time': 'meta', 'control_dt_s': 'meta', 'scene_version': 'meta',
                                 'control': 'meta', 'articulated_entities': 'structure', 'robots': 'structure',
                                 'static_entities': 'structure', 'draggable_free_bodies': 'structure', 'body_drag': 'structure',
                                 'capabilities': 'structure', 'placement': 'world', 'history': 'history'}),
    # Robot entries and TCP goals of every robot together are mixed robot data: world.
    # Tags do not depend on the arguments: `joints` / `bodies` of a robot instance stay world here (tier 3 reads its own robot
    # through robot-read tools instead).
    'ars_state': ('scene-read', {'step': 'meta', 'time_s': 'meta', 'control_dt_s': 'meta', 'playback': 'meta', 'scene_version': 'meta', 'control': 'meta',
                                 'history_version': 'history', 'joints': 'world', 'body_drag': 'world', 'tcp_goals': 'world', 'robots': 'world', 'bodies': 'world', 'free_bodies': 'world',
                                 'beanbags': 'world', 'gas': 'world', 'liquids': 'world', 'particle_loads': 'world', 'surface_fluids': 'world', 'particle_sinks': 'world', 'temperature_k': 'world', 'thermal_energy_j': 'world'}),
    'ars_articulations': ('scene-read', {'*': 'structure'}),
    'ars_joint_pose': ('scene-read', {'*': 'world'}),
    'ars_history': ('history-read', {'*': 'history'}),
    'ars_surface_state': ('scene-read', {'surfaces':'world','soft_contact_reason':'world'}),
    # One robot's proprioception: the readout head is meta, its sampling description debug.
    'ars_joint_torques': ('robot-read', {'step': 'meta', 'time_s': 'meta', 'units': 'meta', 'current': 'meta',
                                         'source': 'debug', 'sample': 'debug', 'proprio': 'proprio'}),
    # The session robot's target, commanded inputs and IK verdict are proprio; solver diagnostics are debug. The `steps`
    # form advances time as part of the move, like tier 3's ars_act (BRIEF 3.1); `steps.result` is ars_step's result.
    'ars_tcp_target': ('robot-write', dict(WRITE_FIELDS, **{
        'joint_velocity':'proprio', 'settled':'proprio', 'relative_to': 'proprio', 'target': 'proprio', 'inputs': 'proprio', 'commanded_change_rad': 'proprio', 'ik_pose': 'proprio',
        'ik': 'proprio', 'ik.time_ms': 'debug', 'ik.iterations': 'debug', 'ik.restarts': 'debug', 'ik.trust_radius_rad': 'debug',
        'ik.seed': 'debug', 'ik.backend': 'debug', 'ik.fallback': 'debug', **SCENE_COLLISION_FIELDS,
        'stop':'world','substeps_advanced':'world','observed':'world','contact_summary':'world','steps': 'meta', 'steps.after': 'world', 'steps.result': 'meta', 'steps.result.proprio': 'proprio',
        'deviation': 'proprio'})),
    'ars_actuators': ('robot-write', WRITE_FIELDS),
    # Starting a paused simulation is its own class; the speed argument is sim-time (`gated`).
    'ars_play': ('sim-start', WRITE_FIELDS),
    'ars_pause': ('sim-time', WRITE_FIELDS),
    # `result` is the read-time state after the steps: proprioception per robot, the rest (step, time) meta.
    'ars_robot_motion': ('sim-time', dict(WRITE_FIELDS, **{'data':'world','data.stop':'world','data.observed':'world','data.contact_summary':'world','data.substeps_advanced':'world','data.joint_velocity':'proprio','data.settled':'proprio','data.tracking_error':'proprio','data.effort_limits':'proprio','deviation':'proprio','receipt':'meta'})),
    'ars_step': ('sim-time', dict(WRITE_FIELDS, **{'result': 'meta', 'result.proprio': 'proprio', 'deviation': 'proprio'})),
    # The record travelled (with the control target it restored) and the cursor are history.
    'ars_undo': ('history-write', dict(WRITE_FIELDS, undone='history', cursor='history', can_undo='history', can_redo='history')),
    'ars_redo': ('history-write', dict(WRITE_FIELDS, redone='history', cursor='history', can_undo='history', can_redo='history')),
    'ars_explore_snapshot': ('explore-state', WRITE_FIELDS),
    'ars_set_state': ('set-state', WRITE_FIELDS),
    'ars_view_capture': ('view-any', VIEW_FIELDS),
    'ars_view_render': ('view-any', VIEW_FIELDS),
    'ars_fk': ('robot-read', {'robot': 'meta', 'frame': 'meta', 'tcp': 'robot-spec', 'pose': 'proprio', 'joint_order': 'robot-spec'}),
    'ars_ik': ('robot-read', {'robot': 'meta', 'frame': 'meta', 'tcp': 'robot-spec', 'q': 'proprio', 'joints': 'proprio', 'residual': 'proprio', 'within_tolerance': 'proprio', 'diagnostics':'debug', 'delta_satisfied':'proprio',
                              'scene_collisions': 'world', 'path_scene_collision': 'world', 'scene_collision': 'proprio', 'base':'world'}),
    'ars_policy_spec': ('robot-read', {'policy': 'robot-spec', 'robot': 'robot-spec', 'robot.channels': 'robot-spec', 'cameras': 'robot-spec'}),
    'ars_base_move': ('robot-write', {'status':'meta','reason':'meta','stall':'meta','pose':'world','odometry':'proprio','error':'world',
                                      'path_m':'world','duration_s':'world','peak':'world','contacts':'world',
                                      'planned_contacts':'world','sample_range':'history'}),
    'ars_base_state': ('robot-read', {'pose': 'proprio', 'twist': 'proprio', 'mode': 'robot-spec'}),
    'ars_robot_model': ('robot-read', {'phase': 'meta', 'robot': 'meta', 'hash': 'meta', 'unchanged': 'meta', 'units': 'meta', 'section': 'meta',
                                      'name': 'meta', 'truncated': 'meta', 'data': 'robot-spec', 'model': 'robot-spec',
                                      'instance': 'robot-spec', 'base': 'robot-spec', 'properties': 'robot-spec', 'joints': 'robot-spec',
                                      'actuators': 'robot-spec', 'tcps': 'robot-spec', 'sites': 'robot-spec',
                                      'collision': 'robot-spec', 'cameras': 'robot-spec', 'sensors': 'robot-spec', 'note': 'meta'}),
    'ars_robot_state': ('robot-read', {'step': 'meta', 'time_s': 'meta', 'units': 'meta', 'robot': 'meta', 'proprio': 'proprio'}),
    'ars_act': ('robot-write', {'robot': 'meta', 'frame': 'meta', 'status': 'meta', 'history_version': 'history', 'action': 'proprio', 'action.end_effector': 'proprio', 'target': 'proprio',
                                'relative_to': 'proprio', 'inputs': 'proprio', 'commanded_change_rad': 'proprio', 'ik': 'proprio', 'limited': 'proprio',
                                'ik.time_ms': 'debug', 'ik.iterations': 'debug', 'ik.restarts': 'debug', 'ik.trust_radius_rad': 'debug',
                                'ik.seed': 'debug', 'ik.backend': 'debug', 'ik.fallback': 'debug', **SCENE_COLLISION_FIELDS, 'waited_steps': 'meta',
                                'playback': 'meta', 'robot_state': 'proprio', 'robot_state.step': 'meta',
                                'robot_state.time_s': 'meta', 'robot_state.units': 'meta', 'robot_state.robot': 'meta'}),
    # The student's events mix every level (its own tier decides what it saw): world, so only a teacher tier that sees
    # world data gets them (tier 2 sees every tag).
    'ars_student_send': ('peer', {'status': 'meta', 'session': 'meta', 'hits': 'meta'}),
    'ars_student_wait': ('peer', {'status': 'meta', 'session': 'meta', 'step': 'meta', 'time_s': 'meta', 'turn': 'meta', 'reply': 'world'}),
    'ars_student_read': ('peer', {'session': 'meta', 'state': 'meta', 'next': 'meta', 'more': 'meta', 'events': 'world', 'images': 'meta',
                                  'returned': 'meta', 'budget': 'meta', tags.IMAGE: 'image-any'}),
    'ars_student_interrupt': ('peer', {'status': 'meta', 'session': 'meta'}),
    # The student's policy is its robot spec; the version / pending state and record path are meta.
    'ars_student_policy_write': ('peer', {'status': 'meta', 'session': 'meta', 'version': 'meta', 'applies': 'meta', 'thread': 'meta',
                                          'policy': 'robot-spec', 'record': 'meta'}),
    # Student-only images and designated camera names.
    'ars_camera_capture': ('view-designated', {tags.IMAGE: 'image-designated', 'camera': 'image-designated', 'view': 'meta',
                                               'step': 'meta', 'time_s': 'meta', 'renderer': 'meta', 'width': 'meta',
                                               'height': 'meta', 'note': 'meta', 'latency_ms': 'debug', 'server_frame_step': 'debug'}),
}
# The teacher's nudge while its student has no control spec (service._nudge), and the student's policy in ars_student_read.
for _name in ('ars_student_send', 'ars_student_wait', 'ars_student_read'):
    TOOL_TAGS[_name][1]['policy_needed'] = 'meta'
TOOL_TAGS['ars_student_read'][1]['policy'] = 'robot-spec'



def _spec(name, spec):
    spec = spec if isinstance(spec, ToolSpec) else ToolSpec(*spec)
    if name in TOOL_TAGS and spec.cls is None and spec.fields is None:
        cls, fields = TOOL_TAGS[name]
        spec = spec._replace(cls=cls, fields=dict(fields))
    return spec


TOOLS.update(POLICY_TOOLS, **TRIAL_TOOLS, **LIDAR_TOOLS, **GRASP_TOOLS, **CONTACT_TOOLS)
TOOL_TAGS.update(POLICY_TAGS, **TRIAL_TAGS)
TOOLS = {name: _spec(name, spec) for name, spec in TOOLS.items()}
for _name in ('ars_view_render', 'ars_camera_capture'):
    _tool = TOOLS[_name]
    _tool.schema['properties']['save_to'] = {'type': 'string', 'description': 'e.g. .agent/views/top.png'}
    TOOLS[_name] = _tool._replace(gated={**(_tool.gated or {}), 'save_to': ('scene-read',
        '`save_to` writes it to a file (returns path, sha256).')},
        fields={**_tool.fields, 'path': 'meta', 'sha256': 'meta', 'files': 'meta'})

def rules(access=tags.FULL, ars_python=None):
    """The developer instructions of a session: the ARS rules for the tools its tier has (tier 1: the full text, with the
    build-mode lines; the ARS interpreter line only when the session exposes ARS_PYTHON and has a shell)."""
    has = access.classes.__contains__
    read = has('scene-read')
    time = has('sim-time')
    out = ["""You are working inside the ARS editor: a physics simulator of a real scene. The user watches the
same scene in the editor next to this panel."""]
    if access.withheld and not access.classes:
        out.append("""- This session has no ARS tools: the driver withholds them all, and a call to one is refused. Use your shell.""")
        if ars_python and access.shell:
            out.append(ARS_CLI_RULE)
        return '\n'.join(out)
    out.append(RUNNING_NOTE)
    if access.withheld:
        out.append(f"""- The driver withholds these ARS tool classes from this session: {', '.join(sorted(access.withheld))}. Their tools
  are not listed, and a call to one is refused.""")
    if access.tier != 1:
        out.append(f"""- This session is {tags.TIER_NAMES[access.tier]} tier: the editor lists only the ARS tools this tier may use and refuses any other
  call; result fields this tier may not see are left out.""")
    if read:
        out.append("""- Read the scene with the ARS MCP tools (ars_scene first, then ars_state / ars_articulations / ars_joint_pose / ars_history);
  do not look for scene files on disk to answer questions about the running scene.""")
    else:
        out.append("""- Use the ARS MCP tools listed for this session; do not look for scene files on disk to answer questions about the
  running scene.""")
    shows = 'a tool\n  result or ars_state shows it' if read else 'a tool\n  result shows it'
    if time:
        out.append(f"""- Change the scene only with the ARS write tools. Physics decides the motion: tcp_target and actuators set targets, the
  scene moves only while physics runs (ars_play / ars_step, or tcp_target `steps`); never claim a motion before {shows}.""")
        out.append("""- Every write asks the user for approval in the editor (unless the user allowed that tool for this session), except
  ars_tcp_target with `steps`; a declined write is final for that request, do not retry it unasked. A write that was not
  run because the user interrupted the turn, or because its approval was withdrawn or timed out, is not a refusal: say it
  did not run and wait for the user's next message.""")
    else:
        out.append(f"""- Change the scene only with the ARS write tools. Physics decides the motion: tcp_target and actuators set targets, the
  scene moves only while physics runs; never claim a motion before {shows}.""")
        out.append("""- Every write asks the user for approval in the editor (unless the user allowed that tool for this session); a
  declined write is final for that request, do not retry it unasked. A write that was not run because the user
  interrupted the turn, or because its approval was withdrawn or timed out, is not a refusal: say it did not run and
  wait for the user's next message.""")
    out.append("""- Writes need the editor's control lease. If a tool answers "Take control in the editor first", ask the user to click Take control in the editor.""")
    if has('history-write'):
        out.append("""- Writes are undoable with ars_undo (the editor's undo); reset and direct state writes are history boundaries.
  Undo restores control targets, it does not rewind physics.""")
    out.append("""- Units: metres, radians, quaternions xyzw, Z up, seconds. Names (entities, bodies, joints, actuators, TCP frames) come from the tools.
  Every tool accepts the optional top-level call_id for RUNNING. Other object keys must be listed unless additionalProperties allows them.""")
    if has('capability-read'):
        out.append("""- A tool description ends with (tree <id>): that capability-tree node links the tool's full usage (arguments, results,
  caveats). Read it with ars_capability_get <id> before you rely on more than the description and schema say.""")
    if offered(TOOLS['ars_robot_model'], access):
        out.append(f'- {ROBOT_MODEL_RULE}')
    if has('peer'):
        out.append("""- You are the teacher of a student agent session in the same editor: ars_student_send sends it a user message,
  ars_student_wait waits for its turn to end, ars_student_read reads its messages, tool calls and images, and
  ars_student_interrupt interrupts it. The user approves the student's writes; you cannot approve or change them.""")
    if access.role == 'student':
        out.append("""- Some of your user messages may come from a teacher agent session in the same editor; the user still approves
  your writes.""")
    if has('peer'):
        out.append("""- ars_student_policy_write sets the student's control spec (its robot, action space and limits).""")
    if access.tier == 3 and access.policy is None:
        out.append("""- This session has no control spec (policy) yet: it has no arm-control tools until one is set. Say so if asked to
  move the arm; do not try other ways.""")
    if access.tier == 3:
        out.append("""- One session controls all scene robots. Name the robot instance on every action and robot reading;
  only a single-robot scene fills it in. TCP poses, targets, FK/IK and workspace use that robot's base frame.
  ars_camera_capture returns only designated fixed and wrist cameras, never the editor view.""")
    if has('view-any'):
        out.append("""- You can see the scene: ars_view_capture returns the editor view the user sees now, ars_view_render a view from a camera
  you choose (the user's view does not move). Both are reads (no approval) and return one JPEG plus camera pose, step and
  time. Each image costs input tokens (about 1,200 at a 1024 px long side, about 200 at 256 px) and stays in the
  conversation; a smaller max_side lowers it. A safety guard allows at most 8 images per 4 s.""")
    if has('scene-edit'):
        out.append(SCENE_RULES)
    out += delegate_rules(access, has)
    if ars_python and access.shell:
        out.append(ARS_CLI_RULE)
    return '\n'.join(out)


# Build-mode scene tools (scene repository revisions gated by an editor reload), registered as full ToolSpecs with their
# tags (scene_tools.SCENE_TOOL_TAGS). Scene-repository writes are auto-approved; each call still commits.
from .scene import ARS_CLI_RULE, DEFERRABLE, SCENE_RULES, SCENE_TOOL_TAGS, SCENE_TOOLS, SceneTools  # noqa: E402
TOOLS.update({name: ToolSpec(kind == 'write', text, schema, session_allowable=kind != 'write',
                             auto_approve=lambda arguments: True, cls=SCENE_TOOL_TAGS[name][0],
                             fields=dict(SCENE_TOOL_TAGS[name][1]))
              for name, (kind, text, schema) in SCENE_TOOLS.items()})
# Writes that only touch the agent work directory .agent/: no approval, but not read-only either.
SCRATCH_WRITES = {name for name, (kind, _, _) in SCENE_TOOLS.items() if kind == 'stage'}
TOOLS.update({name: ToolSpec(False, text, schema, cls='scene-edit', fields=dict(ROBOT_FIELDS))
              for name, (text, schema) in ROBOT_TOOLS.items() if name not in ROBOT_SCENE_WRITES})
# Sensor bindings edit the scene repository: auto-approved writes like the ars_scene_set_* tools; each call commits.
TOOLS.update({name: ToolSpec(True, *ROBOT_TOOLS[name], session_allowable=False, auto_approve=lambda arguments: True,
                             cls='scene-edit', fields=dict(SENSOR_FIELDS)) for name in sorted(ROBOT_SCENE_WRITES)})
SCRATCH_WRITES.update(set(ROBOT_TOOLS) - ROBOT_SCENE_WRITES - {'ars_robot_part_families', 'ars_robot_parts_search'})
# Knowledge-tree queries (knowledge_tools.py): read-only, one `ars knowledge` child process per call.
from .knowledge import CAPABILITY_FIELDS, CAPABILITY_TOOLS, KNOWLEDGE_FIELDS, KNOWLEDGE_TOOLS, KnowledgeTools  # noqa: E402
TOOLS.update({name: ToolSpec(False, text, schema, cls='knowledge-read', fields=dict(KNOWLEDGE_FIELDS))
              for name, (text, schema) in KNOWLEDGE_TOOLS.items()})
TOOLS.update({name: ToolSpec(False, text, schema, cls='capability-read', fields=dict(CAPABILITY_FIELDS))
              for name, (text, schema) in CAPABILITY_TOOLS.items()})
# The scene's frame tree (frame_tools.py): a privileged read like ars_state (other entities' poses), never tier 3.
from .frame import FRAME_FIELDS, FRAME_TOOLS, FrameTools  # noqa: E402
TOOLS.update({name: ToolSpec(False, text, schema, cls='scene-read', fields=dict(FRAME_FIELDS))
              for name, (text, schema) in FRAME_TOOLS.items()})
# The workflow's instruction docs, whole (docs_tools.py): its own per-call byte cap replaces RESULT_LIMIT.
from .docs import DOCS_FIELDS, DOCS_TOOLS, DocsTools  # noqa: E402
from .calls import REPLY_FIELDS, RUNNING_NOTE, WAIT_FIELDS, Busy, CallRuns, Running  # noqa: E402
from .checks_progress import CHECKS_RUNNING_FIELDS  # noqa: E402
TOOLS.update({name: ToolSpec(False, text, schema, cls='docs-read', fields=dict(DOCS_FIELDS))
              for name, (text, schema) in DOCS_TOOLS.items()})
WHOLE_RESULTS = frozenset(DOCS_TOOLS)
# Step watchers (watch.py): a robot read; kinds beyond the session's own robot need scene-read, stop rules sim-time.
from .watch import WATCH_FIELDS, WATCH_GATED, WATCH_RESULT_TOOLS, WATCH_TAGS, WATCH_TOOLS, WatchTools  # noqa: E402
TOOLS.update({name: ToolSpec(False, text, schema, cls=WATCH_TAGS[name][0], fields=dict(WATCH_TAGS[name][1]),
                             gated=WATCH_GATED, needs_policy_robot=True) for name, (text, schema) in WATCH_TOOLS.items()})
for _name in WATCH_RESULT_TOOLS & TOOLS.keys():   # ars_run_controller: below
    TOOLS[_name] = TOOLS[_name]._replace(fields={**TOOLS[_name].fields, **WATCH_FIELDS})
from .controller import CONTROLLER_TOOLS, ControllerTools  # noqa: E402  (a robot write; tier 3 for its policy robot)
TOOLS.update({n: ToolSpec(True, d, s, auto_approve=lambda _: True, cls=k, fields={**f, **WATCH_FIELDS}, needs_policy_robot=True) for n, (d, s, k, f) in CONTROLLER_TOOLS.items()})
# The recon checks CLI (SceneTools.ars_checks); its device lanes run on the editor worker's check world.
TOOLS['ars_checks'] = ToolSpec(False, "Runs the recon checks (same arguments as the checks CLI) in the background; "
                               "device lanes run in the editor's warm worker.", obj({'args': {'type': 'array', 'items': {'type': 'string'}}}, ('args',)),
                               cls='scene-edit', fields={'exit_code': 'meta', 'output': 'structure', 'world': 'debug', 'stale': 'meta', **CHECKS_RUNNING_FIELDS})

# Delegated item workers (tools/delegate.py, session/delegate.py): only a session started with delegation.
from .delegate import (DELEGATE_FIELDS, DELEGATE_GATED, DELEGATE_TOOLS, ITEM_TOOLS, LINE_SYNC_FIELDS, LINE_SYNC_TOOLS,  # noqa: E402
                       SCENE_WRITES, DelegateTools, delegate_rules, item_refusal, line_offers, line_refusal)
TOOLS.update({name: ToolSpec(False, text, schema, cls='delegate', fields=dict(DELEGATE_FIELDS), gated=DELEGATE_GATED.get(name))
              for name, (text, schema) in DELEGATE_TOOLS.items()})
TOOLS.update({name: ToolSpec(False, text, schema, cls='line-sync', fields=dict(LINE_SYNC_FIELDS))
              for name, (text, schema) in LINE_SYNC_TOOLS.items()})

# The capability-tree node (content/capabilities) that says how to use each tool: its binds.docs link the tool's section
# in docs/specs/agent-tools.md. A session that may read the tree sees it as "(tree <id>)" after the description.
# tests/unit/test_tool_schema_budget.py checks that every tool has one and that the node binds the tool. Ids follow
# content/capabilities/moves.jsonl when the tree is reorganised.
TOOL_NODES = {
    'ars_scene': '1.3', 'ars_state': '6.6', 'ars_articulations': '6.6', 'ars_joint_pose': '6.6',
    'ars_scene_object_model': '1.3', 'ars_contact_forces': '6.6', 'ars_surface_state': '3.1.1', 'ars_cloth_state': '3.2.1.1',
    'ars_play': '8.7', 'ars_pause': '8.7', 'ars_step': '8.7', 'ars_watch': '8.7', 'ars_run_controller': '8.19', 'ars_undo': '1.5', 'ars_redo': '1.5',
    'ars_explore_snapshot': '8.18', 'ars_set_state': '8.18',
    'ars_history': '1.5', 'ars_tcp_target': '5.1', 'ars_fk': '5.1', 'ars_ik': '5.2', 'ars_hand_ik': '5.2', 'ars_grasp_synthesize': '5.9', 'ars_robot_waypoints': '5.4',
    'ars_robot_motion': '5.5', 'ars_actuators': '4.5', 'ars_joint_torques': '4.5', 'ars_robot_state': '4.5',
    'ars_robot_model': '4.1', 'ars_base_move': '4.3', 'ars_base_state': '4.3', 'ars_act': '5.7',
    'ars_policy_spec': '5.7', 'ars_view_capture': '6.3', 'ars_view_render': '6.3', 'ars_camera_capture': '6.1', 'ars_lidar_scan': '6.13',
    'ars_recording_render': '6.4', 'ars_view_visibility': '6.5', 'ars_view_coverage': '6.5', 'ars_view_change': '6.5',
    'ars_scene_add_object': '1.1.2', 'ars_asset_stage': '1.1.3', 'ars_asset_check': '1.1.7',
    'ars_scene_drop': '1.2', 'ars_scene_move_object': '1.2', 'ars_scene_remove_object': '1.2', 'ars_scene_set_params': '1.2',
    'ars_scene_set_ground': '1.2', 'ars_scene_revisions': '1.4', 'ars_scene_diff': '1.4',
    'ars_scene_set_robots': '4.1', 'ars_scene_set_cameras': '6.1', 'ars_camera_fit': '6.1', 'ars_scene_set_lighting': '6.4', 'ars_scene_set_look': '6.4',
    'ars_scene_set_contamination': '3.1.1', 'ars_scene_set_liquids': '3.3.1', 'ars_scene_set_films': '3.2.1.7',
    'ars_scene_set_rules': '2.1.4', 'ars_scene_set_deformables': '3.2.1.1', 'ars_robot_parts_search': '4.2.1',
    'ars_robot_part_families': '4.2.2', 'ars_robot_design_fixture': '4.2.2', 'ars_robot_compose': '4.2.1',
    'ars_robot_check': '4.2.6', 'ars_robot_bind_sensor': '6.2', 'ars_robot_unbind_sensor': '6.2',
    'ars_route_select': '8.10', 'ars_plan_read': '8.10', 'ars_scene_write_evidence': '1.7',
    'ars_scene_write_records': '1.7', 'ars_trial_mark': '8.3',
    'ars_student_send': '8.12', 'ars_student_wait': '8.12', 'ars_student_read': '8.12', 'ars_student_interrupt': '8.12',
    'ars_student_policy_write': '8.12', 'ars_interventions': '8.12', 'ars_flag_intervention': '8.12',
    'ars_attempt_reset': '8.12', 'ars_episode_end': '8.12', 'ars_trace_read': '8.12', 'ars_segment_put': '8.12',
    'ars_frames': '6.9', 'ars_docs_read': '8.17', **dict.fromkeys(DELEGATE_TOOLS, '8.21'), **dict.fromkeys(LINE_SYNC_TOOLS, '8.21'), 'ars_checks': '8.13', **dict.fromkeys(KNOWLEDGE_TOOLS, '6.10'), **dict.fromkeys(CAPABILITY_TOOLS, '6.10'),
}


# Whether a tool reads the running (loaded) scene. A live tool first reloads it once over the pending deferred scene edits
# (SceneTools.flush_scene, called by ArsTools._call), so it never sees a stale scene. Every tool is in exactly one of the
# two sets (tests/unit/test_agent_scene_tools.py fails on an unclassified tool, like the tier tags). Not live: scene writes
# (they commit; reload:true reloads), renders, view checks and object-model reads (they compile or read the committed
# scene, HEAD), asset and robot-pack tools (their own files), docs, trees, plans, peers and records.
LIVE_SCENE_TOOLS = frozenset({
    'ars_scene', 'ars_state', 'ars_articulations', 'ars_joint_pose', 'ars_contact_forces', 'ars_surface_state',
    'ars_cloth_state', 'ars_frames', 'ars_history', 'ars_undo', 'ars_redo', 'ars_fk', 'ars_ik', 'ars_hand_ik', 'ars_grasp_synthesize', 'ars_robot_model',
    'ars_robot_state', 'ars_joint_torques', 'ars_policy_spec', 'ars_base_state', 'ars_act', 'ars_actuators',
    'ars_base_move', 'ars_tcp_target', 'ars_play', 'ars_pause', 'ars_step', 'ars_robot_motion', 'ars_robot_waypoints',
    'ars_view_capture', 'ars_view_render', 'ars_camera_capture', 'ars_lidar_scan', 'ars_trial_mark', 'ars_attempt_reset', 'ars_episode_end',
    'ars_explore_snapshot', 'ars_set_state', 'ars_watch', 'ars_run_controller'})
# Tools that wait for the pending fitted collisions of their scene (tools/collision_jobs.py): every tool that reads the
# running scene and the checks, so none of them sees an added object's stand-in hull; ars_pause never waits.
FIT_TOOLS = frozenset({*LIVE_SCENE_TOOLS, 'ars_checks'} - {'ars_pause'})
STATIC_TOOLS = frozenset({
    *SCENE_TOOLS.keys() - {'ars_cloth_state'}, *ROBOT_TOOLS, *KNOWLEDGE_TOOLS, *CAPABILITY_TOOLS, *DOCS_TOOLS,
    'ars_route_select', 'ars_plan_read', 'ars_interventions', 'ars_flag_intervention', 'ars_segment_put', 'ars_trace_read',
    'ars_student_send', 'ars_student_wait', 'ars_student_read', 'ars_student_interrupt', 'ars_student_policy_write',
    *DELEGATE_TOOLS, *LINE_SYNC_TOOLS, 'ars_checks'})  # the committed scene; it flushes pending edits itself, before its check world job (SceneTools.ars_checks)

# How a tool runs beside concurrent calls (Codex runs ARS calls in parallel: mcp_servers.ars.supports_parallel_tool_calls).
# Every tool is in exactly one class (test_agent_scene_tools fails on an unclassified tool); ArsTools._call applies it with
# the editor's scene gate (ars.app.runtime.reload.scene_gate, held by SceneReloader). Live tools flush pending edits first (exclusive).
#   exclusive: the gate alone for the whole call (scene writes and the trial signals); every reload also holds it.
#   control:   the control mutex (one robot or sim command at a time), then the gate shared.
#   read:      the gate shared: the running scene, or the committed scene files a subprocess compiles (renders, view checks).
#   free:      no gate: their own files (.agent/ under its own lock, robot-pack scratch), docs, trees, plans, peers, records;
#              ars_checks holds the gate exclusively itself, only while the editor worker runs its check world job.
EXCLUSIVE_TOOLS = frozenset({*(name for name, (kind, _, _) in SCENE_TOOLS.items() if kind == 'write'), *ROBOT_SCENE_WRITES,
                             'ars_attempt_reset', 'ars_episode_end'})
CONTROL_TOOLS = frozenset({'ars_run_controller', 'ars_act', 'ars_actuators', 'ars_base_move', 'ars_tcp_target', 'ars_play', 'ars_pause', 'ars_step',
                           'ars_robot_motion', 'ars_robot_waypoints', 'ars_undo', 'ars_redo', 'ars_explore_snapshot',
                           'ars_set_state'})
# Exploration and debug state writes (app/runtime/control/explore.py, set_state.py): refused while an episode or attempt is active.
EXPLORE_TOOLS = frozenset({'ars_explore_snapshot', 'ars_set_state'})
READ_TOOLS = frozenset({*(LIVE_SCENE_TOOLS - EXCLUSIVE_TOOLS - CONTROL_TOOLS), 'ars_scene_diff', 'ars_scene_revisions',
                        'ars_scene_object_model', 'ars_recording_render', 'ars_camera_fit', 'ars_view_visibility', 'ars_view_coverage',
                        'ars_view_change'})
FREE_TOOLS = frozenset({*KNOWLEDGE_TOOLS, *CAPABILITY_TOOLS, *DOCS_TOOLS, *(set(ROBOT_TOOLS) - ROBOT_SCENE_WRITES),
                        'ars_asset_check', 'ars_asset_stage', 'ars_route_select', 'ars_plan_read', 'ars_interventions',
                        'ars_flag_intervention', 'ars_segment_put', 'ars_trace_read', 'ars_student_send', 'ars_student_wait',
                        'ars_student_read', 'ars_student_interrupt', 'ars_student_policy_write', *DELEGATE_TOOLS, *LINE_SYNC_TOOLS, 'ars_checks'})
OWNER_STALL_S = float(os.environ.get('ARS_OWNER_STALL_S', 600))
CONCURRENCY = {**dict.fromkeys(FREE_TOOLS, 'free'), **dict.fromkeys(READ_TOOLS, 'read'),
               **dict.fromkeys(CONTROL_TOOLS, 'control'), **dict.fromkeys(EXCLUSIVE_TOOLS, 'exclusive')}


def pushed_schema(schema):
    """An input schema as the catalogue lists it: without empty `required` lists and without `additionalProperties:
    false` (ArsTools._call refuses unknown arguments; rules() tells the agent that objects take only their listed
    keys unless additionalProperties says otherwise), and without `type: string` next to an enum of strings, which
    says it already. Everything else (types, ranges, enums, defaults, required keys) is unchanged."""
    def slim(value, keyword=True):
        if isinstance(value, dict):  # keyword: value is a schema, whose keys are keywords (not a `properties` map)
            string_enum = keyword and isinstance(value.get('enum'), list) and all(isinstance(v, str) for v in value['enum'])
            return {k: slim(v, not (keyword and k == 'properties')) for k, v in value.items()
                    if not (keyword and (k == 'required' and v == [] or k == 'additionalProperties' and v is False
                                         or k == 'type' and v == 'string' and string_enum))}
        return [slim(v) for v in value] if isinstance(value, list) else value
    return slim(schema)


def pushed_bytes(entry):
    """Bytes of one catalogue entry as the model is given it: name, description and input schema as compact UTF-8 JSON
    (the MCP annotations are client hints, not part of the function definition)."""
    model = {key: entry[key] for key in ('name', 'description', 'inputSchema')}
    return len(json.dumps(model, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


RULES = rules()


def surface(access, ars_python=None):
    """What a CLI thread of a session with `access` is given once, at thread start: its tool list (names, descriptions,
    schemas) and its instructions. A policy change that changes it (waiting -> applied, eef <-> joint, eef delta <->
    absolute) needs a fresh thread; one that only changes limits does not."""
    return json.dumps(ArsTools.catalogue(access), sort_keys=True, ensure_ascii=False), rules(access, ars_python)


def session_rules(ars_python=None):
    """A tier 1 session's instructions: RULES, plus the ARS interpreter line when the session exposes it (ARS_AGENT_ARS_CLI)."""
    return rules(tags.FULL, ars_python)

# Result fields a write always passes through; other data fields larger than BULKY_BYTES (compact JSON) are omitted.
PASS_THROUGH = ('status', 'warnings', 'time_ms', 'error')
BULKY_BYTES = 800


def compact(value, limit=RESULT_LIMIT):
    """`value` as compact JSON, cut at `limit` characters (None: never)."""
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False, default=str)
    return text if limit is None or len(text) <= limit else text[:limit] + '…(truncated; ask for one entity)'


def tidy(value, digits=6):
    """Floats rounded (nested); everything else unchanged."""
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: tidy(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(v, digits) for v in value]
    return value


def condense(data):
    """A write's result data for the agent: every field kept (never cut by key count), floats rounded; a field other
    than PASS_THROUGH whose compact JSON exceeds BULKY_BYTES is replaced by its size."""
    out = {}
    for key, value in data.items():
        value = tidy(value)
        size = len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str))
        out[key] = value if key in PASS_THROUGH or size <= BULKY_BYTES else {'omitted': f'{size} bytes'}
    return out


def brief(value):
    """A restored control target for the agent: a TCP goal keeps its pose (and TCP), other values are rounded."""
    if isinstance(value, dict) and 'pose' in value:
        return {k: tidy(value[k]) for k in ('pose', 'tcp') if k in value}
    if isinstance(value, dict):
        return {k: brief(v) for k, v in value.items()}
    return tidy(value)


class WorkerBridge:
    """The editor's worker as seen by the tools: own read connection, writes through the lease holder.

    `startup` is the editor's EditorStartup/AttachedStartup; `control(command)` is the editor's coroutine that sends
    one command through the page holding the lease and returns its result, or None when no page holds it."""
    def __init__(self, startup, control):
        self.startup = startup
        self.control = control
        self.client = self.client_folder = None
        self.lock = asyncio.Lock()
        self.articulations = {}
        self.frame_descriptions = {}
        self.sections = {}
        self.boxes = {}

    def session(self):
        owner = getattr(self.startup, 'owner', None)
        if getattr(self.startup, 'status', None) != 'READY' or owner is None:
            raise ToolError('the ARS scene is not ready yet (editor startup in progress)')
        return owner, owner.worker.ready['session_id']

    async def read(self, kind, command=None, payload=None, *, folder=False):
        return await self._ask(kind, command, write=False, payload=payload, folder=folder)

    async def _exchange(self, kind, command=None, payload=None, *, request_id=None, folder=False):
        """The worker's reply; with `folder`, (reply, the answering worker's session folder), where the files the reply
        names lie (a scene reload switches the worker between two reads)."""
        from ars.app.runtime.session.worker_client import WorkerClient
        async with self.lock:
            owner, session = self.session()
            access = owner.access  # read with `session`, before any await: the same worker
            if self.client is not None and self.client.session_id != session:
                await asyncio.to_thread(self.client.close); self.client = None
            if self.client is None:
                self.client = await asyncio.to_thread(WorkerClient, access, timeout=35.)
                self.client_folder = Path(access).resolve().parent
            try:
                result = await asyncio.to_thread(self.client.exchange, kind, command, payload, request_id=request_id)
                if kind != 'bus_stats':worker_result(result, session)
                return (result, self.client_folder) if folder else result
            except Exception:
                client, self.client = self.client, None
                if client is not None:
                    await asyncio.to_thread(client.close)
                raise

    async def state(self):
        result = await self.read('display')
        if result.get('status') != 'READY':
            raise ToolError('worker state unavailable: ' + str(result.get('error') or result.get('status')))
        return result['data']

    async def articulation(self):
        _, session = self.session()
        if session not in self.articulations:
            state = await self.state()
            result = await self.read('command', command(state['generation'], 'articulation_info', {}))
            if result.get('status') != 'APPLIED':
                raise ToolError('articulation_info: ' + str(result.get('error') or result.get('status')))
            self.articulations = {session: result['data']}
        return self.articulations[session]

    async def frames(self, geoms=False):
        """The worker's frame description (ars.app.runtime.observe.frames), read once per worker session and geoms flag."""
        _, session = self.session()
        key = (session, bool(geoms))
        if key not in self.frame_descriptions:
            state = await self.state()
            result = await self.read('command', command(state['generation'], 'frame_tree', {'geoms': bool(geoms)}))
            if result.get('status') != 'APPLIED':
                raise ToolError('frame_tree: ' + str(result.get('error') or result.get('status')))
            self.frame_descriptions = {k: v for k, v in self.frame_descriptions.items() if k[0] == session}
            self.frame_descriptions[key] = result['data']
        return self.frame_descriptions[key]

    def records(self, root):
        from ars.app.runtime.session.visual_resources import manifest_records
        try:
            yield from manifest_records(Path(self.startup.owner.access).resolve().parent, root)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    def manifest(self):
        """Scene sections of the published manifest that describe entities (not geometry), read once per manifest."""
        root = getattr(self.startup, 'manifest', None)
        if root is None:
            return {}
        if root['manifest_id'] not in self.sections:
            keep = {'robots', 'static_entities', 'editable_statics', 'draggable_bodies', 'designated_cameras', 'cameras'}
            found = {key: [] for key in keep}
            for record in self.records(root):
                if record.get('section') in keep:
                    found[record['section']].append(record['value'])
            header = root.get('header') or {}
            found.update({key: header.get(key) for key in ('units', 'capabilities', 'config_sha256', 'control_dt_s')})
            self.sections = {root['manifest_id']: found}
        return self.sections[root['manifest_id']]

    async def designated_cameras(self, names):
        """Worker RGB bytes and names only; the receipt's privileged frame stays internal."""
        import hashlib
        state = await self.state()
        cmd = command(state['generation'], 'observe_designated_cameras', {'cameras': names})
        cmd['schema'] = 'ars.command.v2'
        result, folder = await self.read('command', cmd, folder=True)
        if result.get('status') != 'APPLIED':
            raise ToolError('observe_designated_cameras: ' + str(result.get('error') or result.get('status')))
        rows = []
        for row in result['data']['cameras']:
            raw = (folder / row['image']['file']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['image']['sha256']:
                raise ToolError('designated camera image digest mismatch')
            rows.append(dict(camera=row['camera'], raw=raw, mime=row['image']['mime_type'],
                             **({'missing': row['missing']} if row.get('missing') else {})))
        return rows

    async def render_camera(self, camera, state):
        """Arbitrary RGB view through the worker's synchronized camera observation."""
        import base64
        import hashlib
        from ars.world.render.cameras import look_at_matrix, xform_from_matrix
        pose = xform_from_matrix(look_at_matrix(camera['position'], camera['target'], camera['up']))
        width, height = camera['width'], camera['height']
        focal = height / (2 * math.tan(math.radians(camera['fov']) / 2))
        rig = dict(schema='ars.camera-rig.v1', cameras=[dict(id='agent', model='pinhole', width=width, height=height,
            intrinsics=dict(fx=focal, fy=focal, cx=width / 2, cy=height / 2),
            mount=dict(kind='world', position=pose[:3].tolist(), quaternion=pose[3:].tolist()))])
        cmd = command(state['generation'], 'observe_cameras', {'rig': rig})
        cmd['schema'] = 'ars.command.v2'
        result, folder = await self.read('command', cmd, folder=True)
        if result.get('status') != 'APPLIED':
            raise ToolError('observe_cameras: ' + str(result.get('error') or result.get('status')))
        data = result['data']
        info = data['cameras']['agent']['files']['rgb']
        raw = (folder / info['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info['sha256']:
            raise ToolError('camera image digest mismatch')
        return dict(image='data:image/png;base64,' + base64.b64encode(raw).decode('ascii'),
                    camera=camera, width=width, height=height, renderer='newton_warp',
                    step=data['step'], time_s=data['time_s'])

    def scene_key(self):
        """(worker session, manifest id): what identifies the published scene description."""
        ready = getattr(getattr(getattr(self.startup, 'owner', None), 'worker', None), 'ready', None) or {}
        return ready.get('session_id'), (getattr(self.startup, 'manifest', None) or {}).get('manifest_id')

    def shape_boxes(self):
        """Shape-local AABBs of the published shapes, [{entity, body, pose, lo, hi}], computed once per manifest (meshes
        from their published vertex resources). The tools place them with the current body poses at read time."""
        root = getattr(self.startup, 'manifest', None)
        if root is None:
            return []
        if root['manifest_id'] not in self.boxes:
            shapes, assets = [], {}
            for record in self.records(root):
                if record.get('section') == 'shapes':
                    shapes.append(record['value'])
                elif record.get('section') == 'assets':
                    assets[record['key']] = record['value']
            boxes = []
            for shape in shapes:
                box = shape_box(shape, lambda key: self.vertices(assets.get(key)))
                if box is not None and shape.get('entity_id') not in (None, 'ground'):
                    boxes.append(dict(entity=shape['entity_id'], body=shape['body_index'], pose=shape['local_pose'], lo=box[0], hi=box[1]))
            self.boxes = {root['manifest_id']: boxes}
        return self.boxes[root['manifest_id']]

    def vertices(self, asset):
        """Flat float list of a mesh asset's vertices, or None when it cannot be read."""
        import array
        import base64
        import sys
        import zlib
        meta = (asset or {}).get('vertices') or {}
        try:
            if meta.get('encoding', asset.get('encoding')) == 'raw-le' or 'resource_id' in meta:
                from ars.app.runtime.session.visual_resources import resource_path
                raw = resource_path(self.startup.context.cache, meta['resource_id']).read_bytes()
            else:
                raw = zlib.decompress(base64.b64decode(meta['data']))
            if len(raw) != meta.get('bytes', len(raw)) or len(raw) % 12:
                return None
            values = array.array('f'); values.frombytes(raw)
            if sys.byteorder == 'big':
                values.byteswap()
            return values
        except Exception:
            return None

    async def _ask(self, kind, cmd, *, write, payload=None, folder=False):
        session = self.scene_key()[0]
        worker = getattr(getattr(self.startup, 'owner', None), 'worker', None)
        process = getattr(worker, 'process', None)
        request_id = cmd['request_id'] if cmd else uuid.uuid4().hex

        def closed():
            return self.scene_key()[0] != session or process is not None and process.poll() is not None

        while True:
            if closed():raise ToolError('CLOSED')
            try:
                reply = await self.control(cmd) if write else await self._exchange(
                    kind, cmd, payload, request_id=request_id, folder=folder)
                result = reply[0] if folder else reply
                if result is None or result.get('status') not in ('not_executed', 'RUNNING'):
                    return reply
                stats = await self._exchange('bus_stats')
            except (OSError, ValueError, RuntimeError):
                if closed():raise ToolError('CLOSED') from None
                raise
            age = stats['data']['progress_age_s']
            if age >= OWNER_STALL_S:raise ToolError(f'OWNER_STALLED {age:.1f}')

    async def write(self, cmd):
        worker_session_id = self.scene_key()[0]
        result = await self._ask('command', cmd, write=True)
        if result is None:
            raise ToolError(LEASE_TEXT)
        worker_result(result, worker_session_id, write=True)
        if result.get('status') == 'REJECTED' and 'lease' in str(result.get('error')):
            worker_result(result)
            raise ToolError(LEASE_TEXT)
        return result

    async def close(self):
        from ars.base.process.stability import stop_all
        if self.client is not None:
            client, self.client = self.client, None
            await asyncio.to_thread(client.close)
        await asyncio.to_thread(stop_all)  # scene stability checks end with the session


def command(generation, name, payload):
    return {'schema': 'ars.command.v1', 'request_id': 'agent-' + uuid.uuid4().hex, 'generation': generation, 'name': name, 'payload': payload}


# tool -> {argument name agents use: the schema's name}; one value given for an array argument becomes a list of it
ARGUMENT_ALIASES = {'ars_docs_read': {'path': 'names', 'paths': 'names', 'name': 'names'}}


def argument_aliases(name, arguments, schema):
    """`arguments` with ARGUMENT_ALIASES renamed (only when the schema name is not given too)."""
    renamed = dict(arguments)
    for alias, target in ARGUMENT_ALIASES.get(name, {}).items():
        if alias in renamed and target not in renamed and alias not in schema['properties']:
            renamed[target] = renamed.pop(alias)
    for key, value in renamed.items():
        if schema['properties'].get(key, {}).get('type') == 'array' and isinstance(value, str):
            renamed[key] = [value]
    return renamed


TRIAL_CONTROL_CLASSES = frozenset({'robot-write', 'sim-time', 'sim-start'})  # writes a physical trial allows (_call)


class ArsTools(CallRuns, WatchTools, ControllerTools, PolicyTools, RouteTools, PlanTools, RobotTools, ContactTools, SceneTools, KnowledgeTools, FrameTools, DocsTools,
               DelegateTools):
    """Tool catalogue + execution. `ask(tool, title, detail, arguments)` returns True when the write may run."""
    def __init__(self, bridge, ask, vision=None):
        self.bridge = bridge
        self.ask = ask
        self.vision = vision  # vision.ViewHub: the editor pages that render ars_view_capture / ars_view_render
        # 'tool path' -> count of result fields no tag covers (tier 1 returns them and counts them; /agent/status shows it).
        self.untagged = {}
        self.runs = {}
        self.active_steps = {}
        # Set by the agent service: guard(name, arguments, access) -> refusal text or None (who holds the arm);
        # observe(access, name, content) sees image results; peer is the service behind the teacher's peer tools.
        self.guard = None
        self.observe = None
        self.peer = None

    @staticmethod
    def catalogue(access=tags.FULL):
        """The tools this session's tier may call, with the arguments (and their description) it may pass."""
        out = []
        for name, spec in TOOLS.items():
            if access.line is not None:
                allowed = line_offers(name, spec, access)
            else:
                allowed = spec.cls in access.classes or (access.items is not None and name in ITEM_TOOLS)
            if not allowed or not offered(spec, access):
                continue
            if name == 'ars_route_select' and route_config() is None:
                continue
            gated = spec.gated or {}
            hidden = {arg for arg, (cls, _) in gated.items() if cls not in access.classes}
            if name == 'ars_act' and access.policy is not None:
                hidden |= set(spec.schema['properties']) - act_fields(access.policy)
            schema = dict(spec.schema, properties={k: v for k, v in spec.schema['properties'].items() if k not in hidden})
            if name == 'ars_base_move' and access.tier == 3:
                schema['properties']['frame'] = {'enum':['base']}
                schema['required'] = [*schema.get('required',()), 'frame']
            if name == 'ars_route_select':
                schema['properties']['profile'] = dict(schema['properties']['profile'], enum=list(route_config()['choices']))
            text = spec.description
            if access.evaluation and name == 'ars_ik':
                text = 'Joints and residual for a base-frame TCP pose [x,y,z,qx,qy,qz,qw]. Moves nothing.'
            if access.evaluation and name == 'ars_run_controller':
                text += ' Below build tier this requires Linux sandbox support; unavailable on Windows.'
            description = ' '.join([text] + [text for arg, (cls, text) in gated.items() if arg not in hidden and text])
            if 'capability-read' in access.classes and name in TOOL_NODES:  # test_tool_schema_budget: every tool has one
                description += f' (tree {TOOL_NODES[name]})'
            out.append({'name': name, 'description': description, 'inputSchema': pushed_schema(schema),
                        'annotations': {'readOnlyHint': CONCURRENCY.get(name) in {'free', 'read'} and not spec.write
                                                        and name not in SCRATCH_WRITES, 'destructiveHint': False,
                                        'idempotentHint': not spec.write, 'openWorldHint': False}})
        return out

    @staticmethod
    def refusal(name, arguments, access=tags.FULL):
        """Why this session may not make this call (its tier lacks the tool's class, or an argument's), or None."""
        spec = TOOLS.get(name)
        if spec is None:
            return f'unknown ARS tool {name}'
        if access.line is not None:
            return line_refusal(name, spec, arguments, access)
        if access.items is not None and name in ITEM_TOOLS:
            return item_refusal(name, arguments, access.items)
        if spec.cls in access.withheld:
            return f"{name}: the driver withholds this ARS tool ({spec.cls}) from this session; nothing was changed"
        if spec.cls not in access.classes or (spec.policy is True and access.policy is None and access.tier != 3):
            return f"{name}: this ARS tool is not available to this session's tier ({tags.TIER_NAMES[access.tier]} tier); nothing was changed"
        if spec.policy is False and access.policy is not None:
            return f"{name}: a session with a policy acts through ars_act and reads its robot with ars_robot_state; nothing was changed"
        if not offered(spec, access):
            if spec.policy_switch:
                return f"{name}: this ARS tool is not available to this session's tier ({tags.TIER_NAMES[access.tier]} tier); nothing was changed"
            return f"{name}: this policy session has no control spec (policy) yet, so no robot control tools; nothing was changed"
        for arg, (cls, _) in (spec.gated or {}).items():
            if isinstance(arguments, dict) and arg in arguments and cls not in access.classes:
                return f"{name}: `{arg}` is not available to this session's tier ({tags.TIER_NAMES[access.tier]} tier); nothing was changed"
        return None

    @staticmethod
    def names():
        return set(TOOLS)

    @staticmethod
    def is_write(name):
        return TOOLS[name].write

    @staticmethod
    def session_allowable(name):
        """True when the user may allow every call of this write tool for the rest of the session in one answer."""
        spec = TOOLS.get(name)
        return spec is not None and spec.write and spec.session_allowable

    @staticmethod
    def auto_approved(name, arguments):
        """True when this call form of a write runs without an approval dialog (ToolSpec.auto_approve)."""
        spec = TOOLS.get(name)
        return bool(spec is not None and spec.write and spec.auto_approve and spec.auto_approve(arguments))

    @staticmethod
    def describe(name, arguments):
        """Dialog text for a write known only by its raw arguments (a CLI-side approval merged into the panel)."""
        return name, compact(arguments, 2000)

    async def call(self, name, arguments, access=tags.FULL):
        recorder = self.peer.recorders.get(access.session) if self.peer is not None else None
        if recorder is None:
            return await self._call(name, arguments, access)
        started = time.monotonic()
        claimed = (name, json.loads(json.dumps(arguments, default=str))) if isinstance(arguments, dict) else None
        published_before = self.peer.published_sample()
        record = dict(recorder=recorder, name=name, request_id=MCP_REQUEST.get(), receipts=[], result=None, before=None, after=None,
                      worker_session_id=self.bridge.scene_key()[0], write_receipt=False)
        token = CALL_RECORD.set(record)
        recorder.active_tools += 1
        result, failed = None, True
        try:
            result, failed = await self._call(name, arguments, access)
            return result, failed
        finally:
            receipts = record['receipts']
            published_after = self.peer.published_sample()
            if record['before'] is None and not record['write_receipt'] and published_before is not None:
                record['before'] = coord(*published_before)
            if record['after'] is None and not record['write_receipt'] and published_after is not None:
                record['after'] = coord(*published_after)
            recorder.tool(name, arguments, record['request_id'], record['result'] if record['result'] is not None else result,
                          worker_session_id=record['worker_session_id'], before=record['before'], after=record['after'],
                          duration=time.monotonic() - started, status='failed' if failed else 'completed', receipts=receipts,
                          thread=self.peer.call_thread(access.session, *claimed) if claimed else None)
            rollout = getattr(getattr(self.bridge.startup, 'episode', None), 'rollout', None)
            if rollout is not None:
                rollout.tool(access, name, arguments, recorder.images(record['result']), failed, record['before'], record['after'])
            if name in SCENE_TOOLS and SCENE_TOOLS[name][0] in {'stage', 'write'}:
                recorder.scan('tool:' + name, request_id=record['request_id'])
            CALL_RECORD.reset(token)
            recorder.active_tools -= 1
            if recorder.close_requested:
                recorder.close()

    async def _call(self, name, arguments, access=tags.FULL):
        """(text or McpContent, is_error). Argument and lease errors are answered as tool errors so the agent can read them.
        `access` is the calling session's (tags.Access): a call outside its tier is refused before anything runs, and the
        result and error text keep only the fields its tier may see."""
        refused = self.refusal(name, arguments, access)
        episode = getattr(getattr(self.bridge, 'startup', None), 'episode', None)
        rollout = getattr(episode, 'rollout', None)
        if refused is None and rollout is not None and not episode.active and (
                TOOLS[name].cls in {'robot-write', 'sim-start'} or name in {'ars_student_send', 'ars_student_policy_write'}):
            refused = 'No attempt is active; control, simulation start and student instructions require an active attempt.'
        if refused is None and getattr(episode, 'active', False) and getattr(episode, 'preserve_sessions', ()):
            # Robot control and sim time are the trial itself (ars_run_controller too); other writes change the scene.
            if (TOOLS[name].write or name in SCRATCH_WRITES) and TOOLS[name].cls not in TRIAL_CONTROL_CLASSES:
                refused = 'End the physical trial before changing the scene or object state.'
        if refused is None and name in EXPLORE_TOOLS and getattr(episode, 'active', False):
            refused = 'Exploration snapshots and debug set_state are refused during a trial or attempt; use them between trials.'
        if refused is None and self.guard is not None:
            refused = self.guard(name, arguments, access)
        if refused is not None:
            return refused, True
        if not isinstance(arguments, dict):
            return 'arguments must be an object', True
        schema = TOOLS[name].schema
        arguments = argument_aliases(name, arguments, schema)
        call_id = arguments.pop('call_id', None)
        expected = arguments.pop('expected_head', None) if name in SCENE_WRITES else None
        if expected is not None and not isinstance(expected, str):
            return f'{name}: expected_head must be a commit id string', True
        extra = set(arguments) - set(schema['properties'])
        missing = set(schema['required']) - set(arguments)
        if extra or missing:
            return (f'{name}: unexpected {sorted(extra)} / missing {sorted(missing)} arguments; it takes '
                    f'{sorted(schema["properties"])}, required {sorted(schema["required"])}'), True
        if expected is not None:
            arguments['expected_head'] = expected  # SceneTools._scene_write reads it; CallRuns._run drops it
        CALL_ARGUMENTS.set(arguments)
        CALL_ACCESS.set(access)
        try:
            result, finished = await self._run(name, arguments, access, call_id), await self.finished(access)  # calls.py
            if isinstance(result, (Running, Busy)):
                return json.dumps({**tags.filtered(result, {**TOOLS[name].fields, **WAIT_FIELDS}, access.tags), **finished}), False
        except ToolError as exc:
            if CALL_RECORD.get() is not None:
                CALL_RECORD.get()['result'] = str(exc)
            if access.evaluation:
                return unexpected_error(name, exc, access), True
            if exc.tag in access.tags:
                return str(exc), True
            return f"{name} failed; the details are not available to this session's tier ({tags.TIER_NAMES[access.tier]} tier)", True
        except (ValueError, TypeError, KeyError, OSError) as exc:  # OSError names its path (a missing file, sidecar)
            if CALL_RECORD.get() is not None:
                CALL_RECORD.get()['result'] = str(exc)
            if access.evaluation:
                return unexpected_error(name, exc, access), True
            return f'{name}: {type(exc).__name__}: {exc}', True
        except Exception as exc:  # noqa: BLE001 - any other failure (a ReloadError, a bug) is the agent's tool error too
            return unexpected_error(name, exc, access), True
        record = CALL_RECORD.get()
        if record is not None:
            record['result'] = result
        if isinstance(result, McpContent):
            if self.observe is not None:
                if name == 'ars_camera_capture':
                    for i in range(0, len(result), 2):self.observe(access, name, result[i:i+2])
                else:
                    self.observe(access, name, result)
            return self.with_finished(self.shaped_content(name, result, access), None, finished), False
        return self.with_finished(self.shaped(name, result, access), None if name in WHOLE_RESULTS else RESULT_LIMIT, finished), False

    def shaped(self, name, value, access):
        """A JSON result as this session may see it: as it is for tier 1 (untagged fields counted), else tag-filtered."""
        fields = {**REPLY_FIELDS, **TOOLS[name].fields}
        if access.unfiltered:
            for path in tags.untagged(value, fields):
                key = f'{name} {path}'
                if key in self.untagged or len(self.untagged) < 100:
                    self.untagged[key] = self.untagged.get(key, 0) + 1
            return value
        visible = tags.filtered(value, fields, access.tags)
        if access.evaluation and name == 'ars_robot_state':
            for tcp in visible.get('proprio', {}).get('tcp', []):
                if 'ik' in tcp:
                    tcp['ik'].pop('status', None)
        if access.evaluation and 'ik' in visible:
            ik = visible['ik']
            ik['warnings'] = [w for w in ik.get('warnings', ()) if w.get('code') in ('self_collision', 'joint_limit')]
            ik.pop('status', None)
        if name == 'ars_base_move' and 'odometry' in visible:
            visible['pose'] = visible.pop('odometry')
        return visible

    def shaped_content(self, name, blocks, access):
        """MCP content blocks (an image plus its JSON text) filtered like `shaped`; the image is the field `$image`."""
        fields, out = {**REPLY_FIELDS, **TOOLS[name].fields}, McpContent()
        for block in blocks:
            if block.get('type') == 'image':
                if access.unfiltered or tags.tag_of((tags.IMAGE,), fields) in access.tags:
                    out.append(block)
            elif block.get('type') == 'text':
                try:
                    value = json.loads(block['text'])
                except ValueError:
                    value = None
                if isinstance(value, dict):
                    out.append(dict(block, text=compact(self.shaped(name, value, access))))
                elif access.unfiltered:
                    out.append(block)
        return out

    # ---------- reads ----------
    async def ars_scene(self):
        access = CALL_ACCESS.get()
        if access is not None and access.line is not None:
            from .line_sim import line_scene_snapshot
            return await asyncio.to_thread(line_scene_snapshot, self._repo())
        state = await self.bridge.state()
        articulation = await self.bridge.articulation()
        sections = self.bridge.manifest()
        history = await self.bridge.read('command', command(state['generation'], 'history', {}))
        entities = []
        for entity in articulation.get('entities', []):
            joints = [dict(label=j['label'], type=j['type'], child=self.body_label(entity, j['child']),
                           limits=[[d.get('lower'), d.get('upper')] for d in j['dofs']]) for j in entity['joints'] if j['dofs']]
            entities.append(dict(entity=entity['entity_id'], kind=entity.get('kind'), movable_joints=joints,
                                 movable_bodies=[b['label'] for b in entity['bodies'] if b.get('movable')],
                                 actuators=[a.get('name') or a.get('label') for a in entity.get('actuators', [])][:24]))
        robots = [dict(instance=r['instance'], tcp=r['tcp'], arm_actuators=r.get('actuators'),
                       gripper_actuators=(r.get('channels', {}).get('gripper') or {}).get('actuators'),
                       ranges=r.get('ranges')) for r in sections.get('robots') or []]
        data = history.get('data') or {}
        # The rules are the session's developer/MCP instructions (service.start, routes); they are not repeated here.
        return dict(schema='ars.agent-scene.v1', scene_version=self.scene_version(state),
                    units=sections.get('units') or articulation.get('units'), control_dt_s=sections.get('control_dt_s'),
                    time=dict(step=state.get('step'), time_s=state.get('time_s'), playback=state.get('playback')),
                    control=await self.control(), articulated_entities=entities, robots=robots,
                    static_entities=sections.get('static_entities'),
                    draggable_free_bodies=[d.get('name') for d in sections.get('draggable_bodies') or []],
                    capabilities=sections.get('capabilities'), placement=self.placement(state, articulation, sections),
                    history=dict(version=state.get('history_version'), can_undo=data.get('can_undo'), can_redo=data.get('can_redo'),
                                 records=len(data.get('records') or [])))

    async def control(self):
        """The editor's control lease: agent writes run only while an editor page holds it."""
        held = await self.bridge.control(None) is not None
        return dict(held=held, by='editor page' if held else None)

    def scene_version(self, state):
        """Short digest of what identifies the scene description: worker session, published manifest, configuration,
        generation (reset/rebuild) and environment version (static entity moves)."""
        import hashlib
        key = [*self.bridge.scene_key(), state.get('config_sha256'), state.get('generation'), state.get('environment_version')]
        return hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()[:12]

    def placement(self, state, articulation, sections):
        """entity -> root body world pose and world AABB (union of its published shapes), from the current state."""
        body_q, names, statics = state.get('body_q') or [], state.get('body_names') or [], state.get('static_poses') or {}
        roots = {e['entity_id']: min((b['index'] for b in e['bodies']), default=None) for e in articulation.get('entities', [])}
        for r in sections.get('robots') or []:
            roots.setdefault(r['instance'], min((i for i, n in enumerate(names) if n.startswith(r['instance'] + '/')), default=None))
        for d in sections.get('draggable_bodies') or []:
            roots.setdefault(d.get('name'), d.get('body_index'))
        found = {}
        for box in self.bridge.shape_boxes():
            entity, body = box['entity'], box['body']
            if body >= 0:
                if body >= len(body_q):
                    continue
                pose = compose(body_q[body], box['pose'])
            else:
                # A static shape sits at the entity's edited pose when it has one (the viewport's rule).
                pose = list(statics.get(entity) or box['pose'])
            lo, hi = world_box(pose, box['lo'], box['hi'])
            row = found.setdefault(entity, dict(lo=lo, hi=hi, body=body, pose=pose))
            row['lo'] = [min(a, b) for a, b in zip(row['lo'], lo)]
            row['hi'] = [max(a, b) for a, b in zip(row['hi'], hi)]
            if 0 <= body < (row['body'] if row['body'] >= 0 else body + 1):
                row['body'] = body
        result = {}
        for entity, row in sorted(found.items()):
            root = roots.get(entity)
            root = root if isinstance(root, int) and 0 <= root < len(body_q) else (row['body'] if row['body'] >= 0 else None)
            result[entity] = dict(root_body=names[root] if root is not None and root < len(names) else None,
                                  root_pose=rounded(body_q[root] if root is not None else row['pose'], 4),
                                  aabb=dict(min=rounded(row['lo'], 4), max=rounded(row['hi'], 4)))
        return result

    @staticmethod
    def body_label(entity, index):
        return next((b['label'] for b in entity['bodies'] if b['index'] == index), index)

    def unknown_entity(self, entity, articulation, sections):
        names = [e['entity_id'] for e in articulation.get('entities', [])]
        return ToolError(f'unknown entity {entity!r}; articulated entities (ars_scene articulated_entities): {names}; '
                         f'robot instances (ars_scene robots): {self.robot_names(sections)}; free bodies (ars_scene '
                         f'draggable_free_bodies): {[d.get("name") for d in sections.get("draggable_bodies") or []]}', 'structure')

    @staticmethod
    def free_indices(state, sections, entity):
        """Body indices of a free body (by name) or of a free object (its `<entity>/` bodies), from the published state."""
        names = state.get('body_names') or []
        found = [d.get('body_index') for d in sections.get('draggable_bodies') or [] if d.get('name') == entity]
        found += [i for i, n in enumerate(names) if n == entity or n.startswith(entity + '/')]
        return sorted({i for i in found if isinstance(i, int) and 0 <= i < len(state.get('body_q') or [])})

    @staticmethod
    def robot_names(sections):
        return sorted({r['instance'] for r in sections.get('robots') or []})

    robot_reading = staticmethod(policy_actions.robot_reading)

    async def ars_state(self, entity=None):
        access = CALL_ACCESS.get()
        if access is not None and access.line is not None:
            from .line_sim import line_state_snapshot
            return await asyncio.to_thread(line_state_snapshot, self._repo(), entity)
        state = await self.bridge.state()
        articulation = await self.bridge.articulation()
        sections = self.bridge.manifest()
        joint_q = state.get('joint_q')
        names = [e['entity_id'] for e in articulation.get('entities', [])]
        robot = entity is not None and entity not in names and entity in self.robot_names(sections)
        free = self.free_indices(state, sections, entity) if entity is not None and entity not in names and not robot else []
        if entity is not None and entity not in names and not robot and not free:
            raise self.unknown_entity(entity, articulation, sections)
        joints = {}
        for item in articulation.get('entities', []):
            values = {}
            for j in item['joints']:
                if j['dofs'] and joint_q is not None:
                    q = joint_q[j['q_start']:j['q_start'] + j['q_count']]
                    values[j['label']] = round(q[0], 5) if len(q) == 1 else rounded(q)
            joints[item['entity_id']] = values
        if robot:
            joints = {entity: {k: round(v, 5) for k, v in self.robot_reading(state, entity)['q'].items()}}
        result = dict(step=state.get('step'), time_s=state.get('time_s'), control_dt_s=sections.get('control_dt_s'),
                      playback=state.get('playback'), history_version=state.get('history_version'),
                      scene_version=self.scene_version(state), control=await self.control(),
                      joints=joints if entity is None or robot else {entity: joints.get(entity, {})},
                      body_drag=state.get('body_drag'), tcp_goals=state.get('tcp_goals') or None)
        robots = []
        body_q = state.get('body_q') or []
        for r in sections.get('robots') or []:
            pose = compose(body_q[r['body_index']], r['local_pose']) if r['body_index'] < len(body_q) else None
            inputs = next((m.get('inputs') for m in state.get('model_robots') or [] if m.get('instance') == r['instance']), None)
            robots.append(dict(instance=r['instance'], tcp=r['tcp'], pose=rounded(pose) if pose else None,
                               inputs={k: round(v, 4) for k, v in (inputs or {}).items()}))
            if r.get('tips') and pose:
                robots[-1]['jaw_opening_m'] = {c: round(jaw_opening(body_q, t), 5) for c, t in r['tips'].items()}
        result['robots'] = robots
        result.update(self.particle_readout(state))
        if free:
            # World pose and world-frame centre-of-mass velocity (body_qd: linear then angular), read from the published state.
            body_names, body_qd = state.get('body_names') or [], state.get('body_qd') or []
            result['free_bodies'] = {body_names[i] if i < len(body_names) else str(i): dict(
                pose=rounded(body_q[i]), linear_velocity=rounded(body_qd[i][:3]) if i < len(body_qd) else None,
                angular_velocity=rounded(body_qd[i][3:6]) if i < len(body_qd) else None) for i in free}
        elif robot:
            body_names = state.get('body_names') or []
            result['bodies'] = {n: rounded(body_q[i]) for i, n in enumerate(body_names) if n.startswith(entity + '/') and i < len(body_q)}
        elif entity is not None:
            item = next(e for e in articulation['entities'] if e['entity_id'] == entity)
            result['bodies'] = {b['label']: rounded(body_q[b['index']]) for b in item['bodies'] if b['index'] < len(body_q)}
        return result

    async def ars_articulations(self, entity=None):
        articulation = await self.bridge.articulation()
        if entity is None:
            return articulation
        found = [e for e in articulation.get('entities', []) if e['entity_id'] == entity]
        if not found:
            raise self.unknown_entity(entity, articulation, self.bridge.manifest())
        return {**articulation, 'entities': found}

    async def ars_joint_pose(self, entity, joint, q):
        state = await self.bridge.state()
        articulation = await self.bridge.articulation()
        item = next((e for e in articulation.get('entities', []) if e['entity_id'] == entity), None)
        if item is None:
            raise self.unknown_entity(entity, articulation, self.bridge.manifest())
        row = next((j for j in item['joints'] if j['label'] == joint), None)
        if row is None:
            raise ToolError(f"unknown joint {joint!r}; joints of {entity}: {[j['label'] for j in item['joints']]}", 'structure')
        if len(row['dofs']) != 1 or row['type'] not in {'REVOLUTE', 'PRISMATIC'}:
            raise ToolError(f"{joint} is {row['type']} with {len(row['dofs'])} dofs; only one-dof revolute/prismatic joints are supported")
        body_q, joint_q = state.get('body_q') or [], state.get('joint_q')
        if joint_q is None:
            raise ToolError('this scene does not publish joint coordinates')
        dof = row['dofs'][0]
        lower, upper = dof.get('lower'), dof.get('upper')
        target = float(q)
        if lower is not None:
            target = max(float(lower), target)
        if upper is not None:
            target = min(float(upper), target)
        current = float(joint_q[row['q_start']])
        parent = body_q[row['parent']] if row['parent'] >= 0 else [0, 0, 0, 0, 0, 0, 1]
        frame = compose(parent, row['X_p'])
        axis = qrot(frame[3:], dof['axis'])
        norm = math.sqrt(sum(c*c for c in axis)) or 1.
        axis = [c/norm for c in axis]
        child = body_q[row['child']]
        delta = target - current
        if row['type'] == 'REVOLUTE':
            half = delta / 2
            turn = [axis[0]*math.sin(half), axis[1]*math.sin(half), axis[2]*math.sin(half), math.cos(half)]
            offset = qrot(turn, [child[i] - frame[i] for i in range(3)])
            pose = [frame[0]+offset[0], frame[1]+offset[1], frame[2]+offset[2], *normalized(qmul(turn, child[3:]))]
        else:
            pose = [child[0]+axis[0]*delta, child[1]+axis[1]*delta, child[2]+axis[2]*delta, *child[3:]]
        return dict(entity=entity, joint=joint, type=row['type'], body=self.body_label(item, row['child']),
                    q_now=round(current, 5), q_target=round(target, 5), limits=[lower, upper], clamped=target != float(q),
                    position=rounded(pose[:3]), quaternion=rounded(normalized(pose[3:]), 6),
                    axis_world=rounded(axis), hinge_point=rounded(frame[:3]))

    async def ars_history(self):
        state = await self.bridge.state()
        result = await self.bridge.read('command', command(state['generation'], 'history', {}))
        data = result.get('data') or {}
        records = data.get('records') or []
        return dict(version=data.get('version'), cursor=data.get('cursor'), can_undo=data.get('can_undo'), can_redo=data.get('can_redo'),
                    records=[{k: r.get(k) for k in ('id', 'action', 'status', 'label', 'source') if k in r} for r in records[-20:]],
                    total=len(records))

    async def ars_surface_state(self, surface="", mask=False):
        state = await self.bridge.state()
        result = await self.bridge.read('command', command(state['generation'], 'surface_state', dict(surface=surface,mask=mask)))
        if result.get('status') != 'APPLIED':
            raise ToolError(str(result.get('error') or result.get('status')))
        return result['data']

    # ---------- robot proprioception (joint torques, commanded vs achieved) ----------
    async def _torques(self, state=None):
        state = state or await self.bridge.state()
        result = await self.bridge.read('command', command(state['generation'], 'joint_torques', {}))
        if result.get('status') != 'APPLIED':
            raise ToolError('joint_torques: ' + str(result.get('error') or result.get('status')))
        data = result.get('data') or {}
        if not data.get('available'):
            raise ToolError(data.get('reason') or 'joint torque readout unavailable')
        return state, data

    async def ars_joint_torques(self, instance):
        state, data = await self._torques()
        robots = data.get('robots') or {}
        if instance not in robots:
            raise ToolError(f'unknown robot instance {instance!r}; robots: {sorted(robots)}', 'structure')
        head = {k: data.get(k) for k in ('step', 'time_s', 'source', 'sample', 'units', 'current')}
        return dict(head, proprio=dict(robots[instance], tcp=self.tcp_feedback(state, instance)))

    def tcp_feedback(self, state, instance):
        """TCP goal (last accepted tcp_target and its IK residual) vs the achieved pose in the published state."""
        body_q, goals, rows = state.get('body_q') or [], (state.get('tcp_goals') or {}).get(instance) or {}, []
        for r in self.bridge.manifest().get('robots') or []:
            if r['instance'] != instance or r['body_index'] >= len(body_q):
                continue
            pose = tcp_pose_in_base(r['mount_pose'], compose(body_q[r['body_index']], r['local_pose']))
            goal = goals if r['tcp'] == 'default' else (goals.get('frames') or {}).get(r['tcp']) or {}
            row = dict(robot=instance, frame='base', tcp=r['tcp'], achieved=rounded(pose), goal=None)
            if r.get('tips'):
                row['jaw_opening_m'] = {c: round(jaw_opening(body_q, t), 5) for c, t in r['tips'].items()}
            if goal.get('pose'):
                target = tcp_pose_in_base(r['mount_pose'], goal['pose'])
                dot = abs(sum(a*b for a, b in zip(normalized(pose[3:]), normalized(target[3:]))))
                row.update(goal=rounded(target), position_error_m=round(math.dist(pose[:3], target[:3]), 5),
                           orientation_error_rad=round(2*math.acos(min(1., dot)), 5),
                           ik={k: goal.get(k) for k in ('status', 'position_error_m', 'orientation_error_rad') if k in goal})
            rows.append(row)
        return rows

    async def action_summary(self, before=None, eps=1e-3):
        """Read-time result of an action: the published state after it plus one `joint_torques` read. Everything is
        robot proprioception (`proprio` per instance: q, q_target, tau, tracking_error, tcp)."""
        state = await self.bridge.state()
        out = dict(step=state.get('step'), time_s=state.get('time_s'))
        if before is not None and before.get('step') is not None and state.get('step') is not None:
            out['steps_advanced'] = state['step'] - before['step']
        try:
            _, data = await self._torques(state)
        except ToolError as error:
            data = {}
            out['torques_unavailable'] = str(error)
        q, q0 = state.get('joint_q') or [], (before or {}).get('joint_q') or []
        robots, lines = {}, []
        for robot in state.get('model_robots') or []:
            name, coordinates = robot['instance'], robot.get('coordinates') or {}
            read = (data.get('robots') or {}).get(name) or {}
            row = dict(q={j: round(q[i], 5) for j, i in coordinates.items() if i < len(q)},
                       ctrl={k: round(v, 5) for k, v in (robot.get('inputs') or {}).items()})
            if q0:
                row['changed'] = {j: [round(q0[i], 5), round(q[i], 5)] for j, i in coordinates.items()
                                  if i < min(len(q), len(q0)) and abs(q[i] - q0[i]) > eps}
            actuators = read.get('actuators') or {}
            if actuators:
                row['q_target'] = {k: v['setpoint'] for k, v in actuators.items() if 'setpoint' in v}
                row['tracking_error'] = {k: v['error'] for k, v in actuators.items() if 'error' in v}
                row['saturated'] = sorted(k for k, v in actuators.items() if v.get('force_saturated'))
            if read.get('joints'):
                row['tau'] = {j: v['tau'] for j, v in read['joints'].items()}
            row['tcp'] = [{**{k: t.get(k) for k in ('tcp', 'achieved', 'goal', 'position_error_m', 'orientation_error_rad')},
                           **{k: t[k] for k in ('jaw_opening_m',) if k in t}} for t in self.tcp_feedback(state, name)]
            robots[name] = row
            arm = {j: a for site in self.bridge.manifest().get('robots') or [] if site['instance'] == name
                   for j, a in zip(site.get('joints') or [], site.get('actuators') or [])}
            joints = read.get('joints') or {}
            lines.append(deviation({j: actuators.get(a, {}).get('error') for j, a in arm.items()},
                                   {j: 'm' if joints.get(j, {}).get('unit') == 'N' else 'rad' for j in arm},
                                   name + ': ' if len(state.get('model_robots') or []) > 1 else ''))
        out['proprio'] = robots
        out['deviation'] = ' '.join(line for line in lines if line)
        return out

    # ---------- vision (page captures or worker camera observations; see vision.py) ----------
    async def _look(self, mode, max_side, quality, camera=None):
        from . import vision
        try:
            side, jpeg_quality = vision.options(max_side, quality)
            has_page = self.vision is not None and any(page['camera'] is not None for page in self.vision.pages.values())
            if mode == 'view' and not has_page:
                return await self.ars_camera_capture(max_side, quality)
            quality = jpeg_quality
            user = self.vision.camera() if has_page else {}
            params = dict(max_side=side, quality=quality)
            if camera is not None:
                width, height = vision.render_size(user, camera.pop('width'), camera.pop('height'), side)
                params['camera'] = dict(camera, width=width, height=height)
            # The page answers once its displayed state is at least as new as the state read here.
            state = await self.bridge.state()
            started = time.perf_counter()
            if has_page:
                reply = await self.vision.request(mode, dict(params, min_step=state.get('step')))
            else:
                reply = await self.bridge.render_camera(params['camera'], state)
        except vision.VisionError as exc:
            raise ToolError(str(exc)) from None
        shot = reply.get('camera') or {}
        text = dict(view='user' if mode == 'view' else 'agent', step=reply.get('step'), time_s=reply.get('time_s'),
                    renderer=reply.get('renderer'), width=reply.get('width'), height=reply.get('height'),
                    camera={k: (rounded(shot[k], 4) if isinstance(shot.get(k), list) else shot.get(k))
                            for k in ('perspective', 'position', 'target', 'up', 'fov') if k in shot},
                    latency_ms=round(1e3 * (time.perf_counter() - started)))
        if reply.get('frame_step') is not None:
            text['server_frame_step'] = reply['frame_step']
        if isinstance(reply.get('step'), int) and isinstance(state.get('step'), int) and reply['step'] < state['step']:
            text['note'] = f"the page still showed step {reply['step']} (state was at {state['step']} when called)"
        return McpContent([vision.image_content(reply['image']), {'type': 'text', 'text': compact(text, 4000)}])

    SAVE_TO_RULE = ('save_to is a new file path relative to the workspace, or under .agent/ (the scratch folder '
                    'ars_scene_write_records reads), with forward slashes and no other dot folders, e.g. .agent/views/top.png')

    def _image_path(self, relative):
        """(root, file, prefix) of a save_to path; checked before the render, so a refused path costs no render."""
        if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
            raise ToolError(self.SAVE_TO_RULE)
        rel, prefix = Path(relative), ''
        workspace = getattr(self.bridge, 'workspace', None)
        if rel.parts[0] == '.agent' and len(rel.parts) > 1:
            root = workspace/'.agent' if workspace is not None else self._agent_dir(self._repo())
            rel, prefix = Path(*rel.parts[1:]), '.agent/'
        elif workspace is not None:
            root = workspace
        else:
            config = getattr(self.peer, 'config', None)
            root = Path(config.cwd) if config is not None else self._agent_dir(self._repo())
        if rel.is_absolute() or any(part.startswith('.') for part in rel.parts):
            raise ToolError(self.SAVE_TO_RULE)
        root = root.resolve()
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ToolError(self.SAVE_TO_RULE)
        if path.exists() or any(path.parent.glob(f'{path.stem}-[0-9][0-9][0-9]{path.suffix}')):
            raise ToolError(f'save_to {relative} already exists; choose a new file name')
        return root, path, prefix

    def _save_images(self, content, save_to):
        root, path, prefix = self._image_path(save_to)
        images = [block for block in content if block['type'] == 'image']
        paths = [path if len(images) == 1 else path.with_name(f'{path.stem}-{index:03d}{path.suffix}')
                 for index in range(len(images))]
        if not images:
            raise ToolError('render returned no image')
        if any(dest.exists() for dest in paths):
            raise ToolError('save_to destination already exists')
        raws = [base64.b64decode(block['data'], validate=True) for block in images]
        files = []
        for dest, raw in zip(paths, raws):
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as stream:
                stream.write(raw)
            files.append(dict(path=prefix + dest.relative_to(root).as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
        return files[0] if len(files) == 1 else dict(files=files)

    async def ars_view_capture(self, max_side=None, quality=None):
        return await self._look('view', max_side, quality)

    async def ars_view_render(self, position, target, up=None, fov=None, width=None, height=None, max_side=None, quality=None, save_to=None):
        if save_to is not None:
            self._image_path(save_to)
        from .vision import DEFAULT_FOV, FOV, VisionError, _vector
        try:
            camera = dict(position=_vector(position, 'position'), target=_vector(target, 'target'),
                          up=_vector(up if up is not None else [0, 0, 1], 'up'), width=width, height=height)
        except VisionError as exc:
            raise ToolError(str(exc)) from None
        if math.dist(camera['position'], camera['target']) < 1e-6:
            raise ToolError('position and target must differ')
        if fov is None:
            try:
                user = self.vision.camera() if self.vision is not None else {}
            except VisionError:
                user = {}
            fov = user.get('fov') or DEFAULT_FOV
        if type(fov) not in (int, float) or not FOV[0] <= fov <= FOV[1]:
            raise ToolError(f'fov: expected degrees in [{FOV[0]:g},{FOV[1]:g}]')
        camera['fov'] = float(fov)
        content = await self._look('render', max_side, quality, camera)
        return self._save_images(content, save_to) if save_to is not None else content

    # ---------- peer (teacher) ----------
    def _peer(self):
        if self.peer is None:
            raise ToolError('peer tools need the agent service')
        return self.peer

    async def ars_student_send(self, text, annotations=None):
        return await self._peer().peer_send(CALL_ACCESS.get(), text, annotations)

    async def ars_student_wait(self, timeout_s=60):
        return await self._peer().peer_wait(CALL_ACCESS.get(), float(timeout_s))

    async def ars_student_read(self, since=0, kinds=None, image_count=None, image_range=None, image_ids=None, text_only=False):
        return await self._peer().peer_read(CALL_ACCESS.get(), since, kinds, image_count, image_range, image_ids, text_only)

    async def ars_student_interrupt(self):
        return await self._peer().peer_interrupt(CALL_ACCESS.get())

    async def ars_student_policy_write(self, policy):
        return await self._peer().peer_policy_write(CALL_ACCESS.get(), policy)

    async def ars_camera_capture(self, max_side=None, quality=None, save_to=None):
        if save_to is not None:
            self._image_path(save_to)
        from .vision import designated_content, options
        options(max_side, quality)
        policy = CALL_ACCESS.get().policy
        names = policy['cameras'] if policy and policy['cameras'] else self.bridge.manifest().get('designated_cameras') or []
        if not names:
            raise ToolError('scene has no designated cameras')
        rows = await self.bridge.designated_cameras(names)
        timed = EVAL_CALL.get()
        if timed is not None:
            timed['rows'] = rows
        content = McpContent(designated_content(rows, max_side, quality))
        return self._save_images(content, save_to) if save_to is not None else content

    # ---------- writes ----------
    async def _send(self, tool, name, payload, title, state=None):
        """Lease check, one approval (none for an auto-approved call form), send; the raw receipt, a ToolError unless APPLIED."""
        state = state or await self.bridge.state()
        if (state.get('checkpoints') or {}).get('mode') == 'operations':  # boundary checkpoints keep ars.command.v1
            raise ToolError('this editor runs with scene checkpoints (ars.command.v2 interactions); ARS agent writes support the '
                            'control-history mode only')
        cmd = command(state['generation'], name, payload)
        await self._approve(tool, title, payload)
        return await self._send_approved(tool, name, cmd, payload)

    async def _approve(self, tool, title, payload):
        # Lease check before asking, so the user is never asked for a write that cannot run (checked again on send).
        if await self.bridge.control(None) is None:
            raise ToolError(LEASE_TEXT)
        if not self.auto_approved(tool, CALL_ARGUMENTS.get()):
            answer = await self.ask(tool, title, json.dumps(payload, ensure_ascii=False), CALL_ARGUMENTS.get())
            if answer is not True:
                raise ToolError(REFUSED.get(answer, REFUSED['declined']))

    async def _send_approved(self, tool, name, cmd, payload):
        access = CALL_ACCESS.get()
        session = access.session if access is not None else 0
        stepping = name in {'step','robot_motion','base_move','controller_run'} or name=='tcp_target' and 'steps' in payload or 'release_steps' in payload or 'ramp_steps' in payload
        if stepping:self.active_steps[session] = cmd['request_id']
        try:
            result = await self.bridge.write(cmd)
        except asyncio.CancelledError:
            if stepping:await self.interrupt_steps(session)
            raise
        finally:
            if stepping:self.active_steps.pop(session, None)
        worker_result(result, write=True)
        if result.get('status') not in ('APPLIED', 'INTERRUPTED'):
            if str((result.get('data') or {}).get('reason') or '').startswith('watch ') and tool in {'ars_tcp_target', 'ars_actuators'}:
                return result   # a watcher's stop rule ended it (ars_watch): the series say why
            if (result.get('data') or {}).get('stop') and (tool=='ars_tcp_target' or
                    tool=='ars_robot_motion' and isinstance(payload.get('stop_if'),list)):return result
            if tool in {'ars_robot_waypoints','ars_actuators'} and result.get('status') == 'STOPPED':return result
            if tool == 'ars_robot_motion':
                raise ToolError(json.dumps(self.motion_receipt(result), ensure_ascii=False, separators=(',', ':'), allow_nan=False), 'world')
            raise ToolError(compact(self.receipt(result), 4000), 'world')   # the worker's receipt: after/data are world state
        return result

    async def interrupt_steps(self, session):
        rid = self.active_steps.get(session)
        if rid is not None:
            await self.bridge.control(None, interrupt=rid)

    @staticmethod
    def receipt(result):
        out = {k: result.get(k) for k in ('status', 'error', 'history_version', 'after') if result.get(k) is not None}
        data = result.get('data')
        if isinstance(data, dict):
            out['data'] = condense(data)
        return out

    async def _write(self, tool, name, payload, title, state=None):
        return self.receipt(await self._send(tool, name, payload, title, state))

    commanded = staticmethod(policy_actions.commanded)

    @staticmethod
    def verdict(data):
        """The IK outcome of an applied tcp_target, faithfully (status, residual, budget, self- and scene collision, warnings)."""
        warnings = [tidy(w) for w in data.get('warnings') or [] if isinstance(w, dict)]
        codes = {w.get('code') for w in warnings}
        scene = data.get('scene_collisions')
        out = dict(status=data.get('status'), within_tolerance='residual' not in codes, budget_exhausted='budget_exhausted' in codes,
                   self_collision_free=data.get('collision_free'), scene_collision_free=None if scene is None else not scene,
                   scene_collisions=tidy(scene), path_scene_collision=tidy(data.get('path_scene_collision')))
        out.update({k: tidy(data.get(k)) for k in ('position_error_m', 'orientation_error_rad', 'iterations', 'restarts', 'joint_jump_rad',
                                                    'trust_radius_rad', 'seed', 'backend', 'fallback') if k in data})
        out.update(warnings=warnings, time_ms=tidy(data.get('time_ms'), 2))
        return out

    async def ars_tcp_target(self, instance, position=None, quaternion=None, tcp=None, delta_position=None, delta_rotation=None,
                             frame=None, max_residual_m=None, steps=None, max_joint_delta=None, settle=False, stop_if=None, observe=None):
        relative = delta_position is not None or delta_rotation is not None
        if relative and (position is not None or quaternion is not None):
            raise ToolError('give either the absolute pose (position/quaternion) or delta_position/delta_rotation, not both')
        if not relative and position is None:
            raise ToolError('give position (absolute) or delta_position and/or delta_rotation (relative)')
        if frame is not None and not relative:
            raise ToolError('frame applies only to delta_position/delta_rotation')
        if frame not in (None, 'world', 'tcp'):
            raise ToolError("frame must be 'world' or 'tcp'")
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 10000):
            raise ToolError('steps must be an integer in 1..10000')
        if max_residual_m is not None and (isinstance(max_residual_m, bool) or not float(max_residual_m) > 0):
            raise ToolError('max_residual_m must be a positive number (m)')
        state = await self.bridge.state()
        if steps is not None and (state.get('playback') or {}).get('running'):
            raise ToolError('steps needs paused playback (pause first); nothing was changed')
        robots = [r for r in self.bridge.manifest().get('robots') or [] if r['instance'] == instance]
        site = next((r for r in robots if r['tcp'] == (tcp or 'default')), robots[0] if robots and tcp is None else None)
        if site is None:
            raise ToolError(f'unknown robot/TCP {instance}/{tcp}; robots: {[(r["instance"], r["tcp"]) for r in self.bridge.manifest().get("robots") or []]}',
                            'structure')
        current = compose(state['body_q'][site['body_index']], site['local_pose'])
        out = {}
        if relative:
            position, quaternion, out['relative_to'] = self.relative_goal(state, instance, site, delta_position, delta_rotation, frame)
        elif quaternion is None:
            quaternion = current[3:]
        payload = dict(instance=instance, smooth=True, position=[float(v) for v in position], quaternion=normalized([float(v) for v in quaternion]))
        monitored = stop_if is not None or observe is not None
        if monitored:
            if steps is None:raise ToolError('stop_if and observe require steps')
            payload.update(steps=steps,**{k:v for k,v in dict(stop_if=stop_if,observe=observe).items() if v is not None})
        if steps and not settle:payload['blend_steps'] = steps
        if site['tcp'] != 'default':
            payload['tcp'] = site['tcp']
        if max_residual_m is not None:
            payload['ik'] = {'max_residual_m': float(max_residual_m)}
        if max_joint_delta is not None:payload.setdefault('ik',{})['max_joint_delta']=max_joint_delta
        before = self.robot_reading(state, instance)
        title = f'{instance}/{site["tcp"]} TCP → {rounded(payload["position"], 3)}' + (f' + {steps} steps' if steps else '')
        result = await self._send('ars_tcp_target', 'tcp_target', payload, title, state)
        data = result.get('data') or {}
        out = {**{k: result.get(k) for k in ('status', 'history_version', 'after') if result.get(k) is not None}, **out,
               'target': dict(position=rounded(payload['position']), quaternion=rounded(payload['quaternion'], 6)),
               'ik': self.verdict(data), 'ik_pose': rounded(data['ik_pose']) if data.get('ik_pose') else None,
               'inputs': {k: round(float(v), 5) for k, v in (data.get('inputs') or {}).items()}}
        changes = [abs(float(v) - before['inputs'][k]) for k, v in (data.get('inputs') or {}).items() if k in before['inputs']]
        out['commanded_change_rad'] = round(max(changes), 6) if changes else None
        def motion_state(sample):
            robot = next(r for r in sample.get('model_robots',[]) if r['instance']==instance)
            velocity = {j:sample['joint_qd'][robot['dofs'][j]] for j in site['joints']}
            close = all(abs(sample['joint_q'][robot['coordinates'][j]]-data['inputs'][a]) <= .001
                        for j,a in zip(site['joints'],site['actuators']))
            return dict(joint_velocity=velocity,settled=close and all(abs(v)<.001 for v in velocity.values()))
        if steps is None:
            out.update(motion_state(await self.bridge.state()))
            return out
        if monitored:
            out.update({k:data[k] for k in ('stop','observed','substeps_advanced','contact_summary') if k in data})
            out['steps'] = dict(count=data['steps_advanced'],status=result['status'],after=result.get('after'),
                                result=await self.action_summary(state), **({'reason': data['reason']} if data.get('reason') else {}))
            out.update(motion_state(await self.bridge.state()))
            return lead(out, out['steps']['result'].pop('deviation'))
        try:
            stepped = await self._send('ars_tcp_target', 'step', dict(count=steps), f'Advance {steps} steps')
        except ToolError as exc:
            out['steps'] = dict(count=steps, status='FAILED', error=str(exc))
            raise ToolError(compact(out, 4000), 'world')   # carries the target receipt (`after`)
        # The post-step outcome is ars_step's summary (ArsTools.action_summary), measured from before the target.
        stopped = stepped.get('data') or {}
        out['steps'] = dict(count=stopped.get('steps_advanced', steps), status=stepped.get('status'), after=stepped.get('after'),
                            result=await self.action_summary(state), **({'reason': stopped['reason']} if stopped.get('reason') else {}))
        out.update(motion_state(await self.bridge.state()))
        return lead(out, out['steps']['result'].pop('deviation'))

    def relative_goal(self, state, instance, site, delta_position, delta_rotation, frame):
        """(position, quaternion, relative_to) of a relative TCP target: composed with this TCP's commanded target of the
        current generation, else with the current TCP pose."""
        goal = self.commanded(state, instance, site['tcp'])
        base = goal if goal is not None else compose(state['body_q'][site['body_index']], site['local_pose'])
        step = [float(v) for v in (delta_position or (0, 0, 0))]
        turn = qaxis([float(v) for v in (delta_rotation or (0, 0, 0))])
        # world: translate along world axes, rotate about world axes through the TCP; tcp: both in the TCP's own axes.
        offset, quaternion = (qrot(base[3:], step), qmul(base[3:], turn)) if frame == 'tcp' else (step, qmul(turn, base[3:]))
        return [base[i] + offset[i] for i in range(3)], quaternion, 'commanded_target' if goal is not None else 'current_tcp'

    # ---------- tier 3 policy ----------
    @staticmethod
    def _policy():
        access = CALL_ACCESS.get()
        if access is None or access.policy is None:
            raise ToolError('this tool needs a session policy (policy tier)')
        return access.policy

    def resolve_robot(self, robot=None, *, names=None):
        access = CALL_ACCESS.get()
        if access and access.evaluation and access.policy:
            if robot is not None and robot != access.policy['robot']:
                raise ArgumentError(f"robot must be {access.policy['robot']!r}, your policy robot; leave it out")
            return access.policy['robot']
        if names is None:
            names = self.robot_names(self.bridge.manifest())
        if robot is None and len(names) == 1:
            return names[0]
        if robot not in names:
            raise ToolError(f'name a robot instance from {names}; got {robot!r}')
        return robot

    def robot_spec(self, policy, data=None, state=None):
        try:
            return policy_actions.robot_spec(self.bridge.manifest().get('robots', []), policy, data, state)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    def tcp_name(self, instance, tcp=None):
        """The TCP frame `tcp` of `instance`; None is 'default', or the only frame of a robot without one."""
        frames = [r.get('tcp', 'default') for r in self.bridge.manifest().get('robots') or [] if r['instance'] == instance]
        if tcp is None:
            tcp = frames[0] if len(frames) == 1 else 'default'
        if tcp not in frames:
            raise ArgumentError(f'{instance!r} has TCP frames {frames}; pass one as `tcp` (got {tcp!r})', 'robot-spec')
        return tcp

    async def _kinematics(self, name, robot, payload, tcp):
        robot = self.resolve_robot(robot)
        state = await self.bridge.state()
        access = CALL_ACCESS.get()
        if tcp is None and access is not None and access.policy:
            tcp = access.policy['eef']['tcp']
        tcp = self.tcp_name(robot, tcp)
        result = await self.bridge.read('command', command(state['generation'], name, dict(instance=robot, tcp=tcp, **payload)))
        if result.get('status') != 'APPLIED':
            text = str(result.get('error') or result.get('status'))
            if text.startswith('expected '):   # the joint count and order of this TCP (world.robots.ik.local)
                raise ArgumentError(('`q`: ' if name == 'robot_fk' else '`seed`: ') + text)
            raise ToolError(name + ': ' + text)
        return result['data']

    async def ars_fk(self, robot=None, q=None, base=None, tcp=None):
        return await self._kinematics('robot_fk', robot, {'q': q, **({'base': base} if base is not None else {})}, tcp)

    async def ars_ik(self, robot=None, target_pose_in_base=None, seed=None, max_joint_delta=None, scene_avoidance=False,
                     include_base=False, base_bounds=None, base_weight=1., tcp=None):
        payload={'target_pose_in_base':target_pose_in_base,'seed':seed}
        if include_base:
            payload.update(include_base=True,base_weight=base_weight)
            if base_bounds is not None:payload['base_bounds']=base_bounds
        if scene_avoidance:payload['scene_avoidance']=True
        if max_joint_delta is not None:payload['max_joint_delta']=max_joint_delta
        return await self._kinematics('robot_ik',robot,payload,tcp)

    async def ars_robot_waypoints(self, instance, waypoints, tcp=None, scene_avoidance=True, keyframes=0, stop_if=None, settle=False,
                                  include_base=False, base_bounds=None, base_weight=1., observe=None):
        tcp = self.tcp_name(instance, tcp)
        rows, images = [], McpContent()
        count = min(len(waypoints), keyframes)
        captures = {math.ceil(i * len(waypoints) / count)-1 for i in range(1,count+1)}
        state = await self.bridge.state()
        reason, line = None, ''
        motion_state = {}
        for index, waypoint in enumerate(waypoints):
            start = time.perf_counter()
            payload = dict(instance=instance, tcp=tcp, settle=settle, waypoint=dict(waypoint, scene_avoidance=scene_avoidance))
            if include_base:
                payload.update(include_base=True,base_weight=base_weight)
                if base_bounds is not None:payload['base_bounds']=base_bounds
            elif index == 0:
                payload['following'] = [dict(w, scene_avoidance=scene_avoidance) for w in waypoints[1:]]
            else:
                payload['continuation'] = result['request_id']
            if stop_if is not None:payload['stop_if']=stop_if
            if observe is not None:payload['observe']=observe
            if index and (isinstance(stop_if,list) or observe is not None):
                payload['monitor_continuation']=result['request_id']
            try:
                result = await self._send('ars_robot_waypoints','robot_motion',payload,instance,state)
            except ToolError as exc:
                reason, line = str(exc), ''
                motion_state = {}
                rows.append(dict(reached=False,time_ms=(time.perf_counter()-start)*1000))
                break
            data = result['data']
            previous_substeps = motion_state.get('substeps_advanced',0)
            motion_state = {k:data[k] for k in ('tracking_error','joint_velocity','settled','stop','observed','contact_summary','substeps_advanced') if k in data}
            line = deviation(data.get('tracking_error'), data.get('units'))
            if motion_state.get('tracking_error'):
                motion_state['tracking_error'] = {j:round(v,5) for j,v in motion_state['tracking_error'].items()}
            if isinstance(stop_if,dict) and observe is None and 'substeps_advanced' in motion_state:
                motion_state['substeps_advanced'] += previous_substeps
                if motion_state['stop']:
                    motion_state['stop'] = dict(motion_state['stop'],substep=motion_state['substeps_advanced'])
            rows.append(dict(data['waypoint'],time_ms=(time.perf_counter()-start)*1000))
            reason = data['reason']
            if index in captures or (reason and len(images)<count):
                frame = await self.ars_view_capture(max_side=512)
                images.extend(block for block in frame if block.get('type')=='image')
            if reason:break
        summary = dict(**({'deviation': line + contact_hint()} if line else {}), waypoints=rows, stopped_at=index if reason else None, reason=reason, **motion_state)
        if images:return McpContent([dict(type='text',text=json.dumps(summary)),*images])
        return summary

    async def ars_robot_motion(self, instance, targets, steps, max_step_delta, tcp=None, stop_if=None, settle=False, observe=None, target_force=None):
        if not isinstance(targets, dict):raise ToolError('targets must be a joint mapping')
        flat_names = [sk for k, v in targets.items() for sk in (v.keys() if isinstance(v, dict) else (k,))]
        widest={name:-1.7976931348623157e308 for name in flat_names}
        reserve = 6000 + (15000 if observe is not None else 0) + (2000 if stop_if else 0)
        if len(json.dumps(dict(final_target=widest,final_q=widest,tracking_error=widest,joint_velocity=widest,reached=dict.fromkeys(flat_names,False)),ensure_ascii=False))+reserve>RESULT_LIMIT:
            raise ToolError('joint identities exceed the complete motion receipt budget; nothing was changed')
        nested = any(isinstance(v, dict) for v in targets.values())
        if tcp is None and not nested and target_force is None and not isinstance(max_step_delta, (int, float)):
            tcp = self.tcp_name(instance, None)
        payload=dict(instance=instance,settle=settle,targets=targets,steps=steps,max_step_delta=max_step_delta)
        if tcp is not None:payload['tcp']=tcp
        if target_force is not None:payload['target_force']=target_force
        if stop_if is not None:payload['stop_if']=stop_if
        if observe is not None:payload['observe']=observe
        label = f'{instance}/{tcp}: {steps} steps' if tcp else f'{instance}: {steps} steps'
        result=await self._send('ars_robot_motion','robot_motion',payload,label)
        return self.motion_receipt(result)

    @staticmethod
    def motion_receipt(result):
        data=result.get('data') or {}
        facts={k:data[k] for k in ('completed','reason','steps_advanced','targets_written','final_target','final_q','tracking_error','reached',
                                   'joint_velocity','settled','effort_limits','stop','observed','substeps_advanced','contact_summary','detection_delay_control_steps','final_q_reason') if k in data}
        if isinstance(facts.get('tracking_error'),dict):
            facts['tracking_error']={j:round(v,5) for j,v in facts['tracking_error'].items()}
        if isinstance(facts.get('final_q'),dict) and not all(math.isfinite(v) for v in facts['final_q'].values()):
            facts.update(final_q=None,completed=False,final_q_reason='nonfinite final joint measurement')
        if len(json.dumps(facts.get('final_q_reason'),ensure_ascii=False))>1000:
            facts['final_q_reason']='final measurement unavailable; full detail in receipt'
        out={k:result[k] for k in ('status','after','history_version') if k in result}
        out['receipt']=dict(identity=result.get('identity'),request_id=result.get('request_id'),query='result')
        reason=facts.get('reason',result.get('error'))
        if reason is not None:
            if len(json.dumps(reason,ensure_ascii=False))<=4000:facts['reason']=reason
            else:facts.update(reason='worker error detail exceeds display budget; see receipt',reason_category='worker_error')
        out['data']=facts
        if isinstance(facts.get('tracking_error'),dict) and facts.get('final_q') is not None:
            return lead(out,deviation(facts['tracking_error'],data.get('units')))
        return out

    async def ars_policy_spec(self, robot=None):
        policy = {**self._policy(), 'robot': self.resolve_robot(robot)}
        try:
            state, data = await self._torques()
        except ToolError:
            state, data = await self.bridge.state(), None   # joint limits need the torque readout; the rest comes from the scene
        # ars_camera_capture gives colour only, so the depth stream a row may be drawn from is not announced.
        cameras = [{k: {a: b for a, b in v.items() if a != 'stream'} if k == 'sensor' else v for k, v in row.items()
                    if k not in ('mount', 'depth_model')} for row in self.bridge.manifest().get('cameras') or []
                   if not policy['cameras'] or row['id'] in policy['cameras']]
        if cameras:policy['cameras'] = [row['id'] for row in cameras]  # an empty list stands for every camera
        return {'policy': policy, 'robot': self.robot_spec(policy, data, state), **({'cameras': cameras} if cameras else {})}

    async def ars_base_move(self, target, robot=None, frame='world', via=None, speed=None, accel=None,
                            tolerance=None, timeout_s=None, on_contact='stop', stall_window_s=None):
        access = CALL_ACCESS.get()
        policy = self._policy() if access is not None and access.tier == 3 else None
        if policy and (frame != 'base' or robot not in (None, policy['robot'])):
            raise ToolError('policy base moves require a relative target on the policy robot')
        robot = self.resolve_robot(policy['robot'] if policy else robot)
        args = dict(instance=robot, frame=frame, target=target, on_contact=on_contact)
        args.update({k:v for k,v in dict(via=via,speed=speed,accel=accel,tolerance=tolerance,timeout_s=timeout_s,
                                          stall_window_s=stall_window_s).items() if v is not None})
        result = (await self._send('ars_base_move','base_move',args,robot))['data']
        if policy:
            state = await self.ars_base_state(robot)
            return dict(odometry=state['pose'], **{k: result[k] for k in ('status', 'reason') if k in result})
        return result

    async def ars_base_state(self, robot=None):
        access = CALL_ACCESS.get()
        policy = self._policy() if access is not None and access.tier == 3 else None
        if policy and robot is not None and robot != policy['robot']:
            raise ToolError('base odometry is available for the policy robot only')
        robot = self.resolve_robot(policy['robot'] if policy else robot)
        state = await self.bridge.state()
        row = next(r for r in state['model_robots'] if r['instance'] == robot)
        mode = row.get('base_mode', 'fixed')
        if not policy and mode == 'fixed':
            return dict(mode=mode)
        if not policy:
            return dict(mode=mode, pose=row['base_pose'], twist=row['base_twist'])
        if mode in ('dynamic_planar', 'planar3'):
            axes = ('ars_base_x', 'ars_base_y', 'ars_base_yaw')
            x, y, yaw = (state['joint_q'][row['coordinates'][a]] for a in axes)
            vx, vy, wz = (state['joint_qd'][row['dofs'][a]] for a in axes)
        elif mode == 'physics' and 'base_odometry' in row:
            return dict(mode=mode, pose=row['base_odometry'], twist=row['odometry_twist'])
        elif mode == 'fixed':
            x = y = yaw = vx = vy = wz = 0.
        else:
            raise ToolError('this base mode has no episode-relative odometry provider')
        return dict(mode=mode, pose=dict(x=x, y=y, yaw_deg=math.degrees(yaw)),
                    twist=dict(vx_m_s=vx, vy_m_s=vy, wz_deg_s=math.degrees(wz)))

    async def ars_robot_model(self, robot=None, section=None, name=None, if_changed=None):
        state = await self.bridge.state()
        names = sorted({r['instance'] for r in state.get('model_robots', [])} | set(self.robot_names(self.bridge.manifest())))
        if not names and robot is None:
            return dict(robot=None, note='no robots in this scene yet')
        robot = self.resolve_robot(robot, names=names)
        result = await self.bridge.read('command', command(state['generation'], 'robot_model', {'instance': robot}))
        if result.get('status') != 'APPLIED':
            raise ToolError('robot_model: ' + str(result.get('error') or result.get('status')))
        try:
            model = result['data']
            access = CALL_ACCESS.get()
            if access and access.tier == 3:
                instance = {k: v for k, v in model['instance'].items() if k != 'source_root'}
                instance['pack'] = model['manifest']['id']
                sensors = [dict(row, pack='/'.join(Path(row['pack']).parts[-2:])) for row in model['summary']['sensors']]
                model = dict(model, instance=instance, summary=dict(model['summary'], sensors=sensors))
            return robot_view(model, section, name, if_changed)
        except ValueError as exc:
            raise ArgumentError(str(exc), 'robot-spec') from exc

    async def ars_robot_state(self, robot=None):
        policy = {**self._policy(), 'robot': self.resolve_robot(robot)}
        state, data = await self._torques()
        robot = policy['robot']
        robots = data.get('robots') or {}
        if robot not in robots:
            raise ToolError(f'no proprioception readout for the policy robot {robot!r}')
        return {'step': data.get('step'), 'time_s': data.get('time_s'), 'units': data.get('units'), 'robot': robot,
                'proprio': dict(robots[robot], tcp=self.tcp_feedback(state, robot))}

    async def ars_act(self, delta_position=None, delta_rotation=None, position=None, quaternion=None, actuators=None, gripper=None, robot=None, end_effector=None):
        policy = {**self._policy(), 'robot': self.resolve_robot(robot)}
        arguments = dict(delta_position=delta_position, delta_rotation=delta_rotation, position=position, quaternion=quaternion,
                         actuators=actuators, gripper=gripper, end_effector=end_effector)
        state, data = await self._torques()
        evaluation, timed = CALL_ACCESS.get().evaluation, EVAL_CALL.get()
        robot = policy['robot']
        try:
            commands, out = policy_actions.plan(policy, arguments, self.bridge.manifest()['robots'],
                                                state, self.robot_spec(policy, data, state), saturate=evaluation,
                                                aliases=policy_actions.joint_actuators(data, robot) if evaluation else None)
        except ValueError as exc:
            raise ArgumentError(str(exc)) from exc
        title = f'{robot} action ' + compact(out['action'], 200)
        receipt = {}
        for name, payload in commands:
            if timed:
                payload = dict(payload, within_s=timed['within_s'])
            receipt = await self._send('ars_act', name, payload, title)
            if timed:
                timed[name] = dict(payload, needed_s=(receipt.get('data') or {}).get('needed_s', 0.))
            if name == 'tcp_target':
                data = receipt.get('data') or {}
                out.update(ik=self.verdict(data), inputs={k: round(float(v), 5) for k, v in (data.get('inputs') or {}).items()})
                before = self.robot_reading(state, robot)['inputs']
                changes = [abs(float(v)-before[k]) for k,v in (data.get('inputs') or {}).items() if k in before]
                out['commanded_change_rad'] = round(max(changes),6) if changes else None
        out = {'status': receipt.get('status'), 'history_version': receipt.get('history_version'), **out}
        # Never advances time: with wait_steps it only waits while physics runs.
        out['waited_steps'], out['playback'] = await self._wait_steps(policy['wait_steps'])
        out['robot_state'] = await self.ars_robot_state(robot)
        return out

    async def _wait_steps(self, count):
        state = await self.bridge.state()
        running = bool((state.get('playback') or {}).get('running'))
        if not count or not running:
            return 0, {'running': running}
        start, dt = state.get('step') or 0, float(self.bridge.manifest().get('control_dt_s') or .01)
        end = asyncio.get_running_loop().time() + count * dt * 20 + 5
        while asyncio.get_running_loop().time() < end:
            await asyncio.sleep(min(.05, count * dt))
            state = await self.bridge.state()
            if (state.get('step') or 0) - start >= count or not (state.get('playback') or {}).get('running'):
                break
        return (state.get('step') or 0) - start, {'running': bool((state.get('playback') or {}).get('running'))}

    async def ars_actuators(self, instance, values, target_force=None, ramp_steps=None, release_steps=None):
        norm = {str(k): ({str(sk): float(sv) for sk, sv in v.items()} if isinstance(v, dict) else float(v))
                for k, v in values.items()}
        payload = dict(instance=instance, values=norm)
        if target_force is not None:payload['target_force']=target_force
        if ramp_steps is not None:payload['ramp_steps']=ramp_steps
        if release_steps is not None:payload['release_steps']=release_steps
        return await self._write('ars_actuators', 'actuators', payload, f'{instance} actuators {payload["values"]}')

    async def ars_play(self, speed=None):
        state = await self.bridge.state()
        playback = state.get('playback') or {}
        if speed is None:
            # Start only: the simulation keeps the speed it has.
            if playback.get('running'):
                raise ToolError('physics is already running; nothing was changed')
            speed = playback.get('speed') or 1.
        return await self._write('ars_play', 'play', dict(speed=float(speed)), f'Play ×{float(speed):g}', state)

    async def ars_pause(self):
        active = self.active_steps.get(CALL_ACCESS.get().session)
        if active is not None:
            await self._approve('ars_pause', 'Pause', {})
            result = await self.bridge.control(None, interrupt=active)
            if result is None:raise ToolError(LEASE_TEXT)
            if result['status']!='ACCEPTED':raise ToolError(compact(result))
            return dict(status='APPLIED')
        return await self._write('ars_pause', 'pause', {}, 'Pause')

    async def ars_step(self, count):
        if type(count) is not int:
            raise ToolError('count must be an integer')
        before = await self.bridge.state()
        out = await self._write('ars_step', 'step', dict(count=count), f'Advance {count} steps', before)
        out['result'] = await self.action_summary(before)
        return lead(out, out['result'].pop('deviation'))

    async def ars_explore_snapshot(self, action, label=None):
        payload = dict(action=action, **({} if label is None else dict(label=label)))
        return await self._write('ars_explore_snapshot', 'explore_state', payload, f'Explore snapshot {action} {label or ""}'.strip())

    async def ars_set_state(self, instance=None, joints=None, base=None, bodies=None):
        payload = {k: v for k, v in dict(instance=instance, joints=joints, base=base, bodies=bodies).items() if v is not None}
        return await self._write('ars_set_state', 'set_state', payload, 'Debug: set state ' + json.dumps(payload, ensure_ascii=False)[:200])

    @staticmethod
    def travelled(result, direction):
        """An undo/redo receipt reduced to what changed: the record travelled and the control target it restored."""
        out = {k: result.get(k) for k in ('status', 'history_version', 'after') if result.get(k) is not None}
        data = result.get('data') or {}
        path, cursor = data.get('path') or [], data.get('cursor')
        index = (cursor if direction == 'undo' else cursor - 1) if isinstance(cursor, int) else None
        record_id = path[index] if index is not None and 0 <= index < len(path) else None
        record = next((r for r in data.get('records') or [] if r.get('id') == record_id), None)
        if record is not None:
            out['undone' if direction == 'undo' else 'redone'] = dict(
                id=record.get('id'), action=record.get('action'), target=record.get('target'),
                restored=brief(record.get('before' if direction == 'undo' else 'after')))
        out.update(cursor=cursor, can_undo=data.get('can_undo'), can_redo=data.get('can_redo'))
        return out

    async def ars_undo(self):
        state = await self.bridge.state()
        return self.travelled(await self._send('ars_undo', 'undo', dict(expected_version=state['history_version']), 'Undo', state), 'undo')

    async def ars_redo(self):
        state = await self.bridge.state()
        return self.travelled(await self._send('ars_redo', 'redo', dict(expected_version=state['history_version']), 'Redo', state), 'redo')
