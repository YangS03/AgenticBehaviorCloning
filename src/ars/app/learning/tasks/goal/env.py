# SPDX-License-Identifier: Apache-2.0
"""Batched RL environment over a ``Backend`` (base.contracts.learning.backend; default ``FleetBackend``, FleetEnv
worlds of a compiled scene): reset-set states, joint position targets, device observations, the
batched goal/reward and an exploit audit; the rsl_rl 2.x ``VecEnv`` surface.

Every per-step quantity stays on the device, including health and masked episode resets. The task, its success
check (``Task.goal`` through ``GoalProgram``) and the physics are the
framework's; this module names no task, robot or object: the robot is ``action.robot`` of the rl-task.

Camera fields (``camera.<id>.rgb|depth|seg``, tier tag ``image-designated``) are images, not part of the flat
observation vectors: app.learning.cameras renders them after every step and reset, outside the CUDA graphs, into
``self.images`` and ``extras['observations'][field]``.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ars.base.contracts.agent.policy import DEFAULTS as POLICY_DEFAULTS, speed_fraction as policy_speed_fraction
from ars.base.contracts.learning.reset_set import StateLayout, layout_difference, reset_set_sha256, validate_reset_set
from ars.base.contracts.learning.rl_task import DEFAULT_JOINT
from ars.base.contracts.physics.seam import FAULT_OVERFLOW, MUJOCO_CAPACITY_KINDS
from ars.app.learning.tasks.goal.backend import FleetBackend
from ars.app.learning.tasks.goal.confirm_queue import ConfirmQueue
from ars.app.learning.tasks.goal.rewards import Reward, RewardInputs
from ars.app.learning.tasks.goal.statistics import Statistics
from ars.app.learning.cameras import camera_fields
from ars.app.learning.init_state.root_pose import quat_mul
from ars.app.learning.init_state.samplers import ResetSampler
from ars.app.learning.init_state.start_success import start_success
from ars.app.learning.init_state.time_limit import row_limits
# Playtest penetration ceiling: a free-body contact deeper than this ends the episode as abnormal.
from ars.base.contracts.robots.acceptance import PEN_M

# Exploit audit window: a success within this long after a world fault or a free-body contact deeper than PEN_M does
# not count (a pop out of a penetration lands in the goal well within it). success_after_deep_contact reports earlier
# deep contacts of a successful episode.
AUDIT_WINDOW_S = 1.
EAGER_STEPS = 3
# Divergence guard: a world whose robot DOF speed exceeds DIVERGED_ROBOT_QD, an object DOF speed DIVERGED_OBJECT_QD
# (rad/s or m/s) or a body COM speed DIVERGED_BODY_V (m/s) has blown up: it ends abnormal like a non-finite one and
# extras['diverged'] lets the trainer mask the transition. Measured on SGS gear runs: healthy robot DOFs < 17 rad/s,
# light gears spin to 43 rad/s, body COM < 1.2 m/s; blow-ups reached 125 - 8e15. Only these simulation faults are
# masked: a task outcome (a dropped object, a lost grasp, an object outside the workspace) never sets extras['diverged']
# and never ends the episode, except under reward kind 'sgs' a goal object outside the workspace (F of SGS Eq. 5).
DIVERGED_ROBOT_QD, DIVERGED_OBJECT_QD, DIVERGED_BODY_V = 50., 200., 20.
# MuJoCo-Warp overflow bits by the capacity that bounds them: per-world constraint rows (njmax) and the shared contact
# pool (nconmax x worlds); ars.app.learning.ppo.capacity does not grow the other kinds.
_KIND = {name: bit for bit, name in MUJOCO_CAPACITY_KINDS.items()}
CAPACITY_ROW_BITS = _KIND['NEFC'] | _KIND['NJMAX_NNZ']
CAPACITY_CONTACT_BITS = _KIND['BROADPHASE'] | _KIND['NARROWPHASE'] | _KIND['CONTACT_MATCH']

# Observation fields and their tier tag (docs/specs/agent-tiers.md): the actor may read a field only when its tag is in
# observation.actor.tags (policy tier) or observation.actor.privileged (training-time teacher); the critic per its tags.
FIELD_TAGS = {'joints.q': 'proprio', 'joints.qd': 'proprio', 'tcp.pose': 'proprio', 'prev_action': 'proprio',
              'action.reference': 'proprio', 'goal.subjects': 'world', 'goal.error': 'world', 'goal.target': 'world',
              'fixed_body.pose': 'world'}
IMAGE_TAG = 'image-designated'
STATE_SHAPES = {'body_q': ('bodies', 7), 'body_qd': ('bodies', 6), 'joint_q': ('coords', None), 'joint_qd': ('dofs', None),
                'ctrl': ('actuators', None)}


class ResetSet:
    """An ars.reset-set.v4 manifest and its states on the device, one tensor per reset column; ``dynamic`` marks the
    rows whose state is a moving one (index[].state): every column of every row is restored, and a dynamic row's arm
    command becomes the action reference (RLEnv._reference). ``extra``: every other states.npz array (rows first), the
    state a task's backend restores beyond the shared columns (Backend.columns names them); float64 arrays stay float64,
    the rest is float32."""

    def __init__(self, path, device):
        path = Path(path)
        raw = json.loads(path.read_text(encoding='utf-8'))
        self.manifest, self.sha256 = validate_reset_set(raw), reset_set_sha256(raw)
        states = path.parent / self.manifest['states']['path']
        if hashlib.sha256(states.read_bytes()).hexdigest() != self.manifest['states']['sha256']:
            raise ValueError(f'{states}: SHA-256 differs from the manifest')
        self.layout = StateLayout(**self.manifest['layout'])
        self.families = [r['family'] for r in self.manifest['index']]
        with np.load(states) as data:
            self.columns = {}
            for column, (field, size) in STATE_SHAPES.items():
                width = getattr(self.layout, field)
                if not width:
                    continue
                shape = (len(self.families), width) + ((size,) if size else ())
                self.columns[column] = torch.as_tensor(np.asarray(data[column], np.float32).reshape(shape), device=device)
            # optional: the fixed-body offset each row was recorded at (init_state.root_pose), (rows, entries, 3), NaN = none
            self.fixed_body_offset = None
            if 'fixed_body_offset' in data:
                self.fixed_body_offset = torch.as_tensor(np.asarray(data['fixed_body_offset'], np.float32).reshape(len(self.families), -1, 3), device=device)
            # optional: a dynamic row's recorded setpoint ramp (init_state.control_state), (rows, channels, 6), NaN = none
            self.control_state, self.control_channels = None, None
            if 'control_state' in data:
                self.control_state = torch.as_tensor(np.asarray(data['control_state'], np.float32), device=device)
                self.control_channels = [str(c) for c in data['control_channels']]
            own = set(STATE_SHAPES) | {'fixed_body_offset', 'control_state', 'control_channels'}
            self.extra = {k: torch.as_tensor(np.asarray(data[k], np.float64 if data[k].dtype == np.float64 else np.float32), device=device)
                          for k in data.files if k not in own}
        self.dynamic = torch.as_tensor([r['state'] == 'dynamic' for r in self.manifest['index']], device=device)

    def __len__(self):
        return len(self.families)


def _get(document, dotted):
    for key in dotted.split('.'):
        document = document[key]
    return document


class RLEnv:
    """The worlds of a ``Backend`` driven by a validated rl-task (base.contracts.learning.rl_task) from a reset set
    (base.contracts.learning.reset_set). ``backend`` defaults to ``FleetBackend`` over the task's scene."""

    program = property(lambda self: self.backend.program, lambda self, value: setattr(self.backend, 'program', value),
                       doc='The goal program of the backend (FleetBackend: GoalProgram of Task.goal); setting it sets that of the backend.')

    def __init__(self, task, rl, reset_set, *, worlds, device, cache, gamma, seed=0, use_cuda_graph=True, backend=None):
        if rl['init_state']['reset_set'] != reset_set.sha256:
            raise ValueError('rl task names another reset set')
        self.task, self.rl, self.reset_set = task, rl, reset_set
        self.gamma = gamma
        self.device = torch.device(device)
        self.num_envs = int(worlds)
        spec = rl['task']
        if 'kind' not in spec['reward']:   # e.g. a run's rl_task.json resolved before reward kinds: never guessed
            raise ValueError('rl task: task.reward has no kind (resolved before reward kinds: add "kind": "terms")')
        self.decimation, self.horizon = spec['decimation'], spec['horizon_steps']
        self.max_episode_length = -(-self.horizon // self.decimation)
        self.backend = backend or FleetBackend(task, worlds=self.num_envs, device=device, cache=cache, use_cuda_graph=use_cuda_graph)
        self.fleet = getattr(self.backend, 'fleet', None)
        # optional backend hook: (W,) bool abnormal ends only the backend can see (a cloth vertex too fast), graph-safe
        self._extra_faults = getattr(self.backend, 'extra_faults', None)
        # backend columns beyond the shared ones (a tie's lock, a screw's logic state, ...): restored from ResetSet.extra
        self._extra_columns = [c for c in self.backend.columns if c not in STATE_SHAPES]
        if missing := [c for c in self._extra_columns if c not in reset_set.extra]:
            raise ValueError(f'reset set has no column {missing} the backend restores')
        # the ARS world execution (FleetBackend); None on a task's own simulation (features needing it refuse)
        e = self.execution = getattr(self.backend, 'execution', None)
        # optional backend hook: observation fields of the task's own state, {name: (tag, fn(view))}
        self.backend_fields = dict(self.backend.fields()) if hasattr(self.backend, 'fields') else {}
        if clash := sorted(set(self.backend_fields) & set(FIELD_TAGS)):
            raise ValueError(f'backend fields {clash} clash with the shared observation fields')
        layout = self.backend.layout()
        if difference := layout_difference(reset_set.layout, layout):
            if backend is None:   # built here: release its worlds
                self.backend.close()
            raise ValueError(f'reset set rows do not fit this simulation: {difference}')
        self.control_hz = float(self.backend.control_hz)
        self.hz = torch.tensor(self.control_hz, dtype=torch.float64, device=self.device)  # a scalar divides by x 1/hz
        # -- action: joint_target waypoints of action.robot through the control stack (base.contracts.robots.control):
        # its arm joints (absolute | delta | ee_delta) and its gripper joints (delta with a delta arm, else absolute over
        # their range), one method
        action = spec['action']  # checked by base.contracts.agent.policy (caps, defaults); refuse what is not implemented here
        if action['action_space'] != 'joint':
            raise ValueError("training actions require action_space 'joint'")
        self.joint_mode = action.get('arm', action['joint'])['mode']
        unsupported = [k for k in ('gripper.range', 'wait_steps') if _get(action, k) != _get(POLICY_DEFAULTS, k)] + ['lidars'] * bool(action.get('lidars'))
        unsupported += [f'eef.{k}' for k, v in action['eef'].items() if k != 'tcp' and v != POLICY_DEFAULTS['eef'][k]]
        if unsupported:
            raise ValueError(f'action fields not implemented for training: {unsupported} (leave them at their defaults)')
        robot = action['robot']
        act = self.backend.actuation(robot, action['eef']['tcp'], policy_speed_fraction(action))
        self.robot, self.binding = robot, act.binding
        grip = action['gripper']['actuators']
        grip = list(act.gripper) if grip == 'from-robot' else list(grip)
        from ars.world.physics.control.actions import joint_step, range_reference
        self.setpoints = setpoints = act.setpoints
        channels = list(setpoints.names)
        if missing := [a for a in [*act.arm, *grip] if a not in channels]:
            raise ValueError(f'action.robot {robot!r}: actuators {missing} are not driven by the control stack')
        self.arm_ch = torch.tensor([channels.index(a) for a in act.arm], device=self.device)
        self.grip_ch = torch.tensor([channels.index(a) for a in grip], dtype=torch.long, device=self.device)
        self.arm = torch.tensor([act.actuators[a] for a in act.arm], device=self.device)
        self.grip = torch.tensor([act.actuators[a] for a in grip], dtype=torch.long, device=self.device)
        # recorded ramps of dynamic rows (ResetSet.control_state): reset-set channel -> setpoint channel, by name, for
        # the arm channels. The gripper keeps the held restored input: its recorded command is one jump the stack ramps
        # over many periods, while its action is one bounded step of a waypoint chain, so a restored
        # far goal would not be the waypoint that chain continues from.
        self.control = None
        if reset_set.control_state is not None:
            arm = [channels[i] for i in self.arm_ch.tolist()]
            pairs = [(i, channels.index(n)) for i, n in enumerate(reset_set.control_channels) if n in arm]
            if not pairs:
                raise ValueError(f'reset set control channels {reset_set.control_channels} name none of the arm channels {arm}')
            source, own = (torch.tensor(p, device=self.device) for p in zip(*pairs))
            self.control = reset_set.control_state[:, source], own
        span = lambda names: torch.tensor([act.ranges[a] for a in names], dtype=torch.float32, device=self.device)
        self.arm_range, self.grip_range = span(act.arm), span(grip) if grip else None
        if grip:
            self.grip_ref, self.grip_half = range_reference(self.grip_range[:, 0], self.grip_range[:, 1])
        self.substeps = int(act.substeps)
        speed = torch.tensor(setpoints.speed_limits, dtype=torch.float32, device=self.device)
        self.joint_step = joint_step(speed[self.arm_ch], self.decimation / self.control_hz).to(self.device)
        # delta mode: the gripper is a joint_target delta like the arm, |a| <= 1 = its speed limit
        self.grip_step = joint_step(speed[self.grip_ch], self.decimation / self.control_hz).to(self.device)
        self.arm_coords = torch.tensor([act.coordinates[j] for j in act.joints], device=self.device)
        scale = action['joint'].get('scale')
        if scale is not None and len(scale) != len(self.arm):
            raise ValueError('joint.scale must have one value per arm joint')
        self.scale = ((self.arm_range[:, 1] - self.arm_range[:, 0]) * action['joint'].get('range_fraction', DEFAULT_JOINT['range_fraction'])
                      if scale is None else torch.tensor(scale, dtype=torch.float32, device=self.device))
        self.arm_actions = 6 if self.joint_mode == 'ee_delta' else len(act.arm)
        self.num_actions = self.arm_actions + (1 if grip else 0)
        self.ee_delta = None
        if self.joint_mode == 'ee_delta':
            from ars.world.physics.control.ik import DifferentialIK
            if e is None:
                raise ValueError('arm mode ee_delta needs a backend with an ARS world execution')
            self.ee_delta = DifferentialIK(e, act.binding, act.tcp, self.device)
            self.ee_scale = torch.tensor(action['arm']['scale'], dtype=torch.float32, device=self.device)
            self.ee_clip = action['arm'].get('clip', True)
        self.coords = torch.tensor(sorted(act.coordinates.values()), device=self.device)
        self.dofs = torch.tensor(sorted(act.dofs.values()), device=self.device)
        robot_dof = torch.zeros(layout.dofs, dtype=torch.bool, device=self.device)
        robot_dof[self.dofs] = True
        self._qd_bound = torch.where(robot_dof, DIVERGED_ROBOT_QD, DIVERGED_OBJECT_QD).float()
        # -- reward (the goal is the backend's: self.program)
        self.sgs = spec['reward']['kind'] == 'sgs'   # SGS Eq. 5: no potential, raw actions, workspace exit = failure
        self.progress_enabled = not self.sgs and spec['reward']['terms'].get('progress', 0.) > 0
        free_info = act.free_bodies
        free = {b for b in free_info if b < layout.bodies}
        self.free_bodies = sorted(free)
        arm_dofs, limits = [act.dofs[j] for j in act.joints], act.velocity_limits
        objects = tuple(b for b in self.program.subjects if b in free - act.robot_bodies)
        self.velocity_limits = {j: (limits[d] if limits[d] != float('inf') else None) for j, d in zip(act.joints, arm_dofs)}
        self.reward = Reward(spec['reward'], RewardInputs(
            tcp_body=int(act.tcp_body), tcp_local=tuple(act.tcp_local[:3]), reach_bodies=objects,
            dofs=tuple(arm_dofs), velocity_limit=tuple(limits[d] for d in arm_dofs),
            reach_local=tuple(tuple(free_info[b]['com']) for b in objects)), self.device)
        # Workspace of the goal objects (kind 'sgs': abnormal when one leaves it; 'terms': counted only): declared, or
        # their extent over the reset set padded by workspace_margin_m.
        self.objects = torch.tensor(objects, dtype=torch.long, device=self.device)
        box, margin = spec['reward']['abnormal']['workspace'], spec['reward']['abnormal']['workspace_margin_m']
        if box is not None:
            self.workspace = [list(box['min']), list(box['max'])]
        elif objects:
            spots = reset_set.columns['body_q'][:, self.objects, :3].reshape(-1, 3)
            self.workspace = [(spots.min(0).values - margin).tolist(), (spots.max(0).values + margin).tolist()]
        else:
            self.workspace = None
        self._box = None if self.workspace is None else torch.tensor(self.workspace, dtype=torch.float32, device=self.device)
        local = act.tcp_local[3:7]  # the TCP site's rotation in its body (identity: the body's own)
        self.tcp_quat = None if list(local) == [0., 0., 0., 1.] else torch.tensor(local, dtype=torch.float32, device=self.device)
        self.subjects = torch.tensor(self.program.subjects, dtype=torch.long, device=self.device)
        # -- observation fields, checked against the tier tags of the rl-task
        observation = spec['observation']
        self.field_tags = {**FIELD_TAGS, **{name: tag for name, (tag, _) in self.backend_fields.items()}}
        for side, allowed in (('actor', set(observation['actor']['tags']) | set(observation['actor']['privileged'])),
                              ('critic', set(observation['critic']['tags']))):
            for field in observation[side]['fields']:
                tag = self.field_tags.get(field)
                if field.startswith('camera.'):
                    tag = 'world' if field.endswith('.depth_ideal') else IMAGE_TAG
                if tag is None:
                    raise ValueError(f'observation.{side}: unknown field {field!r} (known: {sorted(self.field_tags)}, camera.<id>.<kind>)')
                if tag not in allowed:
                    raise ValueError(f'observation.{side}: {field} is tagged {tag!r}, not allowed for this side')
            if observation[side]['history'] != 1:
                raise ValueError('observation history > 1 is not implemented yet')
        flat = lambda fields: [f for f in fields if not f.startswith('camera.')]
        self.actor_fields, self.critic_fields = flat(observation['actor']['fields']), flat(observation['critic']['fields'])
        self.image_fields = list(dict.fromkeys(f for side in ('actor', 'critic') for f in observation[side]['fields']
                                               if f.startswith('camera.')))
        actor_cameras = sorted(camera_fields(observation['actor']['fields']))
        if action['cameras'] != _get(POLICY_DEFAULTS, 'cameras') and sorted(action['cameras']) != actor_cameras:
            raise ValueError(f'action.cameras {action["cameras"]} must be the cameras the actor reads: {actor_cameras}')
        self.cameras = None
        if self.image_fields:
            if e is None:
                raise ValueError('camera observation fields need a backend with an ARS world execution')
            from ars.app.learning.cameras import CameraObservations
            self.cameras = CameraObservations(e, observation.get('cameras', []), self.image_fields,
                                              (spec.get('randomization') or {}).get('render'), seed=seed, device=self.device)
        self.images = {}
        self.cfg = dict(rl_task={**rl, 'task': {k: v for k, v in spec.items() if k != 'definition'}}, worlds=self.num_envs, seed=seed)
        # -- per-world device state
        W, dev = self.num_envs, self.device
        # Fixed-body pose randomisation (init_state.fixed_body_pose): per-world root frames, drawn at every reset.
        self.fixed_pose = None
        if rl['init_state'].get('fixed_body_pose'):
            if e is None:
                raise ValueError('init_state.fixed_body_pose needs a backend with an ARS world execution')
            from ars.app.learning.init_state.root_pose import FixedBodyPose
            self.fixed_pose = FixedBodyPose(rl['init_state']['fixed_body_pose'], e, seed=seed, device=dev,
                                            provenance=[r['provenance'] for r in reset_set.manifest['index']])
            self.robot_base = next(body for label, (body, *_) in e.root_bodies().items() if label.startswith(robot + '/'))
        if 'fixed_body.pose' in set(self.actor_fields) | set(self.critic_fields) and self.fixed_pose is None:
            raise ValueError('observation field fixed_body.pose needs init_state.fixed_body_pose')
        self.sampler = ResetSampler(rl['init_state']['sampler'], reset_set.families, seed=seed, device=dev,
                                    provenance=[r['provenance'] for r in reset_set.manifest['index']])
        self.state_of = torch.zeros(W, dtype=torch.long, device=dev)
        self.family_of = torch.zeros(W, dtype=torch.long, device=dev)
        self.episode_return = torch.zeros(W, dtype=torch.float64, device=dev)
        self.prev_action = torch.zeros((W, self.num_actions), dtype=torch.float32, device=dev)
        self._raw_action, self.prev_raw_action = (torch.zeros_like(self.prev_action) for _ in range(2))   # as output (unclamped)
        self.q_ref = torch.zeros((W, len(self.arm)), dtype=torch.float32, device=dev)
        self.previous_error = torch.zeros(W, dtype=torch.float64, device=dev)
        self.steps = torch.zeros(W, dtype=torch.long, device=dev)
        # Episode time limit in control steps per reset row and per world (the row it started from):
        # ceil(1.5 x the expert's policy steps left to success) + 100, capped by the horizon (init_state.time_limit). A task may still lower row_limit in place before training.
        self.row_limit = row_limits(reset_set.manifest, decimation=self.decimation, control_hz=self.control_hz,
                                    horizon=self.horizon, device=dev)
        self.limit = torch.full((W,), self.horizon, dtype=torch.long, device=dev)
        self.episode_length_buf = torch.zeros(W, dtype=torch.long, device=dev)
        self.episode_depth = torch.zeros(W, dtype=torch.float32, device=dev)
        self.last_fault = torch.full((W,), -10 ** 9, dtype=torch.long, device=dev)
        self.audit_steps = round(AUDIT_WINDOW_S * self.control_hz)
        # Graph inputs written before each replay: the clamped action, per-world fault bits, health (depth, robot contact).
        self._action = torch.zeros((W, self.num_actions), dtype=torch.float32, device=dev)
        self._faults = torch.zeros(W, dtype=torch.int32, device=dev)
        self.truncate_overflow = spec['reward'].get('fault') == 'truncate'
        self._overflow = torch.zeros_like(self._faults)
        # MuJoCo-Warp buffer use (_count_capacity): overflowed world-steps (rows, contacts, other, all world-steps) and
        # peaks (rows of one world, contacts of one world, mean contacts); capacity = the allocated per-world values.
        self._capacity_counts = torch.zeros(4, dtype=torch.long, device=dev)
        self._capacity_peaks = torch.zeros(3, dtype=torch.float32, device=dev)
        # constraint rows per world after the step (MuJoCo-Warp nefc, a view; zeros on other backends)
        self._nefc = torch.zeros(W, dtype=torch.int32, device=dev)
        self.capacity = dict(njmax=None, nconmax=None, njmax_bound=None, nconmax_bound=None)
        capacity = self.backend.capacity()
        if capacity is not None:
            self._nefc = capacity['rows']
            self.capacity = {k: capacity[k] for k in self.capacity}
        self._signals = torch.zeros((W, 4), dtype=torch.float32, device=dev)
        # Optional deferred success check of the backend (a tie's hold test on a twin): candidates(view) (graph) and
        # confirm(worlds) (eager, every confirm_every policy steps, at most confirm_slots worlds chosen by ConfirmQueue).
        # Then the goal counts only in worlds whose check passed on this step (_confirm, _post).
        hooks = [getattr(self.backend, name, None) for name in ('candidates', 'confirm')]
        if (hooks[0] is None) != (hooks[1] is None):
            raise ValueError('a backend success check needs both candidates(view) and confirm(worlds)')
        self.confirm_queue = None
        if hooks[0] is not None:
            self._candidates, self._confirm_check = hooks
            self.confirm_queue = ConfirmQueue(W, self.backend.confirm_slots, self.backend.confirm_every, dev)
            self._confirmed = torch.zeros(W, dtype=torch.bool, device=dev)
            self._policy_steps = 0
        self.diverged = torch.zeros(W, dtype=torch.bool, device=dev)
        # The per-step reward/obs blocks replay as CUDA graphs (one launch instead of ~150) after EAGER_STEPS eager
        # calls; a graph is keyed by the state buffer address, since the execution may swap its two state buffers.
        self._graphs, self._calls = {}, {}
        self.graphs = use_cuda_graph and self.device.type == 'cuda'
        self._clear_stats()
        # Training randomisation (task.randomization): model parameters per world now, sensor and timing errors per step.
        self.randomization = None
        model_randomization = {k: v for k, v in (spec.get('randomization') or {}).items() if k != 'render'}   # render: self.cameras
        if model_randomization:
            if e is None:
                raise ValueError('task.randomization (model) needs a backend with an ARS world execution')
            from ars.app.learning.randomization import Randomization
            self.randomization = Randomization(model_randomization, self, seed=seed)
        # init_state.exclude_start_success: rows whose goal holds at the start are never drawn (no free success)
        self.start_success = None
        if rl['init_state'].get('exclude_start_success') is not None:
            self.start_success = start_success(self.backend, reset_set, self._extra_columns,
                                               rl['init_state']['exclude_start_success'], self.decimation, self.hz)
            self.sampler.exclude(self.start_success)
        self._reset(torch.arange(W, device=dev))
        view = self.backend.view()
        errors, tcp_position = self.program.errors(view['body_q'], view['joint_q'], view['joint_qd']), self.reward.tcp(view['body_q'])
        starts = np.cumsum([0] + [self._field(f, view, errors, tcp_position).shape[1] for f in self.actor_fields])
        self.actor_slices = {f: slice(int(starts[i]), int(starts[i + 1])) for i, f in enumerate(self.actor_fields)}
        self.obs, self.critic_obs = self._outputs(self._observe(view))
        self.num_obs, self.num_privileged_obs = self.obs.shape[1], self.critic_obs.shape[1]
        self._capture(0)
        self.statistics = Statistics(self, spec['statistics']) if spec.get('statistics') is not None else None

    # ------------------------------------------------------------------ resets
    def _reset(self, worlds):
        states = self.sampler.sample(len(worlds))
        initial = {column: values[states] for column, values in self.reset_set.columns.items()}
        if self.fixed_pose is not None:
            own = self.reset_set.fixed_body_offset
            initial = self.fixed_pose.reset(worlds, initial, states, None if own is None else own[states])
        initial.update({c: self.reset_set.extra[c][states] for c in self._extra_columns})
        self.backend.write_rows(initial, worlds=worlds)  # the control stack now holds the reset inputs
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[worlds] = True
        rows = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        rows[worlds] = states
        resumed = self._resume_ramps(mask, rows)
        if self.confirm_queue is not None:
            self.confirm_queue.reset(mask)
        self.state_of[worlds] = states
        self.limit[worlds] = self.row_limit[states]
        self.family_of[worlds] = self.sampler.family[states]
        for buffer in (self.prev_action, self.prev_raw_action, self.steps, self.episode_length_buf, self.episode_depth, self.episode_return):
            buffer[worlds] = 0
        self.last_fault[worlds] = -10 ** 9
        self.backend.reset_goal(worlds)
        view = self.backend.view()
        reference = self._reference(view['joint_q'][worlds][:, self.arm_coords], initial, states)
        if resumed is not None:
            reference = torch.where(resumed[worlds][:, None], self.setpoints.target[worlds][:, self.arm_ch], reference)
        self.q_ref[worlds] = reference
        self._hold_reference(mask, 'ctrl' in initial)
        if self.progress_enabled:
            self.previous_error[worlds] = self.backend.potential(view)[worlds]
        if self.randomization is not None or self.cameras is not None:
            if self.randomization is not None:
                self.randomization.reset_where(mask)
            if self.cameras is not None:
                self.cameras.reset_where(mask, view['body_q'])

    def _hold_reference(self, mask, restored_ctrl):
        """After a reset of the masked worlds (the stack holds the reset inputs): absolute and ee_delta arms take q_ref
        as joint_target, so the hold action (arm prev_action 0) keeps it. Rows that restore ctrl keep that ctrl bitwise
        and ramp from it to q_ref (a dynamic row's q_ref is its stored command: no motion; a rest row's the measured
        joints); without a ctrl column the arm holds q_ref at once instead of the scene's initial inputs.
        prev_action's gripper entry is the held gripper input as an action (delta mode: 0, the hold action)."""
        if self.joint_mode in ('absolute', 'ee_delta'):
            rows = self.setpoints.target.clone()
            rows[:, self.arm_ch] = torch.where(mask[:, None], self.q_ref, rows[:, self.arm_ch])
            (self.setpoints.set if restored_ctrl else self.setpoints.hold)(rows, mask=mask)
        if len(self.grip) and self.joint_mode != 'delta':
            grip = self.setpoints.target[:, self.grip_ch]
            action = ((grip - self.grip_ref) / self.grip_half).mean(-1).clamp(-1., 1.)
            self.prev_action[:, self.arm_actions] = torch.where(mask, action, self.prev_action[:, self.arm_actions])

    def _resume_ramps(self, mask, states):
        """Masked worlds reset to a dynamic row with a recorded setpoint ramp (ResetSet.control_state; states: the row
        of every world) continue that ramp instead of holding their ctrl: start, goal, step, steps and follower velocity
        as recorded, shifted by (restored setpoint - recorded setpoint) so the setpoint stays the restored ctrl. Their
        action reference becomes the recorded waypoint (the command the expert was moving to), which the hold action
        keeps. Returns the (W,) worlds resumed, or None when the set has no ramps."""
        if self.control is None:
            return None
        state, own = self.control
        recorded = state[states]
        resumed = mask & self.reset_set.dynamic[states] & torch.isfinite(recorded).flatten(1).all(1)
        recorded = torch.nan_to_num(recorded)
        shift = self.setpoints.setpoint[:, own] - recorded[..., 4]
        shape = (self.num_envs, self.setpoints.channels)
        def full(values, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=self.device).index_copy_(1, own, values.to(dtype))
        entries = full(resumed[:, None].expand(-1, len(own)), torch.bool)
        self.setpoints.resume_where(entries, full(recorded[..., 0] + shift), full(recorded[..., 1] + shift),
                                    full(recorded[..., 2].round(), torch.int32), full(recorded[..., 3].round(), torch.int32),
                                    full(recorded[..., 5]))
        return resumed

    def _reference(self, measured, initial, states):
        """action.reference (q_ref) of reset rows: the measured arm joints of a rest row, the restored arm command of a
        dynamic row (the command in effect, which the hold action, arm prev_action 0, then keeps)."""
        if 'ctrl' not in initial:
            return measured
        return torch.where(self.reset_set.dynamic[states][:, None], initial['ctrl'][:, self.arm], measured)

    def _reset_where(self, mask):
        states = self.sampler.sample_where(mask)
        initial = {column: values[states] for column, values in self.reset_set.columns.items()}
        if self.fixed_pose is not None:
            own = self.reset_set.fixed_body_offset
            initial = self.fixed_pose.reset_where(mask, initial, states, None if own is None else own[states])
        initial.update({c: self.reset_set.extra[c][states] for c in self._extra_columns})
        self.backend.write_rows(initial, mask=mask)
        resumed = self._resume_ramps(mask, states)
        self.state_of.copy_(torch.where(mask, states, self.state_of))
        self.limit.copy_(torch.where(mask, self.row_limit[states], self.limit))
        self.family_of.copy_(torch.where(mask, self.sampler.family[states], self.family_of))
        for buffer in (self.prev_action, self.prev_raw_action, self.steps, self.episode_length_buf, self.episode_depth, self.episode_return):
            buffer.masked_fill_(mask.view(-1, *([1] * (buffer.dim() - 1))), 0)
        self.last_fault.masked_fill_(mask, -10 ** 9)
        if self.confirm_queue is not None:
            self.confirm_queue.reset(mask)
        self.backend.reset_goal(mask)
        view = self.backend.view()
        reference = self._reference(view['joint_q'][:, self.arm_coords], initial, states)
        if resumed is not None:
            reference = torch.where(resumed[:, None], self.setpoints.target[:, self.arm_ch], reference)
        self.q_ref.copy_(torch.where(mask[:, None], reference, self.q_ref))
        self._hold_reference(mask, 'ctrl' in initial)
        if self.progress_enabled:
            error = self.backend.potential(view)
            self.previous_error.copy_(torch.where(mask, error, self.previous_error))
        if self.randomization is not None:
            self.randomization.reset_where(mask)
        if self.cameras is not None:
            self.cameras.reset_where(mask, view['body_q'])

    # ------------------------------------------------------------------ observations
    def _field(self, name, view, errors, tcp):
        if name == 'joints.q':
            return view['joint_q'][:, self.coords]
        if name == 'joints.qd':
            return view['joint_qd'][:, self.dofs]
        if name == 'tcp.pose':
            quat = view['body_q'][:, self.reward.inputs.tcp_body, 3:7]
            return torch.cat((tcp, quat if self.tcp_quat is None else quat_mul(quat, self.tcp_quat.expand(len(quat), 4))), 1)
        if name == 'action.reference':
            return self.q_ref
        if name == 'prev_action':
            return self.prev_action
        if name == 'goal.subjects':
            return view['body_q'][:, self.subjects].flatten(1)
        if name == 'goal.error':
            return errors
        if name == 'fixed_body.pose':
            return self.fixed_pose.pose_in(view['body_q'], self.robot_base)
        if name in self.backend_fields:
            return self.backend_fields[name][1](view)
        return self.program.centre

    def _observe(self, view):
        errors = self.program.errors(view['body_q'], view['joint_q'], view['joint_qd'])
        tcp = self.reward.tcp(view['body_q'])
        def side(fields):
            if not fields:
                return torch.zeros((self.num_envs, 0), device=self.device)
            values = torch.cat([self._field(f, view, errors, tcp).float() for f in fields], 1)
            return torch.nan_to_num(values, nan=0., posinf=0., neginf=0.)

        actor = side(self.actor_fields)
        return actor, actor if self.critic_fields == self.actor_fields else side(self.critic_fields)

    def _outputs(self, observed):
        """Clones of (actor, critic) observations; the actor's carry the randomised sensor errors."""
        actor, critic = (x.clone() for x in observed)
        return (actor if self.randomization is None else self.randomization.corrupt(actor)), critic

    def _run(self, name, block, view):
        """``block(view)`` eagerly for the first EAGER_STEPS calls, then as a captured CUDA graph (same outputs, in
        place). Everything the block mutates is updated in place, so a replay continues the eager state exactly."""
        if not self.graphs:
            return block(view)
        key = (name, view['body_q'].data_ptr())
        if key not in self._graphs:
            self._calls[name] = self._calls.get(name, 0) + 1
            if self._calls[name] <= EAGER_STEPS:
                return block(view)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = block(view)
            self._graphs[key] = graph, outputs
        graph, outputs = self._graphs[key]
        graph.replay()
        return outputs

    # ------------------------------------------------------------------ VecEnv surface
    def observe(self, fields):
        """Observation fields (FIELD_TAGS names and the backend's own) of the current state as one (W, n) tensor, outside
        the actor/critic layout: students, probes and auxiliary targets read the fields they are allowed to use."""
        unknown = set(fields) - set(self.field_tags)
        if unknown:
            raise ValueError(f'unknown observation fields {sorted(unknown)}')
        view = self.backend.view()
        errors = self.program.errors(view['body_q'], view['joint_q'], view['joint_qd'])
        tcp = self.reward.tcp(view['body_q'])
        values = torch.cat([self._field(f, view, errors, tcp).float() for f in fields], 1)
        return torch.nan_to_num(values, nan=0., posinf=0., neginf=0.)

    def get_observations(self):
        return self.obs, {'observations': {'critic': self.critic_obs, **self.images}}

    def _capture(self, steps):
        """Camera images of the current state (outside the CUDA graphs: the renderer launches its own kernels)."""
        if self.cameras is not None:
            self.images = self.cameras.capture(steps, steps * self.decimation / self.control_hz)

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        self.obs, self.critic_obs = self._outputs(self._observe(self.backend.view()))
        self._capture(0)
        return self.get_observations()

    def _post(self, view):
        """Goal, exploit audit, reward, done flags and statistics of the step just taken (graph body)."""
        faults, signals = self._faults, self._signals
        a, previous = (self._raw_action, self.prev_raw_action) if self.sgs else (self._action, self.prev_action)
        nonfinite = signals[:, 2] > 0
        for key in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
            nonfinite |= ~torch.isfinite(view[key]).flatten(1).all(1)
        diverged = (view['joint_qd'].abs() > self._qd_bound).any(1) | (
            torch.linalg.vector_norm(view['body_qd'][..., :3], dim=-1) > DIVERGED_BODY_V).any(1)
        self.diverged.copy_(diverged | nonfinite)
        nonfinite = nonfinite | diverged   # ends abnormal (abnormal_nonfinite counts both)
        goal = self.backend.goal(view, self.steps.double() / self.hz)  # exact, as the host
        # Exploit audit: a goal reached within AUDIT_WINDOW_S of a world fault or of a free-body contact deeper than the
        # playtest ceiling does not count as success; it is counted (exploit_steps) instead.
        torch.maximum(self.episode_depth, signals[:, 0], out=self.episode_depth)
        self.last_fault.copy_(torch.where((signals[:, 0] > PEN_M) | (faults != 0), self.steps, self.last_fault))
        clean = (self.steps - self.last_fault > self.audit_steps) & ~nonfinite
        reached = goal.success if self.confirm_queue is None else goal.success & self._confirmed
        success = reached & clean
        deep = signals[:, 0] > PEN_M
        outside = torch.zeros_like(deep) if self._box is None else (
            (view['body_q'][:, self.objects, :3] < self._box[0]) | (view['body_q'][:, self.objects, :3] > self._box[1])).flatten(1).any(1)
        error = None
        if self.progress_enabled:
            error = self.backend.potential(view)
        overflow = (faults & FAULT_OVERFLOW) != 0
        failed = deep | nonfinite | outside if self.sgs else deep | nonfinite
        if self._extra_faults is not None:
            failed = failed | self._extra_faults(view)
        reward, abnormal, terms = self.reward(goal=goal, success=success, body_q=view['body_q'],
                                              joint_qd=view['joint_qd'], action=a, prev_action=previous,
                                              faults=faults & ~FAULT_OVERFLOW if self.truncate_overflow else faults, failed=failed,
                                              previous_error=self.previous_error if self.progress_enabled else None,
                                              error=error, gamma=self.gamma, active=self.steps > 0,
                                              terminate_on_success=self.task.terminate_on_success)
        success = success & ~abnormal   # SGS: an abnormal step is never a success (as inside the reward)
        if self.progress_enabled:
            self.previous_error.copy_(error)
        terminated = abnormal | success if self.task.terminate_on_success else abnormal
        truncated = self.steps >= self.limit
        if self.truncate_overflow:
            truncated |= overflow & ~abnormal
        done = terminated | truncated
        time_outs = truncated & ~terminated
        truncated_overflow = done & overflow & ~abnormal
        self.bit_episodes.add_(((self._overflow[:, None] & self._bit_masks) != 0).logical_and(done[:, None]).sum(0))
        self.cap_steps.add_(signals[:, 3].sum(dtype=torch.long))
        ended = done & success
        self.episode_return.add_(reward)
        self.state_totals.index_add_(0, self.state_of, torch.stack((done, ended), 1).long())
        self.family_totals.index_add_(0, self.family_of, torch.stack((
            done, ended, done & deep, done & outside, time_outs, nonfinite,
            self.episode_return * done, self.steps * ended / self.control_hz, truncated_overflow), 1).double())
        self.totals[1:].add_(torch.cat((torch.stack((done, ended, reached & ~clean, done & abnormal, time_outs,
                                                     ended & (signals[:, 1] > 0), ended & (self.episode_depth > PEN_M),
                                                     done & deep, done & outside, nonfinite, truncated_overflow),
                                                    1).sum(0, dtype=torch.float64),
                                        (self.episode_length_buf * done).sum(dtype=torch.float64)[None],
                                        terms.sum(0, dtype=torch.float64))))
        self.metrics.add_(torch.stack((-terms[:, self.reward.terms.index('joint_vel')].sum(dtype=torch.float64) / len(self.reward.dofs),
                                      (self.steps * ended).sum() / self.control_hz)).double())
        self.totals[0] += 1
        return dict(reward=reward, done=done, time_outs=time_outs, success=success)

    def _confirm(self, view):
        """The backend's success check, eager, on every confirm_every-th policy step (before _post): the candidates of
        this state join the ConfirmQueue, which picks up to confirm_slots of them (ending ones first, then the least
        recently tested); worlds whose check passes have their goal counted by _post on this step (success, reward,
        sampler record), the others stay queued. Returns whether a check ran (it syncs with the host)."""
        queue = self.confirm_queue
        self._policy_steps += 1
        if self._policy_steps % queue.check_every:
            return False
        queue.update(self._run('candidates', self._candidates, view), self._policy_steps)
        worlds = queue.pick(-(-(self.limit - self.steps) // self.decimation))   # policy steps before each time-out
        if len(worlds):
            passed = torch.as_tensor(self._confirm_check(worlds), device=self.device).to(torch.bool)
            queue.tested_at(worlds, self._policy_steps)
            self._confirmed[worlds[passed]] = True
        return True

    def _joint_target(self, raw, previous):
        """joint_target waypoints (W, channels) of a policy action (base.contracts.robots.control ACTION_MODES): linear,
        clamped actions; relative ones build on the previous commanded waypoint, never on measured joints."""
        from ars.world.physics.control.actions import to_joint_target
        target = previous.clone()
        n = self.arm_actions
        arm = previous[:, self.arm_ch]
        if self.joint_mode == 'ee_delta':
            a = raw[:, :6].clamp(-1., 1.) if self.ee_clip else raw[:, :6]
            delta = self.ee_delta.base_delta(a * self.ee_scale)
            change = self.ee_delta.step(self.backend.view()['joint_q'], arm, delta) - arm
            target[:, self.arm_ch] = arm + change.clamp(-self.joint_step, self.joint_step)
        elif self.joint_mode == 'absolute':
            target[:, self.arm_ch] = to_joint_target('absolute', raw[:, :n], reference=self.q_ref, scale=self.scale)
        else:
            target[:, self.arm_ch] = to_joint_target('delta', raw[:, :n], previous=arm, scale=self.joint_step)
        if len(self.grip):  # one gripper command for all its joints: a delta in delta mode, else absolute over the range
            g = raw[:, n:n + 1].expand(-1, len(self.grip))
            if self.joint_mode == 'delta':
                target[:, self.grip_ch] = to_joint_target('delta', g, previous=previous[:, self.grip_ch], scale=self.grip_step)
            else:
                target[:, self.grip_ch] = to_joint_target('absolute', g, reference=self.grip_ref, scale=self.grip_half)
        return target

    def step(self, actions):
        b = self.backend
        raw = actions.detach().to(self.device, torch.float32)
        a = raw.clamp(-1., 1.)
        targets = self._joint_target(raw, self.setpoints.target)
        delay = None if self.randomization is None else self.randomization.before_step()
        # The interpolation ramps to the projected waypoints over the policy period (after the action delay).
        self.setpoints.set(targets, steps=self.decimation * self.substeps, delay=delay)
        b.step(self.decimation)
        self.steps += self.decimation
        self.episode_length_buf += 1
        self._action.copy_(a)
        self._raw_action.copy_(raw)
        health = b.health()
        self._overflow.copy_(health['overflow_bits'])
        self._signals[:, 3].copy_(health['solver_iterations'] >= health['solver_iterations_cap'])
        self._faults.copy_(health['faults'])
        self._signals[:, 0].copy_(health['max_contact_depth'])
        self._count_capacity(health)
        self._signals[:, 1].copy_(health['robot_contact'])
        self._signals[:, 2].copy_(health['nonfinite'])
        checked = self.confirm_queue is not None and self._confirm(b.view())
        if self.statistics is not None:   # task.statistics (tasks.goal.statistics)
            self.statistics.post(b.view())
        out = self._run('post', self._post, b.view())
        if checked:
            self._confirmed.zero_()
        self.prev_action.copy_(a)
        self.prev_raw_action.copy_(raw)
        done = out['done']
        # the critic observation of the state each episode ended in, before its reset (timeout bootstrap, ppo.guard)
        final = self._run('obs', self._observe, b.view())[1].clone()
        self.sampler.record_where(done, self.state_of, out['success'])
        self._reset_where(done)
        # Clones: the graph overwrites its outputs on the next replay, rsl_rl may keep the previous observation.
        self.obs, self.critic_obs = self._outputs(self._run('obs', self._observe, b.view()))
        self._capture(1)
        extras = {'time_outs': out['time_outs'].clone(), 'success': out['success'].clone(),
                  'diverged': self.diverged.clone(), 'final_observations': {'critic': final},
                  'observations': {'critic': self.critic_obs, **self.images}}
        reward = out['reward'].clone() if self.statistics is None else self.statistics.step(out['reward'].clone(), done, extras)
        return self.obs, reward, out['done'].clone(), extras

    # ------------------------------------------------------------------ capacity
    def _count_capacity(self, health):
        """MuJoCo-Warp buffer use of this step (device only): world-steps that overflowed constraint rows, the contact
        pool or another buffer, the largest per-world row and contact counts and the largest batch-mean contact count
        (read by ars.app.learning.ppo.capacity through pop_capacity)."""
        bits = health['overflow_bits']
        rows = (bits & CAPACITY_ROW_BITS) != 0
        contacts = (bits & CAPACITY_CONTACT_BITS) != 0
        other = (bits != 0) & ~rows & ~contacts
        self._capacity_counts[:3].add_(torch.stack((rows.sum(), contacts.sum(), other.sum())))
        self._capacity_counts[3] += self.num_envs
        c = health['contact_count'].float()
        torch.maximum(self._capacity_peaks, torch.stack((self._nefc.float().amax(), c.amax(), c.mean())),
                      out=self._capacity_peaks)

    def pop_capacity(self):
        """Host totals of _count_capacity since the last call (one host copy), then zeroed: overflowed world-steps by
        buffer kind, world-steps, peak rows / contacts of one world, peak mean contacts, and the allocated per-world
        row capacity and contact pool share (``capacity``)."""
        counts, peaks = self._capacity_counts.tolist(), self._capacity_peaks.tolist()
        self._capacity_counts.zero_()
        self._capacity_peaks.zero_()
        return dict(row_overflow_steps=counts[0], contact_overflow_steps=counts[1], other_overflow_steps=counts[2],
                    world_steps=counts[3], max_world_rows=peaks[0], max_world_contacts=peaks[1], max_mean_contacts=peaks[2],
                    **self.capacity)

    # ------------------------------------------------------------------ statistics
    STATS = ('steps', 'episodes', 'successes', 'exploit_steps', 'abnormal', 'timeouts', 'success_with_robot_contact',
             'success_after_deep_contact', 'abnormal_deep_contact', 'abnormal_workspace', 'abnormal_nonfinite', 'truncated_overflow', 'length')

    def _clear_stats(self):
        if getattr(self, 'totals', None) is None:
            self.totals = torch.zeros(len(self.STATS) + len(self.reward.terms), dtype=torch.float64, device=self.device)
            self._bit_masks = 1 << torch.arange(10, device=self.device)
            self.bit_episodes = torch.zeros_like(self._bit_masks)
            self.cap_steps = torch.zeros((), dtype=torch.long, device=self.device)
            self.metrics = torch.zeros(2, dtype=torch.float64, device=self.device)
            self.family_totals = torch.zeros((len(self.sampler.family_names), 9), dtype=torch.float64, device=self.device)
            self.state_totals = torch.zeros((self.sampler.count, 2), dtype=torch.long, device=self.device)
            self.last_draws = torch.zeros_like(self.sampler.draws)
        self.state_totals.zero_()
        self.bit_episodes.zero_()
        self.cap_steps.zero_()
        self.metrics.zero_()
        self.family_totals.zero_()
        self.totals.zero_()  # in place: the graph accumulates into this tensor

    def pop_stats(self):
        """Host summary of the episodes that ended since the last call (one iteration of the trainer)."""
        values = self.totals.tolist()
        velocity_square, success_time = self.metrics.tolist()
        bit_episodes = dict(enumerate(self.bit_episodes.tolist()))
        cap_steps = self.cap_steps.item()
        family_values = self.family_totals.tolist()
        curves = self.sampler.curves(self.state_totals, self.sampler.draws - self.last_draws)
        self.last_draws.copy_(self.sampler.draws)
        self._clear_stats()
        families = {}
        for name, (count, successes, deep, workspace, timeouts, nonfinite, returns, seconds, truncated_overflow) in zip(self.sampler.family_names, family_values):
            episodes = max(count, 1.)
            families[name] = dict(truncated_overflow=int(truncated_overflow), episodes=int(count), success_rate=successes / episodes,
                                  abnormal_deep_contact=int(deep), abnormal_workspace=int(workspace), abnormal_nonfinite=int(nonfinite),
                                  timeout_rate=timeouts / episodes, mean_return=returns / count if count else None,
                                  mean_time_to_success_s=seconds / successes if successes else None)
        t = dict(zip(self.STATS, values))
        episodes = max(t['episodes'], 1.)
        per_step = max(t['steps'] * self.num_envs, 1.)
        return dict(episodes=int(t['episodes']), success_rate=t['successes'] / episodes, families=families, **curves,
                    episode_length=t['length'] / episodes, abnormal_rate=t['abnormal'] / episodes,
                    timeout_rate=t['timeouts'] / episodes, exploit_steps=int(t['exploit_steps']),
                    success_with_robot_contact=int(t['success_with_robot_contact']),
                    success_after_deep_contact=int(t['success_after_deep_contact']),
                    abnormal_deep_contact=int(t['abnormal_deep_contact']), abnormal_workspace=int(t['abnormal_workspace']),
                    abnormal_nonfinite=int(t['abnormal_nonfinite']),
                    truncated_overflow=int(t['truncated_overflow']), overflow_bit_episodes=bit_episodes,
                    solver_iteration_cap_steps=cap_steps, joint_velocity_rms=(velocity_square / per_step) ** .5,
                    mean_time_to_success_s=success_time / t['successes'] if t['successes'] else None,
                    terms={k: v / per_step for k, v in zip(self.reward.terms, values[len(self.STATS):])})

    def close(self):
        if self.cameras is not None:
            self.cameras.close()
        self.backend.close()
