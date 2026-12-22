"""Whole-body motion tracking on ARS physics: a floating-base robot pack follows reference clips (``MotionSet``), with
the observation, reward and termination of BeyondMimic as mjlab implements it (mjlab_research@379c55e
tasks/tracking, SuperMimic's gencoord variant: anchor = root body, no end-effector termination, no self-collision
term). Batched over the worlds of one ``WorldExecution``; every per-step quantity stays on the device.

Per step, in mjlab's order: the action sets joint position targets (default pose + scale x action, scale =
``action_scale`` x effort limit / kp), physics advances one control step, then the episode clock, terminations and
rewards are evaluated against the reference frame the action was chosen for, ended worlds restart (``reset``), every
world's reference advances one frame, and the observation is built. A restarted world is placed at its reset frame
and observed one frame later, like mjlab.

Robot body states come from the ported mjlab forward kinematics on the root and joint state, so they are link-frame
poses and link-origin velocities exactly as mjlab reports them.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch

from ars.base.contracts.physics.seam import FAULT_CONTROL, FAULT_OVERFLOW
from ars.base.contracts.scene.config import SceneConfig
from ars.app.learning.speed import learning_speed
from ars.world.scene.compiler import compile_scene
from ars.app.learning.tasks.motion_tracking import quat
from ars.app.learning.tasks.motion_tracking.kinematics import ForwardKinematics
from ars.app.learning.tasks.motion_tracking.motion import MotionSet

# mjlab's simulation settings for G1 tracking: 200 Hz physics, 50 Hz control.
PHYSICS = dict(control_hz=50, substeps=4, solver_iterations=10, mujoco_integrator='implicitfast',
               solver_options=dict(ls_iterations=20, cone='pyramidal', impratio=1), mujoco_njmax=250, mujoco_nconmax=35)
GRAVITY_DIR = (0., 0., -1.)
REWARD_FLOOR = 10.  # a step costs at most this many times the largest step reward


@dataclass(frozen=True)
class TrackingSpec:
    """Task parameters; defaults are mjlab's tracking task (tracking_env_cfg.py) with SuperMimic's changes."""
    bodies: tuple  # tracked bodies, in reward order
    anchor: str = 'pelvis'
    # reward terms: name -> (weight, std) for the exp kernels, weight for the penalties
    rewards: dict = field(default_factory=lambda: {
        'anchor_pos': (0.5, 0.3), 'anchor_ori': (0.5, 0.4), 'body_pos': (1.0, 0.3), 'body_ori': (1.0, 0.4),
        'body_lin_vel': (1.0, 1.0), 'body_ang_vel': (1.0, 3.14), 'action_rate': -0.1, 'joint_limit': -2.0})
    anchor_height_limit: float = 0.25  # |reference - robot| anchor height ending an episode, m
    anchor_gravity_limit: float = 0.8  # |reference - robot| z of gravity in the anchor frame ending an episode
    episode_s: float | None = 10.0  # None: no time limit
    action_scale: float = 0.25  # action scale per joint = action_scale x effort limit / kp
    soft_limit: float = 0.9  # joint_limit penalty bounds: this fraction of each joint range about its middle
    joint_noise: float = 0.1  # reset: uniform joint position offset, rad
    pose_noise: tuple = (0.05, 0.05, 0.01, 0.1, 0.1, 0.2)  # reset: uniform root x y z (m) roll pitch yaw (rad)
    velocity_noise: tuple = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)  # reset: uniform root linear (m/s), angular (rad/s)
    # training randomisation, drawn once per world by randomize (mjlab's startup events)
    friction_geoms: str = r'^(left|right)_foot[1-7]_collision$'  # geoms sharing one sliding friction per world
    friction_range: tuple = (0.3, 1.2)
    com_body: str = 'torso_link'  # body whose centre of mass moves by a uniform offset per world
    com_offset: tuple = (0.025, 0.05, 0.05)  # m, +- per axis
    encoder_bias: float = 0.01  # rad, +- per joint: the controller's joint zero is off by this much

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key in ('bodies', 'pose_noise', 'velocity_noise', 'friction_range', 'com_offset'):
            if key in data:
                data[key] = tuple(data[key])
        if 'rewards' in data:
            data['rewards'] = {k: tuple(v) if isinstance(v, list) else v for k, v in data['rewards'].items()}
        return cls(**data)


def uniform(lo, hi, shape, device, generator=None):
    return lo + (hi - lo) * torch.rand(shape, device=device, generator=generator)


class MotionTrackingEnv:
    def __init__(self, pack, motions, spec, *, num_worlds, cache, device='cuda:0', physics=None, seed=0,
                 use_cuda_graph=True):
        pack = Path(pack).resolve()
        manifest = pack / 'manifest.json'
        config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', **(physics or PHYSICS),
                                            model_robots=[dict(name='robot', pack=str(manifest), source_root=str(pack),
                                                               pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())]))
        self.execution = learning_speed(compile_scene(config, device=device, use_cuda_graph=use_cuda_graph,
                                                      cache=Path(cache), num_worlds=num_worlds))
        self.spec, self.device, self.num_worlds = spec, device, num_worlds
        self.step_dt = 1. / config.control_hz
        self.decimation = int((physics or PHYSICS).get('substeps', 1))
        self.generator = torch.Generator(device=device).manual_seed(seed)
        m = mujoco.MjModel.from_xml_path(str(pack / json.loads(manifest.read_text())['entry']))
        self._layout(m)
        self.motion = MotionSet(motions, self.joint_names, device)
        mo = self.motion
        chunks = [self.fk(*(getattr(mo, k)[i:i + 65536] for k in ('root_pos_w', 'root_quat_w', 'joint_pos',
                                                                  'root_lin_vel_w', 'root_ang_vel_w', 'joint_vel')))
                  for i in range(0, mo.frames, 65536)]
        self.reference_table = tuple(torch.cat(parts) for parts in zip(*chunks))
        w, j = num_worlds, len(self.joint_names)
        self.time_steps = torch.zeros(w, dtype=torch.long, device=device)
        self.episode_steps = torch.zeros(w, dtype=torch.long, device=device)
        self.action = torch.zeros(w, j, device=device)
        self.prev_action = torch.zeros(w, j, device=device)
        self.encoder_bias = torch.zeros(w, j, device=device)
        self.max_steps = None if spec.episode_s is None else int(np.ceil(spec.episode_s / self.step_dt))
        self.reset_frames = self.uniform_frames
        self.nominal_params = None
        self.randomization = None
        self.clip_end = torch.zeros(w, dtype=torch.bool, device=device)
        # Worlds the last step ended for a simulation fault (not a task outcome), and running counts of their causes:
        # invalid state, capacity overflow, refused non-finite action. The counts are device tensors; read them rarely.
        self.diverged = torch.zeros(w, dtype=torch.bool, device=device)
        self.fault_counts = torch.zeros(3, dtype=torch.long, device=device)
        # The reward of one step without a fault, bounded below: the penalties are unbounded in the action and the state.
        self.min_step_reward = -REWARD_FLOOR * self.max_step_reward()
        self._bad_actions = torch.zeros(1, dtype=torch.long, pin_memory=str(device).startswith('cuda'))

    # -- model layout ------------------------------------------------------------------------------------------------
    def _layout(self, m):
        binding = self.execution.model_bindings[0]
        free = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        hinges = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        if len(free) != 1 or len(hinges) != m.njnt - 1 or m.jnt_bodyid[free[0]] != 1:
            raise ValueError('motion tracking needs one free-joint root body with hinges below it')
        self.joint_names = [m.joint(i).name for i in hinges]
        if list(binding.coordinates) != [m.joint(free[0]).name, *self.joint_names]:
            raise ValueError('robot coordinates differ from the model joint order')
        joint_of = {name: i for i, name in enumerate(self.joint_names)}
        actuated = [joint_of[m.joint(m.actuator(name).trnid[0]).name] for name in binding.actuators]
        if sorted(actuated) != list(range(len(self.joint_names))):
            raise ValueError('every joint needs exactly one position actuator')
        dev = self.device
        self.ctrl_columns = torch.tensor(actuated, device=dev)  # ctrl[:, i] = target[:, ctrl_columns[i]]
        rows = [m.actuator(name).id for name in binding.actuators]
        kp, effort = np.zeros(len(actuated)), np.zeros(len(actuated))
        kp[actuated], effort[actuated] = m.actuator_gainprm[rows, 0], m.actuator_forcerange[rows, 1]
        self.action_scale = torch.tensor(self.spec.action_scale * effort / kp, dtype=torch.float32, device=dev)
        self.default_joint_pos = torch.tensor(m.key('home').qpos[7:], dtype=torch.float32, device=dev)
        lo, hi = m.jnt_range[hinges].T
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * self.spec.soft_limit
        self.soft_limits = torch.tensor(np.stack([mid - half, mid + half], -1), dtype=torch.float32, device=dev)
        self.root_com = torch.tensor(m.body_ipos[1], dtype=torch.float32, device=dev)
        bodies = list(self.spec.bodies)
        self.anchor = bodies.index(self.spec.anchor)
        self.fk = ForwardKinematics(m, torch.arange(1, m.nbody), torch.tensor(m.jnt_qposadr[hinges]),
                                    torch.tensor([m.body(name).id - 1 for name in bodies]), device=dev)
        # a few hundred small kernels eagerly; compiled, a handful (one compile per batch shape)
        self.fk_compiled = torch.compile(self.fk, dynamic=False) if str(dev).startswith('cuda') else self.fk

    # -- state -------------------------------------------------------------------------------------------------------
    def read_state(self):
        """Root link pose (wxyz) and origin twist (world frame) and joint state of every world."""
        o = self.execution.observe_tensors()
        jq, jqd = o['joint_q'], o['joint_qd']
        root_quat = quat.wxyz(jq[:, 3:7])
        ang = jqd[:, 3:6].clone()
        lin = jqd[:, :3] - torch.cross(ang, quat.apply(root_quat, self.root_com.expand_as(ang)), dim=-1)
        self.state = dict(root_pos=jq[:, :3].clone(), root_quat=root_quat, joint_pos=jq[:, 7:].clone(),
                          root_lin_vel=lin, root_ang_vel=ang, joint_vel=jqd[:, 6:].clone())
        self.bodies = self.fk_compiled(*(self.state[k] for k in ('root_pos', 'root_quat', 'joint_pos', 'root_lin_vel',
                                                         'root_ang_vel', 'joint_vel')))

    def randomize(self):
        """Draw the spec's training randomisation for every world: one sliding friction for the friction_geoms,
        a centre-of-mass offset of com_body and a per-joint encoder bias (subtracted from the joint targets).
        Evaluation runs without it (nominal model, zero bias). The drawn values are kept in ``randomization``:
        foot_friction (W, 1), base_com (W, 3, com_body's centre of mass in its frame), encoder_bias (W, J); their
        ranges in ``randomization_ranges()``."""
        w, dev, g, s = self.num_worlds, self.device, self.generator, self.spec
        labels = self.execution.world_param_labels()
        geoms = torch.tensor([bool(re.match(s.friction_geoms, name.rsplit('/', 1)[-1])) for name in labels['shapes']],
                             device=dev)
        body = [i for i, name in enumerate(labels['bodies']) if name.rsplit('/', 1)[-1] == s.com_body]
        if not geoms.any() or len(body) != 1:
            raise ValueError(f'randomize: no shapes match {s.friction_geoms!r} or no single body {s.com_body!r}')
        if self.nominal_params is None:
            self.nominal_params = self.execution.world_params()
        model = self.nominal_params
        mu = torch.where(geoms, uniform(*s.friction_range, (w, 1), dev, g), model['shape_mu'])
        com = model['body_com'].clone()
        offset = torch.tensor(s.com_offset, device=dev)
        com[:, body[0]] += uniform(-offset, offset, (w, 3), dev, g)
        self.execution.set_world_params(shape_mu=mu.contiguous(), body_com=com.contiguous())
        self.encoder_bias = uniform(-s.encoder_bias, s.encoder_bias, self.encoder_bias.shape, dev, g)
        self.randomization = dict(foot_friction=mu[:, geoms.nonzero()[0, 0]][:, None].clone(),
                                  base_com=com[:, body[0]].clone(), encoder_bias=self.encoder_bias.clone())

    def randomization_ranges(self):
        """(lo, hi) per column of [foot_friction, base_com, encoder_bias]; base_com's range is the offset range
        (SuperMimic normalises the absolute centre of mass by it, mean 0)."""
        s = self.spec
        return ([tuple(s.friction_range)] + [(-o, o) for o in s.com_offset]
                + [(-s.encoder_bias, s.encoder_bias)] * len(self.joint_names))

    def write_state(self, mask, root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel):
        """Place the worlds in ``mask`` (bool, one per world) at the given full-width states (other rows ignored)."""
        com = quat.apply(root_quat, self.root_com.expand_as(root_pos))
        joint_q = torch.cat([root_pos, quat.xyzw(root_quat), joint_pos], -1)
        joint_qd = torch.cat([root_lin_vel + torch.cross(root_ang_vel, com, dim=-1), root_ang_vel, joint_vel], -1)
        self.execution.reset_where(mask, initial={'joint_q': joint_q.contiguous(), 'joint_qd': joint_qd.contiguous()})

    def full_state(self):
        """SuperMimic's full_state: [root_pos, root_quat wxyz, joint_pos, root_lin_vel, root_ang_vel, joint_vel]."""
        s = self.state
        return torch.cat([s['root_pos'], s['root_quat'], s['joint_pos'], s['root_lin_vel'], s['root_ang_vel'],
                          s['joint_vel']], -1)

    # -- reference ---------------------------------------------------------------------------------------------------
    def _reference(self):
        self.ref = self.reference_bodies(self.time_steps)
        pos, quat_, _, _ = self.ref
        a, robot_pos, robot_quat = self.anchor, self.bodies[0], self.bodies[1]
        base = robot_pos[:, a].clone()
        base[:, 2] = pos[:, a, 2]
        heading = quat.yaw(quat.mul(robot_quat[:, a], quat.conj(quat_[:, a])))[:, None].expand(-1, pos.shape[1], -1)
        self.relative_quat = quat.mul(heading, quat_)
        self.relative_pos = base[:, None] + quat.apply(heading, pos - pos[:, a:a + 1])

    def reference_bodies(self, t):
        """Tracked reference bodies (pos, wxyz quat, lin_vel, ang_vel) at motion frames ``t`` (from a table of every
        frame built once)."""
        return tuple(x[t] for x in self.reference_table)

    def goal(self):
        """(content, rel_pos, rel_ori) of the reference window at each world's frame; see ``MotionSet.goal``."""
        return self.motion.goal(self.time_steps, self.state['root_pos'], self.state['root_quat'])

    # -- episodes ----------------------------------------------------------------------------------------------------
    def uniform_frames(self, count):
        return torch.randint(0, self.motion.frames - 1, (count,), device=self.device, generator=self.generator)

    def reset(self, mask=None, frames=None, noise=True):
        """Restart the worlds in ``mask`` (all when None) at reference ``frames`` (one per world; drawn with
        ``reset_frames`` when None), with the spec's reset noise unless ``noise`` is False. Call ``observe`` after."""
        w, dev, g = self.num_worlds, self.device, self.generator
        mask = torch.ones(w, dtype=torch.bool, device=dev) if mask is None else mask
        frames = self.reset_frames(w) if frames is None else frames
        frames = torch.where(torch.isin(frames, self.motion.ends - 1), frames - 1, frames)
        mo, f = self.motion, frames
        root_pos, root_quat = mo.root_pos_w[f].clone(), mo.root_quat_w[f]
        lin, ang, joint_pos = mo.root_lin_vel_w[f].clone(), mo.root_ang_vel_w[f].clone(), mo.joint_pos[f].clone()
        if noise:
            s = self.spec
            pose = uniform(-torch.tensor(s.pose_noise, device=dev), torch.tensor(s.pose_noise, device=dev), (w, 6), dev, g)
            twist = uniform(-torch.tensor(s.velocity_noise, device=dev), torch.tensor(s.velocity_noise, device=dev),
                            (w, 6), dev, g)
            root_pos += pose[:, :3]
            root_quat = quat.mul(quat.from_euler(*pose[:, 3:].unbind(-1)), root_quat)
            lin, ang = lin + twist[:, :3], ang + twist[:, 3:]
            joint_pos += uniform(-s.joint_noise, s.joint_noise, joint_pos.shape, dev, g)
        joint_pos = joint_pos.clamp(self.soft_limits[:, 0], self.soft_limits[:, 1])
        self.write_state(mask, root_pos, root_quat, joint_pos, lin, ang, mo.joint_vel[f])
        self.time_steps = torch.where(mask, frames, self.time_steps)
        self.episode_steps = torch.where(mask, 0, self.episode_steps)
        self.action = torch.where(mask[:, None], 0., self.action)
        self.prev_action = torch.where(mask[:, None], 0., self.prev_action)

    def observe(self):
        """Advance every world's reference one frame and read the state: what follows a reset or a step."""
        self.time_steps = self.time_steps + 1
        self.read_state()
        self._reference()

    def step(self, action):
        """One control step for every world; ended worlds restart. Returns (reward (W,) already x step_dt,
        terminated (W,) bool: fell or a simulation fault, truncated (W,) bool: clip end or time limit).

        A simulation fault (``diverged``: invalid state, capacity overflow or a non-finite action) ends the world with
        zero reward, counted in ``fault_counts``. A non-finite action also raises FloatingPointError at one of the next
        steps: the check does not wait for the device."""
        if int(self._bad_actions[0]):
            raise FloatingPointError(f'the policy gave non-finite actions in {int(self._bad_actions[0])} world steps '
                                     '(NaN or infinity in the action tensor); those worlds were ended and reset')
        self.prev_action, self.action = self.action, action
        target = self.default_joint_pos + self.action_scale * action - self.encoder_bias
        self.execution.set_controls(target[:, self.ctrl_columns].contiguous())
        self.execution.step(1)
        self.episode_steps = self.episode_steps + 1
        self.read_state()
        terminated, truncated = self._terminations()
        reward = self._reward()
        # A world whose physics is not a valid result (invalid state, dropped contacts or constraint rows) ends as a
        # fall with zero reward and restarts, as mjlab's nan_detection termination does; otherwise its reward reaches
        # the learners and the reset sampler.
        faults = self.execution.health_tensors()['faults']
        refused = (faults & FAULT_CONTROL) != 0
        overflow = (faults & FAULT_OVERFLOW) != 0
        invalid = ((faults & ~(FAULT_CONTROL | FAULT_OVERFLOW)) != 0) | ~torch.isfinite(self.full_state()).all(-1)
        self.diverged = invalid | overflow | refused
        self.fault_counts += torch.stack((invalid, overflow, refused), -1).sum(0)
        self._bad_actions.copy_(self.fault_counts[2:], non_blocking=True)
        terminated = terminated | self.diverged
        reward = torch.where(self.diverged | ~torch.isfinite(reward), 0., reward.clamp(min=self.min_step_reward))
        done = terminated | truncated
        self.reset(done)
        self.observe()
        return reward, terminated, truncated

    def _terminations(self):
        a, s = self.anchor, self.spec
        ref_pos, ref_quat = self.ref[0][:, a], self.ref[1][:, a]
        pos, q = self.bodies[0][:, a], self.bodies[1][:, a]
        down = torch.tensor(GRAVITY_DIR, device=self.device).expand_as(pos)
        fell = (ref_pos[:, 2] - pos[:, 2]).abs() > s.anchor_height_limit
        fell |= (quat.apply_inverse(ref_quat, down)[:, 2] - quat.apply_inverse(q, down)[:, 2]).abs() > s.anchor_gravity_limit
        truncated = torch.isin(self.time_steps + 1, self.motion.ends)
        self.clip_end = truncated.clone()
        if self.max_steps is not None:
            truncated |= self.episode_steps >= self.max_steps
        return fell, truncated

    def reward_terms(self):
        a = self.anchor
        ref_pos, ref_quat, ref_lin, ref_ang = self.ref
        pos, q, lin, ang = self.bodies
        heading = quat.yaw(quat.mul(q[:, a], quat.conj(ref_quat[:, a])))[:, None].expand(-1, pos.shape[1], -1)
        s, lo, hi = self.state['joint_pos'], self.soft_limits[:, 0], self.soft_limits[:, 1]
        return {'anchor_pos': ((ref_pos[:, a] - pos[:, a]) ** 2).sum(-1),
                'anchor_ori': quat.angle_between(ref_quat[:, a], q[:, a]) ** 2,
                'body_pos': ((self.relative_pos - pos) ** 2).sum(-1).mean(-1),
                'body_ori': (quat.angle_between(self.relative_quat, q) ** 2).mean(-1),
                'body_lin_vel': ((quat.apply(heading, ref_lin) - lin) ** 2).sum(-1).mean(-1),
                'body_ang_vel': ((quat.apply(heading, ref_ang) - ang) ** 2).sum(-1).mean(-1),
                'action_rate': ((self.action - self.prev_action) ** 2).sum(-1),
                'joint_limit': ((lo - s).clamp(min=0) + (s - hi).clamp(min=0)).sum(-1)}

    def _reward(self):
        total = 0.
        for name, value in self.reward_terms().items():
            term = self.spec.rewards[name]
            total = total + (term[0] * torch.exp(-value / term[1] ** 2) if isinstance(term, tuple) else term * value)
        return total * self.step_dt

    def max_step_reward(self):
        return self.step_dt * sum(t[0] if isinstance(t, tuple) else t for t in self.spec.rewards.values()
                                  if (t[0] if isinstance(t, tuple) else t) > 0)
