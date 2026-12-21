# unitree-g1-loco

The Unitree G1 humanoid (29 DoF, rubber hands) on a floating base. It walks on the official unitree_rl_lab velocity
policy. `ars_base_move` drives it through the generic legged drive (`src/ars/world/robots/drives/legged.py`). Agents
never see joint targets.

## Sources and licences

- **Model.** [MuJoCo Menagerie `unitree_g1/g1.xml`](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/unitree_g1) (rev 1.0, BSD-3-Clause, Unitree Robotics). It loads its meshes from the Menagerie submodule. `provenance.json` lists what changed.
- **Policy.** `locomotion/policy.onnx` is the G1-29dof velocity policy `v0` from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) (Apache-2.0).
  - It was trained in IsaacLab: `Unitree-G1-29dof-Velocity`, 5 ms physics, 4 steps per action.
  - `locomotion/policy.pt` is the same network as TorchScript (`tools/robots/policy_to_torchscript.py`).

## Joint order, actuators and PD

Every joint has one MuJoCo `<position>` actuator with the joint's name:

- torque = kp (target − q) − kv q̇, clamped to the force limit (the joint's `actuatorfrcrange`, Unitree's rated torque);
- joint armature 0.01; no joint damping or friction loss (as trained);
- kp/kv come from the policy's `deploy.yaml`, which lists them in SDK order.

There are two orders:

- The **MJCF / SDK order** is the order of the actuators in `model.xml` and of the Unitree SDK motor indices: left leg, right leg, waist, left arm, right arm.
- The **policy order** is IsaacLab's breadth-first order. `locomotion.json` (`joint_names`, `actuators`, `default_joint_pos`), the observation and the action all use it, as does the `base` channel in `semantics.json`. `deploy.yaml` `joint_ids_map` maps policy index → SDK index.

Joint target = default + 0.25 × action, sent every 20 ms (50 Hz); the physics step is at most 4 ms.

| Policy index | Joint = actuator | MJCF / SDK index | kp (N m/rad) | kv (N m s/rad) | Force limit (N m) | Default (rad) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `left_hip_pitch_joint` | 0 | 100 | 2 | 88 | -0.1 |
| 1 | `right_hip_pitch_joint` | 6 | 100 | 2 | 88 | -0.1 |
| 2 | `waist_yaw_joint` | 12 | 200 | 5 | 88 | 0 |
| 3 | `left_hip_roll_joint` | 1 | 100 | 2 | 139 | 0 |
| 4 | `right_hip_roll_joint` | 7 | 100 | 2 | 139 | 0 |
| 5 | `waist_roll_joint` | 13 | 200 | 5 | 50 | 0 |
| 6 | `left_hip_yaw_joint` | 2 | 100 | 2 | 88 | 0 |
| 7 | `right_hip_yaw_joint` | 8 | 100 | 2 | 88 | 0 |
| 8 | `waist_pitch_joint` | 14 | 200 | 5 | 50 | 0 |
| 9 | `left_knee_joint` | 3 | 150 | 4 | 139 | 0.3 |
| 10 | `right_knee_joint` | 9 | 150 | 4 | 139 | 0.3 |
| 11 | `left_shoulder_pitch_joint` | 15 | 40 | 10 | 25 | 0.3 |
| 12 | `right_shoulder_pitch_joint` | 22 | 40 | 10 | 25 | 0.3 |
| 13 | `left_ankle_pitch_joint` | 4 | 40 | 2 | 50 | -0.2 |
| 14 | `right_ankle_pitch_joint` | 10 | 40 | 2 | 50 | -0.2 |
| 15 | `left_shoulder_roll_joint` | 16 | 40 | 10 | 25 | 0.25 |
| 16 | `right_shoulder_roll_joint` | 23 | 40 | 10 | 25 | -0.25 |
| 17 | `left_ankle_roll_joint` | 5 | 40 | 2 | 50 | 0 |
| 18 | `right_ankle_roll_joint` | 11 | 40 | 2 | 50 | 0 |
| 19 | `left_shoulder_yaw_joint` | 17 | 40 | 10 | 25 | 0 |
| 20 | `right_shoulder_yaw_joint` | 24 | 40 | 10 | 25 | 0 |
| 21 | `left_elbow_joint` | 18 | 40 | 10 | 25 | 0.97 |
| 22 | `right_elbow_joint` | 25 | 40 | 10 | 25 | 0.97 |
| 23 | `left_wrist_roll_joint` | 19 | 40 | 10 | 25 | 0.15 |
| 24 | `right_wrist_roll_joint` | 26 | 40 | 10 | 25 | -0.15 |
| 25 | `left_wrist_pitch_joint` | 20 | 40 | 10 | 5 | 0 |
| 26 | `right_wrist_pitch_joint` | 27 | 40 | 10 | 5 | 0 |
| 27 | `left_wrist_yaw_joint` | 21 | 40 | 10 | 5 | 0 |
| 28 | `right_wrist_yaw_joint` | 28 | 40 | 10 | 5 | 0 |

The home keyframe is the default pose, with the pelvis at 0.7842 m and the foot spheres on z = 0.

## Policy contract

`locomotion/locomotion.json` (`ars.locomotion-policy.v1`):

- **Observation.** Six terms with a 5-frame history: `base_gyro` × 0.2, `projected_gravity`, `command`, `joint_pos` (minus default), `joint_vel` × 0.05 and `last_action`.
  - Each term's five frames are laid out together, oldest first, the same way unitree_rl_lab stacks them. That gives 5 × 96 = 480 values.
  - After a reset, the first frame fills the history.
- **Scene requirements.** `mujoco_integrator: "euler"`, a physics step of at most 4 ms (for example `control_hz: 50`, `substeps: 6`) and `solver_iterations` of at least 20.

## Behaviour and limits

- Mass 33.34 kg, base height 0.790 m when it stands.
- **Collision.** Every body collides, as in training: the Menagerie collision shapes, a collision copy of each visual mesh without
  one, the four trained foot spheres and a box over each foot. The contacts waist yaw/torso and ankle roll/knee are excluded.
- **Contact cone.** Use the elliptic cone (ARS default). With a pyramidal cone the feet slip and the robot turns at zero command.
- **Standing** at zero command for 10 s: drift 1.8 cm and 0.8°.
- **Walking**: a command of 0.5 m/s gives 0.45 m/s with a heading drift of 11° in 10 s.
- **Turning**: the policy was trained up to 0.2 rad/s and hardly turns below 0.4 rad/s; 1.0 rad/s gives 0.51 rad/s with some side
  steps. `part.json` caps yaw at 1.0 rad/s.
- **`ars_base_move`** closes the loop on the pose: 1 m forward and 90° left takes about 8 s and ends within 1 cm.
- **Verified step**: 3.33 ms at 50 Hz (`timestep_checks.json`). The drive refuses 5 ms and more (limit of the policy: 4 ms).
