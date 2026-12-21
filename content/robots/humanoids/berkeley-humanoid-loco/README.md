# berkeley-humanoid-loco

The Berkeley Humanoid (Hybrid Robotics, UC Berkeley), a 12-joint biped on a floating base. It walks on a joystick
policy that ARS trained with MuJoCo Playground's own recipe. `ars_base_move` drives it through the generic legged drive
(`src/ars/world/robots/drives/legged.py`). Agents never see joint targets.

## Sources and licences

- **Model.** `berkeley-humanoid-loco/model.xml` is MuJoCo Playground's
  [`berkeley_humanoid_mjx_feetonly.xml`](https://github.com/google-deepmind/mujoco_playground/blob/380e5bdc05fd9b5cbb8df3067e888b00f0f79c02/rss2025/mujoco_playground/_src/locomotion/berkeley_humanoid/xmls/berkeley_humanoid_mjx_feetonly.xml)
  (Apache-2.0), the model the policy was trained on.
  - Kinematics, inertials, joint limits, damping, armature, friction loss and servos are unchanged.
  - The meshes load from the Menagerie submodule,
    [`berkeley_humanoid`](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/berkeley_humanoid)
    (BSD-3-Clause, Copyright (c) 2024 Hybrid Robotics). They are byte-identical to the files Playground uses.
  - `provenance.json` lists what changed.
- **Policy.** No pretrained Berkeley Humanoid policy is published, so ARS trained one (Apache-2.0).
  - Recipe: Playground `BerkeleyHumanoidJoystickFlatTerrain` with the defaults of
    [`learning/train_jax_ppo.py`](https://github.com/google-deepmind/mujoco_playground/blob/380e5bdc05fd9b5cbb8df3067e888b00f0f79c02/rss2025/learning/train_jax_ppo.py)
    and domain randomisation, 160.6 M steps.
  - Reward change: `feet_phase` applies only above a command norm of 0.1, and `stand_still` has the weight −1.0. The policy
    therefore stands still at a zero twist, where the standard recipe marches in place.
  - `locomotion/policy.onnx` is the exported network with the observation normalisation folded in; the action is
    tanh(mean). `locomotion/policy.pt` is the same network as TorchScript (`tools/robots/policy_to_torchscript.py`).

## Policy contract

`locomotion/locomotion.json` (`ars.locomotion-policy.v1`), as Playground's `joystick.py` builds it:

- **Observation (52 values).** In order:
  - base linear velocity and angular velocity at the IMU (torso origin);
  - projected gravity;
  - command (vx, vy, wz);
  - joint positions minus the default;
  - joint velocities;
  - the last action;
  - the gait clock `[cos L, cos R, sin L, sin R]`.
- **Gait clock.** 1.375 Hz (the middle of the trained 1.25–1.5 Hz range), feet half a period apart. It keeps running at
  a zero twist, as in training.
- **Action.** Joint target = default + 0.5 × action for the 12 joints. The policy runs every 20 ms.
- **Joint order.** LL_HR, LL_HAA, LL_HFE, LL_KFE, LL_FFE, LL_FAA, then the same six for the right leg (LR_*): hip roll,
  hip abduction, hip flexion, knee, ankle pitch, ankle roll.
- **Default pose.** The Playground home keyframe: `-0.071 0.103 -0.463 0.983 -0.350 0.126` (left) and
  `0.071 -0.103 -0.463 0.983 -0.350 -0.126` (right).
- **Scene requirements.** `mujoco_integrator: "euler"` and a physics step of at most 2 ms (training's step), for example
  `control_hz: 50`, `substeps: 10`. The scene needs at least 20 solver
  iterations; with the 3 iterations of training the robot falls in ARS.

### Actuators

Position servos (`<position>`, target range = joint range), with joint damping, armature and friction loss as trained:

| Joints | kp (N m/rad) | Force limit (N m) | Joint damping (N m s/rad) | Armature (kg m²) | Friction loss (N m) |
| --- | --- | --- | --- | --- | --- |
| HR, HAA | 35 | ±20 | 1.5 | 0.0056 | 0.3 |
| HFE | 35 | ±30 | 1.5 | 0.007614 | 0.3 |
| KFE | 35 | ±30 | 1.5 | 0.0056 | 0.8 |
| FFE | 35 | ±20 | 1.5 | 0.0056 | 1.0 |
| FAA | 1 | ±5 | 0.1 | 0.0004941 | 0.1 |

## Behaviour and limits

- Mass 16.06 kg, base height 0.52 m when it stands. Self-collision is off, as in training.
- **Collision.** The foot boxes carry the contact with the floor (friction 0.6, condim 3, priority 1), so the ground friction of
  the scene does not change it. The other primitives and a convex hull of each visual mesh touch the world only.
- **Standing** at zero command for 10 s: drift 4 mm.
- **Walking**: a command of 0.5 m/s gives 0.43 m/s, 1.0 m/s gives 0.88 m/s. The heading drifts by a few degrees in 10 s.
- **Turning**: 1 rad/s gives 0.93 rad/s, which is the cap in `part.json`. Small commands are tracked badly: 0.5 rad/s turns only 7°
  in 5 s. `ars_base_move` closes the loop on the pose and reaches targets up to 2 m and 180° within its tolerance (5 cm, 5°).
- **Verified step**: 2 ms at 50 Hz (`timestep_checks.json`). The drive refuses a larger step.
- **CUDA**: two runs from the same state can differ by up to 0.24 mm after 20 steps, because MuJoCo-Warp sums contacts in a
  changing order. `solver_options.deterministic: run_to_run` makes runs repeatable and slower.
