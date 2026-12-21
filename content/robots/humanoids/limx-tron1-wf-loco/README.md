# limx-tron1-wf-loco

The LimX Dynamics TRON 1 in its wheel-foot build (WF_TRON1A): two 3-joint legs, each ending in a driven wheel, on a
floating base. It moves on LimX's own released velocity policy. `ars_base_move` drives it through the generic legged
drive (`src/ars/world/robots/drives/legged.py`). Agents never see joint targets.

## Sources and licences

All from LimX Dynamics, Apache-2.0:

- **Model.** `limx-tron1-wf-loco/model.xml` and the STL meshes come from
  [`robot-description`](https://github.com/limxdynamics/robot-description/blob/8e44031d1e7aebb54e493f100c9d10a6963d9855/pointfoot/WF_TRON1A/xml/robot.xml)
  (`pointfoot/WF_TRON1A/xml/robot.xml`).
  - Kinematics, inertials, the primitive collision set and the meshes are unchanged.
  - The motors are replaced by the servos the policy was trained with (see Actuators).
  - `provenance.json` lists every change.
- **Policy and encoder.** `locomotion/policy.onnx` and `locomotion/encoder.onnx` are LimX's released networks from
  [`tron1-rl-deploy-python`](https://github.com/limxdynamics/tron1-rl-deploy-python/blob/f15f78343a6ac0e908720a26b3dc4d8a5efc6843/controllers/model/WF_TRON1A/policy/isaaclab/)
  (`controllers/model/WF_TRON1A/policy/isaaclab/`).
  - They were trained with
    [`tron1-rl-isaaclab`](https://github.com/limxdynamics/tron1-rl-isaaclab/tree/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778)
    (WF velocity task).
  - The runtime contract below follows the deploy controller, `controllers/WheelfootController.py`.
  - `policy.pt` and `encoder.pt` are the same networks as TorchScript (`tools/robots/policy_to_torchscript.py`).

## Policy contract

`locomotion/locomotion.json` (`ars.locomotion-policy.v1`), as `WheelfootController.py` builds it. The policy runs
every 20 ms.

- **Joint order.** abad_L, abad_R, hip_L, hip_R, knee_L, knee_R, wheel_L, wheel_R. These are hip abduction, hip
  flexion, knee and wheel, interleaved left and right.
- **Encoder.**
  - Input: one 28-value frame per period, 10 frames stacked oldest first (280 values).
  - Frame: base angular velocity × 0.25, projected gravity, the six leg joint positions (no wheels), the eight joint
    velocities × 0.05, and the last action.
  - Output: 3 values.
- **Policy observation (34 values).** The encoder output, then the same frame for this period, then the command
  (vx, vy, wz).
- **Action.**
  - Legs: joint target = 0.25 × action. The default pose is all zeros.
  - Wheels: velocity target = 1.0 × action, in rad/s.
- **Scene requirements.** `mujoco_integrator: "euler"`, a physics step of at most 5 ms and at least 20 solver
  iterations. For example `control_hz: 50`, `substeps: 4`.

Two contract keys handle this robot's behaviour. The drive implements both generically.

- **`holonomic: false`.**
  - The policy does not track a sideways twist.
  - Base moves therefore turn to a heading, drive along it (forwards or backwards, whichever turns less), and turn to
    the final yaw.
- **`park_hold`** (gains 1/s on position and 3/s on yaw, clipped to 0.3 m/s and 0.3 rad/s).
  - At a zero twist, the released policy creeps about 0.4 m in 10 s, in plain MuJoCo as well as in ARS.
  - While the commanded twist is zero, the drive therefore feeds the policy the twist that brings the base back to
    where it stopped, in the base frame. The yaw part is IsaacLab's heading command.
  - Any non-zero command passes through unchanged.

### Actuators

These are the servos of `wheelfoot_cfg.py` in tron1-rl-isaaclab:

| Joints | Actuator | Gain | Damping | Force limit (N m) |
| --- | --- | --- | --- | --- |
| abad, hip, knee | position | kp 40 N m/rad | kv 2.5 N m s/rad | ±80 |
| wheel | velocity | kv 0.8 N m s/rad | (none) | ±40 |

## Behaviour and limits

- Mass 22.27 kg. Self-collision is on, as in training.
- **Collision.** The primitives of the vendor model are kept. A convex hull of each visual mesh except the wheels touches the world
  only.
- **Home keyframe**: the stance that the policy settles to at a zero twist: legs bent, wheels on z = 0, base at z 0.794 m.
- **Standing** at zero command for 10 s: drift 5 cm and 3°, most of it in the first second.
- **Moving**: a command of 0.5 m/s gives 0.41 m/s; 1 rad/s gives 1.08 rad/s.
- **`ars_base_move`** normally ends within its tolerance (5 cm, 5°). A short move with a large turn can time out a few centimetres
  from the target, because each turn on the spot slides the wheels by about 5 cm.
- **Verified step**: 5 ms at 50 Hz (`timestep_checks.json`). The drive refuses a larger step.
