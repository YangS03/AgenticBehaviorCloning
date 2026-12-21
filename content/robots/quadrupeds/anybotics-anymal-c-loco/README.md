# anybotics-anymal-c-loco

The ANYbotics ANYmal C quadruped on a floating base. It walks on the velocity policy that Newton ships for its
MuJoCo-Warp solver. `ars_base_move` drives it through the generic legged drive (`src/ars/world/robots/drives/legged.py`).
Agents never see joint targets.

## Sources and licences

- **Model.**
  - Kinematics and visuals: [MuJoCo Menagerie `anybotics_anymal_c`](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/anybotics_anymal_c) (BSD-3-Clause, ANYbotics). The meshes load from the Menagerie submodule.
  - Inertials, foot bodies and the primitive collision set: the model the policy was trained on, [newton-assets `anybotics_anymal_c/usd/anymal_c.usda`](https://github.com/newton-physics/newton-assets/tree/50157c6f6a19a179d7205586a6609da84f01665c/anybotics_anymal_c) (BSD-3-Clause, ANYbotics). It was dumped to MJCF the way Newton's [`example_robot_policy.py`](https://github.com/newton-physics/newton/blob/v1.7.0/newton/examples/robot/example_robot_policy.py) builds it.
  - `provenance.json` lists what changed.
- **Policy.** `locomotion/policy.onnx` is newton-assets `rl_policies/mjw_anymal.onnx` (Apache-2.0). `locomotion/policy.pt` is the same network as TorchScript (`tools/robots/policy_to_torchscript.py`).
  Newton's example uses it with the MuJoCo solver. The vendor does not publish the training configuration.

## Policy contract

`locomotion/locomotion.json` (`ars.locomotion-policy.v1`):

- **Observation (48 values).** Base linear velocity, base angular velocity, projected gravity, command, joint positions minus the default, joint velocities and the last action. There is no history and no scaling.
- **Action.** Joint target = default + 0.5 × action for the 12 joints, in the order LF, LH, RF, RH (HAA, HFE, KFE each). The policy runs every 20 ms.
- **Actuators.** Position servos with kp 300 and kv 10, limited to ±80 N m; joint armature 0.06.
- **Scene requirements.** `mujoco_integrator: "euler"`, a physics step of at most 4 ms (for example `control_hz: 50`, `substeps: 6`) and `solver_iterations` of at least 20.

## Behaviour and limits

- Mass 52.13 kg, base height 0.59 m when it stands. The joints have no limits and self-collision is off, as in training.
- **Collision.** The trained primitives are kept: base and leg cylinders, and foot spheres (radius 0.03 m, friction 0.75). A convex
  hull of each visual mesh except the foot shell collides too.
- **Standing** at zero command for 10 s: drift 4 cm and 5°, most of it in the first 2 s.
- **Moving**: a command of 0.5 m/s gives 0.44 m/s with a heading drift of 7° in 10 s. 1 rad/s gives 0.99 rad/s and is the cap in
  `part.json`; 0.5 rad/s turns only 21° in 5 s.
- **Stopping**: it stands still 0.3 s after a walk. After a turn at 1 rad/s it steps for about 4 s and slides about 5 cm.
- **`ars_base_move`** closes the loop on the pose and reaches targets up to 2 m and 180° within its tolerance (5 cm, 5°).
- **Verified step**: 3.33 ms at 50 Hz (`timestep_checks.json`). The drive refuses 5 ms and more (limit of the policy: 4 ms).
