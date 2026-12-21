# unitree-go1-loco

Unitree Go1 on a floating base, walking on the MuJoCo Playground joystick policy. `ars_base_move` drives it through
the generic legged drive (`src/ars/world/robots/drives/legged.py`); agents never see joint targets.

## Sources and licences

- Model: `go1_mjx_feetonly.xml` from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/tree/1cd954fb9d7b9f26ed730d110787b270ac39ddef) (Apache-2.0), meshes from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/unitree_go1) submodule (BSD-3-Clause). See `provenance.json` for what changed.
- Policy: `locomotion/policy.onnx` is Playground's `go1_policy.onnx` (Apache-2.0), trained by `Go1JoystickFlatTerrain`. `locomotion/policy.pt` is the same network as TorchScript (`tools/robots/policy_to_torchscript.py`).

## Policy contract

`locomotion/locomotion.json` (`ars.locomotion-policy.v1`) gives the joint and actuator order, default pose, action
scale 0.5, policy period 0.02 s and the 48-value observation. Scenes with this robot need
`mujoco_integrator: "euler"`, a physics step of at most 4 ms (for example `control_hz: 50`, `substeps: 6`) and
`solver_iterations` of at least 20. The MuJoCo default (100) is enough; with 4 iterations and the
elliptic cone, the robot drifts about 0.5 m in 10 s while standing.

## Behaviour and limits

- Mass 12.74 kg, base height 0.297 m when it stands. Gains, armature, damping, friction loss and joint ranges are those of Playground.
- **Collision.** Foot spheres as trained. Capsules on thigh and calf, a trunk box and hip boxes collide with the world but not with
  each other.
- **`ars_base_move`** reaches a target within 5 cm and 5°, the `base_move_tolerance` of the contract. The policy settles 3–4 cm and
  3–4° from the goal.
- **Verified step**: 3.33 ms at 50 Hz (`timestep_checks.json`). The drive refuses 5 ms and more (limit of the policy: 4 ms).
