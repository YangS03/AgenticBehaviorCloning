# Grasp candidates for dexterous hands (`world/robots/grasp`)

Generates grasp candidates for any MJCF dexterous hand (alone, on an arm, or on a humanoid) and the collision geometry of any scene object. This is an optional tool. There is no fixed library of grasps, and the agent decides whether and how to use a candidate. No training is needed.

## How it works

1. **Hand** (`hand.py`): finds palm frame, finger chains, joint coupling and the arm TCP from the MJCF and `semantics.json`. No robot or joint names are built in.
2. **Object** (`geometry.py`): reads all collision geometry of the target body, samples surface points and finds parts such as handles and thin edges.
3. **Wrist poses and fingertip IK** (`kinematics.py`, `synthesize.py`): proposes side, top, edge and handle grasps. It places opposing contacts and solves for the pregrasp, contact and squeeze pose. The options `fingers`, `approach_direction`, `keep_out` and `max_force` restrict the search. Small thin parts on a table also get a fingertip pinch.
4. **Scores** (`metrics.py`): force closure (Ferrari-Canny), margin against gravity, penetration of object and support, and reach of the arm.
5. **Simulation check** (`verify.py`): the best candidates close, lift, hold and shake the object in small separate MuJoCo scenes. The live scene does not change.
6. **Cache** (`cache.py`): results are stored in memory and in `<ARS_CACHE_ROOT>/grasp_synth/`. If the object only moved, cached candidates are transformed to the new pose and reach is checked again.

## Interface

- `synthesize_grasps(hand_model, semantics, obj, *, hand_model_xml='', hand=None, constraints=None, ...)` returns ranked candidates.
- `ars.world.physics.probes.grasp_scene:synthesize_for_execution(execution, payload)` is the read-only worker command `grasp_synthesize`, used by the agent tool [`ars_grasp_synthesize`](../../../../../docs/specs/agent-tools.md#ars_grasp_synthesize).

Each candidate has:
- `wrist_pose`, `wrist_pose_in_base`, `pregrasp_wrist_pose` (m, xyzw)
- `joints`, `pregrasp_joints`, `actuators`, `pregrasp_actuators`
- `per_finger_joints`, `per_finger_actuators` for control of single fingers
- `fingertip_targets` (`{tip_site: {site, finger, point, normal, pregrasp_point}}`) for fingertip IK
- `contacts`, `quality`, `reachability`, `sim_check`

## Thin parts

For flat parts on a limited support use [`synthesize_thin_pinch`](../../../../../examples/mechanics/thin-pinch/README.md). It searches for a slide to the edge or a squeeze across opposite edges. The support is given in world coordinates. Plan again if the part or its surroundings moved.
