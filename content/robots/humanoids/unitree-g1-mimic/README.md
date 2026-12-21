# unitree-g1-mimic

The Unitree G1 humanoid (29 DoF, rubber hands) on a floating base, exactly as mjlab trains whole-body motion tracking on it. ARS motion tracking (`src/ars/app/learning/tasks/motion_tracking`, config `examples/playground/g1-tracking/`) runs on this pack, so policies trained in mjlab (SuperMimic, BeyondMimic) and in ARS see the same robot.

## Sources and licences

- **Model.** The G1 scene that mjlab compiles for its tracking task ([HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1), task `SuperMimic-GenCoord-G1`, Apache-2.0). That scene is mjlab's `g1.xml` plus the actuators, armature and collision settings that `g1_constants.py` applies in Python.
- **Meshes.** They are not copied. `model.xml` loads them from the Menagerie submodule (`third_party/mujoco_menagerie/unitree_g1/assets`, BSD-3-Clause). They are listed in the `references` row of `provenance.json` and read by path.
- **Conversion.** `examples/playground/g1-tracking/make_pack.py` regenerates the pack from mjlab's compiled XML. It drops the terrain, lights, visual settings and mjlab's contact sensors; strips the `robot/` prefix; and renames mjlab's `init_state` keyframe (knees bent, pelvis at 0.76 m) to `home`.

## Actuators and collision

Every joint has one `<position>` actuator with the joint's name. The actuators are listed in mjlab's order, grouped by motor type, not in the Unitree SDK order. `semantics.json` groups the joints by limb.

The gains follow BeyondMimic's rule:

- armature = rotor inertia × gear²;
- kp = armature × ω², with ω = 10 Hz × 2π;
- kv = 2 × 2 × armature × ω (damping ratio 2);
- the force limit is the motor's effort limit.

| Motor (joints) | Armature (kg m²) | kp (N m/rad) | kv (N m s/rad) | Force limit (N m) |
|---|---:|---:|---:|---:|
| 7520-14 (hip pitch, hip yaw, waist yaw) | 0.0102 | 40.2 | 2.56 | 88 |
| 7520-22 (hip roll, knee) | 0.0251 | 99.1 | 6.31 | 139 |
| 5020 (shoulders, elbow, wrist roll) | 0.0036 | 14.3 | 0.91 | 25 |
| 4010 (wrist pitch, wrist yaw) | 0.0043 | 16.8 | 1.07 | 5 |
| 2 × 5020 (waist roll, waist pitch, ankles) | 0.0072 | 28.5 | 1.81 | 50 |

Collision uses 31 capsules and 2 spheres (pelvis, torso) on 18 bodies; the meshes are visual only. The 14 foot capsules have condim 3, friction 0.6 and priority 1. The other 19 geoms have condim 1 (frictionless). Four contact excludes filter self-collision.

## Differences from unitree-g1-loco

`unitree-g1-loco` is the same Menagerie robot driven by the unitree_rl_lab velocity policy. Each pack keeps the drive its policy was trained on:

- **Gains.** loco uses unitree_rl_lab's `deploy.yaml` kp/kv (for example hip pitch 100 / 2), armature 0.01 everywhere and the SDK actuator order. mimic uses the armature-derived gains above and mjlab's actuator order.
- **Collision.** loco collides with the meshes of every visual body. mimic collides with mjlab's capsule set.

## Physics

- **Control.** Motion tracking runs at 50 Hz with 4 substeps of 5 ms, implicitfast, a pyramidal cone, impratio 1 and 10 solver iterations, as mjlab trains (`PHYSICS` in `motion_tracking/env.py`).
- **Verified step.** None. The checklist needs a fixed or driven base, and this floating robot has no drive. `part.json` therefore has no
  `verified_timestep_s`, and composition and binding refuse the pack.
- **Contacts.** ARS applies its own contact solref/solimp to geoms that keep the MuJoCo defaults; mjlab does not.
- **Agreement with mjlab.** A policy trained in mjlab gives the same mean return in ARS (0.868 on 40 LAFAN1 clips, no failures). Single
  steps differ mostly where contacts change.
