# ARS robot library

Robot packs for ARS: arms, grippers, dexterous hands, humanoids, mobile bases, sensors and their combinations. A scene references the
`manifest.json` of a pack. [CATALOG.md](../../docs/robots/CATALOG.md) lists every pack with its source, licence and status.

| Directory | Content |
|---|---|
| `arms/`, `grippers/`, `hands/`, `sensors/` | parts, and arms with a built-in gripper |
| `mobile_bases/`, `mobile_manipulators/`, `humanoids/`, `quadrupeds/` | mobile robots |
| `assemblies/` | parts already combined |
| `adapters/` | [mounting adapters](adapters/README.md) between parts |

A pack holds `manifest.json`, `semantics.json` (joints, tool frames, gripper channels), `part.json` (ports), `provenance.json` (sources,
file hashes, how each physical value was obtained) and a README. Packs from MuJoCo Menagerie read XML and meshes from the
`third_party/mujoco_menagerie` submodule; other packs keep their upstream files in their own directory.

## Usage

Run in the repository root. `<cache>` and `<out>` are absolute paths outside the repository.

```sh
ars robots prepare content/robots/assemblies/franka-panda-robotiq-2f85/manifest.json --source-root content/robots/assemblies/franka-panda-robotiq-2f85 --cache-root <cache>
ars robots assemble --arm content/robots/arms/franka-panda-nohand --gripper content/robots/grippers/robotiq-2f85 --name franka-panda-robotiq-2f85 --out <out> --source-root third_party/mujoco_menagerie --cache-root <cache> --reference-assets
```

`assemble` mounts by the ports in `part.json`; `--mount mount.json` gives an explicit transform instead. How ports and compositions
work: [ars.world.robots](../../src/ars/world/robots/README.md).

### Controller records

`controller.json` of a pack records the controller of the real device: control modes and gains, torque and speed limits, motors, heat,
protection and fault codes. [controller.template.json](controller.template.json) explains the fields (generated from
`ars.base.contracts.robots.controller`); [wuji-hand-2-right](hands/wuji-hand-2-right/controller.json) is a complete example. Every number
has a unit, a source and an evidence level; estimated and fitted numbers also have a range. What the maker does not publish goes into
`not_published`, and numbers of the pack model that differ from the device on purpose go into `simulation`.

`ars robots controller <manifest>` checks the record and compares it with `model.xml` and `part.json` joint by joint. With `--write` it
first rewrites the generated section of the pack README. `ars robots check` contains the same check. Composed packs and sealed scenes carry the file.

**Control mode.** The robot field `controller_mode` in a scene selects a mode of the record. Its gains are written into the actuators when the
model is prepared:

```json
{"name": "arm", "pack": "content/robots/arms/ur10e/manifest.json", "source_root": "...", "controller_mode": "servoj"}
```

- Without the field the robot keeps the servo of the pack model. A wrong name gives an error that lists the modes.
- Only modes with `kp` and `kd` can be selected. A mode with `ki` becomes a MuJoCo `<pid>` whose integral torque stays below `integral_limit`.
- A mode changes the control law, the torque limits and the joint damping. The actuator input is still the joint position.
- In a composed robot, all parts that have a mode of this name switch together. `{"<part prefix>": "<mode>"}` selects them one by one.
- The protective stop of the real arm is not simulated: a blocked arm keeps pushing, up to its torque limit.
- Where the maker publishes no gains, `tools/robots/servo_gains.py` estimates them from the tracking delay. The record marks them `estimated`.

**Motor model.** A pack whose record has motors, heat and protection can simulate motor current and temperature: `"motor_model": {}` on the
robot entry. It is off by default, and only the Wuji Hand 2 packs have the data. See
[motor heat and protection](../../src/ars/world/physics/README.md#motor-heat-and-protection).

### Recommended controller settings

A new scene should use the mode of the real robot: the second column of the table. `ars_scene_set_robots` and the robot configuration of real2sim write it for a new robot and leave the robots of the scene as they are. If you write the scene by hand, set `controller_mode` yourself.

- **Another mode.** For contact tasks (insert, wipe, push) and for policies learned from real recordings, take the soft or torque mode of the column "another mode is better". It must be the mode of the real robot during the recording.
- **Without the field** a robot keeps the servo of the pack model, because the recorded motions and trained policies of the examples were made with it. That servo lags more: about 0.10 s for the UR10e and 0.20 s for the UR5e, UR7e and UR3e, instead of 0.05 s. It also has no integral part: 1 kg in the hand lowers the tool by 1 to 3 mm, while a real position-controlled arm returns to the target.
- **Estimated values.** The last column names the fields that we estimated or chose. Range and basis are in the `controller.json` of the pack.

`ars robots controller <manifest>` prints the recommendation of one pack. `ars robots controller --write` rewrites the table.

<!-- recommended modes: generated by `ars robots controller --write`, do not edit -->
| robot | recommended `controller_mode` | why | another mode is better | our estimate or choice in that mode |
|---|---|---|---|---|
| [agilex-piper](arms/agilex-piper) | leave it out (the default) | the position control of the robot; its gains are not published, so ours are estimates |  | `kp`, `kd`, `torque`, `rotor_inertia`, `joint_friction` |
| [aubo-i5](arms/aubo-i5) | `servoJoint` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [boston-dynamics-spot-arm-fixed](arms/boston-dynamics-spot-arm-fixed) | leave it out (the default) | the joint command of the robot with the gains from the code of the maker |  | `rotor_inertia` |
| [dobot-cr5a](arms/dobot-cr5a) | `ServoJ` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [dobot-nova2](arms/dobot-nova2) | `ServoJ` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit`, `holds_weight` |
| [elite-cs66](arms/elite-cs66) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit`, `holds_weight` |
| [fairino-fr5](arms/fairino-fr5) | `ServoJ` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [fanuc-crx5ia](arms/fanuc-crx5ia) | `Stream Motion` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [fanuc-lrmate200id7l](arms/fanuc-lrmate200id7l) | `position` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [flexiv-rizon4](arms/flexiv-rizon4) | leave it out (the default) | the joint impedance of the robot; the stiffness is that of the MuJoCo Menagerie model, because the maker publishes none |  | `kp`, `kd`, `rotor_inertia` |
| [flexiv-rizon4s](arms/flexiv-rizon4s) | leave it out (the default) | the joint impedance of the robot; the stiffness is that of the MuJoCo Menagerie model, because the maker publishes none |  | `kp`, `kd`, `rotor_inertia` |
| [franka-fr3](arms/franka-fr3) | `joint_impedance` | the joint impedance inside the arm, with the stiffness of the examples of the maker | `policy_impedance`: policies trained on Polymetis or DROID recordings, and contact tasks: the arm gives way; `deoxys_impedance`: policies trained with Deoxys | `kd` |
| [franka-fr3-v2](arms/franka-fr3-v2) | `joint_impedance` | the joint impedance inside the arm, with the stiffness of the examples of the maker | `policy_impedance`: policies trained on Polymetis or DROID recordings, and contact tasks: the arm gives way; `deoxys_impedance`: policies trained with Deoxys | `kd` |
| [franka-panda](arms/franka-panda) | `joint_impedance` | the joint impedance inside the arm, with the stiffness of the examples of the maker | `policy_impedance`: policies trained on Polymetis or DROID recordings, and contact tasks: the arm gives way; `deoxys_impedance`: policies trained with Deoxys | `kd`, `viscous_friction` |
| [franka-panda-nohand](arms/franka-panda-nohand) | `joint_impedance` | the joint impedance inside the arm, with the stiffness of the examples of the maker | `policy_impedance`: policies trained on Polymetis or DROID recordings, and contact tasks: the arm gives way; `deoxys_impedance`: policies trained with Deoxys | `kd`, `viscous_friction` |
| [kinova-gen3](arms/kinova-gen3) | `position` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [kinova-gen3-6dof](arms/kinova-gen3-6dof) | `position` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [kinova-jaco2-j2n6s200](arms/kinova-jaco2-j2n6s200) | `position` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [koch-v1-1](arms/koch-v1-1) | leave it out (the default) | the position servo of the robot with the gains of its drives; it sags under load as the real one does |  | nothing |
| [kuka-iiwa-14](arms/kuka-iiwa-14) | `position` | the position mode of the arm: it follows with a short delay and holds the target under load | `joint_impedance`: contact tasks, and policies that need an arm that gives way | `kp`, `kd`, `ki`, `integral_limit` |
| [low-cost-robot-arm](arms/low-cost-robot-arm) | leave it out (the default) | the position servo of the robot with the gains of its drives; it sags under load as the real one does |  | nothing |
| [pollen-reachy2-left](arms/pollen-reachy2-left) | leave it out (the default) | the position control of the robot with the gains of the model of the maker |  | `kp`, `kd`, `torque`, `viscous_friction`, `joint_friction` |
| [pollen-reachy2-right](arms/pollen-reachy2-right) | leave it out (the default) | the position control of the robot with the gains of the model of the maker |  | `kp`, `kd`, `torque`, `viscous_friction`, `joint_friction` |
| [realman-rm75b](arms/realman-rm75b) | `CANFD pass-through` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [rethink-baxter-left](arms/rethink-baxter-left) | leave it out (the default) | the position control of the robot; the gains are our choice, made from the springs in its joints |  | `kp`, `kd`, `rotor_inertia`, `viscous_friction`, `torque` |
| [rethink-baxter-right](arms/rethink-baxter-right) | leave it out (the default) | the position control of the robot; the gains are our choice, made from the springs in its joints |  | `kp`, `kd`, `rotor_inertia`, `viscous_friction`, `torque` |
| [robotis-open-manipulator-x](arms/robotis-open-manipulator-x) | leave it out (the default) | the position servo of the robot with the gains of its drives; it sags under load as the real one does |  | `kp`, `kd` |
| [rokae-ar5-5-07l](arms/rokae-ar5-5-07l) | `joint position` | the position mode of the real controller: its integral part holds the arm at the target under load | `joint impedance`: contact tasks | `kp`, `kd`, `ki`, `integral_limit` |
| [rokae-ar5-5-07r](arms/rokae-ar5-5-07r) | `joint position` | the position mode of the real controller: its integral part holds the arm at the target under load | `joint impedance`: contact tasks | `kp`, `kd`, `ki`, `integral_limit` |
| [sawyer](arms/sawyer) | `position` | the position control of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [seeed-rebot-devarm](arms/seeed-rebot-devarm) | leave it out (the default) | the command of the drives with the gains of LeRobot; the arm sags under its weight as the real one does |  | `kp`, `kd`, `joint_friction`, `rotor_inertia`, `viscous_friction` |
| [so-arm100](arms/so-arm100) | leave it out (the default) | the position servo of the robot with the gains of LeRobot; it sags under load as the real one does |  | nothing |
| [so101](arms/so101) | leave it out (the default) | the position servo of the robot with the gains of LeRobot; it sags under load as the real one does |  | nothing |
| [tianji-marvin-m6s](arms/tianji-marvin-m6s) | leave it out (the default) | the joint impedance of the robot with published stiffness; the damping of the arm is our choice |  | `kd`, `rotor_inertia` |
| [tianji-marvin-m6s-nohand](arms/tianji-marvin-m6s-nohand) | leave it out (the default) | the joint impedance of the robot with published stiffness; the damping of the arm is our choice |  | `kd`, `rotor_inertia` |
| [trossen-wx250s](arms/trossen-wx250s) | leave it out (the default) | the position servo of the robot with the gains of its drives; it sags under load as the real one does |  | `kp`, `kd` |
| [ufactory-lite6](arms/ufactory-lite6) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ufactory-uf850](arms/ufactory-uf850) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ufactory-xarm6](arms/ufactory-xarm6) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ufactory-xarm6-pusher](arms/ufactory-xarm6-pusher) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ufactory-xarm7](arms/ufactory-xarm7) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ufactory-xarm7-nohand](arms/ufactory-xarm7-nohand) | `servo` | the position mode of the real controller: its integral part holds the arm at the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [unitree-z1](arms/unitree-z1) | leave it out (the default) | the low level command of the robot with the gains of its SDK |  | `rotor_inertia`, `joint_friction`, `viscous_friction` |
| [unitree-z1-gripper](arms/unitree-z1-gripper) | leave it out (the default) | the low level command of the robot with the gains of its SDK; the gains of the gripper are our choice |  | `rotor_inertia`, `joint_friction`, `viscous_friction`, `kp`, `kd`, `torque` |
| [ur10e](arms/ur10e) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load | `direct_torque`: contact tasks, and policies that send torques or need an arm that gives way | `kp`, `kd`, `ki`, `integral_limit` |
| [ur3](arms/ur3) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ur3e](arms/ur3e) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load | `direct_torque`: contact tasks, and policies that send torques or need an arm that gives way | `kp`, `kd`, `ki`, `integral_limit` |
| [ur5](arms/ur5) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [ur5e](arms/ur5e) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load | `direct_torque`: contact tasks, and policies that send torques or need an arm that gives way | `kp`, `kd`, `ki`, `integral_limit` |
| [ur7e](arms/ur7e) | `servoj` | the servo programs stream joint targets to on this arm: it follows with a short delay and holds the target under load | `direct_torque`: contact tasks, and policies that send torques or need an arm that gives way | `kp`, `kd`, `ki`, `integral_limit` |
| [yam-v1-linear-4310](arms/yam-v1-linear-4310) | leave it out (the default) | the command of the drives with the gains of the SDK |  | `joint_friction`, `viscous_friction` |
| [tianji-marvin-m6s-single](assemblies/tianji-marvin-m6s-single) | leave it out (the default) | the joint impedance of the robot with published stiffness; the damping of the arm is our choice |  | `kd`, `rotor_inertia` |
| [agibot-omnipicker](grippers/agibot-omnipicker) | leave it out (the default) | the only command the device takes; missing in the simulation: a grip force set per grasp, because the inner loop is not published, so the servo always closes with up to the full force |  | `kp`, `kd` |
| [changingtek-ctag2f90d](grippers/changingtek-ctag2f90d) | leave it out (the default) | the only command the device takes; missing in the simulation: a grip force set per grasp, because the inner loop is not published, so the servo always closes with up to the full force |  | `kp`, `kd` |
| [dh-ag95](grippers/dh-ag95) | leave it out (the default) | the only command the device takes; missing in the simulation: a grip force set per grasp, because the inner loop is not published, so the servo always closes with up to the full force |  | `kp`, `kd` |
| [franka-hand](grippers/franka-hand) | leave it out (the default) | missing in the simulation: the one-shot grasp command with a set speed and force of 30-70 N; the present position servo follows a stream of widths, which the real hand cannot do |  | nothing |
| [robotis-rh-p12-rn](grippers/robotis-rh-p12-rn) | leave it out (the default) | the mode in which the goal current sets the grip force; the gains are our choice |  | `kp`, `kd` |
| [ufactory-xarm-gripper](grippers/ufactory-xarm-gripper) | leave it out (the default) | the only command the device takes: a position and a speed, held with a fixed largest force; its speed is not published, so the simulation has no speed limit |  | `kp`, `kd`, `rotor_inertia` |
| [unitree-dex1-1](grippers/unitree-dex1-1) | leave it out (the default) | the position gains the maker sends to the motor |  | nothing |
| [leap-hand-right](hands/leap-hand-right) | leave it out (the default) | the mode of the software of the maker: the current limit protects the motors; torque limit and gains are estimates |  | `kp`, `kd` |
| [tetheria-aero-hand-open-right](hands/tetheria-aero-hand-open-right) | leave it out (the default) | the position command of the maker with its torque setting; the tendons keep a higher force limit than that setting gives |  | `kp`, `kd` |
| [unitree-g1-29dof](humanoids/unitree-g1-29dof) | leave it out (the default) | the joint command of the robot with the gains of the teleoperation code of the maker, for arm work on held legs | `arm command over the walking controller`: policies and recordings made while the walking controller of the robot ran | nothing |
| [unitree-g1-brainco](humanoids/unitree-g1-brainco) | leave it out (the default) | the joint command of the robot with the gains of the teleoperation code of the maker, for arm work on held legs; the BrainCo hand has no simulated mode of its own: its position command with speed and current limit runs on unpublished gains, so the servo of the pack stands in | `arm command over the walking controller`: policies and recordings made while the walking controller of the robot ran | nothing |
| [unitree-g1-dex3](humanoids/unitree-g1-dex3) | leave it out (the default) | the joint command of the robot with the gains of the teleoperation code of the maker, for arm work on held legs | `arm command over the walking controller`: policies and recordings made while the walking controller of the robot ran | nothing |
| [unitree-g1-inspire-ftp](humanoids/unitree-g1-inspire-ftp) | leave it out (the default) | the joint command of the robot with the gains of the teleoperation code of the maker, for arm work on held legs; the Inspire hand has no simulated mode of its own: its position command that stops at a set grip force runs on unpublished gains, so the servo of the pack stands in | `arm command over the walking controller`: policies and recordings made while the walking controller of the robot ran | nothing |
| [unitree-h1-inspire](humanoids/unitree-h1-inspire) | leave it out (the default) | the joint command of the robot with the gains of the teleoperation code of the maker, for arm work on held legs; the Inspire hand has no simulated mode of its own: its position command that stops at a set grip force runs on unpublished gains, so the servo of the pack stands in | `walking policy`: a walking policy drives the legs | nothing |
| [agilex-bunker](mobile_bases/agilex-bunker) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [agilex-hunter-2](mobile_bases/agilex-hunter-2) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [agilex-scout-2](mobile_bases/agilex-scout-2) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [agilex-scout-mini](mobile_bases/agilex-scout-mini) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [agilex-scout-mini-mecanum](mobile_bases/agilex-scout-mini-mecanum) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-dingo-d](mobile_bases/clearpath-dingo-d) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-husky-a200](mobile_bases/clearpath-husky-a200) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-husky-a300](mobile_bases/clearpath-husky-a300) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-jackal](mobile_bases/clearpath-jackal) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-ridgeback](mobile_bases/clearpath-ridgeback) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [clearpath-warthog](mobile_bases/clearpath-warthog) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [fetch-freight-100](mobile_bases/fetch-freight-100) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [hello-robot-stretch-3-base](mobile_bases/hello-robot-stretch-3-base) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [husarion-lynx](mobile_bases/husarion-lynx) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [husarion-panther](mobile_bases/husarion-panther) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [husarion-panther-mecanum](mobile_bases/husarion-panther-mecanum) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [husarion-rosbot-xl](mobile_bases/husarion-rosbot-xl) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [interbotix-locobot-kobuki](mobile_bases/interbotix-locobot-kobuki) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [irobot-create-3](mobile_bases/irobot-create-3) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [kobuki-small-battery](mobile_bases/kobuki-small-battery) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [mir-250](mobile_bases/mir-250) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [omron-ld-60](mobile_bases/omron-ld-60) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [omron-ld-90](mobile_bases/omron-ld-90) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [pal-pmb2](mobile_bases/pal-pmb2) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [pollen-reachy2-zuuu](mobile_bases/pollen-reachy2-zuuu) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [rainbow-rby1a-base](mobile_bases/rainbow-rby1a-base) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [rainbow-rby1m-base](mobile_bases/rainbow-rby1m-base) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [robotis-ffw-sg2](mobile_bases/robotis-ffw-sg2) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [stanford-tidybot-plus-plus](mobile_bases/stanford-tidybot-plus-plus) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [toyota-hsr-base](mobile_bases/toyota-hsr-base) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [trossen-slate](mobile_bases/trossen-slate) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [turtlebot4-standard](mobile_bases/turtlebot4-standard) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [willow-pr2-base](mobile_bases/willow-pr2-base) | leave it out (the default) | The real base takes speed commands, and the default model already does. |  | nothing |
| [agibot-g2](mobile_manipulators/agibot-g2) | leave it out (the default) | the position control of the robot; the gains are our choice, because the maker publishes none |  | `kp`, `kd` |
| [agibot-g2-nohand](mobile_manipulators/agibot-g2-nohand) | leave it out (the default) | the position control of the robot; the gains are our choice, because the maker publishes none |  | `kp`, `kd` |
| [astribot-s1](mobile_manipulators/astribot-s1) | leave it out (the default) | the position control of the robot; the gains are our choice, because the maker publishes none |  | `kp`, `kd` |
| [astribot-s1-nohand](mobile_manipulators/astribot-s1-nohand) | leave it out (the default) | the position control of the robot; the gains are our choice, because the maker publishes none |  | `kp`, `kd` |
| [rainbow-rby1a](mobile_manipulators/rainbow-rby1a) | `joint position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [rainbow-rby1a-nohand](mobile_manipulators/rainbow-rby1a-nohand) | `joint position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [rainbow-rby1m](mobile_manipulators/rainbow-rby1m) | `joint position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [rainbow-rby1m-nohand](mobile_manipulators/rainbow-rby1m-nohand) | `joint position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [robotis-ffw-sg2-whole](mobile_manipulators/robotis-ffw-sg2-whole) | `position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |
| [robotis-ffw-sg2-whole-nohand](mobile_manipulators/robotis-ffw-sg2-whole-nohand) | `position` | the position control in the drives of the robot: it follows with a short delay and holds the target under load |  | `kp`, `kd`, `ki`, `integral_limit` |

One simulated mode only, so nothing to choose: [robotis-omx](arms/robotis-omx), [robotis-omy-3m](arms/robotis-omy-3m), [trlc-dk1-follower](arms/trlc-dk1-follower), [trossen-wxai](arms/trossen-wxai), [yam](arms/yam), [sharpa-wave-left](hands/sharpa-wave-left), [sharpa-wave-right](hands/sharpa-wave-right), [wonik-allegro-right](hands/wonik-allegro-right), [wuji-hand-2-glove-left](hands/wuji-hand-2-glove-left), [wuji-hand-2-glove-right](hands/wuji-hand-2-glove-right), [wuji-hand-2-left](hands/wuji-hand-2-left), [wuji-hand-2-right](hands/wuji-hand-2-right).
<!-- recommended modes: end -->

## Conventions

- Lengths are metres, angles radians, masses kilograms. `initial_joints` are absolute joint positions.
- A gripper channel says what its command means. Robotiq 2F-85: `ctrl = 255 * closing`, 0 open, 1 closed. The 2F-140 and the xArm
  gripper take radians.
- The TCP of a two-finger gripper is the centre between the pads. The end-effector pose of a dataset can use another frame; the
  `mount.json` of a combination holds the fixed transform.
- Mounting plates are designs of this library, not certified parts of a vendor: 10 mm aluminium, centred on the flange. The Panda with
  2F-85 is mounted at −45° about Z, so the gripper has no net yaw relative to link 7.
- `prepare` reads the current content of referenced files. A missing file is an error; a changed one is not.

## Actuator and grip limits

Speed, torque and grip limits are the specification of the device, not the working point of a dataset. The declaration is described in
[ars.world.robots](../../src/ars/world/robots/README.md).

- Robotiq 2F-85: 235 N in total at the pads (117.5 N per finger). 2F-140: 125 N in total, 110–140 N over openings of 3–135 mm.
- DH AG-95: 160 N per finger. Franka Hand: 70 N continuous. PiKA: at most 19.6 N per finger.
- Provisional grip force: OmniPicker, Astribot S1, Galaxea G1Z, Galbot One, RB-Y1A/M, Rethink Electric, RH-P12-RN,
  Tianji Gento and Marvin, xArm, and all dexterous hands. Their input limits do not convert to one pad force at every opening.

## Robot index

`task.md` names a robot; `ars.world.robots.library.provision` finds the pack through the index below. Case, spaces and hyphens are ignored,
and both the body and the end effector must match when they are named. Without a match the agent composes the robot. A row has one of three
forms:

- **Assembly**: `entry`, `names`, `arm`, `gripper_pack`, `mount`, `gripper`, `arm_count: 1`.
- **Whole pack**: `entry`, `names`, `pack` (a directory with `manifest.json`), optionally `end_effectors`. It may hold several arms or
  hands. A pack with a floating base is refused.
- **Composition**: `entry`, `names`, `composition` (a composition file), optionally `end_effectors`.

Each whole pack or combination has a row here or a `not_provisionable` reason in [catalog.json](../../docs/robots/catalog.json), never both
(`tests.unit.test_robot_pack_catalog`).

```json robot-index
[
  {
    "entry": "aloha",
    "names": [
      "ALOHA 2"
    ],
    "pack": "content/robots/assemblies/aloha",
    "end_effectors": [
      "ALOHA 2 grippers"
    ]
  },
  {
    "entry": "trossen-vx300s",
    "names": [
      "ALOHA static",
      "ViperX 300",
      "Trossen ViperX 300"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/trossen-vx300s",
    "gripper": [
      "ALOHA parallel grippers",
      "ViperX gripper"
    ]
  },
  {
    "entry": "franka-panda-robotiq-2f85",
    "names": [
      "Franka Panda",
      "Panda",
      "DROID"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/franka-panda-nohand",
    "mount": "assemblies/franka-panda-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "flexiv-rizon4-robotiq-2f85",
    "names": [
      "Flexiv Rizon 4",
      "Flexiv Rizon4",
      "Rizon 4"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/flexiv-rizon4",
    "mount": "assemblies/flexiv-rizon4-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "sawyer-rethink-electric",
    "names": [
      "Rethink Sawyer",
      "Sawyer",
      "RoboTurk"
    ],
    "arm_count": 1,
    "gripper": [
      "Rethink electric gripper",
      "Rethink electric parallel gripper",
      "electric parallel gripper"
    ],
    "arm": "content/robots/arms/sawyer",
    "mount": "assemblies/sawyer-rethink-electric/mount.json",
    "gripper_pack": "grippers/rethink-electric-gripper"
  },
  {
    "entry": "universal-robots-ur5-robotiq-2f85",
    "names": [
      "UR5",
      "UR5 CB3",
      "Universal Robots UR5",
      "Berkeley Autolab UR5"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/ur5",
    "mount": "assemblies/universal-robots-ur5-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "unitree-z1-dex1",
    "names": [
      "Unitree Z1",
      "Z1"
    ],
    "arm_count": 1,
    "gripper": [
      "Unitree Dex1-1",
      "Dex1-1",
      "Dex1"
    ],
    "pack": "content/robots/assemblies/unitree-z1-dex1"
  },
  {
    "entry": "realman-rm75b-pika",
    "names": [
      "Realman RM75-B",
      "RM75B",
      "RM75-B"
    ],
    "arm_count": 1,
    "gripper": [
      "AgileX Pika",
      "Pika"
    ],
    "arm": "content/robots/arms/realman-rm75b",
    "mount": "assemblies/realman-rm75b-pika/mount.json",
    "gripper_pack": "grippers/agilex-pika"
  },
  {
    "entry": "dobot-cr5a-dh-ag95",
    "names": [
      "Dobot CR5A",
      "CR5A"
    ],
    "arm_count": 1,
    "gripper": [
      "DH-Robotics AG-95",
      "AG-95",
      "AG95"
    ],
    "arm": "content/robots/arms/dobot-cr5a",
    "mount": "assemblies/dobot-cr5a-dh-ag95/mount.json",
    "gripper_pack": "grippers/dh-ag95"
  },
  {
    "entry": "aubo-i5-ctag2f90d",
    "names": [
      "AUBO i5",
      "AUBO-i5",
      "aubo_i5"
    ],
    "arm_count": 1,
    "gripper": [
      "ChangingTek CTAG2F90-D",
      "CTAG2F90-D",
      "CTAG 2F-90",
      "ctag_2f90d"
    ],
    "arm": "content/robots/arms/aubo-i5",
    "mount": "assemblies/aubo-i5-ctag2f90d/mount.json",
    "gripper_pack": "grippers/changingtek-ctag2f90d"
  },
  {
    "entry": "kinova-gen3-robotiq-2f85",
    "names": [
      "Kinova Gen3 7-DoF",
      "Kinova Gen3 7DOF"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/kinova-gen3",
    "mount": "assemblies/kinova-gen3-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "kuka-iiwa-14-robotiq-2f85",
    "names": [
      "KUKA LBR iiwa 14",
      "KUKA iiwa 14"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/kuka-iiwa-14",
    "mount": "assemblies/kuka-iiwa-14-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "universal-robots-ur10e-robotiq-2f140",
    "names": [
      "Universal Robots UR10e",
      "UR10e"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-140",
      "2f140"
    ],
    "arm": "content/robots/arms/ur10e",
    "mount": "assemblies/universal-robots-ur10e-robotiq-2f140/mount.json",
    "gripper_pack": "grippers/robotiq-2f140"
  },
  {
    "entry": "ufactory-xarm6-gripper",
    "names": [
      "UFactory xArm6",
      "xArm6"
    ],
    "arm_count": 1,
    "gripper": [
      "xArm Gripper",
      "UFactory Gripper"
    ],
    "arm": "content/robots/arms/ufactory-xarm6",
    "mount": "assemblies/ufactory-xarm6-gripper/mount.json",
    "gripper_pack": "grippers/ufactory-xarm-gripper"
  },
  {
    "entry": "flexiv-rizon4-dh-ag95",
    "names": [
      "Flexiv Rizon 4",
      "Flexiv Rizon4",
      "Rizon 4"
    ],
    "arm_count": 1,
    "gripper": [
      "DH-Robotics AG-95",
      "DH AG-95",
      "AG-95",
      "AG95"
    ],
    "arm": "content/robots/arms/flexiv-rizon4",
    "mount": "assemblies/flexiv-rizon4-dh-ag95/mount.json",
    "gripper_pack": "grippers/dh-ag95"
  },
  {
    "entry": "kinova-gen3-6dof-robotiq-2f85",
    "names": [
      "Kinova Gen3 6-DoF",
      "Kinova Gen3 6DOF"
    ],
    "arm_count": 1,
    "gripper": [
      "Robotiq 2F-85",
      "2f85"
    ],
    "arm": "content/robots/arms/kinova-gen3-6dof",
    "mount": "assemblies/kinova-gen3-6dof-robotiq-2f85/mount.json",
    "gripper_pack": "grippers/robotiq-2f85"
  },
  {
    "entry": "ufactory-xarm7",
    "names": [
      "UFactory xArm7",
      "xArm7",
      "xArm 7"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/ufactory-xarm7"
  },
  {
    "entry": "trossen-wx250s",
    "names": [
      "Trossen WidowX 250",
      "WidowX 250",
      "WidowX 250s"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/trossen-wx250s"
  },
  {
    "entry": "google-robot-fixed",
    "names": [
      "Google Robot",
      "Everyday Robots"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/google-robot-fixed"
  },
  {
    "entry": "dlr-edan-surrogate",
    "names": [
      "DLR EDAN",
      "EDAN"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/dlr-edan-surrogate"
  },
  {
    "entry": "unitree-h1-inspire",
    "names": [
      "Unitree H1",
      "H1"
    ],
    "arm_count": 2,
    "pack": "content/robots/humanoids/unitree-h1-inspire",
    "gripper": [
      "Inspire hands",
      "Inspire"
    ]
  },
  {
    "entry": "unitree-g1-dex3",
    "names": [
      "Unitree G1",
      "G1"
    ],
    "arm_count": 2,
    "pack": "content/robots/humanoids/unitree-g1-dex3",
    "gripper": [
      "Dex3"
    ]
  },
  {
    "entry": "franka-fr3-duo",
    "names": [
      "Franka FR3 Duo",
      "FR3 Duo",
      "Franka Research 3 Duo"
    ],
    "arm_count": 2,
    "pack": "content/robots/assemblies/franka-fr3-duo",
    "gripper": [
      "Franka Hand"
    ]
  },
  {
    "entry": "unitree-g1-dex1-1",
    "names": [
      "Unitree G1",
      "G1"
    ],
    "composition": "assemblies/unitree-g1-dex1-1/composition.json",
    "end_effectors": [
      "Dex1-1",
      "Dex1"
    ]
  },
  {
    "entry": "kinova-jaco2-j2n6s200",
    "names": [
      "Kinova Jaco 2",
      "Jaco 2",
      "Jaco2",
      "j2n6s200"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/kinova-jaco2-j2n6s200"
  },
  {
    "entry": "agilex-nero",
    "names": [
      "AgileX NERO",
      "nero7_single_arm"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/agilex-nero"
  },
  {
    "entry": "agilex-piper-x",
    "names": [
      "AgileX PiPER X",
      "PiPER X",
      "piperx"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/agilex-piper-x"
  },
  {
    "entry": "i2rt-yam",
    "names": [
      "I2RT YAM",
      "i2rt_yam"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/yam"
  },
  {
    "entry": "arx-l5",
    "names": [
      "ARX L5",
      "ARX X5",
      "arx5"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/arx-l5"
  },
  {
    "entry": "robotis-omx",
    "names": [
      "ROBOTIS OMX",
      "OMX",
      "omx_follower",
      "omx_f"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/robotis-omx"
  },
  {
    "entry": "robotis-open-manipulator-x",
    "names": [
      "ROBOTIS OpenManipulator-X",
      "OpenManipulator-X",
      "Open Manipulator X"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/robotis-open-manipulator-x"
  },
  {
    "entry": "koch-v1-1",
    "names": [
      "Koch v1.1",
      "Koch",
      "koch_follower"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/koch-v1-1"
  },
  {
    "entry": "elephant-mycobot-280",
    "names": [
      "Elephant myCobot 280",
      "myCobot 280",
      "mycobot280"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/elephant-mycobot-280"
  },
  {
    "entry": "elephant-mycobot-320",
    "names": [
      "Elephant myCobot 320",
      "myCobot 320",
      "mycobot320"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/elephant-mycobot-320"
  },
  {
    "entry": "fairino-fr5",
    "names": [
      "FAIRINO FR5",
      "FR5"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/fairino-fr5"
  },
  {
    "entry": "ufactory-xarm6-pusher",
    "names": [
      "UFactory xArm6",
      "xArm6"
    ],
    "arm_count": 1,
    "pack": "content/robots/arms/ufactory-xarm6-pusher",
    "gripper": [
      "pusher",
      "stick"
    ]
  },
  {
    "entry": "trlc-dk1-follower",
    "names": [
      "TRLC DK1 follower"
    ],
    "pack": "content/robots/arms/trlc-dk1-follower",
    "gripper": [
      "DK1 parallel gripper"
    ],
    "arm_count": 1
  },
  {
    "entry": "tianji-marvin-m6s",
    "names": [
      "Tianji Marvin M6S",
      "Marvin Pro",
      "Tianji Marvin Pro"
    ],
    "arm_count": 2,
    "pack": "content/robots/arms/tianji-marvin-m6s",
    "gripper": [
      "Tianji TJ gripper",
      "TJ gripper"
    ]
  },
  {
    "entry": "tianji-marvin-m6s-single",
    "names": [
      "Tianji M6-S",
      "Marvin M6-S CCS"
    ],
    "arm_count": 1,
    "pack": "content/robots/assemblies/tianji-marvin-m6s-single",
    "gripper": [
      "Tianji TJ gripper",
      "TJ gripper"
    ]
  },
  {
    "entry": "yam-abc-kit",
    "names": [
      "YAM ABC station",
      "YAM ABC kit",
      "ABC station"
    ],
    "arm_count": 2,
    "pack": "content/robots/arms/yam-abc-kit",
    "gripper": [
      "YAM linear gripper",
      "flexible_4310"
    ]
  },
  {
    "entry": "arx-ac-one",
    "names": [
      "ARX AC One",
      "ARX AC-One",
      "AC one"
    ],
    "arm_count": 2,
    "pack": "content/robots/arms/arx-ac-one",
    "gripper": [
      "ARX gripper",
      "ARX parallel gripper"
    ]
  }
]
```

- `I2RT YAM` selects [yam](arms/yam/README.md). A bare `YAM` is not a name, because it could mean several arms.
- `ALOHA static` selects two [trossen-vx300s](arms/trossen-vx300s/README.md) instances; `replay_bindings.json` of that pack maps the left
  and right arm. `aloha` is the ALOHA 2 pack. Mobile ALOHA has no row.

## Dexterous hands

| Pack | Licence | Mass kg | Actuators / joints | Note |
|---|---|---|---|---|
| `leap-hand-right` | MIT; CAD CC BY-NC-SA | 0.75 | 16 / 16 | |
| `wonik-allegro-right` | BSD-2-Clause | 0.64 | 16 / 16 | |
| `sharpa-wave-right`, `sharpa-wave-left` | Apache-2.0 | 1.32 | 22 / 22 | |
| `sharpa-d01-hand-right`, `sharpa-d01-hand-left` | Apache-2.0 | 1.24 | 22 / 22 | taken from the Sharpa D01 robot |
| `tetheria-aero-hand-open-right` | Apache-2.0 | 0.45 | 7 / 16 | tendon driven, coupled joints |
| `shadow-hand-e-right` | Apache-2.0 | 3.79 | 20 / 24 | with forearm and two wrist joints |
| `shadow-dexee` | Apache-2.0 | 4.14 | 12 / 12 | status `surrogate`: position servos replace the PID actuators, so the hand sags at home |
| `wuji-hand-right`, `wuji-hand-left` | MIT | 0.52 | 20 / 20 | Wuji hand, first generation |
| `wuji-hand-2-right`, `wuji-hand-2-left` | MIT | 0.6874 | 20 / 20 | flange ISO 9409-1-50-4-M6 |
| `wuji-hand-2-glove-right`, `wuji-hand-2-glove-left` | MIT | 0.7832 | 20 / 20 | with soft glove; pad contact is estimated |

- **Frames**: `mount` lies on the wrist side of the palm. The +Z axis of `palm` is the palm normal and +X points to the fingers. `tcp_frames`
  lists the palm and every `<finger>_tip` in the frame of the original model. On an arm they become `hand__palm` and
  `hand/<finger>_tip`. A fingertip can be an IK target only when its joints have one position servo each.
- **On an arm**: the composer creates the adapter plate. It warns when hand and plate exceed the payload of the arm, and refuses a pair
  whose parts overlap at home. The Shadow E and DEX-EE weigh over 4 kg with the plate and overload small arms.
- **Checks**: `tests.integration.test_hand_library` tests hold, joint sweep and a grasp by contact and friction alone. The results are in
  the catalogue.
- **Regenerate**: `tools/robots/import_menagerie_hand.py <pack>/hand.json` writes the pack from its specification;
  `tools/robots/pack_look.py <pack>...` applies the `look` colours.
- **Known gap**: LEAP, Allegro, Aero, Shadow E, DEX-EE and the first Wuji hand declare no `actuator_limits`.

## Tests

`python -m unittest tests.integration.test_robot_library -v` checks references, loading, flange kinematics and that parts sit on their
flanges. `tests.integration.test_panda_2f85_acceptance` checks opening, motion, grasp and rest of the Panda with 2F-85. Set
`ARS_TEST_DEVICE=cpu` or `cuda:0`.

## Sources

`third_party/mujoco_menagerie` has one licence file per model. The other packs name their source, licence and changes in their README,
`SOURCE.md` and `provenance.json`.
