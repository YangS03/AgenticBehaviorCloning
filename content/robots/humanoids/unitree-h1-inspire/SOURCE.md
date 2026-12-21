# unitree-h1 upstream files

Raw upstream files, committed unchanged (no git LFS).

| repository | commit | license (first line of LICENSE, or unknown) | role |
|---|---|---|---|
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) | `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d` | BSD 3-Clause License | official MuJoCo H1 joint damping / armature (parameter evidence) |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3) | `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3` | unknown | motor armature / friction per actuator type (parameter evidence) |
| [unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/157ff950351e5f535e03c5d85a16b7d594b3dbcc) | `157ff950351e5f535e03c5d85a16b7d594b3dbcc` | BSD 3-Clause License | robot description: URDF + meshes (the pack source) |

Total 86 files, 67.6 MB.

The H1 visual meshes are COLLADA (.dae), which MuJoCo cannot load. The pack uses OBJ files converted from these .dae files (vertices and faces only, COLLADA unit and node transforms applied); the import read a derived URDF that differs from `h1_with_hand.urdf` only in those mesh suffixes. Collision geometry is the upstream STL and primitives.
Servo gains come from the HumanPlus deployment code that recorded the lerobot/unitreeh1_* data (cited, not committed): https://github.com/MarkFzp/humanplus/blob/ff7148903303ac2951857cf0b7df686d77323917/hardware/hardware_whole_body.py

| file | bytes | url |
|---|---|---|
| `unitree_mujoco/LICENSE` | 1559 | https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/LICENSE |
| `unitree_mujoco/unitree_robots/h1/h1.xml` | 18185 | https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/h1/h1.xml |
| `unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py` | 24164 | https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py |
| `unitree_ros/LICENSE` | 1558 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/LICENSE |
| `unitree_ros/robots/h1_description/CMakeLists.txt` | 292 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/CMakeLists.txt |
| `unitree_ros/robots/h1_description/doc/H1.png` | 863206 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/doc/H1.png |
| `unitree_ros/robots/h1_description/meshes/L_hand_base_link.dae` | 2299524 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/L_hand_base_link.dae |
| `unitree_ros/robots/h1_description/meshes/L_hand_base_link.STL` | 1448084 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/L_hand_base_link.STL |
| `unitree_ros/robots/h1_description/meshes/left_ankle_link.dae` | 704092 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_ankle_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_elbow_link.dae` | 5377248 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_elbow_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_hand_link.dae` | 199480 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_hand_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_hand_link.STL` | 147684 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_hand_link.STL |
| `unitree_ros/robots/h1_description/meshes/left_hip_pitch_link.dae` | 749254 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_hip_pitch_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_hip_roll_link.dae` | 1325852 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_hip_roll_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_hip_yaw_link.dae` | 1450207 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_hip_yaw_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_knee_link.dae` | 1028319 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_knee_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_shoulder_pitch_link.dae` | 1198488 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_shoulder_pitch_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_shoulder_roll_link.dae` | 1527461 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_shoulder_roll_link.dae |
| `unitree_ros/robots/h1_description/meshes/left_shoulder_yaw_link.dae` | 1082813 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/left_shoulder_yaw_link.dae |
| `unitree_ros/robots/h1_description/meshes/Link11_L.dae` | 67766 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link11_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link11_L.STL` | 46584 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link11_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link11_R.dae` | 67769 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link11_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link11_R.STL` | 46884 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link11_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link12_L.dae` | 1699178 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link12_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link12_L.STL` | 917284 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link12_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link12_R.dae` | 1703271 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link12_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link12_R.STL` | 921984 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link12_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link13_L.dae` | 899508 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link13_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link13_L.STL` | 488584 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link13_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link13_R.dae` | 897353 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link13_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link13_R.STL` | 483284 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link13_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link14_L.dae` | 241569 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link14_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link14_L.STL` | 155184 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link14_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link14_R.dae` | 240606 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link14_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link14_R.STL` | 155584 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link14_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link15_L.dae` | 718335 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link15_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link15_L.STL` | 407184 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link15_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link15_R.dae` | 727008 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link15_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link15_R.STL` | 411884 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link15_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link16_L.dae` | 607752 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link16_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link16_L.STL` | 329384 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link16_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link16_R.dae` | 620595 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link16_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link16_R.STL` | 335484 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link16_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link17_L.dae` | 718460 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link17_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link17_L.STL` | 407184 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link17_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link17_R.dae` | 727434 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link17_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link17_R.STL` | 411884 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link17_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link18_L.dae` | 297192 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link18_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link18_L.STL` | 182684 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link18_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link18_R.dae` | 294154 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link18_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link18_R.STL` | 182984 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link18_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link19_L.dae` | 718632 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link19_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link19_L.STL` | 407184 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link19_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link19_R.dae` | 727486 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link19_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link19_R.STL` | 411884 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link19_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link20_L.dae` | 606154 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link20_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link20_L.STL` | 329484 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link20_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link20_R.dae` | 618979 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link20_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link20_R.STL` | 334784 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link20_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link21_L.dae` | 718241 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link21_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link21_L.STL` | 407184 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link21_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link21_R.dae` | 727453 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link21_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link21_R.STL` | 411884 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link21_R.STL |
| `unitree_ros/robots/h1_description/meshes/Link22_L.dae` | 809469 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link22_L.dae |
| `unitree_ros/robots/h1_description/meshes/Link22_L.STL` | 413384 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link22_L.STL |
| `unitree_ros/robots/h1_description/meshes/Link22_R.dae` | 818608 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link22_R.dae |
| `unitree_ros/robots/h1_description/meshes/Link22_R.STL` | 416484 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/Link22_R.STL |
| `unitree_ros/robots/h1_description/meshes/logo_link.dae` | 164544 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/logo_link.dae |
| `unitree_ros/robots/h1_description/meshes/pelvis.dae` | 1075995 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/pelvis.dae |
| `unitree_ros/robots/h1_description/meshes/R_hand_base_link.dae` | 2328822 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/R_hand_base_link.dae |
| `unitree_ros/robots/h1_description/meshes/R_hand_base_link.STL` | 1472384 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/R_hand_base_link.STL |
| `unitree_ros/robots/h1_description/meshes/right_ankle_link.dae` | 704160 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_ankle_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_elbow_link.dae` | 5345608 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_elbow_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_hand_link.dae` | 199496 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_hand_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_hand_link.STL` | 147684 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_hand_link.STL |
| `unitree_ros/robots/h1_description/meshes/right_hip_pitch_link.dae` | 747803 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_hip_pitch_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_hip_roll_link.dae` | 1322626 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_hip_roll_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_hip_yaw_link.dae` | 1450359 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_hip_yaw_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_knee_link.dae` | 1025959 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_knee_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_shoulder_pitch_link.dae` | 1210171 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_shoulder_pitch_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_shoulder_roll_link.dae` | 1542614 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_shoulder_roll_link.dae |
| `unitree_ros/robots/h1_description/meshes/right_shoulder_yaw_link.dae` | 1090850 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/right_shoulder_yaw_link.dae |
| `unitree_ros/robots/h1_description/meshes/torso_link.dae` | 3000859 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/meshes/torso_link.dae |
| `unitree_ros/robots/h1_description/package.xml` | 470 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/package.xml |
| `unitree_ros/robots/h1_description/README.md` | 2100 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/README.md |
| `unitree_ros/robots/h1_description/urdf/h1_with_hand.urdf` | 62624 | https://raw.githubusercontent.com/unitreerobotics/unitree_ros/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/h1_description/urdf/h1_with_hand.urdf |
