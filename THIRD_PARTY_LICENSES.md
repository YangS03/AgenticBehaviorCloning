# Third-party licences

This file lists every third-party asset shipped in this release (robot, gripper, hand, base and sensor packs, example and scene models, textures, HDRIs, vendored web code) with its upstream, the licence the upstream states, and what this repository does to meet it. It records what the sources say. It is not legal advice.

> **Non-commercial and share-alike parts.** A few assets are licensed for non-commercial use only and/or share-alike (CC BY-NC-SA 4.0, CC BY-NC 4.0, CC BY-NC-ND 4.0). They are marked **NC** below. ARS is an academic, non-commercial research project; if you reuse this repository for any commercial purpose, check every row marked NC (or class b/c/d) first. Modified versions of share-alike assets must be released under the same licence.

## Classes

- **a**: free to redistribute; conditions met by shipping the licence text and copyright notice (done in the pack, or via the git submodule for Menagerie models).
- **b**: redistributable with extra conditions (non-commercial, share-alike, GPL copyleft, MPL file-level copyleft); the condition is stated in the row.
- **c**: no licence found in the source we read; the pack is kept and the gap is listed under "Open items" below.
- **d**: the source explicitly restricts what we do with it; kept and listed under "Open items".

Robot library packs (281, all listed): a=232, b=8, c=40, d=1.

## Packs with restrictions or without a stated licence

These packs stay in the release. What the sources say, without a legal conclusion. If you are a rights holder and want a pack changed or removed, please open an issue in this repository on GitHub.

- **toyota-hsr-base** (CC BY-NC-ND 4.0, non-commercial, no derivatives). The meshes come from https://github.com/ToyotaResearchInstitute/hsr_meshes (licence text: "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International Public License"). Please note: this pack contains derived meshes (a convex-hull collision mesh and simplified `*_light.obj` files made by ARS from the originals). The unmodified originals are at the link above. The URDF part (hsr_description) is BSD-3-Clause-Clear.
- **segway-rmp-440-le** (custom Segway licence). The licence text says the files are "for use solely and exclusively with Segway products". Source: https://github.com/sri-robotics/segwayrmp (33d536b).
- **dlr-edan-surrogate** (two contradictory licences at the source). https://github.com/CentroEPiaggio/kuka-lwr (f9b638a) has a LICENSE file with the Unlicense (public domain), while lwr_description/package.xml says "GPLv2". Both texts are in the pack. If the GPL statement is the right one, its copyleft conditions apply to the arm model and meshes.
- **fetch-freight-100** (CC BY-NC-SA 4.0, non-commercial, share-alike). https://github.com/fetchrobotics/fetch_ros (d22b98f) has no LICENSE file; fetch_description/package.xml says "CreativeCommons-Attribution-NonCommercial-ShareAlike-4.0-International". Our changes to the model stay under the same licence.
- **kuka-youbot-base** (GPL-3.0). https://github.com/a2s-institute/youbot_description (cffac5d) has no LICENSE file; its package.xml says "GPLv3". The pack stays under GPL-3.0, with the licence text in the pack, including our changes to it.
- **No licence file at the source** (class c). The source has no licence file; where its package.xml has a licence tag it is quoted: AgileX bases (package.xml says BSD for scout_description and ranger_mini_v3, TODO for bunker, tracer, tracer_mini), Galaxea (BSD), Adept/MobileRobots Pioneer, Powerbot, Seekur (BSD), Omron LD-60/90 (BSD), Kobuki (BSD), PR2 base (BSD), Neobotix MPO-500 (BSD), Fairino FR5 (TODO), DH-Robotics AG95 (no tag), Trossen SLATE housing (no licence text found), agilex-scout-mini-mecanum (vendor STEP download, no licence text read), and arx-ac-one (no licence file found at the source). Exact packs: see the table (class c).

## Changes made by ARS

Meshes taken from upstream were converted to the formats the library uses (OBJ/STL/GLB), simplified (decimation), split or merged by material, and given convex-hull collision parts. Per-file source hashes and each operation are in the pack's `provenance.json`. URDF/MJCF files were rewritten into ARS packs (`part.json`, `manifest.json`, `semantics.json`). Where an upstream condition asks that changes be indicated (CC BY, Apache-2.0, MPL-2.0), this section and the per-pack provenance are that indication.

## Upstreams (robot library)

| Upstream | Source | Commit or version | Licence | Class | Note |
|---|---|---|---|---|---|
| irsl-sbu/amr-ros-config (fork of MobileRobots/amr-ros-config) | https://github.com/irsl-sbu/amr-ros-config | 3fc4a79 | none found | c | No LICENSE file; description/package.xml says "BSD". MobileRobots/amr-ros-config (original) has no LICENSE file either. |
| AgibotTech/genie_sim | https://github.com/AgibotTech/genie_sim | a3995e92 | MPL-2.0 | b | Upstream LICENSE only says that source/geniesim and source/data_collection are under MPL 2.0; it ships no MPL text. Files taken from it stay under MPL-2.0 and our changes to them must be offered in source form. Evidence: "All the data and code within `source/geniesim` and `source/data_collection` are under Mozilla Public License 2.0" |
| AgibotTech/genie_sim_robot_model | https://github.com/AgibotTech/genie_sim_robot_model | fb6de335 | Apache-2.0 | a | Pack already carries the Apache-2.0 text. |
| agibot-world/GenieSimAssets (Hugging Face dataset) | https://huggingface.co/datasets/agibot-world/GenieSimAssets | ae02014f | CC-BY-NC-SA-4.0 | b | Non-commercial, share-alike. The dataset page is gated by an access agreement; check that taking the meshes into this repository is covered. Evidence: "within this repo are under CC BY-NC-SA 4.0" (dataset card) |
| agilexrobotics/ugv_gazebo_sim | https://github.com/agilexrobotics/ugv_gazebo_sim | 27633a95 | none found | c | No LICENSE/COPYING file anywhere in the pinned tree (623 paths checked); package.xml of scout_description, ranger_mini_v3 says "BSD", bunker_description, tracer_description and tracer_mini say "TODO". |
| agilexrobotics/agx_arm_urdf | https://github.com/agilexrobotics/agx_arm_urdf | 680fa925 | MIT | a |  |
| agilexrobotics/pika_ros | https://github.com/agilexrobotics/pika_ros | 1ec77880 | BSD-3-Clause | a | Copyright line names Tixiao Shan (upstream text kept as is). |
| scengrobotics.com Scout Mini Mecanum STEP download | https://www.scengrobotics.com/downloads/scout-mini/Scout-Mini-Mecanum-3D.stp | - | none found | c | A vendor CAD download page; no licence text was looked at for that file. |
| TATP-233/DISCOVERSE | https://github.com/TATP-233/DISCOVERSE | d67f47c0 | MIT | a |  |
| newton-physics/newton-assets | https://github.com/newton-physics/newton-assets | 50157c6 | Apache-2.0 (root); per-model files in subfolders | a |  |
| ARXroboticsX/ARX_Model (AC one URDF) | https://github.com/ARXroboticsX/ARX_Model/tree/a45e8dbb/AC%20one/URDF | a45e8dbb | none found | c | No licence file found at the source (the official ARX_Model repository); files come from the AC one.7z archive in that repository. |
| Astribot-Dev/astribot_descriptions | https://github.com/Astribot-Dev/astribot_descriptions | HEAD | Apache-2.0 | a |  |
| AuboRobot/aubo_robot | https://github.com/AuboRobot/aubo_robot | 32210c0b | BSD-3-Clause | a | Upstream text has no copyright line. |
| Ice_Panda/changingtek (gitee) | https://gitee.com/Ice_Panda/changingtek | dd27be09 | BSD-2-Clause | a |  |
| timqian/bambot | https://github.com/timqian/bambot | eba23eb2 | Apache-2.0 | a |  |
| google-deepmind/mujoco_playground | https://github.com/google-deepmind/mujoco_playground | 380e5bd | Apache-2.0 | a |  |
| clearpathrobotics/clearpath_common | https://github.com/clearpathrobotics/clearpath_common | ca416eaf | BSD-3-Clause | a |  |
| DH-Robotics/dh_gripper_ros | https://github.com/DH-Robotics/dh_gripper_ros | f59f9c2f | none found | c | No LICENSE file in the pinned tree (185 paths); catalogue said "BSD (package.xml)" but no package.xml licence tag was found in dh_robotics_ag95_gripper. |
| Dobot-Arm/DOBOT_6Axis_ROS2_V4 | https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4 | 7807ef8f | MIT | a |  |
| CentroEPiaggio/kuka-lwr (lwr_description) | https://github.com/CentroEPiaggio/kuka-lwr | f9b638a3 | Unlicense (LICENSE file) / GPLv2 (package.xml) | b | The two declarations contradict each other; both texts are shipped in the pack. |
| elephantrobotics/mycobot_ros | https://github.com/elephantrobotics/mycobot_ros | c0d6fbe8 | BSD-3-Clause | a | Upstream text still has the template placeholder "[fullname]" as copyright holder; kept verbatim. |
| Elite-Robots/Elite_Robots_CS_ROS2_Driver | https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver | 3e9e8ca8 | Apache-2.0 | a |  |
| enactic/openarm_mujoco | https://github.com/enactic/openarm_mujoco | 1daab06 | Apache-2.0 | a |  |
| FAIR-INNOVATION/frcobot_ros2 | https://github.com/FAIR-INNOVATION/frcobot_ros2 | eb6d7ce4 | none found | c | No LICENSE file (604 paths); fairino_description/package.xml says "TODO: License declaration". |
| ros-industrial/fanuc and fanuc_experimental | https://github.com/ros-industrial/fanuc | d8f42bd / bc60245 | BSD-3-Clause | a | fanuc_experimental LICENSE has the same form (2012-2014 TU Delft Robotics Institute). |
| frankarobotics/franka_description | https://github.com/frankarobotics/franka_description | 7aeeddc4 | Apache-2.0 | a | Apache-2.0 NOTICE file copied as well. |
| userguide-galaxea/robot_descriptions | https://github.com/userguide-galaxea/robot_descriptions | 72008ea9 | none found | c | No LICENSE file in the pinned tree; package.xml of r1_description, a1_description, a1x_description says "BSD". |
| fetchrobotics/fetch_ros (fetch_description) | https://github.com/fetchrobotics/fetch_ros | d22b98f | CC-BY-NC-SA-4.0 | b | Non-commercial, share-alike. No LICENSE file; evidence: fetch_description/package.xml "CreativeCommons-Attribution-NonCommercial-ShareAlike-4.0-International". |
| GalaxyGeneralRobotics/galbot_one_golf_description | https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description | 2d496b05 | Apache-2.0 | a | Catalogue source field names Galbot-Open-Source/...; the pack SOURCE.md and the repository that answers are GalaxyGeneralRobotics/... |
| robot-descriptions/halodi-robot-models | https://github.com/robot-descriptions/halodi-robot-models | 5d1d5eb | Apache-2.0 | a |  |
| husarion/husarion_ugv_ros | https://github.com/husarion/husarion_ugv_ros | 559e784 | Apache-2.0 | a |  |
| husarion/rosbot_ros | https://github.com/husarion/rosbot_ros | 30ef72f | Apache-2.0 | a |  |
| a2s-institute/youbot_description | https://github.com/a2s-institute/youbot_description | cffac5de | GPL-3.0 | b | Copyleft: the model and our changes to it stay under GPL-3.0. No LICENSE file; evidence: package.xml "GPLv3". |
| realsenseai/realsense-ros (realsense2_description) | https://github.com/realsenseai/realsense-ros | ros2-master (branch) | Apache-2.0 | a | Pack records the default-branch URL, no commit; text read at ros2-master. |
| Interbotix/interbotix_ros_rovers | https://github.com/Interbotix/interbotix_ros_rovers | b1b5a18 | BSD-3-Clause | a |  |
| kobuki-base/kobuki_ros (kobuki_description) | https://github.com/kobuki-base/kobuki_ros | e1fbf7b | none found | c | No LICENSE in kobuki_description; its package.xml says "BSD". LICENSE files exist only in kobuki_node, kobuki_random_walker, kobuki_testsuite. |
| iRobotEducation/create3_sim | https://github.com/iRobotEducation/create3_sim | 6c30584 | BSD-3-Clause | a |  |
| Kinovarobotics/ros_kortex | https://github.com/Kinovarobotics/ros_kortex | c3280d8 | BSD-3-Clause | a |  |
| Kinovarobotics/kinova-ros | https://github.com/Kinovarobotics/kinova-ros | 924781d | BSD-3-Clause | a |  |
| stoic-roboticist/kmriiwa_ws_devel | https://github.com/stoic-roboticist/kmriiwa_ws_devel | 582c2477 | Apache-2.0 | a |  |
| leap-hand/LEAP_Hand_API (CAD) via LEAP_Hand_Sim, dex-urdf, Menagerie | https://github.com/leap-hand/LEAP_Hand_API | default branch | MIT (model chain) / CC-BY-NC-SA (CAD) | b | Menagerie model is MIT (Copyright 2023 Ananye Agarwal, from LEAP_Hand_Sim); the LEAP API repo README says the CAD is CC BY-NC-SA and its LICENSE file says CC BY-NC 4.0. The two repaired fingertip meshes (distal.obj, thumb_distal.obj) come from Menagerie leap_hand/assets @6da8b971 (MIT); they derive from the same CAD chain, so the CC BY-NC-SA condition is carried here: attribution (Shaw, Agarwal, Pathak), licence text, changes noted, share-alike for modified versions. Evidence: "CAD: CC BY-NC-SA (non-commercial use with attribution)" (LEAP_Hand_API readme) |
| SIGRobotics-UIUC/LeKiwi | https://github.com/SIGRobotics-UIUC/LeKiwi | efa608d7 | Apache-2.0 | a |  |
| limxdynamics/robot-description | https://github.com/limxdynamics/robot-description | 8e44031 | Apache-2.0 | a | package.xml says "TODO"; repo LICENSE and README say Apache-2.0. |
| limxdynamics/tron1-rl-deploy-python | https://github.com/limxdynamics/tron1-rl-deploy-python | f15f783 | Apache-2.0 | a |  |
| luxonis/depthai-ros (depthai_descriptions) | https://github.com/luxonis/depthai-ros | 887248d7 | MIT | a |  |
| DFKI-NI/mir_robot | https://github.com/DFKI-NI/mir_robot | 0f32785 | BSD-3-Clause | a |  |
| neobotix/neo_simulation2 | https://github.com/neobotix/neo_simulation2 | 8320414 | MIT | a | MPO-700 pack meshes (BODY, WHEEL, HEAD .dae) are byte-identical (sha256) to neobotix/neo_simulation2@8320414 robots/mpo_700/meshes, which has an MIT LICENSE; MPO-500 BODY-NEW/WHEEL are not in that repo. |
| neobotix/neo_mpo_500-2 and neo_mpo_700-2 | https://github.com/neobotix/neo_mpo_500-2 | 8f0c77ca / 0fd7fca5 | none found | c | No LICENSE file in either repository; package.xml says "BSD". neobotix/neo_simulation2 (MIT) holds a mpo_500 model. |
| NVIDIA-ISAAC-ROS/nova_carter | https://github.com/NVIDIA-ISAAC-ROS/nova_carter | cb00eb3 | Apache-2.0 | a |  |
| OmronAPAC/Omron_LD_ROS_Package | https://github.com/OmronAPAC/Omron_LD_ROS_Package | 1410ce8 | none found | c | No LICENSE file; src/ld_visualisation/package.xml says "BSD". |
| orbbec/OrbbecSDK_ROS2 (orbbec_description) | https://github.com/orbbec/OrbbecSDK_ROS2 | main (branch) | Apache-2.0 | a | Pack records the main-branch URL, no commit; text read at main. NOTICE copied as well. |
| pal-robotics/pmb2_robot | https://github.com/pal-robotics/pmb2_robot | e658413 | Apache-2.0 | a |  |
| pal-robotics/omni_base_robot | https://github.com/pal-robotics/omni_base_robot | 70fa272c | Apache-2.0 | a |  |
| pollen-robotics/reachy2_mujoco | https://github.com/pollen-robotics/reachy2_mujoco | f6d8284e | Apache-2.0 | a |  |
| pollen-robotics/zuuu_description | https://github.com/pollen-robotics/zuuu_description | a17793e5 | Apache-2.0 | a | package.xml of the repo says "TODO: License declaration"; the repo LICENSE file is Apache-2.0. |
| RealManRobot/rm_robot | https://github.com/RealManRobot/rm_robot | 62869d45 | Apache-2.0 | a |  |
| RethinkRobotics/baxter_common | https://github.com/RethinkRobotics/baxter_common | 6c4b0f37 | BSD-3-Clause | a |  |
| RethinkRobotics/intera_common | https://github.com/RethinkRobotics/intera_common | a298fec0 | Apache-2.0 | a |  |
| PickNikRobotics/ros2_robotiq_gripper | https://github.com/PickNikRobotics/ros2_robotiq_gripper | a74d007d | BSD-3-Clause | a |  |
| ROBOTIS-GIT/ai_worker | https://github.com/ROBOTIS-GIT/ai_worker | fa17f6dc | Apache-2.0 | a |  |
| ROBOTIS-GIT/robotis_mujoco_menagerie | https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie | d8344c0d | Apache-2.0 | a |  |
| RobotnikAutomation/robotnik_description | https://github.com/RobotnikAutomation/robotnik_description | 48b4d3cb | BSD-3-Clause | a |  |
| RobotnikAutomation/summit_xl_common | https://github.com/RobotnikAutomation/summit_xl_common | bb11a00 | BSD-2-Clause (two clauses) | a | Text has two conditions (BSD-2-Clause form). |
| RokaeRobot/rokae_ros2 | https://github.com/RokaeRobot/rokae_ros2 | d6a508c3 | Apache-2.0 | a |  |
| sri-robotics/segwayrmp | https://github.com/sri-robotics/segwayrmp | 33d536b | Segway Software License Agreement (custom) | c | Text restricts use to Segway products. Evidence: "intended and supplied to you ... for use solely and exclusively with Segway products" |
| sharpa-robotics/sharpa-urdf-usd-xml | https://github.com/sharpa-robotics/sharpa-urdf-usd-xml | 8007f8ab | Apache-2.0 | a |  |
| jrl-umi3218/pepper_description | https://github.com/jrl-umi3218/pepper_description | b953b44c | BSD-2-Clause | a | The repo LICENSE file is BSD-2-Clause; its package.xml says "Apache 2.0". Two declarations differ; the LICENSE file is used here. |
| jimmyyhwu/tidybot2 | https://github.com/jimmyyhwu/tidybot2 | c8dd238 | MIT | a |  |
| stereolabs/zed-ros2-description | https://github.com/stereolabs/zed-ros2-description | main (branch) | Apache-2.0 | a | Pack records the main-branch URL, no commit. |
| tianjizn/robot-assets | https://github.com/tianjizn/robot-assets | default branch | CC-BY-4.0 | a | Attribution required; changes must be indicated. |
| ToyotaResearchInstitute/hsr_description | https://github.com/ToyotaResearchInstitute/hsr_description | 9281be0 | BSD-3-Clause-Clear | a |  |
| ToyotaResearchInstitute/hsr_meshes | https://github.com/ToyotaResearchInstitute/hsr_meshes | 2d831996 | CC-BY-NC-ND-4.0 | d | Meshes may not be distributed once modified (NoDerivatives). Evidence: "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International Public License" (hsr_meshes/LICENSE.txt, package.xml) |
| robot-learning-co/trlc-dk1 | https://github.com/robot-learning-co/trlc-dk1 | 12f5368a | Apache-2.0 | a |  |
| TrossenRobotics/trossen_arm_description | https://github.com/TrossenRobotics/trossen_arm_description | 1f36d47 | BSD-3-Clause | a | Chassis CAD terms of the SLATE base: the catalogue says "chassis CAD terms unverified" (see notes of pack). |
| Trossen SLATE housing CAD (docs.trossenrobotics.com download) | https://docs.trossenrobotics.com | - | none found | c | Housing geometry comes from a vendor documentation download; no licence text for that download was found. trossen_arm_description (BSD-3) covers only the arm. |
| turtlebot/turtlebot4 | https://github.com/turtlebot/turtlebot4 | 7fd29fb | Apache-2.0 | a |  |
| xArm-Developer/xarm_ros2 | https://github.com/xArm-Developer/xarm_ros2 | ac736c92 | BSD-3-Clause | a |  |
| unitreerobotics/unitree_ros | https://github.com/unitreerobotics/unitree_ros | 157ff95 | BSD-3-Clause | a |  |
| unitreerobotics/unitree_rl_lab | https://github.com/unitreerobotics/unitree_rl_lab | 4960b84 | Apache-2.0 | a |  |
| HybridRobotics/mjlab_research | https://github.com/HybridRobotics/mjlab_research | 379c55e | Apache-2.0 | a |  |
| UniversalRobots/Universal_Robots_ROS2_Description | https://github.com/UniversalRobots/Universal_Robots_ROS2_Description | 0eb1a861 | BSD-3-Clause | a | Only the UR8 Long, UR15/18/20/30, UR10g/17g/18g and Smart Panel meshes fall under UR "Graphical Documentation" terms; the UR3/3e/5/5e/7e/10e models shipped here are BSD-3-Clause. |
| PR2/pr2_common | https://github.com/PR2/pr2_common | 9a8e4fbc | none found | c | No LICENSE file; pr2_description/package.xml says "BSD". |
| wuji-technology/wuji-description | https://github.com/wuji-technology/wuji-description | 21af8a04 | MIT | a |  |
| wuji-technology/wuji-hand-description | https://github.com/wuji-technology/wuji-hand-description | bbc2f64e | MIT | a |  |
| Vector-Wangel/XLeRobot | https://github.com/Vector-Wangel/XLeRobot | de51ed3 | Apache-2.0 | a |  |
| i2rt-robotics/yam-abc-reproduce | https://github.com/i2rt-robotics/yam-abc-reproduce | 7d9f9d13 | Apache-2.0 | a | Text read at the repository default branch; the pinned commit was not re-read. |
| google-deepmind/mujoco_menagerie (42 model folders, git submodule third_party/mujoco_menagerie) | https://github.com/google-deepmind/mujoco_menagerie | c78175e (submodule); packs were imported at 6da8b971, model LICENSE texts identical | per model folder: Apache-2.0 19, BSD-2-Clause 2, BSD-3-Clause 17, MIT 4 | a | Each model folder carries its own LICENSE in the submodule. |
| ARS-authored | this repository | - | MIT (repository LICENSE) | a | Adapters and procedural sensor bodies; no third-party model. |

## Robot library packs

Licence texts are in the pack folder (file named in the last column) unless the pack ships no meshes and only references a Menagerie model.

| Pack | Category | Class | Upstream(s) | Licence | Licence file |
|---|---|---|---|---|---|
| adept-pioneer-3dx | mobile_bases | c | irsl-sbu/amr-ros-config | none found | - |
| adept-powerbot | mobile_bases | c | irsl-sbu/amr-ros-config | none found | - |
| adept-powerbot-ur5e | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| agibot-g2 | mobile_manipulators | b | AgibotTech/genie_sim, AgibotTech/genie_sim_robot_model | MPL-2.0; Apache-2.0 | LICENSE |
| agibot-g2-base | mobile_bases | b | AgibotTech/genie_sim, agibot-world/GenieSimAssets | MPL-2.0; CC-BY-NC-SA-4.0 **NC** | LICENSE, LICENSE.MPL-2.0 |
| agibot-g2-nohand | mobile_manipulators | b | AgibotTech/genie_sim, AgibotTech/genie_sim_robot_model | MPL-2.0; Apache-2.0 | - |
| agibot-omnipicker | grippers | b | AgibotTech/genie_sim, AgibotTech/genie_sim_robot_model | MPL-2.0; Apache-2.0 | - |
| agilex-bunker | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-bunker-mini-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-bunker-pro-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-hunter-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-hunter-se | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-nero | arms | a | agilexrobotics/agx_arm_urdf | MIT | LICENSE |
| agilex-pika | grippers | a | agilexrobotics/pika_ros | BSD-3-Clause | LICENSE |
| agilex-piper | arms | a | Menagerie/agilex_piper | MIT (Menagerie) | third_party/mujoco_menagerie/agilex_piper/LICENSE |
| agilex-piper-x | arms | a | agilexrobotics/agx_arm_urdf | MIT | LICENSE |
| agilex-ranger | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-ranger-air | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-ranger-delta | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-ranger-kinova-gen3 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| agilex-ranger-mini-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-ranger-mini-3 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-scout-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-scout-mini | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-scout-mini-mecanum | mobile_bases | c | scengrobotics.com Scout Mini Mecanum STEP download | none found | - |
| agilex-tracer-2 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-tracer-mini | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| agilex-tracer-v1 | mobile_bases | c | agilexrobotics/ugv_gazebo_sim | none found | - |
| airbot-g2-gripper | grippers | a | TATP-233/DISCOVERSE | MIT | - |
| airbot-mmk2 | mobile_manipulators | a | TATP-233/DISCOVERSE | MIT | LICENSE |
| airbot-mmk2-nohand | mobile_manipulators | a | TATP-233/DISCOVERSE | MIT | - |
| alliedvision-alvium-1800-u-158 | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| aloha | assemblies | a | Menagerie/aloha | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/aloha/LICENSE |
| anybotics-anymal-c-loco | quadrupeds | a | newton-physics/newton-assets, Menagerie/anybotics_anymal_c | Apache-2.0 (root); per-model files in subfolders; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/anybotics_anymal_c/LICENSE |
| arducam-b0469 | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| arx-ac-one | arms | c | ARXroboticsX/ARX_Model | none found | - |
| arx-l5 | arms | a | Menagerie/arx_l5 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/arx_l5/LICENSE |
| astribot-s1 | mobile_manipulators | a | Astribot-Dev/astribot_descriptions | Apache-2.0 | LICENSE |
| astribot-s1-gripper | grippers | a | Astribot-Dev/astribot_descriptions | Apache-2.0 | - |
| astribot-s1-nohand | mobile_manipulators | a | Astribot-Dev/astribot_descriptions | Apache-2.0 | - |
| aubo-i5 | arms | a | AuboRobot/aubo_robot | BSD-3-Clause | LICENSE |
| aubo-i5-ctag2f90d | assemblies | a | Ice_Panda/changingtek, AuboRobot/aubo_robot | BSD-2-Clause; BSD-3-Clause | - |
| bambot-base | mobile_bases | a | timqian/bambot | Apache-2.0 | LICENSE |
| basler-a2a1920-160umbas | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| berkeley-humanoid-loco | humanoids | a | google-deepmind/mujoco_playground, Menagerie/berkeley_humanoid | Apache-2.0; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/berkeley_humanoid/LICENSE |
| boston-dynamics-spot-arm-fixed | arms | a | Menagerie/boston_dynamics_spot | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/boston_dynamics_spot/LICENSE |
| changingtek-ctag2f90d | grippers | a | Ice_Panda/changingtek | BSD-2-Clause | LICENSE |
| clearpath-dingo-d | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-dingo-o | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-husky-a200 | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-husky-a300 | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-husky-a300-mecanum | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-jackal | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-ridgeback | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| clearpath-warthog | mobile_bases | a | clearpathrobotics/clearpath_common | BSD-3-Clause | LICENSE |
| daheng-mer2-160-227u3m-l | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| dh-ag95 | grippers | c | DH-Robotics/dh_gripper_ros | none found | - |
| dlr-edan-surrogate | arms | b | CentroEPiaggio/kuka-lwr | Unlicense (LICENSE) / GPLv2 (package.xml), contradictory | LICENSE, LICENSE.GPL-2.0 |
| dobot-cr5a | arms | a | Dobot-Arm/DOBOT_6Axis_ROS2_V4 | MIT | LICENSE |
| dobot-cr5a-dh-ag95 | assemblies | c | Dobot-Arm/DOBOT_6Axis_ROS2_V4, DH-Robotics/dh_gripper_ros | MIT; none found | - |
| dobot-nova2 | arms | a | Dobot-Arm/DOBOT_6Axis_ROS2_V4 | MIT | LICENSE |
| dynamixel-2r | arms | a | Menagerie/dynamixel_2r | MIT (Menagerie) | third_party/mujoco_menagerie/dynamixel_2r/LICENSE |
| elephant-mycobot-280 | arms | a | elephantrobotics/mycobot_ros | BSD-3-Clause | LICENSE |
| elephant-mycobot-320 | arms | a | elephantrobotics/mycobot_ros | BSD-3-Clause | LICENSE |
| elite-cs66 | arms | a | Elite-Robots/Elite_Robots_CS_ROS2_Driver | Apache-2.0 | LICENSE |
| enactic-openarm-v1-left | arms | a | enactic/openarm_mujoco | Apache-2.0 | LICENSE |
| enactic-openarm-v1-right | arms | a | enactic/openarm_mujoco | Apache-2.0 | - |
| fairino-fr5 | arms | c | FAIR-INNOVATION/frcobot_ros2 | none found | - |
| fanuc-crx5ia | arms | a | Menagerie/fanuc_crx5ia | Apache-2.0 (Menagerie) | LICENSE |
| fanuc-lrmate200id7l | arms | a | ros-industrial/fanuc and fanuc_experimental | BSD-3-Clause | LICENSE |
| fetch-freight-100 | mobile_bases | b | fetchrobotics/fetch_ros | CC-BY-NC-SA-4.0 **NC** | LICENSE |
| flexiv-rizon4 | arms | a | Menagerie/flexiv_rizon4 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/flexiv_rizon4/LICENSE |
| flexiv-rizon4-dh-ag95 | assemblies | c | Menagerie/flexiv_rizon4, DH-Robotics/dh_gripper_ros | Apache-2.0 (Menagerie); none found | third_party/mujoco_menagerie/flexiv_rizon4/LICENSE |
| flexiv-rizon4-robotiq-2f85 | assemblies | a | Menagerie/flexiv_rizon4, Menagerie/robotiq_2f85 | Apache-2.0 (Menagerie); BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/flexiv_rizon4/LICENSE |
| flexiv-rizon4s | arms | a | Menagerie/flexiv_rizon4s | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/flexiv_rizon4s/LICENSE |
| franka-fr3 | arms | a | Menagerie/franka_fr3 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_fr3/LICENSE |
| franka-fr3-duo | assemblies | a | Menagerie/franka_emika_panda, Menagerie/franka_fr3_duo | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-fr3-duo-nohand | assemblies | a | Menagerie/franka_fr3_duo | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_fr3_duo/LICENSE |
| franka-fr3-duo-spine | assemblies | a | Menagerie/franka_emika_panda, Menagerie/franka_fr3_duo | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-fr3-duo-spine-nohand | assemblies | a | Menagerie/franka_fr3_duo | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_fr3_duo/LICENSE |
| franka-fr3-v2 | arms | a | Menagerie/franka_fr3_v2 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_fr3_v2/LICENSE |
| franka-hand | grippers | a | Menagerie/franka_emika_panda | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-panda | arms | a | Menagerie/franka_emika_panda | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-panda-nohand | arms | a | Menagerie/franka_emika_panda | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-panda-robotiq-2f85 | assemblies | a | Menagerie/franka_emika_panda, Menagerie/robotiq_2f85 | Apache-2.0 (Menagerie); BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/franka_emika_panda/LICENSE |
| franka-tmr-v02 | mobile_bases | a | frankarobotics/franka_description | Apache-2.0 | LICENSE, NOTICE |
| galaxea-a1-fixed-gripper | arms | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-g1z-gripper | grippers | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-r1 | mobile_bases | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-r1-lite | mobile_bases | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-r1-pro | mobile_bases | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-r1-pro-whole | mobile_manipulators | c | userguide-galaxea/robot_descriptions | none found | - |
| galaxea-r1-pro-whole-nohand | mobile_manipulators | c | userguide-galaxea/robot_descriptions | none found | - |
| galbot-one-golf | mobile_manipulators | a | GalaxyGeneralRobotics/galbot_one_golf_description | Apache-2.0 | LICENSE |
| galbot-one-golf-nohand | mobile_manipulators | a | GalaxyGeneralRobotics/galbot_one_golf_description | Apache-2.0 | - |
| galbot-one-gripper | grippers | a | GalaxyGeneralRobotics/galbot_one_golf_description | Apache-2.0 | - |
| google-robot-fixed | arms | a | Menagerie/google_robot | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/google_robot/LICENSE |
| gopro-hero9-max-lens-mod | sensors | a | ARS-authored geometry and data; lens calibration numbers from real-stanford/universal_manipulation_interface | MIT (ARS) | - |
| halodi-eve-r3-base | mobile_bases | a | robot-descriptions/halodi-robot-models | Apache-2.0 | LICENSE |
| hello-robot-stretch-3-base | mobile_bases | a | Menagerie/hello_robot_stretch_3 | Apache-2.0 (Menagerie) | LICENSE |
| hello-robot-stretch-3-fixed | arms | a | Menagerie/hello_robot_stretch_3 | Apache-2.0 (Menagerie) | LICENSE |
| hikrobot-mv-cs050-10uc | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| hokuyo-ust-10lx | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| husarion-lynx | mobile_bases | a | husarion/husarion_ugv_ros | Apache-2.0 | LICENSE |
| husarion-panther | mobile_bases | a | husarion/husarion_ugv_ros | Apache-2.0 | LICENSE |
| husarion-panther-mecanum | mobile_bases | a | husarion/husarion_ugv_ros | Apache-2.0 | LICENSE |
| husarion-rosbot-xl | mobile_bases | a | husarion/rosbot_ros | Apache-2.0 | LICENSE |
| ids-u3-38j0xcp-c-hq-rev12 | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| intel-realsense-d405 | sensors | a | realsenseai/realsense-ros | Apache-2.0 | LICENSE |
| intel-realsense-d415 | sensors | a | realsenseai/realsense-ros | Apache-2.0 | LICENSE |
| intel-realsense-d435 | sensors | a | realsenseai/realsense-ros | Apache-2.0 | LICENSE |
| intel-realsense-d435i | sensors | a | realsenseai/realsense-ros | Apache-2.0 | - |
| intel-realsense-d455 | sensors | a | realsenseai/realsense-ros | Apache-2.0 | LICENSE |
| interbotix-locobot-kobuki | mobile_bases | c | Interbotix/interbotix_ros_rovers, kobuki-base/kobuki_ros | BSD-3-Clause; none found | LICENSE |
| irobot-create-3 | mobile_bases | a | iRobotEducation/create3_sim | BSD-3-Clause | LICENSE |
| kinova-gen3 | arms | a | Menagerie/kinova_gen3 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/kinova_gen3/LICENSE |
| kinova-gen3-6dof | arms | a | Kinovarobotics/ros_kortex | BSD-3-Clause | LICENSE |
| kinova-gen3-6dof-robotiq-2f85 | assemblies | a | Kinovarobotics/ros_kortex, Menagerie/robotiq_2f85 | BSD-3-Clause; BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/robotiq_2f85/LICENSE |
| kinova-gen3-robotiq-2f85 | assemblies | a | Menagerie/robotiq_2f85, Menagerie/kinova_gen3 | BSD-2-Clause (Menagerie); BSD-3-Clause (Menagerie) | LICENSE |
| kinova-jaco2-j2n6s200 | arms | a | Kinovarobotics/kinova-ros | BSD-3-Clause | LICENSE |
| kobuki-small-battery | mobile_bases | c | kobuki-base/kobuki_ros | none found | - |
| koch-v1-1 | arms | a | Menagerie/low_cost_robot_arm | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/low_cost_robot_arm/LICENSE |
| kuka-iiwa-14 | arms | a | Menagerie/kuka_iiwa_14 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/kuka_iiwa_14/LICENSE |
| kuka-iiwa-14-robotiq-2f85 | assemblies | a | Menagerie/kuka_iiwa_14, Menagerie/robotiq_2f85 | BSD-3-Clause (Menagerie); BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/kuka_iiwa_14/LICENSE |
| kuka-kmp-200 | mobile_bases | a | stoic-roboticist/kmriiwa_ws_devel | Apache-2.0 | LICENSE |
| kuka-youbot-base | mobile_bases | b | a2s-institute/youbot_description | GPL-3.0 | LICENSE |
| leap-hand-right | hands | b | leap-hand/LEAP_Hand_API | MIT (model chain) / CC-BY-NC-SA (CAD) **NC** | LICENSE, LICENSE.leap-cad-ccbync |
| leap-hand-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| lekiwi-base | mobile_bases | a | SIGRobotics-UIUC/LeKiwi | Apache-2.0 | LICENSE |
| limx-tron1-wf-loco | humanoids | a | limxdynamics/robot-description, limxdynamics/tron1-rl-deploy-python | Apache-2.0 | LICENSE, LICENSE.limx_rl, NOTICE |
| livox-mid-360 | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| low-cost-robot-arm | arms | a | Menagerie/low_cost_robot_arm | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/low_cost_robot_arm/LICENSE |
| luxonis-oak-d | sensors | a | luxonis/depthai-ros | MIT | LICENSE |
| luxonis-oak-d-pro | sensors | a | luxonis/depthai-ros | MIT | LICENSE |
| luxonis-oak-d-s2 | sensors | a | luxonis/depthai-ros | MIT | LICENSE |
| mir-100 | mobile_bases | a | DFKI-NI/mir_robot | BSD-3-Clause | LICENSE |
| mir-250 | mobile_bases | a | DFKI-NI/mir_robot | BSD-3-Clause | LICENSE |
| mir-250-aloha | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| neobotix-mp-400 | mobile_bases | a | neobotix/neo_simulation2 | MIT | LICENSE |
| neobotix-mp-500 | mobile_bases | a | neobotix/neo_simulation2 | MIT | LICENSE |
| neobotix-mpo-500 | mobile_bases | c | neobotix/neo_mpo_500-2 and neo_mpo_700-2 | none found | - |
| neobotix-mpo-700 | mobile_bases | a | neobotix/neo_simulation2 | MIT | LICENSE |
| nvidia-nova-carter | mobile_bases | a | NVIDIA-ISAAC-ROS/nova_carter | Apache-2.0 | LICENSE |
| omron-ld-60 | mobile_bases | c | OmronAPAC/Omron_LD_ROS_Package | none found | - |
| omron-ld-90 | mobile_bases | c | OmronAPAC/Omron_LD_ROS_Package | none found | - |
| orbbec-femto-bolt | sensors | a | orbbec/OrbbecSDK_ROS2 | Apache-2.0 | LICENSE, NOTICE |
| orbbec-gemini-335 | sensors | a | orbbec/OrbbecSDK_ROS2 | Apache-2.0 | LICENSE, NOTICE |
| orbbec-gemini-336 | sensors | a | orbbec/OrbbecSDK_ROS2 | Apache-2.0 | - |
| pal-pmb2 | mobile_bases | a | pal-robotics/pmb2_robot | Apache-2.0 | LICENSE |
| pal-tiago-omni-base | mobile_bases | a | pal-robotics/omni_base_robot | Apache-2.0 | LICENSE |
| pioneer-3-at | mobile_bases | c | irsl-sbu/amr-ros-config | none found | - |
| pollen-reachy2-left | arms | a | pollen-robotics/reachy2_mujoco | Apache-2.0 | LICENSE |
| pollen-reachy2-right | arms | a | pollen-robotics/reachy2_mujoco | Apache-2.0 | - |
| pollen-reachy2-zuuu | mobile_bases | a | pollen-robotics/zuuu_description | Apache-2.0 | LICENSE |
| rainbow-rby1a | mobile_manipulators | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| rainbow-rby1a-base | mobile_bases | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | LICENSE |
| rainbow-rby1a-gripper | grippers | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| rainbow-rby1a-nohand | mobile_manipulators | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| rainbow-rby1m | mobile_manipulators | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| rainbow-rby1m-base | mobile_bases | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | LICENSE |
| rainbow-rby1m-gripper | grippers | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| rainbow-rby1m-nohand | mobile_manipulators | a | Menagerie/rainbow_robotics_rby1 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rainbow_robotics_rby1/LICENSE |
| realman-rm75b | arms | a | RealManRobot/rm_robot | Apache-2.0 | LICENSE |
| realman-rm75b-pika | assemblies | a | RealManRobot/rm_robot, agilexrobotics/pika_ros | Apache-2.0; BSD-3-Clause | - |
| rethink-baxter-left | arms | a | RethinkRobotics/baxter_common | BSD-3-Clause | LICENSE |
| rethink-baxter-right | arms | a | RethinkRobotics/baxter_common | BSD-3-Clause | LICENSE |
| rethink-electric-gripper | grippers | a | RethinkRobotics/intera_common | Apache-2.0 | LICENSE |
| robotiq-2f140 | grippers | a | PickNikRobotics/ros2_robotiq_gripper | BSD-3-Clause | LICENSE |
| robotiq-2f85 | grippers | a | Menagerie/robotiq_2f85 | BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/robotiq_2f85/LICENSE |
| robotis-ffw-sg2 | mobile_bases | a | ROBOTIS-GIT/ai_worker | Apache-2.0 | LICENSE |
| robotis-ffw-sg2-whole | mobile_manipulators | a | ROBOTIS-GIT/ai_worker | Apache-2.0 | LICENSE |
| robotis-ffw-sg2-whole-nohand | mobile_manipulators | a | ROBOTIS-GIT/ai_worker | Apache-2.0 | - |
| robotis-omx | arms | a | ROBOTIS-GIT/robotis_mujoco_menagerie | Apache-2.0 | LICENSE |
| robotis-omy-3m | arms | a | Menagerie/robotis_omy_3m | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/robotis_omy_3m/LICENSE |
| robotis-open-manipulator-x | arms | a | ROBOTIS-GIT/robotis_mujoco_menagerie | Apache-2.0 | LICENSE |
| robotis-rh-p12-rn | grippers | a | ROBOTIS-GIT/ai_worker | Apache-2.0 | - |
| robotnik-rb-car | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb-fiqus | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb-kairos-plus-base | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb-theron | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb-vogui | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb-vogui-xl | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-rb1-base | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| robotnik-summit-xl | mobile_bases | a | RobotnikAutomation/summit_xl_common | BSD-2-Clause (two clauses) | LICENSE |
| robotnik-summit-xl-steel | mobile_bases | a | RobotnikAutomation/robotnik_description | BSD-3-Clause | LICENSE |
| rokae-ar5-5-07l | arms | a | RokaeRobot/rokae_ros2 | Apache-2.0 | LICENSE |
| rokae-ar5-5-07r | arms | a | RokaeRobot/rokae_ros2 | Apache-2.0 | LICENSE |
| sawyer | arms | a | Menagerie/rethink_robotics_sawyer | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rethink_robotics_sawyer/LICENSE |
| sawyer-rethink-electric | assemblies | a | RethinkRobotics/intera_common, Menagerie/rethink_robotics_sawyer | Apache-2.0; Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/rethink_robotics_sawyer/LICENSE |
| seeed-rebot-devarm | arms | a | Menagerie/seeed_rebot_devarm | MIT (Menagerie) | third_party/mujoco_menagerie/seeed_rebot_devarm/LICENSE |
| seekur-jr | mobile_bases | c | irsl-sbu/amr-ros-config | none found | - |
| segway-rmp-440-le | mobile_bases | c | sri-robotics/segwayrmp | none found | LICENSE |
| shadow-dexee | hands | a | Menagerie/shadow_dexee | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/shadow_dexee/LICENSE |
| shadow-dexee-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| shadow-hand-e-right | hands | a | Menagerie/shadow_hand | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/shadow_hand/LICENSE |
| shadow-hand-e-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| sharpa-d01-hand-left | hands | a | sharpa-robotics/sharpa-urdf-usd-xml | Apache-2.0 | - |
| sharpa-d01-hand-left-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| sharpa-d01-hand-right | hands | a | sharpa-robotics/sharpa-urdf-usd-xml | Apache-2.0 | - |
| sharpa-d01-hand-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| sharpa-d01-w | mobile_manipulators | a | sharpa-robotics/sharpa-urdf-usd-xml | Apache-2.0 | LICENSE.txt, NOTICE.txt |
| sharpa-d01-w-nohand | mobile_manipulators | a | sharpa-robotics/sharpa-urdf-usd-xml | Apache-2.0 | - |
| sharpa-wave-left | hands | a | sharpa-robotics/sharpa-urdf-usd-xml, Menagerie/sharpa_wave | Apache-2.0; Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/sharpa_wave/LICENSE |
| sharpa-wave-left-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| sharpa-wave-right | hands | a | sharpa-robotics/sharpa-urdf-usd-xml, Menagerie/sharpa_wave | Apache-2.0; Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/sharpa_wave/LICENSE |
| sharpa-wave-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| so-arm100 | arms | a | Menagerie/trs_so_arm100 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/trs_so_arm100/LICENSE |
| so101 | arms | a | Menagerie/robotstudio_so101 | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/robotstudio_so101/LICENSE |
| softbank-pepper-base | mobile_bases | a | jrl-umi3218/pepper_description | BSD-2-Clause | LICENSE |
| stanford-tidybot-plus-plus | mobile_bases | a | jimmyyhwu/tidybot2 | MIT | LICENSE |
| stereolabs-zed-2 | sensors | a | stereolabs/zed-ros2-description | Apache-2.0 | LICENSE |
| stereolabs-zed-2i | sensors | a | stereolabs/zed-ros2-description | Apache-2.0 | LICENSE |
| stereolabs-zed-mini | sensors | a | stereolabs/zed-ros2-description | Apache-2.0 | LICENSE |
| tetheria-aero-hand-open-right | hands | a | Menagerie/tetheria_aero_hand_open | Apache-2.0 (Menagerie) | third_party/mujoco_menagerie/tetheria_aero_hand_open/LICENSE |
| tetheria-aero-hand-open-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| tianji-gento-gripper | grippers | a | tianjizn/robot-assets | CC-BY-4.0 | - |
| tianji-gento-skye-v4 | mobile_manipulators | a | tianjizn/robot-assets | CC-BY-4.0 | LICENSE |
| tianji-gento-skye-v4-nohand | mobile_manipulators | a | tianjizn/robot-assets | CC-BY-4.0 | - |
| tianji-marvin-gripper | grippers | a | tianjizn/robot-assets | CC-BY-4.0 | LICENSE |
| tianji-marvin-m6s | arms | a | tianjizn/robot-assets | CC-BY-4.0 | LICENSE |
| tianji-marvin-m6s-nohand | arms | a | tianjizn/robot-assets | CC-BY-4.0 | LICENSE |
| tianji-marvin-m6s-single | assemblies | a | tianjizn/robot-assets | CC-BY-4.0 | - |
| toyota-hsr-base | mobile_bases | d | ToyotaResearchInstitute/hsr_description, ToyotaResearchInstitute/hsr_meshes | BSD-3-Clause-Clear; CC-BY-NC-ND-4.0 **NC** | LICENSE, LICENSE.hsr_meshes |
| trlc-dk1-follower | arms | a | robot-learning-co/trlc-dk1 | Apache-2.0 | LICENSE |
| trossen-slate | mobile_bases | c | TrossenRobotics/trossen_arm_description, Trossen SLATE housing CAD | BSD-3-Clause; none found | LICENSE |
| trossen-vx300s | arms | a | Menagerie/trossen_vx300s | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/trossen_vx300s/LICENSE |
| trossen-wx250s | arms | a | Menagerie/trossen_wx250s | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/trossen_wx250s/LICENSE |
| trossen-wxai | arms | a | Menagerie/trossen_wxai | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/trossen_wxai/LICENSE |
| trossen-wxai-biarm | assemblies | a | Menagerie/trossen_wxai | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/trossen_wxai/LICENSE |
| turtlebot4-standard | mobile_bases | a | iRobotEducation/create3_sim, turtlebot/turtlebot4 | BSD-3-Clause; Apache-2.0 | LICENSE, LICENSE.turtlebot4 |
| ufactory-lite6 | arms | a | Menagerie/ufactory_lite6 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/ufactory_lite6/LICENSE |
| ufactory-uf850 | arms | a | xArm-Developer/xarm_ros2 | BSD-3-Clause | LICENSE |
| ufactory-xarm-gripper | grippers | a | xArm-Developer/xarm_ros2 | BSD-3-Clause | LICENSE |
| ufactory-xarm6 | arms | a | xArm-Developer/xarm_ros2 | BSD-3-Clause | LICENSE |
| ufactory-xarm6-gripper | assemblies | a | xArm-Developer/xarm_ros2 | BSD-3-Clause | - |
| ufactory-xarm6-pusher | arms | a | xArm-Developer/xarm_ros2 | BSD-3-Clause | - |
| ufactory-xarm7 | arms | a | Menagerie/ufactory_xarm7 | BSD-3-Clause (Menagerie) | LICENSE |
| ufactory-xarm7-nohand | arms | a | Menagerie/ufactory_xarm7 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/ufactory_xarm7/LICENSE |
| unitree-dex1-1 | grippers | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-g1-29dof | humanoids | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-g1-brainco | humanoids | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-g1-dex1-1 | assemblies | a | unitreerobotics/unitree_ros | BSD-3-Clause | - |
| unitree-g1-dex3 | humanoids | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-g1-inspire-ftp | humanoids | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-g1-loco | humanoids | a | unitreerobotics/unitree_rl_lab, Menagerie/unitree_g1 | Apache-2.0; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/unitree_g1/LICENSE |
| unitree-g1-mimic | humanoids | a | HybridRobotics/mjlab_research, Menagerie/unitree_g1 | Apache-2.0; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/unitree_g1/LICENSE |
| unitree-go1-loco | quadrupeds | a | google-deepmind/mujoco_playground, Menagerie/unitree_go1 | Apache-2.0; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/unitree_go1/LICENSE |
| unitree-h1-inspire | humanoids | a | unitreerobotics/unitree_ros | BSD-3-Clause | LICENSE |
| unitree-z1 | arms | a | Menagerie/unitree_z1 | BSD-3-Clause (Menagerie) | LICENSE |
| unitree-z1-dex1 | assemblies | a | unitreerobotics/unitree_ros, Menagerie/unitree_z1 | BSD-3-Clause; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/unitree_z1/LICENSE |
| unitree-z1-gripper | arms | a | Menagerie/unitree_z1 | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/unitree_z1/LICENSE |
| universal-robots-ur10e-robotiq-2f140 | assemblies | a | PickNikRobotics/ros2_robotiq_gripper, Menagerie/universal_robots_ur10e | BSD-3-Clause; BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/universal_robots_ur10e/LICENSE |
| universal-robots-ur5-robotiq-2f85 | assemblies | a | Menagerie/robotiq_2f85, UniversalRobots/Universal_Robots_ROS2_Description | BSD-2-Clause (Menagerie); BSD-3-Clause | third_party/mujoco_menagerie/robotiq_2f85/LICENSE |
| ur10e | arms | a | Menagerie/universal_robots_ur10e | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/universal_robots_ur10e/LICENSE |
| ur3 | arms | a | UniversalRobots/Universal_Robots_ROS2_Description | BSD-3-Clause | LICENSE |
| ur3e | arms | a | UniversalRobots/Universal_Robots_ROS2_Description | BSD-3-Clause | LICENSE |
| ur5 | arms | a | UniversalRobots/Universal_Robots_ROS2_Description | BSD-3-Clause | LICENSE |
| ur5e | arms | a | Menagerie/universal_robots_ur5e | BSD-3-Clause (Menagerie) | third_party/mujoco_menagerie/universal_robots_ur5e/LICENSE |
| ur7e | arms | a | UniversalRobots/Universal_Robots_ROS2_Description | BSD-3-Clause | LICENSE |
| velodyne-vlp-16 | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| waveshare-os05a20-c | sensors | a | ARS-authored geometry and data | MIT (ARS) | - |
| willow-pr2-base | mobile_bases | c | PR2/pr2_common | none found | - |
| wonik-allegro-right | hands | a | Menagerie/wonik_allegro | BSD-2-Clause (Menagerie) | third_party/mujoco_menagerie/wonik_allegro/LICENSE |
| wonik-allegro-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-2-glove-left | hands | a | wuji-technology/wuji-description | MIT | LICENSE |
| wuji-hand-2-glove-left-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-2-glove-right | hands | a | wuji-technology/wuji-description | MIT | LICENSE |
| wuji-hand-2-glove-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-2-left | hands | a | wuji-technology/wuji-description | MIT | LICENSE |
| wuji-hand-2-left-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-2-right | hands | a | wuji-technology/wuji-description | MIT | LICENSE |
| wuji-hand-2-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-left | hands | a | wuji-technology/wuji-hand-description | MIT | LICENSE |
| wuji-hand-left-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| wuji-hand-right | hands | a | wuji-technology/wuji-hand-description | MIT | LICENSE |
| wuji-hand-right-iso9409-50 | adapters | a | ARS-authored geometry and data | MIT (ARS) | - |
| xlerobot-3omni | mobile_bases | a | Vector-Wangel/XLeRobot | Apache-2.0 | LICENSE |
| yam | arms | a | Menagerie/i2rt_yam | MIT (Menagerie) | third_party/mujoco_menagerie/i2rt_yam/LICENSE |
| yam-abc-kit | arms | a | Menagerie/i2rt_yam, i2rt-robotics/yam-abc-reproduce | MIT (Menagerie); Apache-2.0 | LICENSE, LICENSE.i2rt_abc |
| yam-linear-4310 | arms | a | Menagerie/i2rt_yam | MIT (Menagerie) | third_party/mujoco_menagerie/i2rt_yam/LICENSE |
| yam-v1-linear-4310 | arms | a | Menagerie/i2rt_yam | MIT (Menagerie) | third_party/mujoco_menagerie/i2rt_yam/LICENSE |

## Open items (classes b, c, d)

See the table above for the packs. Per upstream:

- **ToyotaResearchInstitute/hsr_meshes** (class d, 1 packs: toyota-hsr-base). Meshes may not be distributed once modified (NoDerivatives). Evidence: "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International Public License" (hsr_meshes/LICENSE.txt, package.xml)
- **sri-robotics/segwayrmp** (class c, 1 packs: segway-rmp-440-le). Text restricts use to Segway products. Evidence: "intended and supplied to you ... for use solely and exclusively with Segway products"
- **CentroEPiaggio/kuka-lwr (lwr_description)** (class b, 1 packs: dlr-edan-surrogate). LICENSE file is the Unlicense, package.xml says "GPLv2".
- **fetchrobotics/fetch_ros (fetch_description)** (class b, 1 packs: fetch-freight-100). Non-commercial, share-alike; stated in package.xml only.
- **a2s-institute/youbot_description** (class b, 1 packs: kuka-youbot-base). GPL-3.0; stated in package.xml only.
- **AgibotTech/genie_sim** (class b, 4 packs: agibot-g2, agibot-g2-base, agibot-g2-nohand, agibot-omnipicker). Upstream LICENSE only says that source/geniesim and source/data_collection are under MPL 2.0; it ships no MPL text. Files taken from it stay under MPL-2.0 and our changes to them must be offered in source form. Evidence: "All the data and code within `source/geniesim` and `source/data_collection` are under Mozilla Public License 2.0"
- **agibot-world/GenieSimAssets (Hugging Face dataset)** (class b, 1 packs: agibot-g2-base). Non-commercial, share-alike. The dataset page is gated by an access agreement; check that taking the meshes into this repository is covered. Evidence: "within this repo are under CC BY-NC-SA 4.0" (dataset card)
- **leap-hand/LEAP_Hand_API (CAD) via LEAP_Hand_Sim, dex-urdf, Menagerie** (class b, 1 packs: leap-hand-right). Menagerie model is MIT (Copyright 2023 Ananye Agarwal, from LEAP_Hand_Sim); the LEAP API repo README says the CAD is CC BY-NC-SA and its LICENSE file says CC BY-NC 4.0. The two repaired fingertip meshes (distal.obj, thumb_distal.obj) come from Menagerie leap_hand/assets @6da8b971 (MIT); they derive from the same CAD chain, so the CC BY-NC-SA condition is carried here: attribution (Shaw, Agarwal, Pathak), licence text, changes noted, share-alike for modified versions. Evidence: "CAD: CC BY-NC-SA (non-commercial use with attribution)" (LEAP_Hand_API readme)
- **agilexrobotics/ugv_gazebo_sim** (class c, 15 packs: agilex-bunker, agilex-bunker-mini-2, agilex-bunker-pro-2, agilex-hunter-2, agilex-hunter-se, agilex-ranger ...). No LICENSE/COPYING file anywhere in the pinned tree (623 paths checked); package.xml of scout_description, ranger_mini_v3 says "BSD", bunker_description, tracer_description and tracer_mini say "TODO".
- **irsl-sbu/amr-ros-config (fork of MobileRobots/amr-ros-config)** (class c, 4 packs: adept-pioneer-3dx, adept-powerbot, pioneer-3-at, seekur-jr). No LICENSE file; description/package.xml says "BSD". MobileRobots/amr-ros-config (original) has no LICENSE file either.
- **userguide-galaxea/robot_descriptions** (class c, 7 packs: galaxea-a1-fixed-gripper, galaxea-g1z-gripper, galaxea-r1, galaxea-r1-lite, galaxea-r1-pro, galaxea-r1-pro-whole ...). No LICENSE file in the pinned tree; package.xml of r1_description, a1_description, a1x_description says "BSD".
- **neobotix/neo_mpo_500-2 and neo_mpo_700-2** (class c, 1 packs: neobotix-mpo-500). No LICENSE file in either repository; package.xml says "BSD". neobotix/neo_simulation2 (MIT) holds a mpo_500 model.
- **OmronAPAC/Omron_LD_ROS_Package** (class c, 2 packs: omron-ld-60, omron-ld-90). No LICENSE file; src/ld_visualisation/package.xml says "BSD".
- **kobuki-base/kobuki_ros (kobuki_description)** (class c, 2 packs: interbotix-locobot-kobuki, kobuki-small-battery). No LICENSE in kobuki_description; its package.xml says "BSD". LICENSE files exist only in kobuki_node, kobuki_random_walker, kobuki_testsuite.
- **PR2/pr2_common** (class c, 1 packs: willow-pr2-base). No LICENSE file; pr2_description/package.xml says "BSD".
- **DH-Robotics/dh_gripper_ros** (class c, 3 packs: dh-ag95, dobot-cr5a-dh-ag95, flexiv-rizon4-dh-ag95). No LICENSE file in the pinned tree (185 paths); catalogue said "BSD (package.xml)" but no package.xml licence tag was found in dh_robotics_ag95_gripper.
- **FAIR-INNOVATION/frcobot_ros2** (class c, 1 packs: fairino-fr5). No LICENSE file (604 paths); fairino_description/package.xml says "TODO: License declaration".
- **scengrobotics.com Scout Mini Mecanum STEP download** (class c, 1 packs: agilex-scout-mini-mecanum). A vendor CAD download page; no licence text was looked at for that file.
- **Trossen SLATE housing CAD (docs.trossenrobotics.com download)** (class c, 1 packs: trossen-slate). Housing geometry comes from a vendor documentation download; no licence text for that download was found. trossen_arm_description (BSD-3) covers only the arm.
- **ARXroboticsX/ARX_Model (AC one URDF)** (class c, 1 packs: arx-ac-one). No licence file found at the source (the official ARX_Model repository); files come from the AC one.7z archive in that repository.

## Scenes, textures, HDRIs and example models

| Asset | Where | Upstream | Licence | What is shipped |
|---|---|---|---|---|
| 11 HDRI environment maps | content/environments/*.hdr | Poly Haven (https://polyhaven.com/license) | CC0 1.0 | Unmodified files; source page and SHA256 per map in content/environments/index.json (all 11 hashes re-checked). CC0 needs no attribution; credit is given anyway. |
| Textures (plaster, wood, brick, laminate, tiles, fabric and others) | examples/**/textures, tex, packs | Poly Haven and ambientCG (https://docs.ambientcg.com/license/) | CC0 1.0 | Source page per material is recorded in the scene `evidence/look/*.json` files. Some were colour-calibrated by ARS. |
| Library models (kitchenware, dishware, food, decor, furniture) | content/examples/*/library, film-peel/{yogurt,mushroom_*}, examples/** that use them | NVIDIA SimReady Assets | CC-BY-4.0 | Licence text: content/examples/LICENSE-SimReady.txt. Attribution: models by NVIDIA, source id in each `meta.json`. Meshes were converted and simplified by ARS. |
| Library models (jars, bottles, cookware, appliances, table, phone) | content/examples/*/library, film-peel/{table,phone} | NVIDIA USDCraft | Apache-2.0 | Licence text: content/examples/LICENSE-APACHE-2.0. Source id in each `meta.json`. Meshes were converted and simplified by ARS. |
| Kitchen-pour credits (KUKA, Allegro) | examples/fluids-granular/kitchen-pour/eval/credits | Drake / Menagerie (KUKA iiwa, Allegro) | BSD-style (the two licence texts are kept in that folder) | Licence texts Allegro-LICENSE and KUKA-LICENSE. |
| Benchmark factory room (benches, shelf, vise, pallet, crates, tool chest, multimeter, cable tray, parts bin) | examples/benchmark/factory/room | NVIDIA USDCraft | Apache-2.0 | Licence text: content/examples/LICENSE-APACHE-2.0. Source id of each model in the asset table of examples/mechanics/dexhand-factory/README.md. Meshes were converted and simplified by ARS. |
| Benchmark factory room (barrier fence) | examples/benchmark/factory/room | NVIDIA SimReady Assets, `barrier_fence_metal_a02` | CC-BY-4.0 | Licence text: content/examples/LICENSE-SimReady.txt. Model by NVIDIA; mesh converted and simplified by ARS. |
| Benchmark factory textures | examples/benchmark/factory/**/evidence/look | Poly Haven (concrete_floor_worn_001, factory_brick, corrugated_iron_02, metal_plate_02) | CC0 1.0 | Some were colour-calibrated and combined by ARS. |
| Benchmark laptop | examples/benchmark/study/laptop/pack | NVIDIA USDCraft, `ds_R143_01` | Apache-2.0 | Licence text: content/examples/LICENSE-APACHE-2.0. Split into parts with one mesh per key; source SHA256 in provenance.json. |
| Benchmark study chair | examples/benchmark/study/{room,solid-room}, study/bulb/room | NVIDIA USDCraft, `ds_R100_02` | Apache-2.0 | Licence text: content/examples/LICENSE-APACHE-2.0. Triangulated by ARS; source SHA256 in provenance.json. |
| Benchmark lipstick, light bulb, lamp socket, coin, card, reagent bottle and cap, study furniture | examples/benchmark | ARS | MIT (repository LICENSE) | Modelled by ARS; no third-party mesh. |
| Benchmark robots (Franka with Sharpa Wave, gloved Wuji Hand 2 or LEAP Hand; UR10e with Sharpa Wave; iiwa with Allegro) | examples/benchmark/study/{sharpa-mounted,wuji-mounted,hand}, examples/benchmark/factory/ur10e-sharpa-* | the packs listed above | as listed for each pack | Compositions of library packs; the conditions of each pack apply, including those of the LEAP Hand. |
| Procedural and Blender-modelled props | examples/**, content/materials/relief | ARS | MIT (repository LICENSE) | Generated by the scripts in each example; no third-party mesh. |
| Example videos and previews | examples/**/*.mp4, previews | ARS | MIT (repository LICENSE) | Rendered by ARS. |

## Code and web assets

| Item | Where | Licence | Notice |
|---|---|---|---|
| three.js 0.180.0 (+ OrbitControls, TransformControls) | src/ars/front/editor/web/vendor | MIT | THREE-LICENSE.txt, provenance.json (archive SHA256) |
| Code ported from SuperMimic / mjlab and other Apache-2.0 projects | src/ars/app/learning | Apache-2.0 | src/ars/app/learning/NOTICE; each file keeps its upstream header |
| FBA backend | src/ars/world/physics/backends/fba | Apache-2.0 | LICENSE.md (full Apache-2.0 text) |
| MuJoCo Menagerie | third_party/mujoco_menagerie (git submodule) | per model folder | LICENSE in each model folder |
| Python wheels used at runtime | tools/dev/runtime/wheel-notices.txt | various; proprietary wheels are installed from upstream, not shipped | wheel-notices.txt |
| IBM Plex Mono, Regular and SemiBold, cut down to the characters the pictures use | docs/images/fonts; embedded in docs/images/*.svg and docs/architecture/**/*.svg; captions of docs/images/benchmark-tasks.jpg and docs/images/sensors | SIL Open Font License 1.1 | docs/images/fonts/OFL.txt (copyright IBM Corp., reserved font name "Plex"; the subset is renamed "Diagram Mono") |

