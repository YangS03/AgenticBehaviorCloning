# Rethink electric gripper: source

Licence: Apache-2.0 (intera_common/LICENSE, sawyer_robot/LICENSE). The vendor files are unmodified.

To expand the xacro, install `xacro==2.1.1` in a separate virtual environment. [expand_gripper.py](expand_gripper.py) only points `$(find intera_tools_description)` at the files in this directory.
Run in this directory: `python -B expand_gripper.py upstream/sawyer_robot/sawyer_description/urdf/sawyer_electric_gripper.urdf.xacro upstream/sawyer-electric-gripper.urdf gazebo:=false`. All other options are the upstream defaults: standard_narrow fingers, slot 2, basic_soft_tip, inner grasp, connection plate.
The output is `upstream/sawyer-electric-gripper.urdf`; `ars robots import-urdf` makes the [gripper pack](rethink-electric-gripper/model.xml) from it.

- [RethinkRobotics/baxter_common](https://github.com/RethinkRobotics/baxter_common/tree/6c4b0f375fe4e356a3b12df26ef7c0d5e58df86e)
- [RethinkRobotics/intera_common](https://github.com/RethinkRobotics/intera_common/tree/a298fec02b8300e23841085a73c2039261c3d43c)
- [RethinkRobotics/sawyer_robot](https://github.com/RethinkRobotics/sawyer_robot/tree/d1ef3d0ca83d0a943839783efd9b162e6930f2b7)

| File |
|---|
| upstream/intera_common/intera_tools_description/meshes/connector_plate/connector_plate.DAE |
| upstream/intera_common/intera_tools_description/meshes/connector_plate/connector_plate.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/electric_gripper_base.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/electric_gripper_base.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/electric_gripper_w_fingers.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/electric_gripper_w_fingers.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/basic_hard_tip.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/basic_hard_tip.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/basic_soft_tip.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/basic_soft_tip.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/extended_narrow.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/extended_narrow.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/extended_wide.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/extended_wide.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/half_round_tip.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/half_round_tip.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/limiter.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/limiter.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/paddle_tip.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/paddle_tip.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/standard_narrow.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/standard_narrow.STL |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/standard_wide.DAE |
| upstream/intera_common/intera_tools_description/meshes/electric_gripper/fingers/standard_wide.STL |
| upstream/intera_common/intera_tools_description/package.xml |
| upstream/intera_common/intera_tools_description/urdf/connector_plate/connector_plate.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/example_end_effector.urdf.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/basic_hard_tip.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/basic_soft_tip.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/extended_narrow.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/extended_wide.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/half_round_tip.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/none.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/paddle_tip.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/standard_narrow.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/fingers/standard_wide.xacro |
| upstream/intera_common/intera_tools_description/urdf/electric_gripper/rethink_electric_gripper.xacro |
| upstream/intera_common/LICENSE |
| upstream/sawyer_robot/sawyer_description/urdf/sawyer_electric_gripper.urdf.xacro |
| upstream/sawyer_robot/LICENSE |
| upstream/sawyer_robot/sawyer_description/package.xml |
