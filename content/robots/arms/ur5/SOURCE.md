# Source

https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/0eb1a861f7772fceb38510d90fa2f98ec668070c

Commit: `0eb1a861f7772fceb38510d90fa2f98ec668070c`; license: BSD-3-Clause (LICENSE).

Official PyPI https://pypi.org/project/xacro/ xacro 2.1.1; PyYAML 6.0.3.
Command: `xacro-venv/Scripts/python.exe -B expand_review.py`.
Input: `urdf/ur.urdf.xacro`; mappings: `{"force_abs_paths": "false", "joint_limit_params": "upstream/universal-robots-ur5/config/ur5/joint_limits.yaml", "kinematics_params": "upstream/universal-robots-ur5/config/ur5/default_kinematics.yaml", "name": "ur5", "physical_params": "upstream/universal-robots-ur5/config/ur5/physical_parameters.yaml", "safety_k_position": "20", "safety_limits": "false", "safety_pos_margin": "0.15", "smart_panel": "", "tf_prefix": "", "transmission_hw_interface": "", "ur_type": "ur5", "visual_params": "upstream/universal-robots-ur5/config/ur5/visual_parameters.yaml"}`.
The wrapper uses `xacro.process_file` and resolves ROS package names to the unchanged directories above; no ROS installation is needed.
The wrapper is copied alongside this file; expanded.urdf is generated, the wrapper and .gitattributes are local build metadata; all downloaded upstream files are unchanged.

SHA256 (raw bytes):
```text
- .gitattributes
- config/ur5/default_kinematics.yaml
- config/ur5/joint_limits.yaml
- config/ur5/physical_parameters.yaml
- config/ur5/visual_parameters.yaml
- expand_review.py
- expanded.urdf
- LICENSE
- meshes/ur5/collision/base.stl
- meshes/ur5/collision/forearm.stl
- meshes/ur5/collision/shoulder.stl
- meshes/ur5/collision/upperarm.stl
- meshes/ur5/collision/wrist1.stl
- meshes/ur5/collision/wrist2.stl
- meshes/ur5/collision/wrist3.stl
- meshes/ur5/visual/base.dae
- meshes/ur5/visual/forearm.dae
- meshes/ur5/visual/shoulder.dae
- meshes/ur5/visual/upperarm.dae
- meshes/ur5/visual/wrist1.dae
- meshes/ur5/visual/wrist2.dae
- meshes/ur5/visual/wrist3.dae
- package.xml
- urdf/inc/ur_common.xacro
- urdf/inc/ur_joint_control.xacro
- urdf/inc/ur_sensors.xacro
- urdf/inc/ur_transmissions.xacro
- urdf/ros2_control_mock_hardware.xacro
- urdf/ur.urdf.xacro
- urdf/ur_macro.xacro
- urdf/ur_mocked.urdf.xacro
```
