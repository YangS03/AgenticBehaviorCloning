# Source

URL: https://github.com/Kinovarobotics/kinova-ros
Commit: 924781d3dfe241b2b94b3c72a804b80d3658cf02
License: BSD-3-Clause
xacro: 2.1.1 (official PyPI wheel, isolated task-temp venv).
Wheel: https://files.pythonhosted.org/packages/93/6b/3fcfd8589d0e319f5fb56f105acbe791198fd36bb54469a91fbe49d828c4/xacro-2.1.1-py3-none-any.whl
Wheel SHA256: c3b330ebd984a3bce6d6482e0047eae5c5333fedd49b30b9b6df863a086b35f7
Install: `xacro-venv/Scripts/python.exe -m pip install --no-index --no-deps --force-reinstall xacro-2.1.1-py3-none-any.whl`
Raw package files and LICENSE are unchanged. The expanded URDF is generated; expand_official.py and .gitattributes are authored. Re-expansion with the official wheel is byte-identical.
Arguments: `xacro-venv/Scripts/python.exe expand_official.py xacro-sources/kinova-ros-924781d3dfe241b2b94b3c72a804b80d3658cf02/kinova_description xacro-sources/kinova-ros-924781d3dfe241b2b94b3c72a804b80d3658cf02/kinova_description/urdf/j2n6s200_standalone.xacro kinova-jaco2-j2n6s200-expanded.urdf`
Resolver: expand_official.py maps ROS $(find) to the supplied package path; official xacro CLI performs expansion.

| File |
| --- |
| .gitattributes |
| expand_official.py |
| kinova-jaco2-j2n6s200-expanded.urdf |
| kinova_description/meshes/arm.dae |
| kinova_description/meshes/base.dae |
| kinova_description/meshes/finger_distal.dae |
| kinova_description/meshes/finger_proximal.dae |
| kinova_description/meshes/forearm.dae |
| kinova_description/meshes/hand_2finger.dae |
| kinova_description/meshes/ring_big.dae |
| kinova_description/meshes/ring_small.dae |
| kinova_description/meshes/shoulder.dae |
| kinova_description/meshes/wrist.dae |
| kinova_description/package.xml |
| kinova_description/urdf/j2n4s300.xacro |
| kinova_description/urdf/j2n4s300_standalone.xacro |
| kinova_description/urdf/j2n6s200.xacro |
| kinova_description/urdf/j2n6s200_standalone.xacro |
| kinova_description/urdf/j2n6s300.xacro |
| kinova_description/urdf/j2n6s300_standalone.xacro |
| kinova_description/urdf/j2n7s300.xacro |
| kinova_description/urdf/j2n7s300_standalone.xacro |
| kinova_description/urdf/j2s6s200.xacro |
| kinova_description/urdf/j2s6s200_integration.xacro |
| kinova_description/urdf/j2s6s200_standalone.xacro |
| kinova_description/urdf/j2s6s300.xacro |
| kinova_description/urdf/j2s6s300_integration.xacro |
| kinova_description/urdf/j2s6s300_standalone.xacro |
| kinova_description/urdf/j2s7s300.xacro |
| kinova_description/urdf/j2s7s300_standalone.xacro |
| kinova_description/urdf/kinova.gazebo |
| kinova_description/urdf/kinova_common.xacro |
| kinova_description/urdf/kinova_finger_set.xacro |
| kinova_description/urdf/kinova_inertial.xacro |
| kinova_description/urdf/m1n4s200.xacro |
| kinova_description/urdf/m1n4s200_standalone.xacro |
| kinova_description/urdf/m1n6s200.xacro |
| kinova_description/urdf/m1n6s200_standalone.xacro |
| kinova_description/urdf/m1n6s300.xacro |
| kinova_description/urdf/m1n6s300_standalone.xacro |
| kinova_description/urdf/two_arm_robot_example_standalone.xacro |
| LICENSE |
