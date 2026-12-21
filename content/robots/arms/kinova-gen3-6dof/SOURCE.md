# Source

URL: https://github.com/Kinovarobotics/ros_kortex
Commit: c3280d8a6a6b5d96590d51538e3f265710a6c77d
License: BSD-3-Clause
xacro: 2.1.1 (official PyPI wheel, isolated task-temp venv).
Wheel: https://files.pythonhosted.org/packages/93/6b/3fcfd8589d0e319f5fb56f105acbe791198fd36bb54469a91fbe49d828c4/xacro-2.1.1-py3-none-any.whl
Wheel SHA256: c3b330ebd984a3bce6d6482e0047eae5c5333fedd49b30b9b6df863a086b35f7
Install: `xacro-venv/Scripts/python.exe -m pip install --no-index --no-deps --force-reinstall xacro-2.1.1-py3-none-any.whl`
Raw package files and LICENSE are unchanged. The expanded URDF is generated; expand_official.py and .gitattributes are authored. Re-expansion with the official wheel is byte-identical.
Arguments: `xacro-venv/Scripts/python.exe expand_official.py xacro-sources/ros_kortex-c3280d8a6a6b5d96590d51538e3f265710a6c77d/kortex_description xacro-sources/ros_kortex-c3280d8a6a6b5d96590d51538e3f265710a6c77d/kortex_description/robots/gen3.xacro kinova-gen3-6dof-expanded.urdf dof:=6 vision:=true sim:=false`
Resolver: expand_official.py maps ROS $(find) to the supplied package path; official xacro CLI performs expansion.

| File |
| --- |
| .gitattributes |
| expand_official.py |
| kinova-gen3-6dof-expanded.urdf |
| kortex_description/arms/gen3/6dof/meshes/base_link.STL |
| kortex_description/arms/gen3/6dof/meshes/bicep_link.STL |
| kortex_description/arms/gen3/6dof/meshes/bracelet_with_vision_link.STL |
| kortex_description/arms/gen3/6dof/meshes/forearm_link.STL |
| kortex_description/arms/gen3/6dof/meshes/shoulder_link.STL |
| kortex_description/arms/gen3/6dof/meshes/spherical_wrist_1_link.STL |
| kortex_description/arms/gen3/6dof/meshes/spherical_wrist_2_link.STL |
| kortex_description/arms/gen3/6dof/urdf/gen3_macro.xacro |
| kortex_description/package.xml |
| kortex_description/robots/gen3.xacro |
| kortex_description/robots/kortex_robot.xacro |
| LICENSE |
