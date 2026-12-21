# Source

Integrated fixed-base arm and AGX gripper; xacro 2.1.1 expanded via process_file with no mappings, package find resolved only in derived copies. Full official flange geometry/inertia included. Virtual driver removed; fingers coupled equally/oppositely. Same-source STL visuals; raw DAE preserved. Bimanual base placement uncalibrated. Gravity compensation models the official agilex-arm-gravity-compensation piper_x controller example, not identified hardware gains.

The files are stored as in the upstream repository. The SHA256 values are of the raw bytes.

| File | URL | commit | Licence |
|---|---|---|---|
| `agilex-piper-x/upstream/agilex/LICENSE` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/LICENSE | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/agx_gripper/meshes/gripper_base.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/gripper_base.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/agx_gripper/meshes/gripper_link1.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/gripper_link1.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/agx_gripper/meshes/gripper_link2.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/gripper_link2.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/agx_gripper/urdf/agx_gripper_description.urdf` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/urdf/agx_gripper_description.urdf | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/base_link.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/base_link.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/flange.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/flange.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link1.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link1.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link2.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link2.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link3.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link3.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link4.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link4.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link5.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link5.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/meshes/link6.stl` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/link6.stl | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/urdf/piper_x_description.urdf` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/urdf/piper_x_description.urdf | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `agilex-piper-x/upstream/agilex/piper_x/urdf/piper_x_with_gripper_description.xacro` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/urdf/piper_x_with_gripper_description.xacro | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |

The pack holds only the STL, URDF/Xacro and licence files that it uses. The model reads the vendor STL files.
| `upstream/agilex/piper_x/meshes/dae/base_link.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/base_link.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/flange.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/flange.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link1.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link1.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link2.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link2.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link3.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link3.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link4.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link4.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link5.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link5.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/piper_x/meshes/dae/link6.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/piper_x/meshes/dae/link6.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/agx_gripper/meshes/dae/gripper_base.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/dae/gripper_base.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/agx_gripper/meshes/dae/gripper_link1.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/dae/gripper_link1.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
| `upstream/agilex/agx_gripper/meshes/dae/gripper_link2.dae` | https://github.com/agilexrobotics/agx_arm_urdf/raw/680fa925cd00db7e2628563d2edc5540963045de/agx_gripper/meshes/dae/gripper_link2.dae | `680fa925cd00db7e2628563d2edc5540963045de` | MIT |
