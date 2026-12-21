# WUJI Hand 2.3 (Beta), right, bare

Vendor release v2026.12.21, MIT. [Pinned source](https://github.com/wuji-technology/wuji-description/tree/21af8a041ede95e8e8c9993db85a2dd7c4646e72) · [Specifications](https://docs.wuji.tech/docs/en/wuji-hand2/v2.3/specs) · [Joint table](https://docs.wuji.tech/docs/en/wuji-hand2/v2.3/joint-table).

The original files below are under `meshes/` with their upstream paths.

| Vendor path | Bytes |
|---|---:|
| `LICENSE` | 1072 |
| `hand2/hand2_3/body/mjcf/right.xml` | 26852 |
| `hand2/hand2_3/body/urdf/right.urdf` | 33970 |
| `hand2/hand2_3/body/meshes/right/r_mount.STL` | 1782584 |
| `hand2/hand2_3/body/meshes/right/r_wrist.STL` | 1181684 |
| `hand2/hand2_3/body/meshes/right/r_thumb_proximal.STL` | 116384 |
| `hand2/hand2_3/body/meshes/right/r_thumb_proximal_abd.STL` | 59384 |
| `hand2/hand2_3/body/meshes/right/r_thumb_middle.STL` | 40984 |
| `hand2/hand2_3/body/meshes/right/r_thumb_distal.STL` | 1042584 |
| `hand2/hand2_3/body/meshes/right/r_thumb_tip_sensor_frame.STL` | 134884 |
| `hand2/hand2_3/body/meshes/right/r_index_finger_proximal.STL` | 71684 |
| `hand2/hand2_3/body/meshes/right/r_index_finger_proximal_abd.STL` | 60584 |
| `hand2/hand2_3/body/meshes/right/r_index_finger_middle.STL` | 105484 |
| `hand2/hand2_3/body/meshes/right/r_index_finger_distal.STL` | 479984 |
| `hand2/hand2_3/body/meshes/right/r_index_finger_tip_sensor_frame.STL` | 336884 |
| `hand2/hand2_3/body/meshes/right/r_middle_finger_proximal.STL` | 71684 |
| `hand2/hand2_3/body/meshes/right/r_middle_finger_proximal_abd.STL` | 60584 |
| `hand2/hand2_3/body/meshes/right/r_middle_finger_middle.STL` | 105484 |
| `hand2/hand2_3/body/meshes/right/r_middle_finger_distal.STL` | 479984 |
| `hand2/hand2_3/body/meshes/right/r_middle_finger_tip_sensor_frame.STL` | 336884 |
| `hand2/hand2_3/body/meshes/right/r_ring_finger_proximal.STL` | 71684 |
| `hand2/hand2_3/body/meshes/right/r_ring_finger_proximal_abd.STL` | 60584 |
| `hand2/hand2_3/body/meshes/right/r_ring_finger_middle.STL` | 105484 |
| `hand2/hand2_3/body/meshes/right/r_ring_finger_distal.STL` | 479984 |
| `hand2/hand2_3/body/meshes/right/r_ring_finger_tip_sensor_frame.STL` | 336884 |
| `hand2/hand2_3/body/meshes/right/r_pinky_proximal.STL` | 67984 |
| `hand2/hand2_3/body/meshes/right/r_pinky_proximal_abd.STL` | 62484 |
| `hand2/hand2_3/body/meshes/right/r_pinky_middle.STL` | 106984 |
| `hand2/hand2_3/body/meshes/right/r_pinky_distal.STL` | 479984 |
| `hand2/hand2_3/body/meshes/right/r_pinky_tip_sensor_frame.STL` | 336884 |

Flange drawing consulted in the vendor checkout: [wuji-hand2-description-adapter-flange_hand2_3.pdf](https://github.com/wuji-technology/wuji-description/tree/21af8a041ede95e8e8c9993db85a2dd7c4646e72/hand2/hand2_3/attachment/wuji-hand2-description-adapter-flange_hand2_3.pdf), 62189 bytes. The flange and wrist adapter are included in the mount mesh.

The bare MJCF totals 687.4 g. The vendor quotes approximately 830 g including soft pad, adapter mount and flange, and 180 x 80 x 40 mm excluding the adapter mount and flange. Peak fingertip force is rated at least 12 N. [Product](https://wuji.tech/en/hand2) · [Hardware specifications](https://docs.wuji.tech/docs/en/wuji-hand2/v2.3/specs).

The vendor uses independently actuated rotary joints, one actuator per joint. The MJCF uses one convex collision hull per link mesh and default friction (sliding 1.0, torsional 0.005 m, rolling 0.0001 m). The coefficient is a simulation parameter. The vendor does not give a measured pad/object friction pair in the specifications.

## Joint torque limits: deviation from the vendor MJCF

The pack limits each joint to the torque the hand's firmware allows, not to the `forcerange` of the vendor MJCF. A vendor reply in [wuji-description issue 29](https://github.com/wuji-technology/wuji-description/issues/29) says that `forcerange` was not derived from the motors and asks for it to be replaced by the read-back values until a corrected model is released. The files under `meshes/` stay unchanged; `hand.json` `grip_force` sets the values.

| Joint (N·m) | Vendor MJCF and URDF | Firmware ceiling, used here | Vendor setting for long holds |
|---|---:|---:|---:|
| Thumb CMC flexion | 0.6 | 0.8272 | 0.6204 |
| Thumb CMC abduction | 0.6 | 0.709 | 0.5318 |
| Thumb MCP | 0.3 | 0.4432 | 0.3324 |
| Thumb IP | 0.3 | 0.2658 | 0.1994 |
| Index, middle, ring MCP flexion | 2.0 | 0.8272 | 0.6204 |
| Index, middle, ring MCP abduction | 0.2 | 0.3346 | 0.2510 |
| Index, middle, ring PIP and DIP | 0.3 | 0.3346 | 0.2510 |
| Little MCP flexion | 2.0 | 0.8922 | 0.6692 |
| Little MCP abduction | 0.2 | 0.223 | 0.1673 |
| Little PIP and DIP | 0.3 | 0.223 | 0.1673 |

The ceilings were read from a Hand 2.2 with firmware 3.1.1. The vendor's [settings for Hand 2.3](https://docs.wuji.tech/docs/zh/wuji-hand2/v2.3/best-practices) are 75 % of them on every joint, so the same ceilings apply here. They are [joint output torques](https://docs.wuji.tech/docs/zh/wuji-sdk/latest/api/wuji-hand-2) at the motor current limit; the delivered torque was not measured.

## Joint controller: deviation from the vendor MJCF

The hand leaves the factory in the mode `MIT_V2`: torque = kp (target - position) + kd (target speed - speed) + feed-forward, cut to `effort_limit`, computed at 1000 Hz per joint. Commands may come at up to 1000 Hz. The gains are 0 after every power-on and the program must set them, so there are no firmware default gains; the SDK accepts any finite value from 0. [Specifications](https://docs.wuji.tech/docs/zh/wuji-hand2/v2.3/specs) · [Control law](https://docs.wuji.tech/docs/zh/wuji-hand2/v2.3/mit-control) · [Interface](https://docs.wuji.tech/docs/zh/wuji-sdk/latest/api/wuji-hand-2)

The pack uses the vendor's basic scheme for Hand 2.3, recommended for long holds, everyday teleoperation and in-hand manipulation. The vendor MJCF gains are several times softer. In simulation the target speed and the feed-forward are 0. [Vendor schemes](https://docs.wuji.tech/docs/zh/wuji-hand2/v2.3/best-practices)

| Joint | Vendor MJCF kp | kp here (N·m/rad) | kd here (N·m·s/rad) |
|---|---:|---:|---:|
| Thumb CMC flexion | 0.41 | 4.103 | 0.0821 |
| Thumb CMC abduction | 0.69 | 3.517 | 0.0703 |
| Thumb MCP | 0.24 | 2.198 | 0.0440 |
| Thumb IP | 0.21 | 1.318 | 0.0264 |
| Index, middle, ring MCP flexion | 0.36 to 0.37 | 4.103 | 0.0821 |
| Index, middle, ring MCP abduction | 0.42 to 0.46 | 1.660 | 0.0332 |
| Index, middle, ring PIP and DIP | 0.18 to 0.25 | 1.660 | 0.0332 |
| Little MCP flexion | 0.37 | 4.426 | 0.0885 |
| Little MCP abduction, PIP and DIP | 0.20 to 0.41 | 1.106 | 0.0221 |

The vendor also publishes a softer scheme (0.6 times kp, 0.5 times kd and the ceiling torque) and a stiffer one (1.6 times kp). The basic scheme sets `effort_limit` to 75 % of the ceilings above; the pack keeps the ceilings, because they are what the joint can do.
