# KG-ROB-003 TCP control needs a fixed base or a mobile support

TCP targets work for arms with a fixed base and for arms mounted on a mobile base. Free-floating robots without a support, multi-finger hands without a TCP, packs with two arms in one, and torque or velocity actuators are refused with `TCP is not supported for this instance`.

**Workaround.** Mount the arm on a mobile base with `ars_robot_compose` or `ars robots compose`.
