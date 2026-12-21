# robotnik-summit-xl

## Physics checklist

- Source 51 kg, equipped 45 kg, payload 20 kg. Legacy rubber-wheel Summit XL uses the 2020 datasheet. Retain the four 6.5 kg wheel masses and allocate the remaining 19 kg to the chassis. [Specifications](https://robotnik.eu/wp-content/uploads/2020/06/Robotnik_DATASHEET_SUMMIT-XL_EN-Copia.pdf)
- Four driven wheels on 0.458 m wheelbase and 0.47 m track. [Chassis model](https://github.com/RobotnikAutomation/summit_xl_common/tree/bb11a00)
- The pack drives as `dynamic_planar` (force-limited planar root); the wheels are visual and have no joints.
- Speed 1 m/s, acceleration 2.5 m/s², yaw rate 1 rad/s and yaw acceleration 3.2 rad/s². Wheel torque capped at 100 Nm. https://github.com/RobotnikAutomation/summit_xl_common/tree/bb11a00 rubber_wheel joint effort. [Limits](https://github.com/RobotnikAutomation/summit_xl_common/blob/bb11a00/summit_xl_navigation/config/base_local_planner_params.yaml)

