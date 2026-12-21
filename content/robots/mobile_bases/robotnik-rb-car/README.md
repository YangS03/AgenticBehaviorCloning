# Robotnik RB-CAR

## Physics checklist

- The Gazebo model uses a 125 kg housing, four 8 kg wheels and six 1 g dummy steering and axle carriers. The datasheet curb mass includes batteries. Remove dummy carriers and assign the residual 768 kg to the housing, scaling its full tensor by 768/125 about its vendor COM. Battery positions are unpublished. [Vendor model](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95)
- 227 kg cargo rating on the rear bed. The passenger allowance is separate. The inferred mounting frame is the area centroid of the rear bed surface. [Datasheet](https://robotnik.eu/wp-content/uploads/2022/02/Robotnik-RB-CAR-Datasheet-220110-EN.pdf)
- Four compliant wheel contacts, two 204.95 Nm rear drive motors and two 50 Nm steering actuators. The 35 km/h chassis rating limits the vendor controller's 39.02 rad/s axle range. [Controller](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95/simulators/gazebo_ignition/rbcar/rbcar_control.urdf.xacro) · [Axle model](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95/urdf/wheels/rbcar/suspension_wheel_v4.urdf.xacro)
