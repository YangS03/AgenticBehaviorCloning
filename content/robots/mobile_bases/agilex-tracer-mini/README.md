# Tracer Mini

## Physics checklist

- The URDF weighs 102.66 kg. Four wheels each repeat a 17.416 kg inertial and the laser contributes 8.42 kg. Use 19.5 kg, the midpoint of the 18–21 kg curb range. Wheel masses use solid tyre envelopes and an inferred density of 1100 kg/m³. Scale the housing tensor by the remaining mass. [AgileX manual](https://www.agilex-italia.it/wp-content/uploads/2024/02/TRACER_MINI_E-BOOK.pdf)
- The CAD includes the wheels in the base mesh. Separate the hub surfaces and rear tyres at their URDF centres. The two rear supports use freely rolling spherical contacts as a caster approximation. The swing-arm suspension is at its nominal flat-ground pose. [Vendor model](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/tracer_mini)
- Payload 50 kg. The later manual lists 1.67 km/h, while Weston lists 1.6 m/s. Use the lower manual speed. Infer tractive effort from the 8-degree climb rating. [Weston specifications](https://westonrobot.github.io/docs-legacy/robot_user_guide/agilex/tracer_mini.html)
- Top plate and side rails are centred on their CAD faces. Mating patterns are unverified.
