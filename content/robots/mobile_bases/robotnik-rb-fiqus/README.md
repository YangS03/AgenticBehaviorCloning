# robotnik-rb-fiqus

## Physics checklist

- Source 111 kg, corrected to 450 kg. Vendor fixed masses chassis_link 50 kg, rocker_link 5 kg, left_rear_protection_link 3 kg, right_rear_protection_link 3 kg. Housing, battery and covers share a corrected 400 kg after retaining the moving module masses. The vendor does not give an as-built component breakdown. Infer the aggregate fixed-body tensor from its measured housing envelope and corrected mass. [CAD](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95)
- Rated payload 1000 kg, speed 1.0 m/s.  [Datasheet](https://www.roscomponents.com/wp-content/uploads/2025/05/Robotnik_Datasheet_RB-FIQUS_EN.pdf)
- Four 750 W drives. Wheel geometry follows the vendor module frames and the 0.193 m radius. Compliant vertical travel distributes the contact loads.
- Deck ports are inferred from horizontal CAD faces. Bolt pattern unverified.
