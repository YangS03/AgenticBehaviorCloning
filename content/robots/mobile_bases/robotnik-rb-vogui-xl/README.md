# robotnik-rb-vogui-xl

## Physics checklist

- Source 100 kg, corrected to 250 kg. Vendor fixed masses chassis_link 25 kg, battery_link 45 kg. Housing, battery and covers share a corrected 220 kg after retaining the moving module masses. The vendor does not give an as-built component breakdown. Infer the aggregate fixed-body tensor from its measured housing envelope and corrected mass. [CAD](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95)
- Rated payload 200 kg, speed 1.0 m/s.  [Datasheet](https://robotnik.eu/wp-content/uploads/2024/07/Robotnik_Datasheet_RB-VOGUI-XL_2024_EN.pdf)
- Four 750 W drives. Wheel geometry follows the vendor module frames and the 0.1745 m radius. Compliant vertical travel distributes the contact loads.
- Deck ports are inferred from horizontal CAD faces. Bolt pattern unverified.
