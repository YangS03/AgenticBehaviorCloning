# robotnik-rb-kairos-plus-base

## Physics checklist

- Source 151 kg, corrected to 115 kg. Vendor fixed masses base_link 125 kg. Housing, battery and covers share a corrected 89 kg after retaining the moving module masses. The vendor does not give an as-built component breakdown. Infer the aggregate fixed-body tensor from its measured housing envelope and corrected mass. [CAD](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95)
- Rated payload 100 kg, speed 1.5 m/s. The base-only sheet gives 115 kg. Standard mecanum wheels are rated for 100 kg; the 250 kg option requires the high-load wheel set. [Datasheet](https://robotnik.eu/wp-content/uploads/2024/09/Robotnik_Datasheet_RB-KAIROS_2024_EN.pdf)
- Four 500 W drives. Wheel geometry follows the vendor module frames and the 0.127 m radius. Compliant vertical travel distributes the contact loads.
- Deck ports are inferred from horizontal CAD faces. Bolt pattern unverified.
