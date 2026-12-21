# robotnik-rb-vogui

## Physics checklist

- Source 100 kg, corrected to 165 kg. Vendor fixed masses chassis_link 25 kg, battery_link 45 kg. Housing, battery and covers share a corrected 135 kg after retaining the moving module masses. The vendor does not give an as-built component breakdown. Infer the aggregate fixed-body tensor from its measured housing envelope and corrected mass. [CAD](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3cbe9c9db56cca7b6b1976890547c431d95)
- Rated payload 150 kg, speed 2.5 m/s. The 2021 bare base sheet specifies 150 kg payload. The 2024 MMR's 125 kg rating applies to the arm-equipped configuration. [Datasheet](https://robotnik.eu/wp-content/uploads/2021/06/Robotnik_DATASHEET_RB-VOGUI_EN_010621_compressed.pdf)
- Four 500 W drives. Wheel geometry follows the vendor module frames and the 0.1165 m radius. Compliant vertical travel distributes the contact loads.
- Deck ports are inferred from horizontal CAD faces. Bolt pattern unverified.
