# Neobotix MPO-700

## Physics checklist

- The vendor xacro assigns 140 kg to the housing and 13.9 kg to each module. The manual specifies 142 kg complete and 18 kg per module. Retain 1.2 kg per wheel and assign the remaining module mass to the steering head, leaving 70 kg for the bare housing. The single repeated housing inertia is replaced using the CAD housing envelope about its centre. Tyre tensors use the published radius and CAD width. [Model](https://github.com/neobotix/neo_mpo_700-2/tree/0fd7fca5ebced2710f5a6e474bb573b59b1c5f29) · [Specifications](https://www.neobotix-robots.com/fileadmin/images/downloads/Bedienungsanleitung_2022/MPO-700_Englisch.pdf)
- Standard payload 400.0 kg. [Datasheet](https://www.neobotix-robots.com/products/mobile-robots/mobile-robot-mpo-700)
- swerve drive, wheel radius 0.09 m. The navigation configuration sets 0.8 m/s, 0.25 m/s² and 0.8 rad/s. [Controller](https://github.com/neobotix/neo_mpo_700-2/tree/0fd7fca5ebced2710f5a6e474bb573b59b1c5f29/configs/navigation/navigation.yaml)
- Ports use upper CAD deck faces. Bolt pattern unverified.
- All four wheel centres sit 45 mm outboard of their steering pivots. Feedforward accounts for chassis yaw and relative steering rate.
