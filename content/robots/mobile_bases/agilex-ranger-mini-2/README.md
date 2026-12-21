# AgileX Ranger Mini 2.0

## Physics checklist

- The xacro omits a housing inertial and assigns all 32 kg to its four modules. Infer a 32.5 kg housing tensor from its CAD envelope and distribute each 8 kg module between the rotating hub and the steering fork using the corresponding V3 fork mass. The V2 wheel inertias exceed the envelope of an 8 kg, 100 mm radius hub. Replacement tensors use the hub mass, 100 mm radius and 80 mm tyre width. Fork tensors use their CAD envelopes and assigned masses. [CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_mini/ranger_mini_v2)
- The AgileX catalog defines the 64.5 kg configuration with an 80 kg payload. The 5.4 km/h operating speed is 1.5 m/s. [Product specifications](https://www.majurobotics.com/agilex/catalog.pdf)
- Four bounded drive and steering actuators. Motor power 350 W per hub, steering range ±2.1 rad, steering effort 5 Nm. Independent vertical compliance represents the suspension. Wheel centres use the product drawing. [Controller geometry](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_mini/ranger_mini_v2)
- Deck ports use the horizontal mounting faces; their bolt patterns are inferred.
