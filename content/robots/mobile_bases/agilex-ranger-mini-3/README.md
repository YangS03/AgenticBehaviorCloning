# AgileX Ranger Mini 3.0

## Physics checklist

- The xacro assigns a round 10 kg to the housing. Preserve four 8 kg wheels and four 1 kg steering forks and rescale the housing tensor to its 39 kg residual mass. Its published COM is above the CAD roof. Move it to the housing envelope centre. The source cylinder tensor uses a 90 mm radius with its spin principal axis along z, while the joint spins about y. Replacement tensors use the hub mass, 100 mm radius and 80 mm tyre width. Fork tensors use their CAD envelopes and assigned masses. [CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_mini/ranger_mini_v3)
- The model-specific product sheet rates 120 kg payload and 75 kg curb weight; reseller tables also list 100 kg payload, and the 2026 general catalog lists 73 kg curb weight. [Product specifications](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/RM3.0_product_sheet.pdf?v=1792663120)
- Four bounded drive and steering actuators. Motor power 350 W per hub, steering range ±2.1 rad, steering effort 5 Nm. Independent vertical compliance represents the suspension. Wheel centres use the product drawing. [Controller geometry](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_mini/ranger_mini_v3)
- Deck ports use the horizontal mounting faces; their bolt patterns are inferred.
