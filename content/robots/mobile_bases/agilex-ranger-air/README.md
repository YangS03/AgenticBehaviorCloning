# AgileX Ranger Air

## Physics checklist

- Source assembly 16.405 kg, corrected to 50 kg. CAD housing 9.626 kg corrected to 43.294 kg, retaining vendor hub and steer masses and their tensors. The vendor does not itemize the housing discrepancy. Scale its full tensor proportionally about its CAD COM. Select the 50 kg lower end of the product weight range for the standard base with optional sensors removed. Their mount frames are retained. [Vendor CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_air/ranger_air_description)
- Rated payload 80 kg, speed 1.5 m/s. 4 driven and steerable modules use CAD wheel centres and radii. [AgileX product catalog](https://general-laser.at/flyers/GL_Agilex-Robotics%202026CatalogV1.0.pdf)
- https://cdn.shopify.com/s/files/1/0551/0630/6141/files/RANGER_AIR_USER_MANUAL.pdf?v=1792566920 Four 150 W hub motors divided by rated speed. Steering effort is bounded by the no-slip moment of one evenly loaded tyre about its outer radius. Independent suspension time constants follow the wheel sag at rated curb mass.
- Top ports are inferred from CAD deck geometry; bolt patterns unverified.
