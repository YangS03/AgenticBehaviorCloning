# AgileX Ranger Delta

## Physics checklist

- Source assembly 10.663 kg, corrected to 45 kg. CAD housing 4.666 kg corrected to 39.061 kg, retaining vendor hub and steer masses and their tensors. The vendor does not itemize the housing discrepancy. Scale its full tensor proportionally about its CAD COM. Select the 45 kg lower end of the product weight range for the standard base with optional sensors removed. Their mount frames are retained. [Vendor CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger_delta/ranger_delta_description)
- Rated payload 80 kg, speed 1.5 m/s. 3 driven and steerable modules use CAD wheel centres and radii. [AgileX product catalog](https://general-laser.at/flyers/GL_Agilex-Robotics%202026CatalogV1.0.pdf)
- https://general-laser.at/flyers/GL_Agilex-Robotics%202026CatalogV1.0.pdf Minimum required steady effort from full-load weight times sin(8 degree grade); losses and peak torque unreported. Steering effort is bounded by the no-slip moment of one evenly loaded tyre about its outer radius. Independent suspension time constants follow the wheel sag at rated curb mass.
- Top ports are inferred from CAD deck geometry; bolt patterns unverified.
