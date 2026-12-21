# AgileX Ranger

## Physics checklist

- Source assembly 143.014 kg, corrected to 100 kg. CAD housing 88.758 kg corrected to 45.744 kg, retaining vendor hub and steer masses and their tensors. The vendor does not itemize the housing discrepancy. Scale its full tensor proportionally about its CAD COM. [Vendor CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a956c845903ee630538afeb17fe70afdd84/ranger/ranger_desription)
- Rated payload 150 kg, speed 2.6 m/s. 4 driven and steerable modules use CAD wheel centres and radii. [AgileX product catalog](https://general-laser.at/flyers/GL_Agilex-Robotics%202026CatalogV1.0.pdf)
- https://www.manualslib.com/manual/3379791/Agilex-Ranger.html?page=8 Four 22 Nm drive motors divided by measured radius. Steering effort uses the servo rating of 35 Nm. Independent suspension time constants follow the wheel sag at rated curb mass.
- Top ports are inferred from CAD deck geometry; bolt patterns unverified.
