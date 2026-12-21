# agilex-bunker-pro-2

## Physics checklist

- Single-link AgileX CAD weighs 117.130 kg. The curb rating is 225 kg and the rated payload is 120 kg. The CAD export gives no breakdown of the mass difference. All six COM tensor components scale by 1.92094, preserving the vendor COM and radii of gyration. [AgileX specifications](https://global.agilex.ai/products/bunker-pro-all-terrain-tracked-ugv)
- Two belts share a tractive effort of 1430.3 N inferred from the full-load 25° climb. The nonholonomic planar drive enforces coupled belt speeds, a 1.5 m/s chassis ceiling and a 1 rad/s CAN yaw limit. [AgileX manual](https://static.generation-robots.com/media/agilex-bunker-pro-2.0-user-manual.pdf)
- Tread vertices determine the support rectangle. Rail and plate ports are inferred from the mesh. The bolt pattern is unverified. [CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/bunker/bunker_pro2)
