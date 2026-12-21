# agilex-bunker-mini-2

## Physics checklist

- Single-link AgileX CAD weighs 40.954 kg. The curb rating is 56 kg and the rated payload is 25 kg. The CAD export gives no breakdown of the mass difference. All six COM tensor components scale by 1.36739, preserving the vendor COM and radii of gyration. [AgileX specifications](https://global.agilex.ai/products/bunker-mini-tracked-mobile-robot)
- Two belts share a tractive effort of 138.0 N inferred from the full-load 10° climb. The nonholonomic planar drive enforces coupled belt speeds, a 1 m/s chassis ceiling and a 2 rad/s CAN yaw limit. [AgileX manual](https://www.agilex-italia.it/wp-content/uploads/2024/02/BUNKER_MINI_2.0_E-BOOK.pdf)
- Tread vertices determine the support rectangle. Rail and plate ports are inferred from the mesh. The bolt pattern is unverified. [CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/bunker/bunker_mini)
