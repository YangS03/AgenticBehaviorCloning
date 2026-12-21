# pal-tiago-omni-base

## Physics checklist

- Housing, dock, antennas, suspension arms and four wheels total 42.108 kg. Preserve wheel and suspension masses and assign the missing mass to the housing, scaling its tensor. Use the handbook configuration (48 kg, 150 kg payload, 1 m/s), matching the CAD envelope and controller speed. The 2023 sales sheet describes 100 kg and 1.5 m/s. [Specifications](https://docs.pal-robotics.com/tiago-omni-base/handbook.html)
- Four 6 Nm wheel actuators. PAL configures translation to 1 m/s and 1 m/s2, yaw to 2.09 rad/s and 2.09 rad/s2. [Limits](https://github.com/pal-robotics/omni_base_robot/tree/70fa272c16daf2147b5827948fb90bc6e30f9478/omni_base_controller_configuration/config/mobile_base_controller.yaml)
- Four driven hubs and four passive equivalent rollers. Top port uses top of the upper base_link housing box. [Geometry](https://github.com/pal-robotics/omni_base_robot/tree/70fa272c16daf2147b5827948fb90bc6e30f9478)
