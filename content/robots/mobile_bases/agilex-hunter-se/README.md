# AgileX HUNTER SE

## Physics checklist

- Source total 43.634 kg, corrected to 42 kg with 50 kg payload. The steering links include the front tyres a second time. Preserve the four wheel tensors, remove the duplicate wheel solids and assign the remainder of the curb mass to the housing. Scale its tensor by its corrected/source mass ratio. The source gives no separate battery tensor. [Vendor CAD](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/hunter_se/hunter_se_description)
- The SE manual specifies 42 kg, 4.8 m/s and a 1.9 m turning radius. [Manual](https://device.report/m/8ab60651b2c492e3c9cf53f6ca9551d21691cdafcd794d66e20d6498249a5e62) · [Product data](https://device.report/m/8ab60651b2c492e3c9cf53f6ca9551d21691cdafcd794d66e20d6498249a5e62)
- Four CAD wheel centres define the polygon. The rear axle midpoint is the planar reference. Top mount is inferred from the deck surface; bolt pattern unverified. Wheel visuals keep vendor transforms; tyre contact uses smooth spheres and compliant vertical travel. [Geometry](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/hunter_se/hunter_se_description)
- Two bounded rear velocity motors and two front steering servos. Wheel effort 9.844 Nm, speed 4.8 m/s and steering ±22°. The servo stiffness and critical damping follow the unloaded Ackermann bench.
