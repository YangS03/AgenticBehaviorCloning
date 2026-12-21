# bambot-base

## Physics checklist

- URDF has no inertials. Estimate 0.896 kg printed body from signed STL volume and wall area, 15% infill, 0.84 mm sides, 1 mm caps and 1.27 g/cm³ filament from https://github.com/timqian/bambot/releases/tag/v0.0.1. Add three 55 g servos and three 105 g wheels (https://www.vexrobotics.com/wheels.html). Controller, wires and fasteners are unweighed. Use the component mesh shapes for inertia. [Specifications](https://github.com/timqian/bambot/tree/eba23eb2f4db4e0761911f983cd1a9f72e247a7b/hardware/README.md)
- The native wheels have fused roller geometry without passive roller joints. The wheel controller requires one child roller hinge per powered hub. The pack therefore drives as `dynamic_planar`. [Original model](https://github.com/timqian/bambot/tree/eba23eb2f4db4e0761911f983cd1a9f72e247a7b/website/public/URDFs/bambot_v0_base.urdf)
- 0.660 kg payload, 0.239389 m/s, 0.85273 rad/s and 6.867 m/s². [Controller](https://cdn.robotshop.com/media/F/Fit/RB-Fit-155/pdf/feetech_12v_30kg_cm_magnetic_encoding_servo_sts321_specification_pdf.pdf)
- Native arm attachment from the full assembly; screw pattern unverified. [Geometry](https://github.com/timqian/bambot/tree/eba23eb2f4db4e0761911f983cd1a9f72e247a7b/website/public/URDFs/bambot_v0_base.urdf)
