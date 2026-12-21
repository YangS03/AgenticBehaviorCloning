# Clearpath Husky A300 (mecanum)

## Physics checklist

- The 70 kg chassis and four 2.5 kg mecanum wheels sum to the rated 80 kg. The original housing inertia formula is retained. Rated payload 100 kg. [Specifications](https://clearpathrobotics.com/husky-unmanned-ground-vehicle-robot/) · [CAD](https://github.com/clearpathrobotics/clearpath_common/tree/ca416eaf752e1db86fb1c725122dc5a33c758170/clearpath_platform_description/urdf/a300)
- Four bounded driven hubs, each with one passive equivalent roller and compliant suspension. Split each cylinder tensor among its coincident suspension, hub and roller bodies.  The omni controller config lists a 0.1625 m wheel radius; the option-specific xacro specifies 0.1524 m, used for both contact and actuator conversion.
- Controller limits 2.0 m/s, 2.0 m/s², 2.0 rad/s, 4.0 rad/s². [Clearpath controller](https://github.com/clearpathrobotics/clearpath_common/tree/ca416eaf752e1db86fb1c725122dc5a33c758170/clearpath_control/config/a300/control/omni_4wd.yaml)
- The mounting ports use the vendor frame chain. Bolt patterns unverified.
