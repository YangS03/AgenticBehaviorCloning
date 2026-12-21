# Clearpath Dingo-O

## Physics checklist

- The model uses a round 14 kg housing and omits a configuration-specific battery/module mass breakdown. Preserve four 0.4 kg wheels, remove the dummy IMU mass and scale the housing tensor to 15.9 kg. Rated payload 25 kg. [Specifications](https://docs.clearpathrobotics.com/docs_robots/indoor_robots/dingo/user_manual_dingo/) · [CAD](https://github.com/clearpathrobotics/clearpath_common/tree/ca416eaf752e1db86fb1c725122dc5a33c758170/clearpath_platform_description/urdf/do100)
- Four bounded driven hubs, each with one passive equivalent roller and compliant suspension. Split each cylinder tensor among its coincident suspension, hub and roller bodies. 
- Controller limits 1.3 m/s, 1.0 m/s², 4.0 rad/s, 2.0 rad/s². [Clearpath controller](https://github.com/clearpathrobotics/clearpath_common/tree/ca416eaf752e1db86fb1c725122dc5a33c758170/clearpath_control/config/do100/control/omni_4wd.yaml)
- The mounting ports use the vendor frame chain. Bolt patterns unverified.
