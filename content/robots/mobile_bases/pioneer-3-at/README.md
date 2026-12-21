# pioneer-3-at

## Physics checklist

- Source 27.4 kg, equipped 12 kg, payload 12 kg. Retain measured link geometry and wheel masses; correct housing for the equipped mass. Hard-floor payload applies. [Specifications](https://www.generationrobots.com/media/Pioneer3AT-P3AT-RevA-datasheet.pdf)
- Four driven wheels on 0.269 m wheelbase and 0.394 m track. The contact model uses independently compliant hubs, 5% rolling-radius static sag and critical damping, following the framework skid bench. [Chassis model](https://github.com/irsl-sbu/amr-ros-config/tree/3fc4a79/description)
- Speed 0.7 m/s, acceleration 3.24074 m/s², yaw rate 2.44346 rad/s and yaw acceleration 34.5658 rad/s². Wheel torque capped at 2.13889 Nm. https://www.generationrobots.com/media/Pioneer3AT-P3AT-RevA-datasheet.pdf Loaded grade force times radius divided among four wheels. [Limits](https://www.generationrobots.com/media/Pioneer3AT-P3AT-RevA-datasheet.pdf)
