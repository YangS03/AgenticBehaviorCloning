# seekur-jr

## Physics checklist

- Source 80 kg, equipped 77 kg, payload 40 kg. The source uses P3AT hub coordinates and a transposed box. Apply the manufacturer drawing to the longitudinal body and pneumatic tyre envelope; infer hub spacings by subtracting tyre diameter and tread width from overall length and width. [Specifications](https://www.generationrobots.com/media/SeekurJr-Datasheet-RevB.pdf)
- Four driven wheels on 0.7916 m wheelbase and 0.635 m track. The contact model uses independently compliant hubs, 5% rolling-radius static sag and critical damping, following the framework skid bench. [Chassis model](https://github.com/irsl-sbu/amr-ros-config/tree/3fc4a79/description)
- Speed 1.2 m/s, acceleration 5.886 m/s², yaw rate 1.39626 rad/s and yaw acceleration 20.1743 rad/s². Wheel torque capped at 34.984 Nm. https://www.generationrobots.com/media/SeekurJr-Datasheet-RevB.pdf Loaded grade force times radius divided among four wheels. [Limits](https://www.generationrobots.com/media/SeekurJr-Datasheet-RevB.pdf)
