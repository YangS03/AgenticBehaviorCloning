# segway-rmp-440-le

## Physics checklist

- Source 106.01 kg, equipped 120 kg, payload 90 kg. The equipped housing includes batteries and electronics. Table 3 distinguishes 180 kg centered payload from 90 kg for turning on high-traction ground. Use the high-traction rating and firmware default speed. [Specifications](https://www.generationrobots.com/media/UserManual-RMP440LE.pdf)
- Four driven wheels on 0.571496 m wheelbase and 0.6735 m track. The contact model uses independently compliant hubs, 5% rolling-radius static sag and critical damping, following the framework skid bench. [Chassis model](https://github.com/sri-robotics/segwayrmp/tree/33d536b/rmp_description)
- Speed 2.2357 m/s, acceleration 3.923 m/s², yaw rate 3 rad/s and yaw acceleration 28.274 rad/s². Wheel torque capped at 100 Nm. https://www.generationrobots.com/media/UserManual-RMP440LE.pdf Table 3 per-wheel peak torque. [Limits](https://www.generationrobots.com/media/UserManual-RMP440LE.pdf)
