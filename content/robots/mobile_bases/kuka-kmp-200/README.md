# kuka-kmp-200

## Physics checklist

- The fixed-wheel URDF chassis, scanners and wheels sum to 441.82 kg. Scale link masses and tensors to the 397 kg bare vehicle and place the aggregate COM at the 260 mm unloaded height. The V7 manual gross limit of 595 kg leaves 198 kg; the older sales sheet lists 390 kg and 200 kg payload. [Specifications](https://ballardintl.com/wp-content/uploads/2025/06/KMR-iiwa-omniMove-Spec-Sheet.pdf)
- 1 m/s longitudinal and 0.56 m/s lateral; scalar bound 0.56 m/s. Yaw 0.51 rad/s, acceleration 0.5 m/s2, normal braking 1 m/s2. Effective wheel torque derives from gross braking force times radius/4. The midpoint of the specified static friction interval (0.3, 0.7) exceeds the 3% grade. [Limits](https://ballardintl.com/wp-content/uploads/2025/06/KMR-iiwa-omniMove-Spec-Sheet.pdf pp.72-74)
- Four driven hubs and four passive equivalent rollers. Top port uses base link to iiwa mounting frame atop three housing layers. [Geometry](https://github.com/stoic-roboticist/kmriiwa_ws_devel/tree/582c2477ec29c9eb68bd826c64f2ec1f76feb4a6/src/kmr_bringup)
