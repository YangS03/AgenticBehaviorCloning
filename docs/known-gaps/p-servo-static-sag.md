# KG-ROB-001 Arms with proportional servos sag too much

The servo gains of the ALOHA/ViperX, OMX, Koch and Stretch models are softer than the real motors, and there is no gravity compensation. The wrist of the ViperX 300s sags 0.039 rad in simulation and 0.009 rad in reality; the elbow sags about twice as much as the real one.

**Workaround.** Compare the pack with a real recording: `ars robots playtest ... --scenarios rollout` writes `static_sag.json`.
