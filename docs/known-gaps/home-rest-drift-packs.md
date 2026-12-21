# KG-ROB-011 Six packs move in their home pose

The home pose and the servo gains do not fit together, so links drift by more than 0.5 mm at rest: ALOHA 24.5 mm, H1 Inspire 25.2 mm, Trossen WXAI bimanual 8.5 mm, G1 Inspire 2.4 mm, G1 BrainCo 2.4 mm, Hello Robot Stretch 0.9 mm. In the three humanoids the arms and hands hold still; the rest comes from the ankles, because the legs have no gravity compensation.

**Workaround.** Let the robot settle and take the settled state as the start state.
