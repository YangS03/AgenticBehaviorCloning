# KG-ROB-004 Suction cups are approximated by spheres

MuJoCo-Warp loses the adhesion contact between two boxes when they are farther apart than the margin. ARS therefore turns the front of a suction pad into a sphere of `contact_radius_m`. This holds a 0.1 kg box for 3 s, within 0.3 mm of native MuJoCo. It is not a model of a vacuum seal, and it works on rigid bodies only. On some real packs the housing covers the cup.

**Workaround.** Declare the suction channel, `contact_radius_m` and the TCP, and test the grasp with your own pack.
