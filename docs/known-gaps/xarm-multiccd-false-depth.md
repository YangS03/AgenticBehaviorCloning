# KG-PHY-008 multiCCD can report a false depth

With MuJoCo 3.15, multiCCD reported a penetration of 137 mm in a sweep of the xArm. The true distance is 0.37 mm, which is also the result without multiCCD. Newer versions have not been tested on this case.

**Workaround.** Compare a suspicious depth with `mj_geomDistance`, or run without multiCCD.
