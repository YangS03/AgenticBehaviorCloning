# KG-CLOTH-008 libuipc cloth sticks even without friction

In libuipc the contact is defined between mesh elements, so cloth must climb over the unevenness of the mesh to slide. This acts like a static friction of 0.01–0.06 even if the coefficient is 0. Example: fingers without friction hold a 12 g towel at 5.7 N and drop it at 2.9 N.

**Workaround.** Do not trust results that depend on a friction below 0.1. To show that a grasp fails without friction, use a light grip and state the force.
