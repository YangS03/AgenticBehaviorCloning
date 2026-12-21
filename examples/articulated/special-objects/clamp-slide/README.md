# Clamp lever and friction hinge

![A slide with a clamp lever](images/rgb.jpg)

A tool post slides on a rail. With the red lever up, a `type: lock` mechanism gives the rail 40 N of friction and the finger cannot push the post. With the lever down, the friction is 0.5 N and the post moves.

The lever itself is a `type: friction_hold` joint (0.15 N·m): it stays where you leave it, like a laptop hinge.

In the interaction the finger first pushes the locked post (`pushed_mm`), then presses the lever to about −30° and pushes the post by about 30 mm. The `when` condition of a lock can also read a script state.
