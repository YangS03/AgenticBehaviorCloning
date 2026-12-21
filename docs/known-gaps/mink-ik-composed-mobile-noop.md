# KG-ROB-038 The mink solver does not move arms on mobile bases

With `"ik": {"backend": "mink"}` on an AgileX Ranger with a Kinova Gen3, `tcp_target` returns the start pose. The likely cause is that wheels touching the ground count as a collision.

**Workaround.** Use the default backend `local_lm`, which reaches the target within 0.1 mm.
