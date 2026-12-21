# KG-PHY-006 Thin boxes can get a false deep contact on CUDA

In MuJoCo-Warp 3.15 the box-box collider sometimes returned one extra contact for thin boxes, such as finger pads 4–10 mm thick: 29–80 mm deep, with force peaks of 1.6–2.9 kN. The minimal case `tests/fixtures/mjwarp_boxbox_spurious.xml` is correct in the installed version. A grasp with the complete ARX L5 has not been measured again on CUDA.

**Workaround.** Use capsules for finger pads, and compare grasps with thin boxes against a CPU run.
