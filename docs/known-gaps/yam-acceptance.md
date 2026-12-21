# KG-ROB-013 The I2RT YAM sags under load

The controller has no integral term, so the TCP drops about 10 mm with a 0.35 kg load, and the arm places objects with an error of 18–20 mm.

**Workaround.** Allow for the sag in tasks that need an exact height, and use 2.5 ms steps or finer.
