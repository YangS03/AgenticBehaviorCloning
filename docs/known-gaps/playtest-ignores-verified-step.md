# KG-ROB-043 The playtest ignores the verified time step of a pack

`ars robots playtest` runs with 5 ms steps, even if the pack was verified with a finer step. The Tianji M6S arm, verified at 2.5 ms, fails the sweep for this reason.

**Workaround.** Use `ars.app.evaluation.robots.timestep.playtest_rows`, which runs the same checks with the verified step.
