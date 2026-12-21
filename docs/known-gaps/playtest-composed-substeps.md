# KG-ROB-039 The playtest refuses some composed robots

`ars robots playtest` uses 2 substeps. A composed robot that was verified with another number of substeps is refused.

**Workaround.** Use the checks that `ars robots compose` runs. From Python, pass `physics_options`.
