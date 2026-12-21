# KG-CLOTH-009 NeDO cloth rests deeper than VBD cloth

The learned solver (`vbd_backend: "nedo"`) follows another contact law. Cloth on a table sinks in 13 µm, against 0.3 µm with VBD. The time until a dropped cloth settles varies from run to run (0.02–1.4 s).

**Workaround.** Use the default `vbd_backend: "vbd"` if you need a smaller resting depth.
