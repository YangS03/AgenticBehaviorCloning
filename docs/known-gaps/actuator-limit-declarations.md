# KG-ROB-010 Some packs do not declare motor limits

19 packs lack a speed or torque limit for at least one motor. The list is in [index.json](index.json) under `KG-ROB-010`.

**Workaround.** Treat the speed of these motors as unverified. Add a limit only from a data sheet.
