# Cloth physics acceptance

`acceptance.json` is the frozen threshold table. `measure.py` builds the fixtures through the scene compiler; `tests/integration/_physics_cloth.py` only compares measurements. Run `python -m unittest discover -s tests/integration -p "test_physics_cloth_*.py"` with `ARS_TEST_DEVICE=cpu` or `cuda:0`.

Drag mounts the pack's 2F-85 on an actuated x/z carriage, closes its fingers, presses a cloth corner and travels 20 cm. It uses no cloth fixed sets or particle commands. The Panda/2F-85 pack separately checks pad-resolution refusal and owner-held cloth readings. The negative control raises the pad path by 20 mm during press and drag. The carriage travels the same distance with the pads clear of the cloth.

Landing drops a terry towel 3 cm onto the table beside the parked carriage, which puts every table contact on FBA's partitioned lite path, and requires it to land without rebound and lie still.
