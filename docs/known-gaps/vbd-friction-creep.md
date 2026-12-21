# KG-CLOTH-001 Cloth held by VBD friction creeps

VBD friction needs a small sliding speed to carry a load. At half of the friction limit, cloth creeps about 0.5 mm/s with the default `friction_epsilon` of 1e-2, and 2.4 mm/s at 90 % of the limit. More iterations do not help.

**Workaround.** Set `friction_epsilon` to 1e-3 (0.01 mm/s at half of the limit) and keep holding times short.
