# KG-CLOTH-005 Cloth contacts are thicker than real cloth

Contacts act on particles whose radius must cover the gaps of the mesh. A 5 mm mesh needs a radius of 2–4 mm, so the cloth behaves as if it were 4–8 mm thick; real cloth is 1–3 mm thick. Stacks become too high.

**Workaround.** Do not write goals that depend on the absolute height of a stack of cloth.
