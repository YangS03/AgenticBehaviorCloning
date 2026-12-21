# Porous sponge

![A sponge held over a tray of water](images/rgb.jpg)

A sponge dips into a tray of water, soaks it up, is pressed to half its height and gives water back.

```sh
../venv-ars/bin/python examples/soft-goods/porous-sponge/demo.py OUTPUT
```

The run writes a half-speed video and a sheet of frames with Nyx.

## Scene

Add `porous_bath` to an FBA scene, or pass it to `ars_scene_set_deformables`. `body` is the name of the soft body and `liquid` the name of a water or milk entity. Read the absorbed volume in mL with the goal container `@absorbed:<body>`.

- The pores hold porosity × rest volume. Pressing the sponge reduces this, and the extra water leaves at the surface.
- Absorbed water makes the sponge heavier and softer.

## Limits

- Water does not spread inside the sponge.
- Use water particles smaller than the pore volume of one mesh cell.
- Porosity and wet stiffness are chosen values.
