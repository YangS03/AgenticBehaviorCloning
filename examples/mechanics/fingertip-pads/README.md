# Compliant hand pads

![A dexterous hand holding a thin card at a table edge](images/rgb.jpg)

The hand packs in `content/robots/hands` have soft fingertip pads. This example uses them to pinch a needle, a coin or a card.

```sh
../venv-ars/bin/python examples/mechanics/fingertip-pads/pinch.py content/robots/hands/leap-hand-right needle
../venv-ars/bin/python examples/mechanics/fingertip-pads/pinch.py content/robots/hands/wonik-allegro-right card --edge
```

The script compares three grasps. `--edge` places the part at a table edge, which makes flat parts easier to pick up.

## Declare pads

Add `contact_pads` to the `hand.json` of a hand pack: `radius_m`, `rolling_length_m` and a list of `regions`. Each region has `geoms` (the paths of the MJCF collision geoms it covers), `thickness_m`, the material as `shore_a` or `modulus_pa`, and the source of these values. An optional `surface` gives the outside of a pad that is modelled as a separate mesh. The importer applies the block; import the hand again after a change.

## Contact model

- Contact starts at the drawn surface of the pad, so a finger touches when it is seen to touch, and two pads can close on a needle or a sheet. The soft layer lies inside: contact gets stiffer with depth, up to a nearly rigid core at `thickness_m`.
- The pad uses six-dimensional MuJoCo contact: sliding friction stays the same, and spin and rolling resistance are added ([MuJoCo contact dimensions](https://mujoco.readthedocs.io/en/stable/computation/#condim)). The standard radius is 5 mm and the rolling length 0.5 mm.
- The layer stiffness is E·A/h, with the 5 mm contact disk as A. Young's modulus E is given or follows from the Shore A hardness by Gent's formula. It is limited to about 58 kN/m, the most that a contact time of 4 ms resolves, so all harder materials behave alike.
- The response is tuned for an effective mass of 50 g and an elliptic cone. Lighter objects sink in deeper.
- The model gives no pressure distribution.

| Hand | Pad thickness | Material | Layer stiffness | Basis |
|---|---|---|---|---|
| Sharpa Wave | 5 mm, from the vendor mesh | Shore A 30 | 18 kN/m | hardness estimated |
| Allegro | 2 mm | Shore A 50 rubber | 96 kN/m, limited | estimated |
| LEAP | 5 mm | NinjaFlex, 12 MPa | 188 kN/m, limited | modulus from the [data sheet](https://ninjatek.com/wp-content/uploads/NinjaFlex-TDS.pdf), thickness estimated |
| Shadow E | 2 mm | Shore A 50 rubber | 96 kN/m, limited | estimated |
| DEX-EE | 2 mm | Shore A 30 silicone | 45 kN/m | estimated |
| Aero Hand Open | 2.4 to 7.5 mm, from the moulds | [Ecoflex 00-30](https://www.smooth-on.com/products/ecoflex-00-30/), 0.069 MPa | 0.7 to 2.3 kN/m | data sheet |
| Wuji Hand 1 | 1 mm | rigid plastic caps | limited | estimated |

`contact_forces` returns `largest_equivalent_patch_m2` for each finger. The `contact_patch_area` goal uses the largest patch of its subject.
