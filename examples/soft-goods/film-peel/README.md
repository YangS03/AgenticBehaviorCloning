# Peel adhesive films

<img src="images/rgb.jpg" width="32%" alt="Film peeled from a mushroom tub"> <img src="images/rgb-phone.jpg" width="32%" alt="Screen film on a phone"> <img src="images/rgb-yogurt.jpg" width="32%" alt="Foil lid peeled from a yogurt cup">

A Panda pinches the tab of a film and peels it by contact and friction. The adhesion comes from `cloth_uipc.films` (agent tool `ars_scene_set_films`).

```bash
../venv-ars/bin/python examples/soft-goods/film-peel/run_examples.py --out <output_dir> --device cuda:0 [--case all] [--no-render]
```

| `--case` | Film |
|---|---|
| `pi1_mushroom_tub` | Cling film on a mushroom tub, glued at the rim (`pe_cling`) |
| `yogurt_foil_seal` | Aluminium foil on a yogurt cup; it stays curled and can tear along a line (`foil`) |
| `phone_screen_protector` | Stiff screen protector; it springs back flat and sticks again when pressed (`pet_protector`) |

The peel front moves only when the pull exceeds the strength of the bond, and the force depends on the peel angle. `film_state` reads the peeled fraction, the forces and the area that sticks again (`readhered_fraction`).

## Limits

- Needs CUDA, `pyuipc` and the MuJoCo Menagerie.
- Films can share a scene with PBF and MPM particles, but not with Newton cloth, soft bodies, rods, Host, OneWay or FBA.
- Render with Nyx or OVRTX. `newton_warp` refuses transparent films.
