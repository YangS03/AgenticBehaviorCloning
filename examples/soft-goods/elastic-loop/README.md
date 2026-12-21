# Rubber band on a lid

![A rubber band around a box lid](images/rgb.jpg)

A rubber band with a round section of 1 mm radius holds the lid of a box against a constant pull of 0.18 N.

`scene.json` is the whole example. `tests/integration/test_elastic_loop.py` shows how to run it: support the lid with `drag_rigid` while the band is fitted, and let go at 0.55 s.

## Scene parameters

Declare the band in `cloth_uipc.elastic_loops`, or use the agent tool `ars_scene_set_deformables` with `softs=[]` and `backend="uipc"`.

- List the nodes of the centre line. The last node connects to the first.
- `stretch` is how far the band is stretched in this shape: rest length = given length / `stretch`.
- `fit_offset` starts the band beside its place, moves it there and releases it after `fit_seconds`. Without it, the band starts in place.
- Friction against objects comes from the collider (0.5 here).

`<name>_tension_N` is the mean tension of the band. The modulus of 1.03 MPa comes from [tensile data for pure rubber](https://pmc.ncbi.nlm.nih.gov/articles/PMC6751957/); the density of 930 kg/m³ is assumed. libuipc needs CUDA.
