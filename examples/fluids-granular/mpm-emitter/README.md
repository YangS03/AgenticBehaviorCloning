# Rice dispenser

![Rice falling from a spout into a cup](images/rgb.jpg)

A spout drops 16 mL of rice (13.6 g) into a receiver at 32 mL/s.

The nozzle is an MPM [emitter](../emitters/README.md). The target box counts each particle at its first visit; `sink_at_target: true` also removes it there. The readout gives emitted, remaining, active and removed counts, volumes (nL) and masses (ng).

- The grains leave one by one, spread over the outlet. The spout here widens by 12°; the default outlet is parallel.
- Rice has a bulk density of 850 kg/m³. `sugar` uses 837 kg/m³ ([198 g per cup](https://www.kingarthurbaking.com/learn/ingredient-weight-chart)) and `cereal` 733 kg/m³ ([farina](https://creamofwheat.com/product/original-1-minute/)). Friction comes from [free-heap](../free-heap/README.md).

## Limits

- The solver treats the rice as one bulk material. The renderer draws one [rice-sized](https://pmc.ncbi.nlm.nih.gov/articles/PMC6423265/) ellipsoid per particle, always in the same orientation.
- For fine powders the picture shows fewer grains than the real dose has.
- The reservoir is not refilled.
