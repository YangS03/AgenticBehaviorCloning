# Brittle egg drop

![Broken egg shell](images/rgb.jpg)

An empty egg shell falls on the floor and breaks into pieces.

Set `ARS_ARTIFACT_ROOT` and `ARS_CACHE_ROOT`, then run `clip.py` in this directory for a half-speed Nyx video. To use the scene yourself, load `scene.json` and score it with a `piece_count` goal on `egg`.

`cuttables[].fracture.energy_j` is the impact energy that breaks the object. The solver adds up the contact work of each impact; above the threshold the object splits near the contact point. The number of break sites is two plus the number of times the energy was reached, up to `max_fragments`.

For a solid, give a closed triangle surface. For a shell, give the outer surface and `thickness_m`.

## Limits

- The crack pattern is procedural, not calibrated.
- One world, no CUDA graph; runs on CPU and CUDA.
- The model has no egg contents and no membrane.

The 3.728 mJ threshold comes from [Sutanto et al. (2025)](https://doi.org/10.1038/s42005-025-02087-0), measured on whole eggs. Wall thickness 0.240 mm and density 2140 kg/m³ come from [Nedomová et al. (2009)](https://www.sciencedirect.com/science/article/pii/S0260877409001770).
