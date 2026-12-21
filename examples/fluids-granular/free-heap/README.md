# Free heap

![A heap of rice on the floor](images/rgb.jpg)

A small hopper drops 45 mL of grains on a flat floor, and they form a cone. The example calibrates the granular materials against measured angles of repose.

```sh
../venv-ars/bin/python examples/fluids-granular/free-heap/pour.py
```

Run on CUDA with `ARS_CACHE_ROOT` set. Read the slope in degrees from `particle_regions["sample"]["heap_angle_deg"]`. It works for one heap on a level floor and returns `None` when too little of the slope is visible.

| Material | Angle of repose | Source |
| --- | ---: | --- |
| Rice | 32.6° | Milled rice, 13.8% moisture: [Chukwu and Akande, tables 1–2](https://www.thaiscience.info/Journals/Article/AUJT/10290658.pdf#page=4) |
| Sugar | 32.4° | Granulated sugar, 555 μm: [table 2](https://www.jstage.jst.go.jp/article/fstr/25/1/25_11/_html/-char/en) |
| Dry cereal (farina) | 23° | Semolina: [Deng and Manthey, table 1](https://www.wmcinc.org/wp-content/uploads/2020/05/Deng-2019-Pasta-paper.pdf#page=5) |
| Dry sand | 34° | [Jahanger, §3.2.5](https://etheses.whiterose.ac.uk/id/eprint/21297/1/Jahanger_Z.K._School%20of%20Chemical%20and%20Process%20Engineering_PhD_2018.pdf#page=95) |

Internal friction and the shear yield term of the presets are fitted to these values. Sand is also compared with the runout of a collapsing column ([Lube et al., table 2](https://doi.org/10.1017/S0022112004009036)). Wall friction of sugar and cereal comes from [shear measurements, table 2](https://www.mdpi.com/2227-9717/12/6/1246).
