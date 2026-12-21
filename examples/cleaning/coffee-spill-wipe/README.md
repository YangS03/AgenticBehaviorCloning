# Coffee spill and towel

![A towel under a pressing block wipes a coffee stain](images/rgb.jpg)

A nozzle spills 16 mL of coffee on a slightly porous table. The table soaks up a part and turns dark, and a towel then wipes the table in three passes.

```sh
../venv-ars/bin/python examples/cleaning/coffee-spill-wipe/demo.py --out <output> --backend nyx_fast
```

The run needs CUDA and `pyuipc`. It writes `coffee-spill-wipe.mp4`, five key frames and `metrics.json` with the stain area, the volumes in the table and the towel, and the volume error.

- The coffee is a PBF liquid. `absorbency=0.45` sets how much the table takes in.
- The towel is a `cloth_uipc` cloth that holds up to 12 mL (`capacity_ml`). It soaks up the puddle and removes the stain by contact pressure and sliding.
- The liquid volume is counted in nanolitres, so none is lost between puddle, table and towel.
