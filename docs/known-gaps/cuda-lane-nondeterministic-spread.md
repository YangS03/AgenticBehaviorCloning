# KG-PHY-002 CUDA runs are not bit-identical

MuJoCo-Warp reduces contacts in an order that depends on the scheduler, so repeated CUDA runs of a scene with many contacts differ. Example: the penetration between two pressed books is 0.98 mm on the CPU, and between 1.2 mm (median) and 2.2 mm (worst) on CUDA.

**Workaround.** Judge a CUDA scene by several runs. Use the CPU when you need repeatable numbers.
