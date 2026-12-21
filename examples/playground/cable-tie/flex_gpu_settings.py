"""MuJoCo-Warp settings of the flex cable tie. Import this module BEFORE flex_expert / flex_tie in every script that
steps the tie on the GPU (flex_gpu_closed.py, flex_gpu_replay.py, flex_env.py, the GPU probes). CPU scripts do not
import it and keep the CPU values.

1. Bending kernel: ars.world.physics.backends.mujoco.mjwarp_flex_bending.install() (KG-PHY-010). The upstream kernel multiplies
   the bending stencil by absolute float32 positions and leaves a net force of 3.7 mN on the 0.475 g tie.
   CT_UPSTREAM_BENDING=1 keeps the upstream kernel (momentum probe only).

2. Contact impedance of the tie (CT_FLEX_SOLIMP, read by flex_tie.SOLIMP): 0.983 0.9967 on GPU, 0.95 0.99 on CPU.
   MuJoCo C reports a flex vertex contact once per triangle that shares the vertex (3 inside the two-row strap);
   MuJoCo-Warp reports it once. The soft-constraint regulariser R is per contact and R ~ (1 - d) / d, so three
   coincident contacts act like one contact of R / 3. To get the CPU contact stiffness (normal and friction) per
   vertex from one GPU contact, (1 - d) / d is divided by 3: 0.95 -> 0.983, 0.99 -> 0.9967. Measured contact counts
   and expert results with and without it: README, section "v3 GPU closed-loop expert".
   The value is GPU-only: on CPU it makes every contact 3x stiffer than the tuned model (expert: 7 teeth instead of 35).
"""
import os

CONTACTS_PER_VERTEX_CPU = 3
SOLIMP_CPU = (0.95, 0.99, 0.0001)


def gpu_solimp(d):
    return 1.0 / (1.0 + (1.0 - d) / d / CONTACTS_PER_VERTEX_CPU)


SOLIMP_GPU = (0.983, 0.9967, 0.0001)      # gpu_solimp(0.95) = 0.9828, gpu_solimp(0.99) = 0.9966; the values of the measured runs
os.environ.setdefault("CT_FLEX_SOLIMP", "_".join(f"{v:g}" for v in SOLIMP_GPU))

if not os.environ.get("CT_UPSTREAM_BENDING"):
    from ars.world.physics.backends.mujoco import mjwarp_flex_bending
    mjwarp_flex_bending.install()
