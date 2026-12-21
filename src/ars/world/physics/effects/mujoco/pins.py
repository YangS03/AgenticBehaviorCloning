"""Audited checkpoint pins of the solver classes the MuJoCo effects stack on Newton's SolverMuJoCo
(backends/mujoco/extension.py CheckpointPin). Each class declares its pin as `ars_checkpoint_pin`; the MuJoCo checkpoint
hashes the class's source file and refuses a save when it differs from `sha256`, so a changed file needs an audit for
new solver state and a new digest here. `over`: the owners a class may stack on directly; `rank`: its position in the
checkpoint's solver_sources (after Newton's SolverMuJoCo).

Source pins cover import paths and line endings as well as solver code. Keep the audited sources LF-normalized;
a checkpoint carrying an earlier digest requires the corresponding source. Moving adhesion_contacts or changing the
import path for SPRINGYIELD_ATTRIBUTES changes the digest without adding solver state. The scene-cable subclass sets
flex and edge-equality solref/solimp during spec construction and is pinned next to its base owner.
"""
from ars.world.physics.backends.mujoco.extension import ROOT, CheckpointPin

PINS = {pin.name: pin for pin in (
    # Mesh-asset cache across cutting topologies: on Newton's solver or the adhesion and plasticity owners only.
    CheckpointPin('cut_meshes',
                  '72c6dab4dfdecc29601c7513f2d981a82791d28e7c376ea4a64fbca4e8fc996e', (ROOT, 'adhesion', 'plasticity'), 1),
    # Scene cables: a build-time subclass of one of the adapted owners below.
    CheckpointPin('cables',
                  'dd64b64495c60f2c5434a176b62c2605ca5af9ec3152d7428c4186e92516a7da', (ROOT, 'adhesion', 'plasticity'), 2),
    CheckpointPin('adhesion',
                  '861b9002199b83773e11e05c20ce1a6b628b178215fc6ab2112cdd2f362cb80c', (ROOT,), 3),
    # mjData.plastic is a member of mjSTATE_INTEGRATION (bit 14) on MuJoCo C and MuJoCo-Warp: no extra field.
    CheckpointPin('plasticity',
                  '08e1f612177726797862883539a226a3e520524539875675124273b761c579f4', ('adhesion',), 4),
)}
