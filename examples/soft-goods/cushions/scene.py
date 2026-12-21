"""A Panda at a low table with a cotton seat cushion, a 1 kg box and a cotton neck-roll pillow (base.contracts.scene.cushions)."""
from pathlib import Path

from ars.base.contracts.scene import cushions

ROOT = Path(__file__).resolve().parents[3]
TABLE_TOP = .20
BOX = .03  # half extent of the 1 kg box (6 cm: inside the Panda's 80 mm opening)
CUSHION = dict(kind='cushion', name='cushion', position=[.50, .02, TABLE_TOP + .002], size=[.40, .40, .15], fill='cotton')
# A neck roll along x: 7.5 cm across, so the Panda's fingers close over it.
PILLOW = dict(kind='bolster', name='pillow', position=[.45, .40, TABLE_TOP + .002], size=[.30, .075, .075], fill='cotton',
              spacing=.025)
BOX_START = (.42, -.30, TABLE_TOP + BOX + .001)


def scene(source_root=None, demo='carry'):
    """The scene dict; `source_root` is a MuJoCo Menagerie checkout (default: the repository's submodule)."""
    manifest = ROOT / 'content/robots/arms/franka-panda/manifest.json'
    arm = dict(name='arm', pack=str(manifest),
               source_root=str(source_root or ROOT / 'third_party/mujoco_menagerie'), speed_fraction=1.)
    rows = [CUSHION, PILLOW]
    if demo != 'carry':
        rows = [dict(kind='pillow', name='cushion', position=[.48, 0., TABLE_TOP + .002], fill='cotton')]
        if demo == 'stack':
            rows.append(dict(rows[0], name='pillow', position=[.48, 0., TABLE_TOP + .19]))
    return dict(schema_version=1, solver='mujoco', control_hz=60, substeps=4, solver_iterations=100, gravity=-9.81,
                ground_height=0., robots=[arm],
                statics=[dict(name='table', kind='box', position=[.48, .05, TABLE_TOP / 2], half_extents=[.30, .50, TABLE_TOP / 2],
                              friction=.8)],
                bodies=[dict(name='box', position=list(BOX_START), half_extents=[BOX] * 3, density=1. / (2 * BOX) ** 3,
                             friction=.9)] if demo == 'carry' else [],
                softs=[cushions.expand(row) for row in rows], soft_contact=dict(friction=cushions.SOFT_FRICTION),
                fba=dict(cushions.fba_options(rows, None), memory_budget_bytes=4 << 30),
                fba_coupling=dict(direction='two_way', soft_iterations=cushions.SOFT_ITERATIONS))
