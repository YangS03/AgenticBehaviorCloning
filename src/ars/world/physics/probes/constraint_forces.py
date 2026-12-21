"""Read-only equality-constraint forces of the last solved substep from a single-world MuJoCo solver (MuJoCo C on
CPU: mjData.efc_*; MuJoCo-Warp on CUDA: Data.efc.*). Nothing is solved or written."""
import numpy as np


def weld_force(rigid, eq):
    """World force the weld rows of MuJoCo equality indices `eq` put on its body2: the efc force of its first three
    rows (their Jacobian is body1's minus body2's anchor Jacobian, so it acts on body2 with the opposite sign). Zero
    when the weld is off (no rows)."""
    import mujoco
    if rigid.use_mujoco_cpu:
        d = rigid.mj_data
        n = d.nefc
        kind, ident, force = d.efc_type[:n], d.efc_id[:n], d.efc_force[:n]
    else:
        d = rigid.mjw_data
        n = int(d.nefc.numpy()[0])
        kind, ident, force = (a.numpy()[0, :n] for a in (d.efc.type, d.efc.id, d.efc.force))
    rows = np.flatnonzero((kind == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & np.isin(ident, eq))
    return -np.asarray(force[rows[:3]], dtype=np.float64) if len(rows) >= 3 else np.zeros(3)
