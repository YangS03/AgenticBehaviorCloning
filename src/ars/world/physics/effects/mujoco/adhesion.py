"""Preserve adhesion contact bands after Newton model updates."""
import numpy as np

from ars.world.physics.backends.mujoco.bvh import SolverMuJoCo as BaseSolver
from ars.world.physics.backends.mujoco.extension import SpecMutator
from ars.world.physics.effects.mujoco.pins import PINS


class SolverMuJoCo(BaseSolver):
    ars_checkpoint_pin = PINS['adhesion']   # the MuJoCo checkpoint pins this source (backends/mujoco/extension.py)

    def _notify_model_changed(self, flags):
        super()._notify_model_changed(flags)
        adhesion_contacts(self)


def adhesion_contacts(rigid):
    """Retain authored contact margins for body-transmission actuators."""
    types = getattr(rigid.model.mujoco, "actuator_trntype", None)
    if types is None or not np.any(types.numpy() == 4):
        return
    # Newton 1.7.0 suppresses margins for CCD, including adhesion's contact band.
    m = rigid.mj_model
    cup = np.isin(m.geom_bodyid, m.actuator_trnid[m.actuator_trntype == 5, 0])
    shape = rigid.mjc_geom_to_newton_shape.numpy()
    authored = rigid.model.shape_margin.numpy()[shape]
    if rigid.use_mujoco_cpu:
        m.geom_margin[cup] = authored[0, cup]
    else:
        margins = rigid.mjw_model.geom_margin.numpy()
        margins[:, cup] = authored[:, cup]
        rigid.mjw_model.geom_margin.assign(margins)
        import mujoco_warp
        convex = np.isin(m.geom_type, (6, 7))  # MuJoCo BOX, MESH: io.py's margin restriction.
        if np.any(cup & convex & (authored[0] != 0)):
            rigid.mjw_model.opt.disableflags |= int(mujoco_warp.DisableBit.NATIVECCD | mujoco_warp.DisableBit.MULTICCD)
    if m.npair:
        selected = cup[m.pair_geom1] | cup[m.pair_geom2]
        authored = rigid.model.mujoco.pair_margin.numpy().reshape(-1, m.npair)
        if rigid.use_mujoco_cpu:
            m.pair_margin[selected] = authored[0, selected]
        else:
            margins = rigid.mjw_model.pair_margin.numpy()
            margins[:, selected] = authored[:, selected]
            rigid.mjw_model.pair_margin.assign(margins)
            if np.any(selected & convex[m.pair_geom1] & convex[m.pair_geom2] & (authored[0] != 0)):
                rigid.mjw_model.opt.disableflags |= int(mujoco_warp.DisableBit.NATIVECCD | mujoco_warp.DisableBit.MULTICCD)


def _adhesion_actuators(model, config):
    types = getattr(model.mujoco, "actuator_trntype", None)
    return types is not None and bool(np.any(types.numpy() == 4))


# SpecMutator (backends/mujoco/extension.py): scenes with adhesion actuators run this solver class.
SPEC_MUTATOR = SpecMutator('adhesion', _adhesion_actuators, lambda base, model, config: SolverMuJoCo)
