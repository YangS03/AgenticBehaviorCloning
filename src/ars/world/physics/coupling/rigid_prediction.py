"""Unloaded rigid endpoint for same-substep particle contact."""
from copy import copy

import mujoco
import warp as wp


class RigidPrediction:
    def __init__(self, rigid):
        self.rigid = rigid
        self.preview = copy(rigid)
        if rigid.use_mujoco_cpu:
            self.preview.mj_data = mujoco.MjData(rigid.mj_model)
        else:
            import mujoco_warp as mw
            from ars.base.contracts.physics.seam import MUJOCO_WARP_STEP_CARRY, MUJOCO_WARP_SLEEP_CARRY

            d = rigid.mjw_data
            with wp.ScopedDevice(rigid.model.device):
                self.preview.mjw_data = mw.put_data(rigid.mj_model, rigid.mj_data, nworld=d.nworld,
                    naconmax=d.naconmax, naccdmax=d.naccdmax, njmax=d.njmax, njmax_nnz=d.njmax_nnz, nvmax=d.nvmax)
                size = mujoco.mj_stateSize(rigid.mj_model, mujoco.mjtState.mjSTATE_INTEGRATION)
                self.integration = wp.empty((d.nworld, size), dtype=float)
            fields = MUJOCO_WARP_STEP_CARRY + (MUJOCO_WARP_SLEEP_CARRY if rigid.enable_sleeping else ())
            self.carry = [(getattr(self.preview.mjw_data, k), getattr(d, k)) for k in fields]

    def step(self, state_in, state_out, control, dt):
        rigid, preview = self.rigid, self.preview
        if rigid.use_mujoco_cpu:
            mujoco.mj_copyData(preview.mj_data, rigid.mj_model, rigid.mj_data)
        else:
            import mujoco_warp as mw
            mw.get_state(rigid.mjw_model, rigid.mjw_data, self.integration, mw.State.INTEGRATION)
            mw.set_state(rigid.mjw_model, preview.mjw_data, self.integration, mw.State.INTEGRATION)
            for dest, source in self.carry:
                wp.copy(dest, source)
        preview._step = rigid._step
        preview.step(state_in, state_out, control, None, dt)
