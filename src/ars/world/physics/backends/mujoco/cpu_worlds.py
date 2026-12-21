"""Multi-world MuJoCo C: the worlds of a replicated Newton model on the CPU, stepped by MuJoCo 4.1's mujoco.batch.

Newton 1.9's SolverMuJoCo runs MuJoCo C for one world. With separate_worlds=True (deprecated in Newton 1.9, the only
way to get the template) it compiles the template world's mj_model and steps world 0 only. cpu_worlds(base) keeps that
model and steps every world in a persistent mujoco.batch.Batch, one MjData per world, on the CPUs this process may use (GIL released).
The batch reads the live mj_model (set_models), so timestep and model edits apply as they do to a single world.

Each step does what the single-world CPU step does, per world. Newton's own per-world kernels push the state and
inputs into float32 (worlds, n) rows (_Rows looks like MuJoCo-Warp data to them). The rows are copied into the batch's
float64 state, MuJoCo C steps every world, and the result is pulled back through float32. ctrl, qfrc_applied and
xfrc_applied start from zero every step as there. A world of an N-world execution is therefore bit-identical to a
single-world execution given the same inputs (tests.integration.test_cpu_worlds).

Refused (CpuWorldsUnsupported): particles and flexes, sleeping, solver observables, and, when a step meets one,
a kinematic root (Newton holds it with a weld whose reference is model data, one per MuJoCo model). Roots posed by
Newton joints (mocap) and constraint switches (eq_active) are copied per world. Frames of roots hinged or sliding on the world
(WorldExecution.set_root_frames) differ per world on per-world copies of mj_model (set_world_body_frames), which
every model notification re-copies from the template. Per-world model parameters
(set_world_params) stay CUDA-only, and the checkpoint profile refuses multi-world MuJoCo checkpoints on every device.
A reset also puts the plastic state of MuJoCo spring yields (mjData.plastic) back to the compiled rest.
"""
import copy
import os
import warnings

import numpy as np
import warp as wp

# MjData fields a step reads from the previous one (or from Newton's setup) beyond qpos and qvel.
CARRIED = ('act', 'ctrl', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied', 'time', 'eq_active', 'mocap_pos', 'mocap_quat',
           'userdata')
# MjData fields MuJoCo carries from one step to the next that SolverMuJoCo.reset clears (with the joint state).
RESET_FIELDS = ('qacc_warmstart', 'qfrc_applied', 'ctrl', 'act', 'xfrc_applied')


class CpuWorldsUnsupported(ValueError):
    """A scene feature multi-world MuJoCo C does not run; features names them."""

    def __init__(self, features):
        self.features = tuple(features)
        super().__init__('multi-world MuJoCo C (cpu) does not support: ' + ', '.join(self.features) +
                         '; use cuda or a single world')


class _Rows:
    """float32 (worlds, n) rows in the MuJoCo-Warp data layout that SolverMuJoCo's push and pull kernels take."""

    def __init__(self, mj_model, worlds, device):
        self.nworld = worlds
        zeros = lambda *shape, dtype=wp.float32: wp.zeros(shape, dtype=dtype, device=device)
        self.qpos, self.qvel = zeros(worlds, mj_model.nq), zeros(worlds, mj_model.nv)
        self.ctrl, self.qfrc_applied = zeros(worlds, mj_model.nu), zeros(worlds, mj_model.nv)
        self.xfrc_applied = zeros(worlds, mj_model.nbody, dtype=wp.spatial_vector)


def cpu_worlds(base):
    """base (a SolverMuJoCo class) for a model with world_count > 1 on the CPU."""

    class CpuWorlds(base):
        def __init__(self, model, **options):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'SolverMuJoCo separate_worlds is deprecated')
                super().__init__(model, separate_worlds=True, **options)
            unsupported = [name for name, present in (
                ('particles', self._particle_qpos_adr.shape[0] > 0 or model.particle_count > 0),
                ('sleeping', bool(self.enable_sleeping))) if present]
            if unsupported:
                raise CpuWorldsUnsupported(unsupported)
            from mujoco.batch import Batch
            self.worlds = model.world_count
            threads = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()   # the CPUs we may use
            self.batch = Batch(self.mj_model, self.worlds, nthread=threads, persistent=True)
            self.batch.set_models([self.mj_model] * self.worlds)   # read the live model: timestep, model edits
            self.world_models = None   # per-world mj_model copies once root frames differ (set_world_body_frames)
            self._world_frames = {}
            self.rows = _Rows(self.mj_model, self.worlds, model.device)
            # Every world starts from the template MjData, as a single world starts from mj_data.
            for name in CARRIED:
                self.batch.bind(name)[:] = getattr(self.mj_data, name)

        def field(self, name):
            """Live (worlds, ...) float64 view of an MjData state field of every world (qpos, qvel, act, ctrl, time, ...)."""
            return self.batch.bind(name)

        def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
            if observables is not None:
                raise CpuWorldsUnsupported(['observables'])
            rows, batch, model = self.rows, self.batch, self.model
            apply_control = (control is not None and control.joint_f is not None) or state_in.body_f is not None
            for buffer in (rows.ctrl, rows.qfrc_applied, rows.xfrc_applied):
                buffer.zero_()
            self._apply_mjc_control(model, state_in, control, rows)
            batch.bind('xfrc_applied')[:] = rows.xfrc_applied.numpy().reshape(self.worlds, -1, 6)
            if apply_control:
                batch.bind('ctrl')[:] = rows.ctrl.numpy()
                batch.bind('qfrc_applied')[:] = rows.qfrc_applied.numpy()
            if self._update_data_interval > 0 and self._step % self._update_data_interval == 0:
                self._update_mjc_data(rows, model, state_in)
                batch.bind('qpos')[:] = rows.qpos.numpy()
                batch.bind('qvel')[:] = rows.qvel.numpy()
                if self._jnt_mocap is not None:   # roots posed by Newton joints: Newton writes them per world in mjw_data
                    batch.bind('mocap_pos')[:] = self.mjw_data.mocap_pos.numpy()
                    batch.bind('mocap_quat')[:] = self.mjw_data.mocap_quat.numpy()
            if self.mj_model.neq:   # Newton keeps each world's constraint switches in mjw_data (one MjData holds world 0's)
                active = self.mjw_data.eq_active.numpy()
                if self._kinematic_weld_eq is not None and active[:, self._kinematic_weld_eq_np].any():
                    raise CpuWorldsUnsupported(['kinematic_root'])   # its weld reference would be per world: model eq_data
                batch.bind('eq_active')[:] = active
            self.mj_model.opt.timestep = dt
            if self.world_models is not None and self.world_models[0].opt.timestep != dt:
                for world_model in self.world_models:
                    world_model.opt.timestep = dt
                self.batch.set_models(self.world_models)
            batch.step()
            errors = [batch.error(world) for world in range(self.worlds)]
            if any(errors):
                raise RuntimeError(f'MuJoCo C step, world {next(w for w, e in enumerate(errors) if e)}: {next(e for e in errors if e)}')
            rows.qpos.assign(batch.bind('qpos').astype(np.float32))
            rows.qvel.assign(batch.bind('qvel').astype(np.float32))
            self._update_newton_state(model, state_out, rows, state_prev=state_in)
            self._step += 1

        def set_world_body_frames(self, bodies, pos, quat):
            """Per-world MuJoCo body frames (body_pos, body_quat wxyz; (worlds, len(bodies), 3 / 4)) of jointed root
            bodies: each world then steps on its own copy of mj_model."""
            for index, body in enumerate(bodies):
                self._world_frames[int(body)] = (np.array(pos[:, index], np.float64), np.array(quat[:, index], np.float64))
            if self.world_models is None:
                self._copy_world_models()
            else:
                for world, world_model in enumerate(self.world_models):
                    for body in bodies:
                        world_model.body_pos[body], world_model.body_quat[body] = (v[world] for v in self._world_frames[int(body)])
                self.batch.set_models(self.world_models)

        def _copy_world_models(self):
            self.world_models = [copy.copy(self.mj_model) for _ in range(self.worlds)]
            for world, world_model in enumerate(self.world_models):
                for body, (pos, quat) in self._world_frames.items():
                    world_model.body_pos[body], world_model.body_quat[body] = pos[world], quat[world]
            self.batch.set_models(self.world_models)

        def notify_model_changed(self, flags):
            super().notify_model_changed(flags)
            if getattr(self, 'world_models', None) is not None:
                self._copy_world_models()   # the template took the edit; each world keeps its own root frames

        def reset(self, state, world_mask=None, flags=None):
            super().reset(state, world_mask=world_mask, flags=flags)   # Newton state and the template mj_data
            worlds = np.arange(self.worlds) if world_mask is None else np.flatnonzero(world_mask.numpy()[:self.worlds])
            for name in RESET_FIELDS:
                self.batch.bind(name)[worlds] = 0.
            if self.mj_model.nplastic:   # spring-yield rest: the template keeps the compiled one (only the batch steps)
                self.batch.bind('plastic')[worlds] = self.mj_data.plastic

    CpuWorlds.__name__ = CpuWorlds.__qualname__ = f'CpuWorlds{base.__name__}'
    return CpuWorlds
