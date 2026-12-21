"""MuJoCo 4 elasto-plastic springs: joint and tendon ``springyield`` of imported MJCF, run by Newton SolverMuJoCo.

A spring with a yield threshold y moves its rest position whenever its deflection exceeds y, so a bent wire or a dented
part keeps its shape after the load is gone. Newton 1.9 imports MJCF without ``springyield``: the robot adapter (robots.adapters.newton,
``register_springyield``) declares it as the ``mujoco:dof_springyield`` / ``mujoco:tendon_springyield`` custom attributes, so ``add_mjcf`` keeps the authored
values (angles in the MJCF's compiler unit, converted to rad), and ``SolverMuJoCo`` writes them into the MjSpec before
Newton compiles it. MuJoCo C (cpu) and MuJoCo-Warp (cuda) then allocate and step the plastic state ``mjData.plastic``.
It is part of mjSTATE_INTEGRATION, so ARS checkpoints save and restore it; ``SolverMuJoCo.reset`` returns it to the
compiled rest.

Flex ``stressyield`` has no path here: imported MJCF flexes are refused (robots.importers.mjcf, ``flex``).
"""
import mujoco
import numpy as np

from ars.world.physics.effects.mujoco.adhesion import SolverMuJoCo as BaseSolver
from ars.base.contracts.physics.seam import SPRINGYIELD_ATTRIBUTES as ATTRIBUTES
from ars.world.physics.backends.mujoco.extension import SpecMutator
from ars.world.physics.effects.mujoco.pins import PINS

def declared(model):
    """Whether a Newton model carries any positive spring yield."""
    attrs = getattr(model, 'mujoco', None)
    return any(getattr(attrs, name.split(':')[1], None) is not None and
               np.any(getattr(attrs, name.split(':')[1]).numpy() > 0) for name in ATTRIBUTES)


def _template(values, worlds, what):
    """The world-0 rows of per-world values; MuJoCo has one yield per joint/tendon for all worlds."""
    if worlds > 1:
        rows = values.reshape(worlds, -1)
        if np.any(rows != rows[:1]):
            raise ValueError(f'{what} must be equal in every world: MuJoCo compiles one value for all worlds')
        return rows[0]
    return values


class SolverMuJoCo(BaseSolver):
    """SolverMuJoCo with MJCF spring yields written into the spec and plastic state reset with the joints."""
    ars_checkpoint_pin = PINS['plasticity']   # the MuJoCo checkpoint pins this source (backends/mujoco/extension.py)

    def _init_actuators(self, model, spec, template_world, actuator_args, mjc_actuator_ctrl_source_list,
                        mjc_actuator_to_newton_idx_list, mjc_actuator_to_target_q_idx_list,
                        mjc_actuator_to_target_q_axis_idx_list, mjc_actuator_to_newton_ball_jnt_list, dof_to_mjc_joint,
                        mjc_joint_names, selected_tendons, mjc_tendon_names, body_name_mapping, site_mapping=None):
        # Newton's last spec-building call before spec.compile(): every joint and tendon exists by now.
        count = super()._init_actuators(
            model, spec, template_world, actuator_args, mjc_actuator_ctrl_source_list, mjc_actuator_to_newton_idx_list,
            mjc_actuator_to_target_q_idx_list, mjc_actuator_to_target_q_axis_idx_list,
            mjc_actuator_to_newton_ball_jnt_list, dof_to_mjc_joint, mjc_joint_names, selected_tendons,
            mjc_tendon_names, body_name_mapping, site_mapping)
        attrs = model.mujoco
        joint_yield = getattr(attrs, 'dof_springyield', None)
        if joint_yield is not None:
            values = _template(joint_yield.numpy(), model.world_count, 'springyield')
            joints = {}
            for dof, joint in enumerate(dof_to_mjc_joint):
                if values[dof] > 0 and joint < 0:
                    raise ValueError(f'springyield on Newton DOF {dof}: no MuJoCo joint to carry it')
                if joint >= 0:
                    joints.setdefault(int(joint), set()).add(float(values[dof]))
            for joint, found in joints.items():
                if len(found) > 1:
                    raise ValueError(f'springyield of joint {mjc_joint_names[joint]!r} differs between its DOFs')
                target = spec.joint(mjc_joint_names[joint])
                value = found.pop()
                if spec.compiler.degree and target.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_BALL):
                    value = float(np.degrees(value))  # Newton's spec compiles angles in degrees; the attribute is rad
                target.springyield = value
        tendon_yield = getattr(attrs, 'tendon_springyield', None)
        if tendon_yield is not None and len(selected_tendons):
            values = tendon_yield.numpy()
            for tendon, name in zip(selected_tendons, mjc_tendon_names, strict=True):
                spec.tendon(name).springyield = float(values[tendon])
        return count

    def reset(self, state, world_mask=None, flags=None):
        """Newton's reset, then the plastic state of the selected worlds back to the compiled rest."""
        super().reset(state, world_mask, flags)
        if not self.mj_model.nplastic:
            return
        rest = mujoco.MjData(self.mj_model).plastic  # mj_resetData: joint qpos_spring, tendon springlength
        selected = None if world_mask is None else np.asarray(
            world_mask.numpy() if hasattr(world_mask, 'numpy') else world_mask, dtype=bool)[:self.model.world_count]
        if self.use_mujoco_cpu:
            if selected is None or selected[0]:
                self.mj_data.plastic[:] = rest
            return
        plastic = self.mjw_data.plastic.numpy()
        plastic[slice(None) if selected is None else selected] = rest
        self.mjw_data.plastic.assign(plastic)


# SpecMutator (backends/mujoco/extension.py): adhesion's subclass, so adhesion bands keep working.
SPEC_MUTATOR = SpecMutator('plasticity', lambda model, config: declared(model), lambda base, model, config: SolverMuJoCo)
