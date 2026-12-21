"""Native actuator effort limits for gripper commands."""
from ars.world.physics.probes.joint_torques import limited_actuator


class EffortCap:
    def __init__(self, execution, instance, name):
        rigid, index = limited_actuator(execution, instance, name)
        self.live = rigid.mj_model.actuator_forcerange[index]
        # Simulated motors cut the live range while they run (world.physics.effects.mujoco.motors): the range to give back is theirs.
        motors = next((e for e in execution.effects if hasattr(e, 'given_range')), None)
        given = None if motors is None else motors.given_range(index)
        self.original = self.live.copy() if given is None else given
        self.limits = self.original.copy()
        self.device_limits = None if rigid.use_mujoco_cpu else rigid.mjw_model.actuator_forcerange[0:1,index:index+1]

    def set(self, limits):
        self.limits[:] = self.live[:] = limits
        if self.device_limits is not None:
            self.device_limits.assign(self.limits.astype('float32').reshape(1,1,2))

    def restore(self):
        self.set(self.original)
