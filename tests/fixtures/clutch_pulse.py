"""An oblique torque pulse with a brief dip near the cam peak."""
from scipy.spatial.transform import Rotation

API_VERSION = 1


def step(ctx):
    if 1 <= ctx.step < 19:
        scale = .2 if ctx.step in (5, 6) else 1.
        frame = Rotation.from_quat(ctx.pose('core')[3:])
        ctx.apply_force('piece13', (0,0,0), torque=frame.apply([.04*scale,0,.085*scale]))
