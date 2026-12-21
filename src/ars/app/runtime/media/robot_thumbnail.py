"""Offscreen robot preview using the shared Newton tiled renderer."""
import numpy as np
from ars.base.contracts.world_frame import UP
from ars.world.scene.engine import preferred_device
from ars.world.render.cameras import look_at_matrix
from ars.world.render.newton_warp.tiled import NewtonTiledRenderer


def render(entry, output):
    import mujoco
    import newton
    import warp as wp
    from PIL import Image
    device = preferred_device()
    model = mujoco.MjModel.from_xml_path(entry)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lo = np.min(data.geom_xpos - model.geom_rbound[:, None], axis=0)
    hi = np.max(data.geom_xpos + model.geom_rbound[:, None], axis=0)
    centre, radius = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
    builder = newton.ModelBuilder()
    builder.add_mjcf(entry, parse_mujoco_options=False, convert_mjc_equality_constraints=False, force_show_colliders=True,
                     collapse_fixed_joints=False)
    scene = builder.finalize(device=device)
    state = scene.state()
    newton.eval_fk(scene, scene.joint_q, scene.joint_qd, state)
    renderer = NewtonTiledRenderer(scene)
    renderer.refit(state)
    optical = look_at_matrix(centre + np.array([1.5, -2., 1.2]) * radius, centre, UP)
    rgb = renderer.render(state, 384, 384, (360., 360., 191.5, 191.5), optical, depth=False)['rgb']
    wp.synchronize_device(scene.device)
    Image.fromarray(rgb).save(output)
    renderer.close()
