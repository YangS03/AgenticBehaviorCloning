"""Collision shape counts for MuJoCo-Warp capacity sizing."""
import newton
import numpy as np


def moving_shapes_per_world(model, worlds):
    """Collision shapes on moving bodies (any non-fixed joint on the chain to the world) of the fullest world, global
    shapes included."""
    moving = np.zeros(model.body_count + 1, bool)  # index -1 (world) stays False
    if model.joint_count:
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        fixed = model.joint_type.numpy() == int(newton.JointType.FIXED)
        for _ in range(model.joint_count):  # propagate along chains whatever the joint order
            before = moving.copy()
            moving[child] |= ~fixed | moving[parent]
            if (moving == before).all():break
    counts = np.zeros(worlds + 1, int)
    if model.shape_count:
        body = model.shape_body.numpy()
        collide = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        world = model.shape_world.numpy() if model.shape_world is not None else np.zeros(model.shape_count, int)
        hit = collide & (body >= 0) & moving[body]
        np.add.at(counts, np.clip(world[hit], -1, worlds - 1), 1)
    return int(counts[:worlds].max()) + int(counts[-1])  # global (-1) shapes belong to every world
