"""Example agent IK objective (ARS contract API_VERSION 1): one least-squares file for local_lm and mink.

While the ARS TCP task keeps priority, two lower-priority terms: a per-joint posture towards a blend of the pack
home keyframe and the joint range centre, and a one-sided "elbow above the shoulder" height term. Nothing here
names a robot; `params` may override the defaults (JSON only):
  centre_blend, posture_weight, elbow_body, elbow_min_z, elbow_margin, elbow_weight.
"""
import mujoco
import numpy as np

API_VERSION = 1


def _setup(ctx):
    """Per-backend constants, computed once (ctx.state is the backend's cache)."""
    state = ctx.state
    if 'target' not in state:
        model, p = ctx.model, ctx.params
        blend = float(p.get('centre_blend', 0.5))
        state['target'] = (1 - blend) * ctx.home + blend * ctx.centre
        middle = model.joint(ctx.joints[len(ctx.joints) // 2]).id
        state['elbow'] = model.body(p['elbow_body']).id if p.get('elbow_body') else int(model.jnt_bodyid[middle])
        if 'elbow_min_z' in p:
            state['z_min'] = float(p['elbow_min_z'])
        else:
            data = mujoco.MjData(model); data.qpos[:] = ctx.home_full; mujoco.mj_kinematics(model, data)
            shoulder = int(model.jnt_bodyid[model.joint(ctx.joints[1]).id])
            state['z_min'] = float(data.xpos[shoulder][2]) + float(p.get('elbow_margin', 0.1))
        state['jacobian'] = np.zeros((3, model.nv))
    return state


def residuals(ctx, q):
    state, p = _setup(ctx), ctx.params
    posture = {'name': 'posture', 'r': q - state['target'], 'weight': p.get('posture_weight', 0.05),
               'jacobian': np.eye(len(q))}
    # ctx.data is posed at q: the elbow height and its Jacobian are read directly.
    below = ctx.data.xpos[state['elbow']][2] - state['z_min']
    jacobian = np.zeros((1, len(q)))
    if below < 0:
        mujoco.mj_jacBody(ctx.model, ctx.data, state['jacobian'], None, state['elbow'])
        jacobian = state['jacobian'][2:3, ctx.dof_indices]
    elbow = {'name': 'elbow_up', 'r': [min(0.0, below)], 'weight': p.get('elbow_weight', 0.5), 'jacobian': jacobian}
    return [posture, elbow]
