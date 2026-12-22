# SPDX-License-Identifier: Apache-2.0
"""Robot speeds that are a diverged simulation, not a motion: per joint DOF, from the robot's own model.

A rigid-body step that diverges stays finite for a while: links at 1e9 m/s and more with no NaN. Limit signals and
rewards then describe garbage. The bound of a hinge is half a turn per physics substep (beyond it the step cannot tell
one direction of rotation from the other) or SPEED_FACTOR times the speed the pack declares for the joint, whichever is
lower. A base or slide joint may move as fast as the robot's reach (its longest chain of links) at the largest hinge
bound. The margins are wide on purpose: thrashing at the torque limits stays below them; they say "this state is not a
simulation result", not "the real robot could not do this" (compare with ``inspection.joint_velocity_limits`` for that).
Free objects have no bound here (their speed is the health signal ``max_body_speed``).
"""
import math

import newton
import numpy as np

SPEED_FACTOR = 20.
DECLARED_BELOW = 1e5  # newton's joint_velocity_limit default (1e6) means undeclared


def impossible_speeds(execution):
    """float32 per joint DOF of all worlds (rad/s, m/s); inf outside robots."""
    model, config = execution.model, execution.config
    bound = np.full(model.joint_dof_count, np.inf, np.float32)
    robots = tuple(b.instance + '/' for b in execution.model_bindings)
    if not robots or not len(bound):
        return bound
    worlds = max(1, int(model.world_count))
    joints, dofs = model.joint_count // worlds, model.joint_dof_count // worlds
    half_turn = math.pi * config.control_hz * config.substeps
    labels, types = list(model.body_label), model.joint_type.numpy()[:joints]
    parent, child = model.joint_parent.numpy()[:joints], model.joint_child.numpy()[:joints]
    start = model.joint_qd_start.numpy()[:joints + 1]
    offset = [np.linalg.norm(x.numpy()[:joints, :3], axis=1) for x in (model.joint_X_p, model.joint_X_c)]
    declared = model.joint_velocity_limit.numpy()[:dofs]
    hinges = np.where(declared < DECLARED_BELOW, np.minimum(SPEED_FACTOR * declared, half_turn), half_turn)
    reach, largest, rows = {}, {}, []
    distance = {}
    for j in range(joints):
        if not str(labels[child[j]]).startswith(robots):
            continue
        name = str(labels[child[j]]).split('/', 1)[0]
        inside = int(parent[j]) in distance
        distance[int(child[j])] = distance[int(parent[j])] + offset[0][j] + offset[1][j] if inside else 0.
        reach[name] = max(reach.get(name, 0.), distance[int(child[j])])
        span = range(int(start[j]), int(start[j + 1]))
        kind = int(types[j])
        if kind in (int(newton.JointType.REVOLUTE), int(newton.JointType.BALL)):
            angular = span
        elif kind == int(newton.JointType.FREE):
            angular = span[3:]
        else:
            angular = span[:0]
        for d in angular:
            bound[d] = hinges[d] if kind == int(newton.JointType.REVOLUTE) else half_turn
        if kind == int(newton.JointType.REVOLUTE):
            largest[name] = max(largest.get(name, 0.), float(hinges[span[0]]))
        rows += [(name, d) for d in span if d not in angular]
    for name, d in rows:  # base translation and slide joints (and joint types with mixed DOFs)
        bound[d] = max(reach[name], 1.) * largest.get(name, half_turn)
    return np.tile(bound[:dofs], worlds)


def bound_of(execution):
    """impossible_speeds of a single-world execution, computed once."""
    if execution.speed_bound is None:
        execution.speed_bound = impossible_speeds(execution)
    return execution.speed_bound
