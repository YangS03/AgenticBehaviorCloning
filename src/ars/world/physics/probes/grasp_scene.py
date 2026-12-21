"""Live-scene Newton-to-MuJoCo snapshot bridge for read-only dexterous grasp synthesis."""
from __future__ import annotations

from typing import Any

import mujoco

from ars.base.sim.solvers import mujoco_solver
from ars.world.robots.grasp.geometry import extract_object_geometry
from ars.world.robots.grasp.synthesize import GraspConstraints, synthesize_grasps


def synthesize_for_execution(execution: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Worker-side entry point for the read-only `grasp_synthesize` command.

    Snapshots live body/joint state under read lock into a private MuJoCo MjData,
    extracts the target object's collision geometry, and runs grasp synthesis without
    mutating the live scene or solver.
    """
    rigid = mujoco_solver(getattr(execution, "solver", None))
    if rigid is None:
        raise ValueError("grasp_synthesize requires a MuJoCo rigid-body solver in the live scene")
    if hasattr(execution, "layout"):
        raise ValueError("grasp_synthesize is supported on single-world scenes only")

    robot_name = payload.get("robot") or payload.get("instance")
    bindings = [b for b in getattr(execution, "model_bindings", ()) if getattr(b, "world_id", 0) == 0]
    if robot_name:
        binding = next((b for b in bindings if b.instance == robot_name), None)
        if binding is None:
            raise ValueError(f"robot {robot_name!r} not found; available: {[b.instance for b in bindings]}")
    else:
        if len(bindings) == 1:
            binding = bindings[0]
        else:
            hand_bindings = [
                b for b in bindings
                if any(
                    (c.get("kind") == "hand" or "hand" in k.lower())
                    for k, c in (getattr(b, "semantics", None) or {}).get("channels", {}).items()
                    if isinstance(c, dict)
                )
            ]
            if len(hand_bindings) == 1:
                binding = hand_bindings[0]
            else:
                raise ValueError(f"multiple robots in scene; specify `robot` from {[b.instance for b in bindings]}")

    obj_name = payload.get("object")
    if not obj_name or not isinstance(obj_name, str):
        raise ValueError("grasp_synthesize requires `object` (scene body name)")

    mj_model = rigid.mj_model
    mj_data = mujoco.MjData(mj_model)
    with execution.read_state() as state:
        q_newton = state.joint_q.numpy()
        starts = execution.model.joint_q_start.numpy()
        mj_starts = rigid.mj_q_start.numpy()
        mj_data.qpos[:] = mj_model.qpos0
        for j in range(execution.model.joint_count):
            n_q = int(starts[j + 1] - starts[j])
            s0 = int(starts[j])
            m0 = int(mj_starts[j])
            if n_q == 7:
                # Newton free joint stores [x, y, z, qx, qy, qz, qw]; MuJoCo stores [x, y, z, qw, qx, qy, qz].
                mj_data.qpos[m0 : m0 + 3] = q_newton[s0 : s0 + 3]
                mj_data.qpos[m0 + 3] = q_newton[s0 + 6]
                mj_data.qpos[m0 + 4 : m0 + 7] = q_newton[s0 + 3 : s0 + 6]
            elif n_q == 1:
                mj_data.qpos[m0] = q_newton[s0]
        mujoco.mj_kinematics(mj_model, mj_data)

    body_labels: list[str] = [""] * mj_model.nbody
    if hasattr(rigid, "mjc_body_to_newton_body"):
        bmap = rigid.mjc_body_to_newton_body.numpy()[0]
        for mb in range(mj_model.nbody):
            nb = int(bmap[mb])
            if 0 <= nb < len(execution.model.body_label):
                body_labels[mb] = str(execution.model.body_label[nb])

    obj_geom = extract_object_geometry(mj_model, mj_data, obj_name, body_labels=body_labels)
    hand_model = mujoco.MjModel.from_xml_path(binding.kinematic_xml)
    constraints = GraspConstraints.from_dict(payload)
    return synthesize_grasps(
        hand_model,
        binding.semantics or {},
        obj_geom,
        hand_model_xml=str(binding.kinematic_xml),
        hand=payload.get("hand"),
        constraints=constraints,
        execution=execution,
        robot_instance=binding.instance,
        mount_pose_world=list(binding.mount_pose),
    )
