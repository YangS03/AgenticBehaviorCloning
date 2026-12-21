"""Compact awake solves for single-world rigid CUDA steps. Keep the full graph for drops and mass wakes."""
import warp as wp


def options(options, cuda, integrator):
    """SolverMuJoCo keyword arguments for solver_options.sleep, or UnsupportedSolverOption where it cannot run."""
    from ars.base.contracts.scene.solver import UnsupportedSolverOption
    if options is None or not options.sleep:
        return {}
    if not cuda:
        raise UnsupportedSolverOption("sleep", "MuJoCo C (cpu)", "Newton 1.9 SolverMuJoCo runs sleeping on MuJoCo-Warp only; "
                                      "run the scene on cuda")
    if options.constraint_solver == "cg":
        raise UnsupportedSolverOption("sleep", "MuJoCo-Warp (cuda)", "sleeping needs the Newton constraint solver (MuJoCo-Warp "
                                      "compacts awake DOFs for it only); drop constraint_solver=cg")
    if integrator == "rk4":
        raise UnsupportedSolverOption("sleep", "MuJoCo-Warp (cuda)", "sleeping is not available with the RK4 integrator")
    return dict(enable_sleeping=True, sleep_tolerance=options.sleep_tolerance)


def policies(model, config, driven):
    """Sleep policy per kinematic tree; `driven`: root body names the composition root says never sleep."""
    from newton.solvers import SolverMuJoCo
    policy = SolverMuJoCo.SleepPolicy
    # An unsupported free body at zero speed is not at rest. Let native sleep settle unknown supports.
    level = (0., 0., 0., 1.)
    supports = [s for s in config.statics if s.kind == 'box' and s.quaternion == level]
    resting = set()
    for b in config.bodies:
        if b.quaternion != level:continue
        x, y, z = b.position
        w, h, depth = b.half_extents
        if (config.implicit_ground and z == config.ground_height + depth) or any(
                abs(x-s.position[0])+w <= s.half_extents[0] and abs(y-s.position[1])+h <= s.half_extents[1]
                and z == s.position[2]+s.half_extents[2]+depth for s in supports):
            resting.add(b.name)
    import newton
    roots = {}
    values = [policy.AUTO] * model.body_count
    for child, parent, kind in zip(model.joint_child.numpy(), model.joint_parent.numpy(), model.joint_type.numpy()):
        root = roots.get(parent)
        if root is None and kind != newton.JointType.FIXED:root = child
        roots[child] = root
        if root is None:continue
        label = model.body_label[child]
        if label.split('/')[0] in driven:values[root] = policy.NEVER
        elif label in resting and child == root:values[root] = policy.INIT
    model.mujoco.sleep_policy = wp.array(values, dtype=wp.int32, device=model.device)


def capture(e, block):
    """Reserve the full Newton launch width for initial drops and overflow retries."""
    from ars.base.contracts.physics.effects import CONTROL_STACK, MOTORS
    solver = e.solver
    if (not getattr(solver, 'enable_sleeping', False) or any(x.info not in (CONTROL_STACK, MOTORS) for x in e.effects)
            or solver.mjw_data.nworld != 1 or e.model.particle_count or not getattr(solver, 'ars_compact_sleep', True)
            or e.config.substeps % 2):
        return None
    m, d = solver.mj_model, solver.mjw_data
    import mujoco
    pinned = m.tree_sleep_policy == mujoco.mjtSleepPolicy.mjSLEEP_NEVER
    limit = int(m.tree_dofnum[pinned].sum()) + 192
    if limit >= m.nv:return None
    from .cuda_codec import CONTINUATION_FIELDS, INTEGRATION_FIELDS, SLEEP_FIELDS
    arrays = [getattr(d, name) for name in (*INTEGRATION_FIELDS, *CONTINUATION_FIELDS, *SLEEP_FIELDS, 'overflow')]
    arrays.extend((e.state_0.joint_q, e.state_0.joint_qd, e.state_0.body_q, e.state_0.body_qd))
    if e.effects:
        from ars.world.physics.control.checkpoint import ControlStackCheckpoint
        arrays.extend(a for _, a in ControlStackCheckpoint(e.effects[0]).arrays())
        arrays.extend((e.control.mujoco.ctrl, e.control.joint_f))
        arrays.extend(a for x in e.effects if x.info is MOTORS for a in x.state.values())
    backup = [(a, wp.empty_like(a)) for a in arrays if a is not None and a.size]
    if not e.use_cuda_graph:return limit, None, backup
    with wp.ScopedCapture(device=e.model.device) as small:
        _compact_block(d, limit, backup, block)
    return limit, small.graph, backup


def _compact_block(d, limit, backup, block):
    from mujoco_warp._src.io import _nvmax_pad
    # Sparse models reuse full-width vector storage. The factorization is sized at launch.
    full = d.nvmax, d.nvmax_pad
    try:
        d.nvmax, d.nvmax_pad = limit, _nvmax_pad(limit)
        for live, saved in backup:wp.copy(saved, live)
        block()
    finally:
        d.nvmax, d.nvmax_pad = full


def launch(graph_full, compact, solver, block):
    if compact:
        from mujoco_warp import OverflowType
        limit, graph, backup = compact
        d = solver.mjw_data
        if d.nv_awake.numpy()[0] <= limit:
            if graph is None:_compact_block(d, limit, backup, block)
            else:wp.capture_launch(graph)
            if not int(d.overflow.numpy()[0]) & int(OverflowType.NVMAX):return
            for live, saved in backup:wp.copy(live, saved)
    if graph_full is None:block()
    else:wp.capture_launch(graph_full)
