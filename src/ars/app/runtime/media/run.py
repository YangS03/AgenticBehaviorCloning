"""``ars run``: compile an explicit config, step it, save state and reset; no second simulation loop or state owner."""
from ars.base.process.watched import emit_progress
import importlib.metadata
import time
from ars.base.project.loading import load_project as load_config
from ars.base.records.state import save_state


def run(config_path, context, *, device, steps, use_cuda_graph=True, profile=None, checkpoints=False, allow_ik_objectives=False, bake_start=False, step_progress=False):
    startup = time.monotonic()
    config, origins = load_config(config_path, profile=profile)
    context.write("config.json", {"effective": config.to_dict(), "sources": origins, "sha256": config.sha256})
    from ars.world.robots.ik.records import record_objectives
    from ars.world.physics.probes.rest_support import rest_snapshot
    from ars.world.scene.compiler import compile_scene
    execution = None
    try:
        record_objectives(config, context, allowed=allow_ik_objectives, solves=False)
        from .rollout import kernel_loads, cache_evidence
        with kernel_loads() as loads:
            execution = compile_scene(config, device=device, use_cuda_graph=use_cuda_graph and not bake_start, cache=context.cache, checkpoints=checkpoints)
        if (config.cloths or config.softs) and config.host is None:
            save_state(context, "topology.json", execution.topology_snapshot())
        save_state(context, "initial.json", rest_snapshot(execution))
        if config.host is not None:save_state(context,"host-initial.json",execution.host_snapshot())
        started = last = time.monotonic()
        timing = dict(startup_s=started-startup, **cache_evidence(loads))
        emit_progress("step", 0, steps, started, **timing)
        from ars.base.process.stability import tail_step
        tail = tail_step(steps, config.control_hz) if (config.cloths or config.softs or config.cloth_uipc or config.particles or config.rods) else 0
        stops = set(range(1, steps) if step_progress else range(32, steps, 32)) | {steps}
        if tail:
            stops.add(tail)
        offset = 0
        stepping_s = 0.
        for done in sorted(stops - {0}):
            if step_progress:
                emit_progress("step", offset, steps, started, active=True, stepping_s=stepping_s)
            tick = time.monotonic()
            execution.step(done - offset)
            stepping_s += time.monotonic() - tick
            if step_progress:
                emit_progress("step", done, steps, started, active=False, stepping_s=stepping_s)
            offset = done
            if done == tail:
                save_state(context, f'state-{tail}.json', execution.snapshot())
            if not step_progress and (done == steps or time.monotonic() - last >= 10):
                emit_progress("step", done, steps, started)
                last = time.monotonic()
        save_state(context, "state.json", rest_snapshot(execution))
        if config.host is not None:save_state(context,"host-state.json",execution.host_snapshot())
        if config.host is not None or config.fba_coupling is not None:
            from ars.base.records.coupling import write_measurement
            write_measurement(context,'coupling.json',execution.coupling_snapshot())
        if bake_start:
            from ars.base.records.checkpoint.store import write_checkpoint
            checkpoint = write_checkpoint(context, execution.capture_checkpoint(fault=False), transaction_id='settled',
                                          branch='main', parent=None, kind='boundary', label='Settled scene')
        execution.reset()
        save_state(context, "reset.json", execution.snapshot())
        if config.host is not None:save_state(context,"host-reset.json",execution.host_snapshot())
        report = {**context.identity(), "status": "COMPLETE", **timing, "steps_completed": offset, "stepping_s": stepping_s, "diagnostics": execution.diagnostics(),
                  "dependencies": {p: importlib.metadata.version(p) for p in ("newton", "warp-lang", "numpy")}}
        if bake_start:
            report['checkpoint'] = checkpoint
        context.write("manifest.json", report)
        return report
    except Exception as exc:
        context.write("failure.json", {**context.identity(), "status": "INCOMPLETE", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if execution is not None:
            execution.close()
