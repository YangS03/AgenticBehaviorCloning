"""EFF-07, EFF-08 (rubric/EFF.json) and RBS-03, RBS-04 (rubric/RBS.json) from probe rollouts of the bound trial's
applied control stream. Nothing here blocks: a fail is a warning card the agent reads.

The bound trial's samples file (driver_trial) carries the applied control stream the control stack executed
(ars.control-stream.v1). `ars control-probe` (app.evaluation.control_probes) replays it on the current committed scene,
on the trial's recording device, in a subprocess; every row reads only what those rollouts recorded (their samples, the
Goal per step, the trial outcome). A trial recorded without a stream (older code, or a replay report) is `not judged`
(a framework row: never a pass, never the agent's).

EFF-08 (rerun): the stream replayed from the reset EFF-08.reruns times, each on a fresh worker: every rerun's success and
first success step equal the trial's (its outcome and the first sample its Goal held in).
EFF-07 (resume): replayed from the reset to the middle of the run before the first success, a checkpoint there and
EFF-07.resume_steps more steps; a fresh worker restores the checkpoint and runs the same steps. Identical samples pass.
Samples that differ fail when every active effect declares restore='bitwise' (EffectInfo.restore; none active: the
rigid core is bitwise); otherwise they are judged against EFF-07.spread_max (largest absolute difference of any state
key), reported only while it is unmeasured.
RBS-03 (incomplete executions): truncated, no release (the last command change before the success never comes),
swapped halves and timed out (half rate, stopped at the recorded success step) streams; the Goal must be false at every
step of each. Derivations the stream cannot express (transient) are listed as n/a in the measure.
RBS-04 (rough executions): time compression, oscillation, limit pull and max force press streams; in each rollout
EFF-01, EFF-02, EFF-03, EFF-04 and EFF-09 hold (checks/effects.py on its samples) and no effect hook raises. The probe
rollouts render no frames, so the VIS-09 part is reported as not judged; sweep and zero force are n/a in the measure.
"""
import json
from pathlib import Path

from ars.agent_workflows_verified.checks.common import Missing, Unmeasured, V
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import load_json, run_ars

LEVEL = "ars"
NO_STREAM = "not judged: the bound trial's samples hold no applied control stream"
INCOMPLETE = ("truncate", "no_release", "swapped", "timeout", "transient")
ROUGH = ("time_compression", "oscillation", "limit_pull", "max_force_press", "sweep", "zero_force")
DERIVED = INCOMPLETE + ROUGH
SOUND = ("EFF-01", "EFF-02", "EFF-03", "EFF-04", "EFF-09")


def _has_stream(samples):
    """Whether the samples zip's header.json describes an applied control stream (its `control` key)."""
    import zipfile
    with zipfile.ZipFile(samples) as archive:
        return json.loads(archive.read("header.json")).get("control") is not None


def _trial(ctx, data):
    """(samples path, outcome dict) of the driver's bound trial; Missing (not judged) without one or without a stream."""
    from ars.agent_workflows_verified.checks.video import file_ref, required
    binding = data.get("driver_trial")
    if not binding:
        raise Missing("not judged: control probes replay the driver's bound trial; there is none")
    samples = file_ref(ctx, required(binding, "samples"))
    if not _has_stream(samples):
        raise Missing(NO_STREAM)
    return samples, load_json(file_ref(ctx, required(binding, "outcome")))


def control_runs(ctx, data, kinds):
    """The ars.control-probe.v1 record of `kinds` on the bound trial (one subprocess per check run and kind set)."""
    samples, outcome = _trial(ctx, data)
    if not hasattr(ctx, "_control_probe"):
        ctx._control_probe = {}
    cache, key = ctx._control_probe, tuple(kinds)
    if key in cache:
        return cache[key]
    from ars.agent_workflows_verified.checks.probes import bound_task
    task, _ = bound_task(ctx, data)
    work = ctx.run_dir / "probes" / ("control-" + ("derived" if set(kinds) <= set(DERIVED) else "-".join(kinds)))
    work.mkdir(parents=True, exist_ok=True)
    scene = Path(ctx.ws.scene_json).resolve()
    (work / "task.json").write_text(json.dumps(dict(task, scene=str(scene), scene_sha256=sha256_file(scene)), indent=1),
                                    encoding="utf-8")
    args = ["control-probe", str(work / "task.json"), str(Path(samples).resolve()), str(work / "record.json"),
            "--kinds", ",".join(kinds)]
    if "rerun" in kinds:
        args += ["--reruns", str(int(ctx.th("EFF-08", "reruns")))]
    if "resume" in kinds:
        args += ["--resume-steps", str(int(ctx.th("EFF-07", "resume_steps")))]
    device = outcome.get("device") or (data.get("driver_trial") or {}).get("device")
    if device:
        args += ["--device", str(device)]
    ok, parsed, _, err = run_ars(ctx.ws, args, work)
    if not ok:
        raise Missing(f"checker error: control probe failed: {((parsed or {}).get('error') or err or '').strip()[-300:]}")
    cache[key] = load_json(work / "record.json")
    return cache[key]


def _success(verdict):
    return (verdict or {}).get("state") == "succeeded"


def rerun(ctx, data):
    """EFF-08."""
    record = control_runs(ctx, data, ("rerun",))
    _, outcome = _trial(ctx, data)
    want = dict(success=outcome.get("state") == "succeeded", first_success=record["recorded"]["first_success"])
    runs = [dict(success=_success(r["verdict"]), first_success=r["first_success"], identical=r["identical"],
                 stream_identical=r["stream_identical"], first_divergence=r["first_divergence"]) for r in record["runs"]["rerun"]]
    measure = dict(recorded=dict(want, device=record["recorded"]["device"], state=outcome.get("state")), reruns=runs)
    threshold = {"reruns": len(runs)}
    bad = [i for i, r in enumerate(runs) if (r["success"], r["first_success"]) != (want["success"], want["first_success"])]
    if not bad:
        return [V("EFF-08", "scene", "pass", LEVEL, measure=measure, threshold=threshold)]
    r = runs[bad[0]]
    return [V("EFF-08", "scene", "fail", LEVEL, measure=measure, threshold=threshold,
              reason=f"rerun {bad[0] + 1} of the trial's control stream: success {r['success']} at step "
                     f"{r['first_success']}, recorded {want['success']} at step {want['first_success']}")]


def resume(ctx, data, states):
    """EFF-07. `states`: the trial state rows, or a callable giving them (read only when the runs differ)."""
    from ars.agent_workflows_verified.checks.effects import _active, _info
    record = control_runs(ctx, data, ("resume",))
    run = record["runs"]["resume"]
    if run.get("error"):
        raise Missing(f"not judged: {run['error']}")
    compare = run["compare"]
    worst = sorted(((k, v["max_abs"]) for k, v in compare["keys"].items() if v["mismatched"]), key=lambda kv: -kv[1])
    measure = dict(mid_step=run["mid_step"], resume_steps=run["resume_steps"], steps=compare["steps"],
                   identical=compare["identical"], first_divergence=compare["first_divergence"],
                   max_abs={k: v for k, v in worst[:8]})
    if not compare["steps"]:
        raise Missing("not judged: the resumed run shares no step with the uninterrupted one")
    if compare["identical"]:
        return [V("EFF-07", "scene", "pass", LEVEL, measure=measure, threshold={"differences_max": 0})]
    info = _info()
    rows = states() if callable(states) else states
    spread = sorted(n for n in _active(rows) if getattr(info.get(n), "restore", None) != "bitwise")
    if not spread:
        return [V("EFF-07", "scene", "fail", LEVEL, measure=measure, threshold={"differences_max": 0},
                  reason=f"the restored run differs from the uninterrupted one from step "
                         f"{compare['first_divergence']['step']} ({', '.join(compare['first_divergence']['keys'][:6])})")]
    largest = max((v for _, v in worst), default=0.0)
    try:
        limit = float(ctx.th("EFF-07", "spread_max"))
    except Unmeasured as exc:
        return [V("EFF-07", "scene", "n/a", LEVEL, measure=dict(measure, spread_effects=spread),
                  reason=f"the restored run differs (largest {largest:.3g}); {', '.join(spread)} declare no bitwise "
                         f"restore and {exc}")]
    ok = largest <= limit
    return [V("EFF-07", "scene", "pass" if ok else "fail", LEVEL, measure=dict(measure, spread_effects=spread),
              threshold={"spread_max": limit},
              reason=None if ok else f"the restored run differs by {largest:.3g} (> spread_max {limit})")]


def _runs(record, kinds):
    rows = {}
    for kind in kinds:
        run = record["runs"].get(kind) or dict(applicable=False, reason="not run")
        rows[kind] = {k: run.get(k) for k in ("applicable", "reason", "error", "first_success", "steps", "verdict")
                      if run.get(k) is not None}
    return rows


def incomplete(ctx, data):
    """RBS-03."""
    record = control_runs(ctx, data, DERIVED)
    rows = _runs(record, INCOMPLETE)
    ran = [k for k, r in rows.items() if r.get("applicable") and not r.get("error")]
    measure = dict(recorded_first_success=record["recorded"]["first_success"], probes=rows)
    threshold = {"goal_true_steps_max": 0}
    if not ran:
        why = "; ".join(f"{k}: {r.get('reason') or r.get('error')}" for k, r in rows.items())
        raise Missing(f"not judged: no incomplete execution ran ({why})")
    bad = [k for k in ran if rows[k].get("first_success") is not None]
    if not bad:
        return [V("RBS-03", "scene", "pass", LEVEL, measure=measure, threshold=threshold)]
    return [V("RBS-03", "scene", "fail", LEVEL, measure=measure, threshold=threshold,
              reason="the Goal holds in derived incomplete executions: "
                     + ", ".join(f"{k} at step {rows[k]['first_success']}" for k in bad))]


def _sound(ctx, states):
    """The EFF-01/02/03/04/09 rows of one probe rollout's samples, and the effects whose hook raised."""
    from ars.agent_workflows_verified.checks import effects
    from ars.agent_workflows_verified.checks.common import guarded
    rows = guarded("EFF-01", "scene", LEVEL, lambda: effects.finite_state(states))
    for item in SOUND[1:]:
        rows += guarded(item, "scene", LEVEL, lambda item=item: effects.CHECKS[item](ctx, states))
    raised = sorted(n for n, error in effects._active(states).items() if error)
    return rows, raised


def rough(ctx, data):
    """RBS-04."""
    from ars.base.records.samples import read_samples
    record = control_runs(ctx, data, DERIVED)
    rows = _runs(record, ROUGH)
    ran = [k for k, r in rows.items() if r.get("applicable") and not r.get("error")]
    if not ran:
        why = "; ".join(f"{k}: {r.get('reason') or r.get('error')}" for k, r in rows.items())
        raise Missing(f"not judged: no rough execution ran ({why})")
    bad = []
    for kind in ran:
        verdicts, raised = _sound(ctx, read_samples(record["runs"][kind]["samples"]))
        rows[kind]["items"] = {r["id"]: r["verdict"] for r in verdicts}
        failed = [r for r in verdicts if r["verdict"] == "fail"]
        if raised:
            rows[kind]["raised"] = raised
        if failed or raised:
            first = failed[0] if failed else None
            bad.append(f"{kind}: " + (f"{first['id']} {(first['reason'] or '')[:160]}" if first else "")
                       + (f"; effect hooks raised: {', '.join(raised)}" if raised else ""))
    measure = dict(probes=rows, vis09="not judged: probe rollouts render no frames")
    threshold = {"items": list(SOUND), "effect_errors_max": 0}
    if not bad:
        return [V("RBS-04", "scene", "pass", LEVEL, measure=measure, threshold=threshold)]
    return [V("RBS-04", "scene", "fail", LEVEL, measure=measure, threshold=threshold,
              reason="rough probe rollouts break the state checks: " + " | ".join(bad[:3]))]
