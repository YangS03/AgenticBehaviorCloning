"""EFF: properties every active physical effect's state must hold over the bound trial (rubric/EFF.json).

The final module (checks/final.py) runs these at the seal on the trial's samples (final.trial_states). Every row reads
only what the samples carry: the Newton state, the run-health row (`run_health`) and each active effect's self-check
row (`effect_health[<effect>]`, Effect.invariants: the keys base.contracts.physics.effects.INVARIANT_KEYS), with the
effect's static declarations (EffectInfo). No row branches on an effect's or a scene's name: names are only targets.

EFF-01 (finite state): every sample's simulator state is finite: every array under a Newton state key (`*_q`, `*_qd`:
body, joint and particle coordinates and velocities, whatever effect owns them), every `finite` array an effect
declares, NaN anywhere in the sample, and the run-health row's own `nonfinite` count. The row names the first sample
and step, the key, and the body (body_names) or particle set (particle_spans) the first bad element belongs to.
EFF-02 (ledgers): every declared ledger's residual initial + sources - sinks - sum(parts), relative to the largest of
its terms, is within residual_rel_max, or within the ledger's own tol_abs.
EFF-03 (containment): the run health's particle pass-through count (cumulative; zero before the first robot contact,
at most manipulation_pass_through_frac_max of the particles over the trial), intersecting cloth triangles (zero before
the first robot contact, reported after) and particle depth into rigid bodies (particle_depth_max_m), and every
declared bound on one of those signals.
EFF-04 (blow-up): the run health's peak particle speed (speed_max_mps) and edge stretch (stretch_max; reported from
stretch_report) when the trial holds particles, and every other declared bound (`limit`, else the threshold its
`limit_source` names, else EFF-04.<signal>; none: reported).
EFF-05 (rest): each particle set (particle_spans) or declared `rest` entity, between settle_s and the first robot
contact: centroid drift over drift_window_s within drift_max_m and a p95 speed that does not grow (decays).
EFF-06a (draw support): every active effect with drawn state of its own (a solver, a writer of particle_q, a render
channel or one that declares render support) declares render_support True on each judged renderer (effects.RENDERERS).
EFF-06b (drawn geometry, a hint): every declared `drawn` entity: pieces drawn equal the physical pieces, the shell
offset within shell_offset_max_cells cells; the volume ratio is reported.
EFF-09 (transitions): every declared discrete state change meets its declared preconditions (`*_min` >=, `*_max` <=,
other values equal).
EFF-11 (report): the trial's real-time factor (simulated over wall seconds of its samples) against the scene's
particle_options.min_rtf.
An active effect with state to check that does not declare the key an item reads, or whose hook raised, makes the row
`not judged: ` (a framework row: never a pass, never the agent's) when nothing else judges it.
EFF-07 (restore) and EFF-08 (rerun) replay the bound trial's applied control stream (checks/control.py).
"""
import math
import re

import numpy as np

from ars.agent_workflows_verified.checks.common import V, guarded

LEVEL = "ars"
STATE_KEY = re.compile(r"(?:^|_)(?:q|qd)$")
# Items judged from probe rollouts of the bound trial's applied control stream (checks/control.py).
CONTROL = ("EFF-07", "EFF-08")
# The run-health and declared-bound signals EFF-03 judges (containment); every other declared bound is EFF-04's.
CONTAINMENT = ("particle_pass_through", "cloth_intersecting_triangles", "particle_penetration_m")


def not_judged(item, batch):
    return V(item, "scene", "unknown", LEVEL, reason=f"not judged: checker ships in batch {batch}")


def _bad(value):
    """Number of non-finite elements of a numeric value (a list, a NumPy array or a number); 0 for anything else."""
    if isinstance(value, (bool, str)) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(not math.isfinite(value))
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return 0
    return int(array.size - np.count_nonzero(np.isfinite(array)))


def _first_index(value):
    array = np.asarray(value, dtype=np.float64)
    flat = np.flatnonzero(~np.isfinite(array.reshape(len(array), -1)).all(axis=1)) if array.ndim else np.array([0])
    return int(flat[0]) if flat.size else None


def _nan_anywhere(value, path=""):
    """(path, count) of the NaN values nested in a sample value outside the Newton state keys."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _nan_anywhere(child, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)) and value and not all(isinstance(x, (int, float)) for x in value):
        for i, child in enumerate(value):
            yield from _nan_anywhere(child, f"{path}[{i}]")
    elif isinstance(value, float) and math.isnan(value):
        yield path, 1
    elif isinstance(value, (list, tuple, np.ndarray)) and len(value):
        array = np.asarray(value, dtype=np.float64) if not isinstance(value, np.ndarray) else value
        if array.dtype.kind == "f" and (count := int(np.isnan(array).sum())):
            yield path, count


def _owner(state, key, index):
    """The body or particle set that element `index` of state[key] belongs to, when the sample names it."""
    if index is None:
        return None
    if key.startswith("body") and index < len(state.get("body_names") or ()):
        return state["body_names"][index]
    if key.startswith("particle"):
        for span in state.get("particle_spans") or ():
            if span.get("start", 0) <= index < span.get("end", -1):
                return span.get("name")
    return None


def finite_state(states):
    """EFF-01 over the trial samples (dicts): fail on the first sample with a non-finite element, else pass."""
    if not states:
        return [V("EFF-01", "scene", "unknown", LEVEL, reason="no trial samples")]
    total, first = 0, None
    for n, state in enumerate(states):
        if not isinstance(state, dict):
            continue
        found = []
        for key, value in state.items():
            if key == "effect_health" and isinstance(value, dict):
                for name, row in value.items():
                    row = row if isinstance(row, dict) else {}
                    for array, values in (row.get("finite") or {}).items():
                        if count := _bad(values):
                            found.append(dict(key=f"effect_health.{name}.finite.{array}", count=count))
                    rest = {k: v for k, v in row.items() if k != "finite"}
                    found += [dict(key=path, count=count) for path, count in _nan_anywhere(rest, f"effect_health.{name}")]
            elif key == "run_health":
                count = int((value or {}).get("nonfinite") or 0) if isinstance(value, dict) else 0
                if count:
                    found.append(dict(key="run_health.nonfinite", count=count))
            elif STATE_KEY.search(key):
                if count := _bad(value):
                    index = _first_index(value)
                    found.append(dict(key=key, count=count, element=index, owner=_owner(state, key, index)))
            else:
                found += [dict(key=path, count=count) for path, count in _nan_anywhere(value, key)]
        if found:
            total += sum(f["count"] for f in found)
            if first is None:
                step = (state.get("run_health") or {}).get("step") if isinstance(state.get("run_health"), dict) else None
                first = dict(sample=n, step=state.get("step", step), found=found[:5])
    measure = dict(samples=len(states), nonfinite_elements=total, first=first)
    if first is None:
        return [V("EFF-01", "scene", "pass", LEVEL, measure=measure, threshold={"nonfinite_elements_max": 0})]
    where = first["found"][0]
    owner = f" ({where['owner']})" if where.get("owner") else ""
    return [V("EFF-01", "scene", "fail", LEVEL, measure=measure, threshold={"nonfinite_elements_max": 0},
              reason=f"non-finite state from sample {first['sample']} (step {first['step']}): {where['key']}{owner}, "
                     f"{total} elements over the trial")]


def _info():
    from ars.base.contracts.physics.effects import EFFECTS
    return {info.name: info for info in EFFECTS}


def _active(states):
    """{effect name: first hook error or None} of the effects the samples' effect_health lists."""
    out = {}
    for state in states:
        for name, row in (state.get("effect_health") or {}).items():
            if out.get(name) is None:
                out[name] = (row or {}).get("error")
    return out


def _holds_state(info):
    """An effect with physical state of its own to check and draw: a solver, a writer of particle state, a render
    channel or an effect that declares what the renderers draw of it (an effect that only adds forces or commands holds
    none)."""
    return info is not None and (info.kind == "solver" or "particle_q" in info.writes or bool(info.render_channel)
                                 or bool(info.render_support))


def _declared(states, key):
    """[(sample index, step, effect, value)] of every effect_health[<effect>][key] in the samples."""
    return [(n, state.get("step"), name, row[key]) for n, state in enumerate(states)
            for name, row in (state.get("effect_health") or {}).items() if isinstance(row, dict) and key in row]


def _particles(states):
    return any(len(s.get("particle_q") or ()) or len(s.get("effect_q") or ()) for s in states)


def _health(states, key):
    """[(sample index, step, value)] of a run-health signal present in the samples."""
    return [(n, (s.get("run_health") or {}).get("step", s.get("step")), s["run_health"][key]) for n, s in enumerate(states)
            if isinstance(s.get("run_health"), dict) and s["run_health"].get(key) is not None]


def _first_contact(states):
    """Index of the first sample with robot contact (len(states) when none)."""
    return next((n for n, s in enumerate(states) if (s.get("run_health") or {}).get("robot_contact")), len(states))


def _close(item, states, key, judged, bad, measure, threshold, level=LEVEL):
    """The item row: fail on any bad, pass when anything was judged, else not judged (an active effect with state
    that does not declare `key`, or whose hook raised) or n/a (nothing to judge)."""
    active, info = _active(states), _info()
    errors = {name: error for name, error in active.items() if error}
    silent = sorted(name for name in active if _holds_state(info.get(name)) and key not in (info[name].invariants or ())
                    and name not in errors)
    measure = dict(measure, **({"not_declaring": silent} if silent else {}), **({"hook_errors": errors} if errors else {}))
    if bad:
        return [V(item, "scene", "fail", level, measure=measure, threshold=threshold, reason="; ".join(bad[:4]))]
    if judged:
        return [V(item, "scene", "pass", level, measure=measure, threshold=threshold)]
    if errors:
        name, error = next(iter(errors.items()))
        return [V(item, "scene", "unknown", level, measure=measure, reason=f"not judged: effect {name} self-check raised: {error}")]
    if silent:
        return [V(item, "scene", "unknown", level, measure=measure,
                  reason=f"not judged: effect {', '.join(silent)} does not declare {key}")]
    return [V(item, "scene", "n/a", level, measure=measure, reason=f"no active effect state publishes {key}")]


def ledgers(ctx, states):
    """EFF-02."""
    rel_max = ctx.th("EFF-02", "residual_rel_max")
    worst, bad, failed = {}, [], set()
    for n, step, name, rows in _declared(states, "ledger"):
        for row in rows or ():
            parts = sum(float(v) for v in (row.get("parts") or {}).values())
            terms = [float(row.get(k) or 0) for k in ("initial", "sources", "sinks")]
            residual = terms[0] + terms[1] - terms[2] - parts
            scale = max([abs(t) for t in terms] + [abs(parts), 1e-12])
            key = f"{name}/{row.get('quantity')}"
            rel = abs(residual) / scale
            if not math.isfinite(rel) or (rel > rel_max and abs(residual) > float(row.get("tol_abs") or 0)):
                if key not in failed:
                    failed.add(key)
                    bad.append(f"{key} ({row.get('unit')}) off by {residual:.4g} ({100*rel:.2f} %) at sample {n} (step {step})")
            if key not in worst or not rel <= worst[key]["residual_rel"]:
                worst[key] = dict(residual=residual, residual_rel=rel, sample=n, step=step, unit=row.get("unit"))
    return _close("EFF-02", states, "ledger", worst, bad, {"ledgers": worst}, {"residual_rel_max": rel_max})


def _bounds(ctx, states, item):
    """Declared bounds of `item` (EFF-03: the CONTAINMENT signals; EFF-04: the others): (judged, bad, measure)."""
    judged, bad, measure = {}, [], {}
    for n, step, name, rows in _declared(states, "bounds"):
        for row in rows or ():
            signal = str(row.get("signal"))
            if (signal in CONTAINMENT) != (item == "EFF-03"):
                continue
            key, value, limit = f"{name}/{signal}", row.get("value"), row.get("limit")
            if limit is None:  # a rubric threshold: the one `limit_source` names (`<item>.<key>`), else <item>.<signal>
                source, _, field = str(row.get("limit_source") or "").partition(".")
                limit = (ctx.thresholds.get(source) or {}).get(field) if source == item else None
                limit = (ctx.thresholds.get(item) or {}).get(signal) if limit is None else limit
            entry = judged.setdefault(key, dict(peak=value, unit=row.get("unit"), limit=limit, window=row.get("window")))
            if value is not None and (entry["peak"] is None or value > entry["peak"]):
                entry["peak"] = value
            if limit is None:  # an unmeasured limit: reported, not judged
                entry["reported_only"] = True
            elif value is None or not math.isfinite(value) or value > limit:
                if not entry.get("failed"):
                    bad.append(f"{key} {value} {row.get('unit') or ''} > {limit} at sample {n} (step {step})")
                entry["failed"] = True
    measure["declared"] = judged
    return {k: v for k, v in judged.items() if not v.get("reported_only")}, bad, measure


def containment(ctx, states):
    """EFF-03."""
    th = ctx.thresholds.get("EFF-03") or {}
    judged, bad, measure = _bounds(ctx, states, "EFF-03")
    contact = _first_contact(states)
    rows = _health(states, "particle_pass_through")
    if rows and _particles(states):
        count = max(len(s.get("particle_q") or ()) for s in states)
        rest = max((v for n, _, v in rows if n < contact), default=0)
        total = max(v for _, _, v in rows)
        judged["particle_pass_through"] = measure["particle_pass_through"] = dict(rest=rest, total=total, particles=count)
        if rest > th.get("rest_pass_through_max", 0):
            bad.append(f"{rest} particle pass-throughs before the first robot contact")
        if total - rest > th.get("manipulation_pass_through_frac_max", .01) * count:
            bad.append(f"{total - rest} particle pass-throughs during manipulation ({count} particles)")
    rows = _health(states, "cloth_intersecting_triangles")
    if rows:
        rest = max((v for n, _, v in rows if n < contact), default=0)
        judged["cloth_intersecting_triangles"] = measure["cloth_intersecting_triangles"] = dict(
            rest=rest, peak=max(v for _, _, v in rows))
        if rest > th.get("rest_intersecting_triangles_max", 0):
            bad.append(f"{rest} intersecting cloth triangles before the first robot contact")
    rows = _health(states, "particle_penetration_m")
    if rows and _particles(states):
        n, step, peak = max(rows, key=lambda r: r[2] if math.isfinite(r[2]) else math.inf)
        judged["particle_penetration_m"] = measure["particle_penetration_m"] = dict(peak=peak, sample=n, step=step)
        if not peak <= th.get("particle_depth_max_m", .02):
            bad.append(f"particles {peak:.4f} m deep in a rigid body at sample {n} (step {step})")
    return _close("EFF-03", states, "bounds", judged, bad, measure,
                  {k: th.get(k) for k in ("rest_pass_through_max", "manipulation_pass_through_frac_max",
                                          "rest_intersecting_triangles_max", "particle_depth_max_m")})


def blowup(ctx, states):
    """EFF-04."""
    th = ctx.thresholds.get("EFF-04") or {}
    judged, bad, measure = _bounds(ctx, states, "EFF-04")
    if _particles(states):
        for key, limit, what in (("particle_max_speed", th.get("speed_max_mps", 10.), "m/s"),
                                 ("particle_max_edge_stretch", th.get("stretch_max", 5.), "stretch")):
            rows = _health(states, key)
            if not rows:
                continue
            n, step, peak = max(rows, key=lambda r: r[2] if math.isfinite(r[2]) else math.inf)
            judged[key] = measure[key] = dict(peak=peak, sample=n, step=step, limit=limit)
            if key == "particle_max_edge_stretch" and peak >= th.get("stretch_report", .5):
                measure[key]["reported"] = True
            if not peak <= limit:
                bad.append(f"{key} {peak:.3g} {what} > {limit} at sample {n} (step {step})")
    return _close("EFF-04", states, "bounds", judged, bad, measure,
                  {k: th.get(k) for k in ("speed_max_mps", "stretch_max", "stretch_report", "thermal_excess_j")})


def _series(states, window):
    """{entity: [(t_s, centroid, p95 speed)]} over the samples in `window` (indices): particle sets from particle_spans
    and every declared `rest` entity."""
    out = {}
    for n in window:
        state = states[n]
        t = state.get("time_s", (state.get("run_health") or {}).get("time_s"))
        q, qd = state.get("particle_q") or (), state.get("particle_qd") or ()
        for span in state.get("particle_spans") or ():
            a, b = int(span.get("start", 0)), int(span.get("end", 0))
            if b <= a or len(q) < b or len(qd) < b:
                continue
            speeds = np.linalg.norm(np.asarray(qd[a:b], dtype=float), axis=1)
            out.setdefault(span.get("name"), []).append(
                (t, np.asarray(q[a:b], dtype=float).mean(axis=0), float(np.percentile(speeds, 95))))
        for name, rows in (state.get("effect_health") or {}).items():
            for entity, row in ((rows or {}).get("rest") or {}).items():
                out.setdefault(f"{name}/{entity}", []).append(
                    (t, np.asarray(row.get("centroid_m"), dtype=float), float(row.get("p95_speed_mps"))))
    return out


def rest(ctx, states):
    """EFF-05."""
    settle, span, drift_max = (ctx.th("EFF-05", k) for k in ("settle_s", "drift_window_s", "drift_max_m"))
    contact = _first_contact(states)
    window = [n for n in range(contact) if (states[n].get("time_s") or 0) >= settle]
    series = _series(states, window)
    if not series:
        return _close("EFF-05", states, "rest", {}, [], {"rest_samples": len(window)}, None)
    judged, bad = {}, []
    for entity, rows in series.items():
        rows = [r for r in rows if r[0] is not None]
        if not rows or rows[-1][0] - rows[0][0] < span:
            judged[entity] = dict(window_s=(rows[-1][0] - rows[0][0]) if rows else 0., judged=False)
            continue
        end = next(r for r in rows if r[0] - rows[0][0] >= span)
        drift = float(np.linalg.norm(end[1] - rows[0][1]))
        decays = end[2] <= rows[0][2] + 1e-6
        judged[entity] = dict(drift_m=drift, p95_start_mps=rows[0][2], p95_end_mps=end[2], decays=decays, window_s=span)
        if not drift <= drift_max:
            bad.append(f"{entity} drifts {drift*1000:.1f} mm in {span} s at rest")
        elif not decays:
            bad.append(f"{entity} speeds up at rest (p95 {rows[0][2]:.4f} -> {end[2]:.4f} m/s)")
    measured = {k: v for k, v in judged.items() if v.get("judged", True)}
    if not measured:
        return [V("EFF-05", "scene", "n/a", LEVEL, measure={"entities": judged},
                  reason=f"the rest window before the first robot contact is shorter than {settle} + {span} s")]
    return _close("EFF-05", states, "rest", measured, bad, {"entities": judged},
                  {"settle_s": settle, "drift_window_s": span, "drift_max_m": drift_max})


def draw_support(ctx, states):
    """EFF-06a."""
    from ars.base.contracts.physics.effects import RENDERERS
    info, judged, bad, silent = _info(), {}, [], []
    for name in sorted(_active(states)):
        if not _holds_state(info.get(name)):
            continue
        support = dict(info[name].render_support)
        judged[name] = {r: support.get(r) for r in RENDERERS}
        bad += [f"{r} does not draw {name}: {support[r]}" for r in RENDERERS if isinstance(support.get(r), str)]
        if any(r not in support for r in RENDERERS):
            silent.append(name)
    if silent and not bad:
        return [V("EFF-06a", "scene", "unknown", LEVEL, measure={"effects": judged},
                  reason=f"not judged: effect {', '.join(silent)} does not declare render_support")]
    if not judged:
        return [V("EFF-06a", "scene", "n/a", LEVEL, reason="no active effect draws state of its own")]
    return [V("EFF-06a", "scene", "fail" if bad else "pass", LEVEL, measure={"effects": judged},
              reason="; ".join(bad[:4]) or None)]


def drawn(ctx, states):
    """EFF-06b (a hint)."""
    cells = ctx.th("EFF-06b", "shell_offset_max_cells")
    judged, bad = {}, []
    for n, step, name, rows in _declared(states, "drawn"):
        for entity, row in (rows or {}).items():
            key = f"{name}/{entity}"
            judged[key] = dict(row, sample=n)
            if row.get("pieces") is not None and row.get("physical_pieces") is not None \
                    and row["pieces"] != row["physical_pieces"] and key + ":pieces" not in judged:
                judged[key + ":pieces"] = True
                bad.append(f"{key} draws {row['pieces']} pieces of {row['physical_pieces']} at sample {n}")
            offset, cell = row.get("shell_offset_m"), row.get("cell_m")
            if offset is not None and cell and not offset <= cells * cell and key + ":offset" not in judged:
                judged[key + ":offset"] = True
                bad.append(f"{key} shell {offset*1000:.1f} mm off its particles at sample {n}")
    return _close("EFF-06b", states, "drawn", judged, bad, {"drawn": {k: v for k, v in judged.items() if ":" not in k}},
                  {"shell_offset_max_cells": cells})


def _meets(measured, key, required):
    value = measured.get(key)
    if value is None:
        return False
    if key.endswith("_min"):
        return value >= required
    if key.endswith("_max"):
        return value <= required
    return value == required


def transitions(ctx, states):
    """EFF-09."""
    seen, bad = {}, []
    for n, step, name, rows in _declared(states, "transitions"):
        for row in rows or ():
            key = (name, row.get("kind"), row.get("step"))
            if key in seen:
                continue
            required, measured = row.get("required") or {}, row.get("measured") or {}
            missed = sorted(k for k, v in required.items() if not _meets(measured, k, v))
            seen[key] = dict(effect=name, kind=row.get("kind"), step=row.get("step"), missed=missed)
            if missed:
                bad.append(f"{name} {row.get('kind')} at step {row.get('step')}: "
                           + ", ".join(f"{k} {measured.get(k)} (needs {required[k]})" for k in missed[:3]))
    return _close("EFF-09", states, "transitions", list(seen.values()), bad,
                  {"events": list(seen.values())[:20], "count": len(seen)}, {"violations_max": 0})


def realtime(ctx, states):
    """EFF-11 (a report)."""
    timed = [(s.get("time_s"), (s.get("usage") or {}).get("wall_s")) for s in states]
    timed = [(t, w) for t, w in timed if t is not None and w is not None]
    if len(timed) < 2 or timed[-1][1] <= timed[0][1]:
        return [V("EFF-11", "scene", "unknown", LEVEL, reason="the trial samples carry no wall time")]
    rtf = (timed[-1][0] - timed[0][0]) / (timed[-1][1] - timed[0][1])
    floor = (ctx.scene.get("particle_options") or {}).get("min_rtf")
    measure = {"rtf": rtf, "sim_s": timed[-1][0] - timed[0][0], "wall_s": timed[-1][1] - timed[0][1], "min_rtf": floor}
    ok = floor is None or rtf >= floor
    return [V("EFF-11", "scene", "pass" if ok else "fail", LEVEL, measure=measure, threshold={"min_rtf": floor},
              reason=None if ok else f"real-time factor {rtf:.3f} below the scene's min_rtf {floor}")]


CHECKS = {"EFF-02": ledgers, "EFF-03": containment, "EFF-04": blowup, "EFF-05": rest, "EFF-06a": draw_support,
          "EFF-06b": drawn, "EFF-09": transitions, "EFF-11": realtime}


def run(ctx, items, skipped_trial=None):
    """The EFF rows for `items` (the module's applicable rubric ids). Without a trial every EFF item is n/a."""
    from ars.agent_workflows_verified.checks.final import trial_states
    wanted = sorted(i for i in items if i.startswith("EFF-") and (i == "EFF-01" or i in CONTROL or i in CHECKS))
    if skipped_trial:
        return [V(i, "scene", "n/a", LEVEL, reason=skipped_trial) for i in wanted]
    loaded = []
    def states():
        if not loaded:
            loaded.append(trial_states(ctx))
        return loaded[0]
    rows = []
    if "EFF-01" in wanted:
        rows += guarded("EFF-01", "scene", LEVEL, lambda: finite_state(states()))
    for item in (i for i in wanted if i in CHECKS):
        rows += guarded(item, "scene", LEVEL, lambda item=item: CHECKS[item](ctx, states()) if states()
                        else [V(item, "scene", "unknown", LEVEL, reason="no trial samples")])
    for item in (i for i in wanted if i in CONTROL):
        rows += guarded(item, "scene", LEVEL, lambda item=item: _control(ctx, item, states))
    return rows


def _control(ctx, item, states):
    """EFF-07 / EFF-08 from the bound trial (<run>/inputs/task.json driver_trial)."""
    from ars.agent_workflows_verified.checks import control
    from ars.agent_workflows_verified.scene_tools.workspace import load_json
    run_dir = getattr(ctx, "run_dir", None)
    path = None if run_dir is None else run_dir / "inputs/task.json"
    data = load_json(path) if path is not None and path.is_file() else {}
    return control.rerun(ctx, data) if item == "EFF-08" else control.resume(ctx, data, states)
