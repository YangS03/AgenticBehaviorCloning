"""ARS-level checks through ARS subprocesses: ARS-01/02/03, PHY-02b, PHY-07, EFF-10, ART-10b/10c, VIS-05.

ARS-03 device lanes reuse their health records by physical identity. EFF-10 reads each soft body's evidence (its
Young's modulus against the material prior); finite state over the trial is EFF-01 (checks/effects.py).

ART-10b starts each joint at its open limit through a home keyframe in a temporary copy of the model with the
object's base fixed (ARS has no command that sets a passive joint, dependency D3) and measures the joint-coordinate
drift; the scene repository is never modified. One copy per object (a source root must be a Git checkout) holds a
keyframe per joint; the joints run concurrently, one `ars commands` process each (initial state, step-0 contacts, rest),
and each joint's rows are stored under the check output (`spots/<key>.json`) for later runs with the same inputs.
VIS-05 compiles the scene in ARS (CPU) with the appearance profile the front end loads and compares the material
of every shown shape with the scene_recon render material (ars.app.runtime.media.appearance_probe, run in ARS's Python).
"""
from ars.base.process.stability import coupled_scene
from ars.base.process.watched import watched_run
import json
import math
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ars.agent_workflows_verified.checks import reuse, scope
from ars.agent_workflows_verified.checks.coupled_rest import (_contacts_text, _drift, _frame, _holder_prefixes,  # noqa: F401
    _rest_device, _robot_prefixes, coupled_rest, creeping, held_rest, rest_drift)
from ars.agent_workflows_verified.checks.common import NO_JOINT, UNLIMITED_HINGE, V, Missing, checker_error, guarded, write_module
from ars.agent_workflows_verified.scene_tools.lib import _remove_tree, sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, dump_json, git, load_json, run_ars

LEVEL = "ars"
LOOKS_PROBE = "ars.app.runtime.media.appearance_probe"  # run with -m in the ARS candidate (PYTHONPATH=<ars src>)
# Scene keys an ART-10b spot scene leaves out: the other entities and what names them or a scene file. Its scene.json
# lies in the spot directory, so a path relative to the scene (robot packs under dependencies/, a behaviour sidecar,
# a cloth mesh) would not resolve there.
SPOT_OMITS = ("objects", "bodies", "robots", "model_robots", "cloths", "softs", "rods", "cuttables", "blades",
              "contaminated_surfaces", "fba", "fba_coupling", "host", "one_way", "self_contact", "constraints", "rules",
              "behavior", "camera_rig", "lighting", "surface_materials", "cloth_uipc", "initial_checkpoint")


# A device lane this host cannot run (no visible CUDA device) is an infra gap, not the scene's fault: its row is an
# unknown framework error (a diagnostic, never a trial refusal; checks/common.py framework_error), and a CUDA lane
# is not started at all when CUDA_VISIBLE_DEVICES hides every GPU.
NO_DEVICE = re.compile(r"no CUDA-capable device|Invalid device identifier: cuda|cloth_uipc needs a CUDA device|Scene start requires the (?:cpu|cuda) checkpoint backend")


def _lane(ws, args, device, base, **budget):
    """run_ars for one device lane: (ok, parsed, out, err, absent); `absent` says why this host lacks `device`."""
    if device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        why = f"framework: {device} is not available on this host (CUDA_VISIBLE_DEVICES hides every GPU)"
        return False, None, "", why, why
    ok, parsed, out, err = run_ars(ws, args, base, **budget)
    if err.startswith(("stalled:", "partial:")):
        return False, None, out, err, "framework: " + err
    found = None if ok else NO_DEVICE.search(f"{(parsed or {}).get('error') or ''} {err}")
    return ok, parsed, out, err, found and f"framework: {device} is not available on this host: {found.group(0)}"


def _unavailable(id, device, why, threshold=None):
    return dict(V(id, "scene", "unknown", LEVEL, measure={"device": device}, threshold=threshold, reason=why),
                framework_error=True)


def _deformation(ctx):
    """PHY-07: visibly deforming objects (or rigid thin-sheet film/seal surrogates) must not be rigid lids."""
    from ars.agent_workflows_verified.checks.film_lid import rigid_film_surrogate
    out = []
    for obj in ctx.objects:
        surrogate = rigid_film_surrogate(ctx, obj)
        if surrogate is not None:
            out.append(V("PHY-07", obj.name, "fail", LEVEL, measure=surrogate,
                         reason=f"thin sheet body {surrogate['body']!r} ({surrogate['min_mm']} mm) modelled as a rigid lid; "
                                "author adhered films with ars_scene_set_films (cloth_uipc.films), not rigid bodies or switchable welds"))
            continue
        record = (obj.sidecar or {}).get("deformation")
        if not isinstance(record, dict) or type(record.get("visible")) is not bool or not record.get("cue"):
            out.append(V("PHY-07", obj.name, "unknown", LEVEL, reason="sidecar deformation {visible, level, cue} not recorded"))
        else:
            out.append(V("PHY-07", obj.name, "fail" if record["visible"] else "pass", LEVEL, measure=record,
                         reason="visibly deforming object is modelled rigid; declare it in cloths (a sheet), cloth_uipc.films (adhered film) or softs (a volume)" if record["visible"] else None))
    return out


def _soft_material(ctx):
    """EFF-10: per soft body, `young` inside its material's prior (thresholds EFF-10.material_young_pa)."""
    softs = ctx.scene.get("softs") or []
    if not softs:
        return [V("EFF-10", "scene", "n/a", LEVEL, reason="no soft bodies")]
    priors, out = ctx.th("EFF-10", "material_young_pa"), []
    for soft in softs:
        name, target = soft["name"], "scene/" + soft["name"]
        path = ctx.ws.root / "evidence" / (name + ".json")
        try:
            doc = load_json(path) if path.is_file() else {}
            params = doc.get("params", {}) if isinstance(doc, dict) else None
            entry = (params.get("young") or {}) if isinstance(params, dict) else None
            if not isinstance(entry, dict):
                raise ValueError("params.young must be an object")
        except ValueError as exc:  # the scene's evidence file: a fail, not a checker error
            out.append(V("EFF-10", target, "fail", LEVEL, reason=f"evidence/{name}.json is invalid: {exc}"))
            continue
        material = str(entry.get("material", "")).lower()
        bounds = priors.get(material)
        measure = {"young_pa": soft["young"], "material": material or None}
        if bounds is None:
            out.append(V("EFF-10", target, "unknown", LEVEL, measure=measure,
                         reason=f"evidence/{name}.json params.young.material must be one of {sorted(priors)}"))
        else:
            good = bounds[0] <= soft["young"] <= bounds[1]
            out.append(V("EFF-10", target, "pass" if good else "fail", LEVEL, measure=measure, threshold=bounds,
                         reason=None if good else f"young {soft['young']} Pa outside the {material} prior {bounds}"))
    return out


def identity(ctx):
    """The ARS package versions (once per check run)."""
    if not hasattr(ctx, "_identity"):
        ctx._identity = _identity(ctx.ws)
    return ctx._identity


def _identity(ws):
    command, env = ws.ars_command()
    probe = ("import json,platform,importlib.metadata as m;"
             "print(json.dumps({'python':platform.python_version(),**{p:m.version(p) for p in ('newton','mujoco','mujoco-warp','warp-lang','numpy')}}))")
    try:
        result = watched_run([command[0], "-c", probe], env=env, stall_s=120, relay=True).check_stall()
        return json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:  # identity is evidence, not a gate
        return {"error": str(exc)}


def check_prepare(ctx, obj, details):
    """ARS-01 checks objects with the same passive semantics and source root as scene loading."""
    ok, parsed, out, err = run_ars(ctx.ws, ["robots", "prepare", str(obj.pack), "--source-root", str(obj.source_root),
                                         "--passive"], ctx.run_dir)
    details["runs"][f"prepare:{obj.name}"] = {"ok": ok, "result": parsed, "stderr_tail": err[-1500:]}
    return [V("ARS-01", obj.name, "pass" if ok else "fail", LEVEL, measure={"status": (parsed or {}).get("status")},
              reason=None if ok else ((parsed or {}).get("error") or err.strip()[-300:]))]


def target_devices(ctx):
    declared = ctx.scene.get("target_devices")
    if declared:
        return declared
    worker = getattr(getattr(ctx, 'world', None), 'device', None) or getattr(ctx, 'worker_device', None)
    devices = ctx.th("ARS-03", "devices")
    if worker in devices and "probe_s" in ctx.thresholds["ARS-03"]:
        return [worker]
    return devices


def counts(ctx):
    """ARS-03 rollout steps per device."""
    steps, devices = ctx.th("ARS-03", "steps"), target_devices(ctx)
    duration = ctx.thresholds["ARS-03"].get("probe_s")
    if duration is not None:
        count = max(1, min(steps, math.ceil(duration * ctx.scene.get("control_hz", 50))))
        settle_device = _rest_device(devices) if coupled_scene(ctx.scene) else None
        return {device: steps if device == settle_device else count for device in devices}
    legacy = ctx.th("ARS-03", "fba_steps") if ctx.scene.get("fba") is not None else {}
    return {device: legacy.get(device, steps) for device in devices}


def lanes(ctx):
    """(key, stored record or None) of the once-per-identity lanes. The key holds the scene's physical identity
    (ars.base.project.bundle.evidence_identity: camera, lighting, look and record edits keep it), the checker code, the
    workspace's ARS config, the ARS packages and the ARS-03/PHY-02 thresholds."""
    from ars.agent_workflows_verified.checks.common import physical_identity
    physical = physical_identity(ctx)  # each call: the module run that asks depends on it
    if not hasattr(ctx, "_lanes"):
        key = reuse._sha(reuse._canonical([physical, reuse.code_digest(ctx), ctx.ws.config["ars"], identity(ctx),
                                           counts(ctx), ctx.thresholds.get("ARS-03"), ctx.thresholds.get("PHY-02")]))
        path = _lanes_path(ctx, key)
        ctx._lanes = key, load_json(path) if path.is_file() else None
    return ctx._lanes


def _lanes_path(ctx, key):
    return ctx.run_dir.parent / "lanes" / f"{key}.json"


def _world_lane_of(world, device, steps):
    """The check world when its rollout is this lane (same device and steps; known before the job ends), else None."""
    return None if world is None or world.device != device or world.steps != steps else world


def _world_lane(world, device, steps):
    """`_lane` of the check world's rollout, when it is this lane (waits for a job still running)."""
    if _world_lane_of(world, device, steps) is None:
        return None
    if world.record["status"] == "PARTIAL":
        return False, world.record, "", world.error, "framework: " + world.error
    return world.ok, {**world.record, "artifact_path": str(world.out), "error": world.error}, "", "", None


def effect_devices(scene):
    """{effect: its declared devices (EffectInfo.devices)} of the effects the scene file configures: each registered
    effect whose config_field the scene sets (base.contracts.physics.effects.EFFECTS; the checks read the contract,
    they never build the scene)."""
    from ars.base.contracts.physics.effects import EFFECTS
    return {info.name: tuple(info.devices) for info in EFFECTS if info.config_field and scene.get(info.config_field)}


def declared_lanes(ctx, devices):
    """(the ARS-03 devices every configured effect of the scene declares it runs on, {device: why its lane is not
    run})."""
    declared = effect_devices(ctx.scene or {})
    kept, skipped = [], {}
    for device in devices:
        kind = "cuda" if str(device).startswith("cuda") else "cpu"
        lacking = sorted(name for name, runs_on in declared.items() if kind not in runs_on)
        if lacking:
            skipped[device] = (f"not run on {device}: effect {', '.join(lacking)} declares it runs only on "
                               f"{' and '.join(declared[lacking[0]])} (EffectInfo.devices)")
        else:
            kept.append(device)
    return kept, skipped


def _workers():
    """Concurrent ARS subprocesses of one module run: the CPUs this process may use, at most 8."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        cpus = os.cpu_count() or 1
    return max(2, min(8, cpus))


def run(ctx):
    """The ARS subprocesses of this module (the device lanes, ARS-01 prepares, ART-10b spots, the VIS-05 probe) are
    independent: they run concurrently, the lanes first, and their rows are written in the order of a serial run. A
    lane the editor worker's check world serves (ctx.world) is read when its rows are made, so a world job still
    running overlaps the subprocess lanes."""
    started = time.monotonic()
    ws, verdicts, details = ctx.ws, [], {"identity": identity(ctx), "candidate": ctx.ws.config["ars"]["candidate"], "runs": {}}
    base = ctx.run_dir
    cand = ws.config["ars"]["candidate"]
    fba = ctx.scene.get("fba") is not None
    eager = ["--eager"] if fba else []  # FBA refuses the control-step CUDA graph
    world = getattr(ctx, "world", None)
    try:
        steps_of = counts(ctx)
        devices = list(steps_of)
        missing = None
    except Missing as exc:
        devices, steps_of, missing = [], {}, exc
    devices, undeclared = declared_lanes(ctx, devices)
    steps_of = {device: steps for device, steps in steps_of.items() if device not in undeclared}
    key, stored = lanes(ctx) if devices else (None, None)
    hz = float(ctx.scene.get("control_hz", 50.0))
    keep = getattr(ctx, "pre_trial", None) or {"ART-10b", "VIS-05"}  # 0.12 pre-trial: only the profile's items
    out = (scope.of(ctx) or {}).get("out", {}) if "ART-10b" in keep else ()

    capture = coupled_scene(ctx.scene) and not ctx.scene.get('initial_checkpoint')
    start_device = _rest_device(devices)
    if capture and start_device:
        steps_of = {**steps_of, start_device: ctx.th('ARS-03', 'steps')}

    budget = {"wall_s": ctx.thresholds["ARS-03"]["wall_s"]} if devices and "wall_s" in ctx.thresholds["ARS-03"] else {}
    def subprocess_lane(device, steps):
        bake = ['--bake-start'] if capture and device == start_device else []
        return _lane(ws, ["run", str(ws.scene_json), "--device", device, "--steps", str(steps), "--candidate", cand, *eager, *bake],
                     device, base, **budget)

    def world_lane(device):
        if capture and device == start_device and not getattr(world, 'bake_start', False):
            return None
        return _world_lane_of(world, device, steps_of[device])

    def own(fn, *args):  # a task's details["runs"] rows, merged in serial order later
        rows = {"runs": {}}
        return fn(*args, rows), rows["runs"]

    # before the pool: a spot plan reads the stored joint rows untracked (reuse.untracked is not thread-local)
    plans = [_plan_rows(guarded("ART-10b", obj.name, LEVEL, lambda: _spot_plan(ctx, obj, hz)))
             for obj in ctx.objects if "ART-10b" in keep and obj.name not in out]
    with ThreadPoolExecutor(_workers(), thread_name_prefix="ars-check") as pool:
        rollouts = {device: pool.submit(subprocess_lane, device, steps_of[device]) for device in devices
                    if stored is None and world_lane(device) is None}
        prepares = [pool.submit(own, lambda obj, rows: guarded("ARS-01", obj.name, LEVEL, lambda: check_prepare(ctx, obj, rows)), obj)
                    for obj in ctx.objects]
        copies = [pool.submit(_spot_runs, ctx, plan, base, pool) if _pending(plan) else None for plan in plans]
        appearance = pool.submit(own, lambda rows: guarded("VIS-05", "scene", LEVEL, lambda: _appearance(ctx, base, rows))) \
            if "VIS-05" in keep else None

        for future in prepares:
            rows, runs = future.result()
            verdicts += rows
            details["runs"].update(runs)
        if missing is not None:
            verdicts.append(V("ARS-03", "scene", "unknown", LEVEL, reason=str(missing)))
        verdicts += [V("ARS-03", "scene", "n/a", LEVEL, measure={"device": device}, reason=why)
                     for device, why in undeclared.items()]
        store = {"rows": {}, "runs": {}}
        for device in devices:
            steps, name = steps_of[device], f"run{steps_of[device]}:{device}"
            if stored is not None:
                details["runs"][name] = dict(stored["runs"][device], reused_from=stored["commit"])
                verdicts.append(stored["rows"][device])
                continue
            lane = _world_lane(world_lane(device), device, steps)
            ok, parsed, _, err, absent = lane or rollouts[device].result()
            details["runs"][name] = {"ok": ok, "artifact": (parsed or {}).get("artifact_path"),
                                     "error": (parsed or {}).get("error") or err.strip()[-500:], **({"via": "worker"} if lane else {})}
            timing = {k: parsed[k] for k in ('startup_s', 'steps_completed', 'stepping_s', 'execution_reused', 'shared_kernel_cache',
                                              'shared_cache_hit', 'cached_modules', 'compiled_modules') if parsed and k in parsed}
            details["runs"][name].update(timing)
            if absent:
                verdicts.append(_unavailable("ARS-03", device, absent, threshold={"steps": steps, "device": device}))
                verdicts[-1]["measure"].update(timing)
                continue
            verdicts.append(V("ARS-03", f"scene", "pass" if ok else "fail", LEVEL, threshold={"steps": steps, "device": device},
                              measure={**timing, "device": device, "status": (parsed or {}).get("status"), "duration_s": steps / hz,
                                       "artifact": (parsed or {}).get("artifact_path")},
                              reason=None if ok else details["runs"][name]["error"]))
            store["rows"][device], store["runs"][device] = verdicts[-1], details["runs"][name]
        for obj in ctx.objects:
            device = 'cpu' if 'cpu' in steps_of else start_device
            imported = details["runs"].get(f"run{steps_of.get(device)}:{device}", {})
            from ars.agent_workflows_verified.checks.model import load_spec, FREE, HINGE, SLIDE
            m = load_spec(obj.entry).compile()
            types_ok = all(m.jnt_type[j] in (FREE, HINGE, SLIDE) for j in range(m.njnt))
            if not types_ok:
                verdicts.append(V("ARS-02", obj.name, "fail", LEVEL, reason="joint types other than hinge/slide/free"))
            elif imported.get("ok"):
                verdicts.append(V("ARS-02", obj.name, "pass", LEVEL, evidence=imported.get("artifact")))
            else:
                loss = "possible loss" in str(imported.get("error", ""))
                verdicts.append(V("ARS-02", obj.name, "fail" if loss else "unknown", LEVEL, reason=str(imported.get("error"))[:300]))

        from ars.agent_workflows_verified.checks.stability import verdict
        def stability_row():
            if not coupled_scene(ctx.scene):
                row = verdict(ctx, "PHY-02b", LEVEL)
                if row['verdict'] != 'n/a':
                    return [row]
            def keep_start(root):
                from ars.agent_workflows_verified.checks.stability import save_coupled_start
                manifest = root/'manifest.json'
                if manifest.exists() and (receipt := load_json(manifest).get('checkpoint')):
                    save_coupled_start(ctx, {}, receipt)
            return [coupled_rest(ctx, details["runs"], steps_of, subprocess_lane, on_rest=keep_start if capture else None)]

        verdicts += guarded("PHY-02b", "scene", LEVEL, stability_row)
        if stored is None and key is not None and set(store["rows"]) == set(devices) and not any(
                row.get("framework_error") for row in store["rows"].values()):
            with reuse.untracked():  # where the lanes were made (provenance in later runs' details), not an input
                commit = ctx.commit
            dump_json(_lanes_path(ctx, key), {**store, "commit": commit})
        details["lanes"] = {"key": key, "reused_from": stored and stored["commit"]}
        verdicts += guarded("PHY-07", "scene", LEVEL, lambda: _deformation(ctx))
        verdicts += guarded("EFF-10", "scene", LEVEL, lambda: _soft_material(ctx))

        for future in [*_spot_parts(plans, copies), *([appearance] if appearance else [])]:
            rows, runs = future.result()
            verdicts += rows
            details["runs"].update(runs)
    return write_module(ctx, "ars", verdicts, details, started), verdicts


def _same_material(a, b):
    """Equal ``looks.ars_effective`` results (texture files compared by content)."""
    from ars.agent_workflows_verified.scene_tools.rendering.looks import same_file
    close = lambda x, y: math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-5)  # ARS keeps shape colours in float32

    def same_texture(ta, tb):
        return (same_file(ta["path"], tb["path"]) and ta["projection"] == tb["projection"]
                and all(len(ta.get(k, ())) == len(tb.get(k, ())) and all(close(x, y) for x, y in zip(ta.get(k, ()), tb.get(k, ())))
                        for k in ("size", "offset"))
                and ta.get("transform") == tb.get("transform"))
    return (set(a["textures"]) == set(b["textures"]) and all(same_texture(a["textures"][s], b["textures"][s]) for s in a["textures"])
            and a["double_sided"] == b["double_sided"] and a["alpha_mode"] == b["alpha_mode"]
            and all(close(a[k], b[k]) for k in ("roughness", "metallic"))
            and all(close(x, y) for k in ("base_color", "emission") for x, y in zip(a[k], b[k])))


def _appearance(ctx, base, details):
    """VIS-05: the material ARS's Nyx viewport gives each shown shape equals the scene_recon render material."""
    from ars.agent_workflows_verified.scene_tools import render
    from ars.agent_workflows_verified.scene_tools.rendering import looks as looks_mod
    from ars.agent_workflows_verified.scene_tools.workspace import ReconError
    started = time.monotonic()
    try:
        profile_path, profile, expected, notes = render.ars_appearance(ctx.ws, Path(base) / "ars_appearance.json")
    except ReconError as exc:  # the scene's geometry or look files are invalid: the agent's to fix, not a checker error
        return [V("VIS-05", "scene", "fail", LEVEL, reason=f"scene appearance inputs are invalid: {exc}")]
    out = Path(base) / "ars_appearance_shapes.json"
    _, cache = ctx.ws.ars_roots(base)
    command, env = ctx.ws.ars_command()
    result = watched_run([command[0], "-B", "-m", LOOKS_PROBE, str(ctx.ws.scene_json), str(profile_path), str(cache), str(out)],
                            env=env, relay=True).check_stall()
    seconds = round(time.monotonic() - started, 1)
    details["runs"]["appearance"] = {"ok": result.returncode == 0, "profile": str(profile_path), "shapes": str(out),
                                     "seconds": seconds, "notes": notes, "stderr_tail": result.stderr[-1500:]}
    if result.returncode or not out.is_file():
        return [V("VIS-05", "scene", "unknown", LEVEL, evidence=str(profile_path),
                  reason=f"ARS appearance probe failed: {result.stderr.strip()[-300:]}")]
    shapes = load_json(out)["shapes"]
    want = {k.replace("-", "_"): (k, v) for k, v in expected.items()}
    mismatched, unpredicted, own_texture, seen = [], [], [], set()
    for label, row in shapes.items():
        key = label.replace("-", "_")
        if key not in want:
            unpredicted.append(label)
            continue
        seen.add(key)
        source = row["source_material"]  # the MJCF/MTL material, which the render draws too
        got = looks_mod.ars_effective(row["rule"], row["shape_color"], row["mesh"] if source else None)
        if not source and row.get("mesh") and looks_mod.ars_effective(row["rule"], row["shape_color"], row["mesh"]) != got:
            # ARS also shows the texture Newton loads with the mesh (an OBJ without one selected MTL material), which
            # scene_recon does not draw; reported, the material is compared without it.
            own_texture.append(label)
        if not _same_material(got, want[key][1]):
            mismatched.append({"label": label, "ars": got, "render": want[key][1], "rule": (row["rule"] or {}).get("shapes")})
    missing = [want[k][0] for k in want if k not in seen]
    measure = {"ars_shapes": len(shapes), "rules": len(profile["materials"]), "mismatched": len(mismatched),
               "missing_in_ars": len(missing), "not_predicted": len(unpredicted), "mesh_texture_in_ars": len(own_texture),
               "seconds": seconds, "examples": {"mismatched": mismatched[:5], "missing_in_ars": missing[:5],
                                                "not_predicted": unpredicted[:5], "mesh_texture_in_ars": own_texture[:5]}}
    if mismatched or missing:
        verdict = "fail"
        reason = f"{len(mismatched)} shape(s) get another material in ARS, {len(missing)} predicted shape(s) not shown by ARS"
    elif unpredicted:
        verdict, reason = "unknown", f"{len(unpredicted)} shape(s) shown by ARS are not shown by the scene_recon render"
    else:
        verdict, reason = "pass", None
    return [V("VIS-05", "scene", verdict, LEVEL, measure=measure, evidence=str(profile_path), reason=reason)]


def fix_base(root, model, qpos):
    """Fix the object's base in a spot copy: remove the free joints of its MJCF tree `root` (`model` compiled from it)
    so the object cannot fall, and return `qpos` without their coordinates. The copy's keyframes go too: their qpos
    holds the free coordinates."""
    from ars.agent_workflows_verified.checks.model import FREE
    free = [j for j in range(model.njnt) if model.jnt_type[j] == FREE]
    if not free:
        return qpos
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "freejoint" or child.tag == "joint" and child.get("type") == "free" or child.tag == "keyframe":
                parent.remove(child)
    keep = np.ones(model.nq, bool)
    for j in free:
        keep[model.jnt_qposadr[j]:model.jnt_qposadr[j] + 7] = False
    return np.asarray(qpos)[keep]


def joint_drift(initial, final, index, hinge):
    delta = abs(final['joint_q'][index] - initial['joint_q'][index])
    return float(np.degrees(delta)) if hinge else delta


def returning_joints(ctx, om):
    """Joint names of `om` with a declared spring or return: MJCF stiffness, or a behaviour drive or detent on it."""
    from ars.agent_workflows_verified.checks.mechanisms import sidecar
    behavior = sidecar(ctx)
    declared = {d.joint for d in behavior.drives} | {m.joint for m in behavior.mechanisms if m.type == "detent"}
    return {j["name"] for j in om.joints
            if om.model.jnt_stiffness[j["id"]] > 0 or f"{om.obj.name}/{j['name']}" in declared}


def _done(rows, runs=None):
    part = Future()
    part.set_result((rows, runs or {}))
    return part


def _plan_rows(plan):
    """A spot plan, or the rows of an object whose planning failed (guarded) as a plan of one done part."""
    return plan if isinstance(plan, dict) else {"parts": [_done(plan)]}


def _pending(plan):
    return [part for part in plan["parts"] if isinstance(part, dict)]


def _spot_parts(plans, copies):
    """The (rows, runs) futures of spot plans in serial order, a joint's job in place of its plan dict."""
    out = []
    for plan, copy in zip(plans, copies):
        jobs = iter(copy.result() if copy else ())
        out += [next(jobs) if isinstance(part, dict) else part for part in plan["parts"]]
    return out


def _spot_path(ctx, key):
    return ctx.run_dir.parent / "spots" / f"{key}.json"


def _spot_plan(ctx, obj, hz):
    """ART-10b/10c of one object: one spot per joint, the object alone in the scene's world settings, its base fixed,
    started at its open limit through a home keyframe. ART-10b judges the joint-coordinate drift; a joint with a declared
    spring or return reports it as ART-10c (information). Plan parts in serial order: done futures of (rows, details
    runs), from the store when a joint's cache key (everything its spot scene and verdict depend on) has rows there, and
    a dict per joint still to run (_spot_runs). Every key input is also in the module key (reuse.py), so the store is
    read untracked."""
    from ars.agent_workflows_verified.checks.model import HINGE, ObjectModel
    om = ObjectModel(obj)
    if not om.joints:
        return {"parts": [_done([V(i, obj.name, "n/a", LEVEL, reason=NO_JOINT) for i in ("ART-10b", "ART-10c")])]}
    secs, lim_m, lim_deg = ctx.th("ART-10", "rest_s"), ctx.th("ART-10", "slide_drift_max_m"), ctx.th("ART-10", "hinge_drift_max_deg")
    returning = returning_joints(ctx, om)
    steps = int(round(secs * hz))
    scene = {k: v for k, v in ctx.scene.items() if k not in SPOT_OMITS}
    with reuse.untracked():
        tree = git(ctx.ws.root, "rev-parse", f"HEAD:{obj.model_dir}", executable=ctx.ws.env().get("git"))
    parts = []
    for j in om.joints:
        target = f"{obj.name}/{j['name']}"
        item, other = ("ART-10c", "ART-10b") if j["name"] in returning else ("ART-10b", "ART-10c")
        rows = [V(other, target, "n/a", LEVEL, reason="declared spring or return: ART-10c" if other == "ART-10b" else
                  "no declared spring or return: ART-10b")]
        hinge = j["type"] == HINGE
        if j["open"] is None:
            parts.append(_done(rows + [V(item, target, "n/a", LEVEL, reason=UNLIMITED_HINGE) if hinge else
                                       V(item, target, "fail", LEVEL, reason="slide joint has no range")]))
            continue
        lim = lim_deg if hinge else lim_m
        key = reuse._sha(reuse._canonical([tree, obj.name, obj.manifest, obj.position, obj.quaternion, j["name"], float(j["open"]),
                                           item, scene, steps, secs, lim, ctx.ws.config["ars"], identity(ctx),
                                           reuse.code_digest(ctx)]))
        with reuse.untracked():
            path = _spot_path(ctx, key)
            stored = load_json(path) if path.is_file() else None
        if stored is not None:
            parts.append(_done(rows + stored["rows"], {f"spot:{target}": dict(stored["run"], stored=key)}))
            continue
        parts.append(dict(joint=j, target=target, item=item, rows=rows, key=key, hinge=hinge, lim=lim,
                          threshold={"rest_s": secs, "device": "cpu", ("hinge_drift_max_deg" if hinge else "slide_drift_max_m"): lim}))
    return {"obj": obj, "om": om, "steps": steps, "scene": scene, "parts": parts}


def _spot_runs(ctx, plan, base, pool):
    """Makes the object's spot copy once (one home keyframe per joint to run) and submits one job per joint; their futures
    in plan order."""
    obj, om, pending = plan["obj"], plan["om"], _pending(plan)
    try:
        work = base / "ars_spot" / obj.name
        if work.exists():
            _remove_tree(work)
        src = work / "source"
        shutil.copytree(ctx.ws.root / obj.model_dir, src / obj.model_dir)
        entry = src / obj.manifest["entry"]
        tree = ET.parse(entry)
        root = tree.getroot()
        homes = [fix_base(root, om.model, om.state("closed", {p["joint"]["name"]: p["joint"]["open"]})) for p in pending]
        frame = root.find("keyframe") if root.find("keyframe") is not None else ET.SubElement(root, "keyframe")
        for p, qpos in zip(pending, homes):
            ET.SubElement(frame, "key", name=f"recon_open_{p['joint']['name']}", qpos=" ".join(repr(float(x)) for x in qpos))
        tree.write(entry, encoding="utf-8", xml_declaration=False)
        executable = ctx.ws.env().get("git")
        git(src, "init", "-q", executable=executable)
        git(src, "config", "core.autocrlf", "false", executable=executable)
        git(src, "add", "-A", executable=executable)
        git(src, *AUTHOR, "commit", "-q", "-m", "spot check copy", executable=executable)
        for p in pending:
            folder = p["folder"] = work / p["joint"]["name"]
            pack = folder / "pack"
            pack.mkdir(parents=True)
            (pack / "semantics.json").write_bytes(json.dumps({"home": f"recon_open_{p['joint']['name']}"}).encode())
            manifest = {**obj.manifest, "semantics": "semantics.json", "semantics_sha256": sha256_file(pack / "semantics.json")}
            (pack / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode())
            spot = dict(plan["scene"], bodies=[], objects=[{
                "name": obj.name, "pack": str(pack / "manifest.json"), "pack_sha256": sha256_file(pack / "manifest.json"),
                "source_root": str(src), "position": obj.position, "quaternion": obj.quaternion}])
            (folder / "scene.json").write_bytes(json.dumps(spot, indent=2).encode())
    except Exception as exc:  # the copy failed: every joint still to run is unknown
        return [_done(p["rows"] + [V(p["item"], p["target"], "unknown", LEVEL, reason=checker_error(exc))]) for p in pending]
    return [pool.submit(_spot_job, ctx, plan, p) for p in pending]


def _spot_job(ctx, plan, p):
    runs = {}
    return p["rows"] + guarded(p["item"], p["target"], LEVEL, lambda: _rest(ctx, plan, p, runs)), runs


def _rest(ctx, plan, p, runs):
    """One joint's spot in one `ars commands` process: initial state, step-0 contacts, then the rest steps. Rows of a
    completed process are stored under the joint's key."""
    def command(rid, name, payload):
        return {"schema": "ars.command.v1", "request_id": rid, "generation": 0, "name": name, "payload": payload}
    j, folder, steps = p["joint"], p["folder"], plan["steps"]
    script = [command("initial", "snapshot", {}), command("contacts", "penetration", {}),
              command("joints", "articulation_info", {})]
    script += [command(f"rest-{n}", "step", {"count": min(10000, steps - n)}) for n in range(0, steps, 10000)]
    (folder / "spot.json").write_text(json.dumps(script))
    ok, parsed, _, err = run_ars(ctx.ws, ["commands", str(folder / "scene.json"), str(folder / "spot.json"), "--device", "cpu",
                                          "--eager", "--candidate", ctx.ws.config["ars"]["candidate"]], folder)
    artifact = Path((parsed or {}).get("artifact_path", ""))
    final = load_json(artifact / "state.json") if ok and (artifact / "state.json").is_file() else None
    run = runs[f"spot:{p['target']}"] = {"ok": ok, "artifact": (parsed or {}).get("artifact_path"), "error": None if ok else err[-500:]}
    if final is None:
        return [V(p["item"], p["target"], "fail", LEVEL,
                  reason=f"ars commands failed: {((parsed or {}).get('error') or err.strip())[-300:]}")]
    initial, contacts, info = (receipt["data"] for receipt in parsed["receipts"][:3])
    suffix = '/' + j['name'].replace('-', '_')
    index = next((joint['q_start'] for entity in info['entities'] for joint in entity['joints']
                  if joint['label'].endswith(suffix) and joint['q_count'] == 1), None)
    if index is None:
        out = [V(p["item"], p["target"], "unknown", LEVEL, reason=f"joint coordinate unavailable for {p['target']}")]
    else:
        value = joint_drift(initial, final, index, p["hinge"])
        bad = not np.isfinite(value) or value >= p["lim"]
        out = [V(p["item"], p["target"], "fail" if bad else "pass", LEVEL, threshold=p["threshold"],
                 measure={"drift": value, "unit": "deg" if p["hinge"] else "m", "start": "open limit (home keyframe)",
                          "metric": "joint coordinate (joint_q), base fixed"},
                 evidence=run["artifact"], reason=_contacts_text(contacts["rows"]) if bad else None)]
    path = _spot_path(ctx, p["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{j['name']}.tmp")
    dump_json(temporary, {"rows": out, "run": run})
    os.replace(temporary, path)
    return out
