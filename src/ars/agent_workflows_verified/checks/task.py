"""Privileged robot, rule, trial and plan checks for the calling agent's rubric.

<run_dir>/inputs/task.json names plan {store, plan_id}, robots keyed by instance, rule_reasons keyed by rule id and
hint_review. At the seal the driver adds driver_trial (seal.publish_trial): the binding of the successful trial and
hashed refs ({path, sha256}) of its editor records, task, outcome and samples. outcome is ars.episode-outcome.v1
{episode_id, state, reason, coord:{worker_session_id,generation,step}, usage}; samples are ars.samples.v1.
TSK-01 and TSK-03 read that trial and the plan selected for sealing; before the seal they are unknown.
"""
from ars.base.process.watched import PROGRESS_STALL_S
from ars.base.contracts.scene.repo import resolve_reference
import hashlib
import json
import math
from pathlib import Path
import time

from ars.agent_workflows_verified.checks import cameras, probes, reuse, robot_frames
from ars.agent_workflows_verified.checks.common import Missing, V, guarded, scene_current, write_module
from ars.agent_workflows_verified.checks.task_probe import PROBE, probe  # noqa: F401 - task.PROBE / task.probe are the probe's names
from ars.agent_workflows_verified.checks.video import evidence, file_ref, frame_index, nonempty, required
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.profiles import replays
from ars.agent_workflows_verified.scene_tools.workspace import load_json
from ars.base.records.samples import read_samples

OUTCOME_SCHEMA = "ars.episode-outcome.v1"
OUTCOME_FIELDS = ("episode_id", "state", "reason", "coord")
LEVELS = {"measured", "observed", "inferred", "prior", "assumed"}

def plan(ctx, data, parse_goals=False):
    ref = required(data, "plan")
    path = ctx.ws.root / required(ref, "store")
    if not path.exists():
        raise Missing(f"missing plan store {path}")
    value = probe(ctx, "plan", store=str(path), plan_id=required(ref, "plan_id"),
                  **({"parse_goals": True} if parse_goals else {}))
    if not value["shots_verified"]:
        raise ValueError("plan shot hash mismatch")
    return value["plan"]


def result(item, target, good, measure=None, level="ars", reason=None):
    return [V(item, target, "pass" if good else "fail", level, measure=measure, reason=reason)]


def robot_check(ctx, data, robot, item):
    name = robot["name"]
    target = "scene/" + name
    row = required(required(data, "robots"), name)
    if item == "ROB-01":
        pack = resolve_reference(ctx.ws.root, robot["pack"])
        if not pack.is_file():
            raise Missing(f"missing robot pack {pack}")
        prepared = load_json(file_ref(ctx, required(row, "prepare")))
        ir = probe(ctx, "robot", pack=str(pack), ir=str(file_ref(ctx, required(row, "ir"))))
        good = prepared["status"] == "PREPARED" and prepared["sha256"] == ir["sha256"] and ir["matches"]
        return result(item, target, good, {"ir_sha256": ir["sha256"], "frames": ir["frames"]})
    if item == "ROB-02":
        assembly = load_json(file_ref(ctx, required(row, "assembly")))
        # publish_robots computes the assembly from this scene pack at the same check run: no hash binds it.
        good = True
        for part in (("pack",) if "pack" in assembly else ("arm", "gripper", "mount")):
            source = required(assembly, part)
            if not source.get("local_id"):
                nonempty(source, "url")
                file_ref(ctx, source)
        reference = required(assembly, "reference")
        actual = required(assembly, "assembled")
        good &= required(reference, "joint_mapping") == required(actual, "joint_mapping")
        good &= robot_frames.transform_matches(required(reference, "mount_transform"), required(actual, "mount_transform"))
        left, right = required(reference, "tcp"), required(actual, "tcp")
        measure = {}
        if isinstance(left, dict) and isinstance(right, dict) and (left or right):
            prefix = assembly.get("tcp_prefix", "")
            if "tcp_prefix" not in assembly and assembly.get("cue", "").startswith("library entry "):
                prefix = "gripper__"  # Older library records also name the mount's child-local TCP.
            measure = probe(ctx, "tcp", ir=str(file_ref(ctx, required(row, "ir"))), reference=left, actual=right, prefix=prefix)
            good &= measure["tcp"]["matches"]
            if prefix:
                good &= measure["prepared_tcp"]["matches"]
        elif isinstance(left, list) and isinstance(right, list):
            good &= robot_frames.transform_matches(left, right)
        else:
            good &= left == right
        return result(item, target, good, measure)
    contact = load_json(file_ref(ctx, required(row, "initial_contacts")))
    if not scene_current(ctx, contact["scene_sha256"]):
        raise Missing("initial collision report belongs to another scene")
    if set(nonempty(contact, "robots")) != {r["name"] for r in ctx.scene["robots"]}:
        raise Missing("initial contacts do not cover all robots")
    required(contact, "exclusions")
    if required(contact, "complete") is not True:
        raise Missing("initial contact coverage incomplete")
    depths = required(contact, "penetration_m")
    if not depths:
        raise Missing("no initial penetration measurements")
    limit = ctx.th(item, "penetration_max_m")
    return result(item, target, all(math.isfinite(v) and 0 <= v <= limit for v in depths), {"depths": depths, "threshold": limit})


def rules_check(ctx, data):
    # No `rules` key is the canonical form of no rules: SceneConfig.to_dict drops an empty list.
    rules = ctx.scene.get("rules", [])
    if not rules:
        return result("RUL-01", "scene", True, {"rules": []}, "model", "scene declares no rules")
    reasons = required(data, "rule_reasons")
    constraints = {c["id"]: c for c in nonempty(ctx.scene, "constraints")}
    problems = []
    for rule in rules:
        when, then = required(rule, "when"), required(rule, "then")
        reason = nonempty(reasons, rule["id"])
        good = set(rule) == {"id", "when", "then"} and set(when) == {"joint", "gte"} and set(then) == {"release"}
        good &= isinstance(when.get("gte"), (int, float)) and math.isfinite(when["gte"])
        constraint = constraints.get(then.get("release"))
        good &= bool(constraint and constraint["joint"] == when.get("joint") and reason)
        if not good:
            problems.append(rule["id"])
    return result("RUL-01", "scene", not problems, {"rules": rules, "invalid": problems}, "model")


def finite(sample):
    fields = ("body_q", "body_qd", "joint_q", "joint_qd")
    nonempty(sample, "body_q")
    nonempty(sample, "joint_q")
    fields += tuple(k for k in ("particle_q", "particle_qd") if k in sample)
    return all(math.isfinite(v) for field in fields for row in required(sample, field)
               for v in (row if isinstance(row, list) else [row]))


def step_order(steps):
    """Plan step order, reported in the TSK-01 measure only: each step Goal is
    first met no later than the next one (the same sample counts) and the final step Goal holds at the final sample.
    Rows come from the goals probe, all met. Returns the violation, or None."""
    for before, after in zip(steps, steps[1:]):
        if before['first_met'] > after['first_met']:
            return f"step Goal {after['step_id']} first met before {before['step_id']}"
    if steps and not steps[-1]['holds_at_end']:
        return f"final step Goal {steps[-1]['step_id']} not holding at the final sample"
    return None


def completed_steps(steps):
    return [{'step_id': s['step_id'], 'coord': s['coord'], 'holds_at_end': s['holds_at_end']}
            for s in steps if s['first_met'] is not None]


def bound_trial(ctx, data):
    """The trial the driver bound and published at the seal (seal.publish_trial): its binding, task, outcome and
    samples file."""
    if "driver_trial" not in data:
        raise Missing("the driver publishes the bound trial at the seal")
    binding = data["driver_trial"]
    if binding is None:
        raise Missing("driver has no physical trial")
    return dict(binding=binding, task=load_json(file_ref(ctx, required(binding, "task"))),
                outcome=load_json(file_ref(ctx, required(binding, "outcome"))),
                samples=file_ref(ctx, required(binding, "samples")))


def key_pose_check(ctx, data, raw_plan):
    """TSK-03: each key pose of the plan selected for sealing against the bound trial's recorded states
    (world.robots.ik.key_poses): the matching recorded state of its tcp_obj (min error, against position_max_m and
    rotation_max_deg) and collision-free IK within tolerance there."""
    trial = bound_trial(ctx, data)
    run_id = trial["outcome"]["episode_id"]
    target = "scene/" + run_id
    robots = {r["name"]: r for r in nonempty(ctx.scene, "robots")}
    default = next(iter(robots)) if len(robots) == 1 else None
    poses = [(step["id"], i, pose) for step in raw_plan["steps"] for i, pose in enumerate(step["key_poses"])]
    covered = {pose.get("robot", default) for _, _, pose in poses}
    if covered != set(robots):
        raise Missing(f"key poses cover robots {sorted(map(str, covered))}; the scene has {sorted(robots)}")
    foreign = [f"{step} key_poses[{i}]" for step, i, pose in poses if pose["from_trial"] != run_id]
    if foreign:
        return result("TSK-03", target, False, {"poses": foreign},
                      reason=f"from_trial is not the bound trial {run_id}: {', '.join(foreign)}")
    rows = probe(ctx, "key_poses", stall_s=PROGRESS_STALL_S, samples=str(trial["samples"]), steps=raw_plan["steps"],
                 robots=[robots[name] for name in sorted(robots)], default_robot=default, scene_root=str(ctx.ws.root),
                 cache=str(ctx.ws.ars_roots(ctx.run_dir)[1]))
    measure = {"poses": rows,
               **{f"max_{part}_{key}": max(r[part][key] for r in rows)
                  for part in ("match", "ik") for key in ("position_error_m", "rotation_error_deg")}}
    unreached = [f"{r['step_id']} key_poses[{r['pose_index']}]" for r in rows
                 if not (r["ik"]["within_tolerance"] and r["ik"]["collision_free"])]
    if unreached:
        return result("TSK-03", target, False, measure,
                      reason="no self-collision-free IK within tolerance at the recorded state: " + ", ".join(unreached))
    try:
        limits = ctx.th("TSK-03", "position_max_m"), ctx.th("TSK-03", "rotation_max_deg")
    except Missing as exc:
        return [V("TSK-03", target, "unknown", "ars", measure=measure, reason=str(exc))]
    far = [f"{r['step_id']} key_poses[{r['pose_index']}]" for r in rows
           if r["match"]["position_error_m"] > limits[0] or r["match"]["rotation_error_deg"] > limits[1]]
    return result("TSK-03", target, not far, measure,
                  reason="tcp_obj matches no recorded state of the bound trial: " + ", ".join(far) if far else None)


def task_load_errors(ctx, data):
    """What the trial's episode load rejects in task.json, built as the driver builds it (pipeline.episode_task);
    one probe per check run."""
    if "task_load_errors" not in ctx.__dict__:
        ctx.task_load_errors = probe(ctx, "task", task=ctx.ws.env()["task"], scene=str(ctx.ws.scene_json),
            text=(data.get("text") or "").strip() or (Path(ctx.ws.config["inputs"]["root"]) / "task.md").read_text(encoding="utf-8").strip(),
            trial_budgets=ctx.ws.env()["trial_budgets"], plan_id=(data.get("plan") or {}).get("plan_id"),
            output=str(ctx.run_dir / "pre-trial-task.json"))["errors"]
    return ctx.task_load_errors


def goal_label_errors(ctx, sources):
    """Goal reference errors of each {where: goal} against the compiled scene, as the evaluator resolves them
    (base.tasks.definition Goal.check). Results are kept per check run, so callers share one compile."""
    cache = ctx.__dict__.setdefault("goal_label_errors", {})
    todo = {where: goal for where, goal in sources.items() if where not in cache}
    if todo:
        found = getattr(ctx, "world", None) and ctx.world.file("labels.json")  # read by the worker's check world
        labels = {"labels": load_json(found)} if found else {}
        cache.update(probe(ctx, "labels", stall_s=PROGRESS_STALL_S, scene=str(ctx.ws.scene_json),
                           cache=str(ctx.ws.ars_roots(ctx.run_dir)[1]), sources=todo, **labels)["errors"])
    return [error for where in sources for error in cache[where]]


def task_sources(ctx):
    task = ctx.ws.env().get("task")
    return {"task.json goal": required(load_json(task), "goal")} if task else {}


def task_preconditions(ctx, data):
    """Pre-trial, every profile with a trial: task.json must load as the episode task and its Goal references must
    resolve in the compiled scene. These are not rubric items; the scorecard lists them as FAIL precondition rows."""
    if not ctx.ws.env().get("task"):
        return []
    return task_load_errors(ctx, data) or goal_label_errors(ctx, task_sources(ctx))


def goal_widths(goal, path="goal"):
    """Widths in the Goal's native coordinates, keyed by leaf path, for every Goal form the evaluator accepts
    (base.tasks.definition GOAL_KINDS, in Goal.to_dict form): combinators recurse; relative_pose reports its two
    tolerances, surface_clean its remaining-fraction threshold (it holds at or below it), surface_polished its glossy
    fraction and gloss (it holds at or above the fraction), every other leaf the half
    width of its [lower, upper] interval."""
    if "of" in goal:
        return {key: value for i, child in enumerate(goal["of"])
                for key, value in goal_widths(child, f"{path}.of[{i}]").items()}
    kind = goal.get("kind")
    if kind == "button_sequence":
        return {path: dict(kind=kind, pressed=goal["pressed"], released=goal["released"])}
    if kind == "relative_pose":
        return {path: dict(position_m=goal["position_tolerance"], angle_rad=goal["angle_tolerance"])}
    if kind == "surface_clean":
        return {path: dict(kind=kind, threshold=goal["threshold"])}
    if kind == "python":  # a true/false condition: no width, its statement says what it checks
        return {path: dict(kind=kind, statement=goal["statement"])}
    if kind == "display_text":  # exact text: no width, the text is the target
        return {path: dict(kind=kind, text=goal["text"])}
    if kind == "surface_polished":
        return {path: dict(kind=kind, fraction=goal["fraction"], gloss=goal["gloss"])}
    if ("lower" in goal) != ("upper" in goal):
        key = "lower" if "lower" in goal else "upper"
        return {path: {"kind": kind, key: goal[key]}}
    if "lower" in goal and "upper" in goal:
        return {path: dict(kind=kind, half_width=(goal["upper"] - goal["lower"]) / 2)}
    raise ValueError(f"Goal widths: {path} is a {kind!r} leaf with none of lower/upper, threshold or pose tolerances "
                     f"(fields {sorted(goal)})")


def replay_check(ctx, data):
    replay = required(data, 'replay')
    task = load_json(file_ref(ctx, required(replay, 'task')))
    outcome = load_json(file_ref(ctx, required(replay, 'outcome')))
    if required(task, 'scene_sha256') != sha256_file(ctx.ws.scene_json):
        raise ValueError('replay belongs to another scene')
    if outcome.get('schema') != OUTCOME_SCHEMA:raise ValueError('invalid replay Outcome')
    for key in OUTCOME_FIELDS:required(outcome, key)
    return result('TSK-01', 'scene', outcome['state'] == 'succeeded',
                  dict(outcome=outcome, goal_widths=goal_widths(required(task, 'goal'))))


BASE_MODES = {"fixed", "track_pose", "dynamic"}


def base_check(ctx, data, item):
    """ROB-05/TSK-06 from the replay report's per-instance base rows (agent_workflows_verified/driver/replay.py)."""
    report = load_json(file_ref(ctx, required(required(data, "replay"), "report")))
    rows = {r["instance"]: r for r in required(report, "base")}
    if set(rows) != {r["name"] for r in nonempty(ctx.scene, "robots")}:
        raise Missing("replay base modes do not cover all robots")
    if item == "ROB-05":
        good = all(r["mode"] in BASE_MODES and (r["mode"] == "dynamic" or r["balance"] == "not validated") for r in rows.values())
        return result(item, "scene", good, {"base": [{k: r.get(k) for k in ("instance", "kind", "mode", "balance")} for r in rows.values()]})
    tracked = [r for r in rows.values() if r["mode"] == "track_pose"]
    if not tracked:
        return [V(item, "scene", "n/a", "ars", reason="no tracked base")]
    caps = ctx.th(item, "position_max_m"), ctx.th(item, "rotation_max_deg")
    good = all(r["position_error_max_m"] <= caps[0] and r["rotation_error_max_deg"] <= caps[1] for r in tracked)
    return result(item, "scene", good, {"base": [{k: v for k, v in r.items() if k != "stream"} for r in tracked]})


def driver_trial_check(ctx, data, raw_plan):
    binding = data['driver_trial']
    if binding is None:
        return result('TSK-01', 'scene', False, reason='driver has no physical trial')
    for name in ('task', 'outcome', 'samples'):
        ref = required(binding, name)
        if not (ctx.ws.root / required(ref, 'path')).is_file():
            return result('TSK-01', 'scene', False, reason='missing driver trial ' + name)
    task = load_json(file_ref(ctx, binding['task']))
    outcome = load_json(file_ref(ctx, binding['outcome']))
    if outcome.get('schema') != OUTCOME_SCHEMA:
        raise ValueError('invalid trial Outcome')
    for key in OUTCOME_FIELDS:required(outcome, key)
    if outcome['state'] != 'succeeded':
        return result('TSK-01', 'scene', False, reason='physical trial: ' + outcome['state'])
    # The scene itself is bound by its physical identity below (designated cameras may change after the trial).
    if (binding['commit'] != ctx.commit or task['scene_sha256'] != binding['scene_sha256']
            or task['plan_id'] != binding['plan_id']
            or binding['task']['sha256'] != binding['task_sha256']
            or binding['outcome']['sha256'] != binding['outcome_sha256']):
        return result('TSK-01', 'scene', False, reason='driver trial binding mismatch')
    if not probe(ctx, 'trial_identity_matches', scene=str(ctx.ws.scene_json), work=str(ctx.run_dir / 'driver-identity'),
                 expected=binding['physical_identity'], trial_commit=binding.get('trial_commit')):
        return result('TSK-01', 'scene', False, reason='trial physical identity mismatch')
    probe(ctx, 'trial_plan', store=str(ctx.ws.root / data['plan']['store']), plan_id=data['plan']['plan_id'],
          task=task, outcome=outcome, task_sha256=binding['task_sha256'],
          outcome_sha256=binding['outcome_sha256'], scene_sha256=binding['scene_sha256'])
    rules = rules_check(ctx, data)[0]
    if rules['verdict'] != 'pass':
        return result('TSK-01', 'scene', False, reason='invalid generic rules')
    samples_ref = dict(path=str(file_ref(ctx, binding['samples']).resolve()), sha256=binding['samples']['sha256'])
    samples = read_samples(samples_ref['path'])
    if not samples:
        raise Missing('no driver trial Goal samples')
    coord = outcome['coord']
    if any(any(s[k] != coord[k] for k in ('worker_session_id', 'generation')) for s in samples):
        return result('TSK-01', 'scene', False, reason='trial samples mix worker generations')
    steps = [s['step'] for s in samples]
    if steps != sorted(set(steps)) or steps[-1] > coord['step']:
        return result('TSK-01', 'scene', False, reason='trial sample coordinates invalid')
    evaluated = probe(ctx, 'goals', samples=samples_ref, trial=dict(budgets=task['budgets'], outcome_usage=outcome['usage']),
                      plan=raw_plan)
    steps = evaluated['steps']
    # The immutable terminal Outcome (at or after the last sample) witnesses an identical final step Goal unmet in
    # the samples: first met there, and holding at the end.
    if (all(s['first_met'] is not None for s in steps[:-1]) and steps[-1]['first_met'] is None
            and task['goal'] == raw_plan['steps'][-1]['done_when']):
        steps[-1].update(first_met=len(samples), coord=coord, holds_at_end=True)
    # TSK-01 is the agent's task Goal (the succeeded Outcome above) within budget with finite states;
    # the plan steps, their order and the final step holding at the end are information, not required.
    order = (step_order(steps) if all(s['first_met'] is not None for s in steps)
             else 'driver samples do not witness all step Goals')
    good = (evaluated['within_budget'] and all(finite(s) for s in samples)
            and 1 >= ctx.th('TSK-01', 'successful_trials_min'))
    return result('TSK-01', 'scene', good, dict(successful_trials=1, completed=completed_steps(steps), outcome=outcome,
                                                task_goal_widths=goal_widths(task["goal"]), step_order=order),
                  reason=None if good else 'trial state or budget violation')


def task_check(ctx, data, item):
    if replays(getattr(ctx.ws, "profile", None) or "video-task"):
        if item == 'TSK-01':return replay_check(ctx, data)
        raise Missing('replay has no plan')
    if item == 'TSK-01' and 'driver_trial' in data and data['driver_trial'] is None:
        return result(item, 'scene', False, reason='driver has no physical trial')
    raw_plan = plan(ctx, data)
    if item == "TSK-03":
        return key_pose_check(ctx, data, raw_plan)
    if 'driver_trial' not in data:
        raise Missing("the driver publishes the bound trial at the seal")
    widths = {path: width for step in raw_plan['steps']
              for path, width in goal_widths(step['done_when'], step['id'] + '.done_when').items()}
    rows = driver_trial_check(ctx, data, raw_plan)
    for row in rows:
        row['measure'] = {**(row['measure'] or {}), 'goal_widths': widths}
    return rows


def feasibility_check(ctx, data, phase="all"):
    """Check declared per-step envelopes; this is not a trajectory/dynamics proof."""
    if phase == "pre-trial" and ctx.ws.env().get("task"):
        required(required(data, "plan"), "plan_id")
        errors = task_load_errors(ctx, data)
        if errors:
            return result("TSK-04", "scene", False, reason=errors[0])
    raw = plan(ctx, data, parse_goals=phase == "pre-trial")
    if phase == "pre-trial":
        # Goal references resolve against the compiled scene's labels before the trial, as the evaluator resolves
        # them; the task.json Goal shares this compile with the preconditions.
        errors = goal_label_errors(ctx, {**task_sources(ctx),
                                         **{f"plan step {step['id']} done_when": step["done_when"] for step in raw["steps"]}})
        if errors:
            return result("TSK-04", "scene", False, {"goal_labels": errors}, reason=errors[0])
    models = {}
    for robot in nonempty(ctx.scene, "robots"):
        row = required(required(data, "robots"), robot["name"])
        models[robot["name"]] = probe(ctx, "robot", pack=str(resolve_reference(ctx.ws.root, robot["pack"])),
            ir=str(file_ref(ctx, required(row, "ir"))))
    verdicts = []
    for step in raw["steps"]:
        def check_step():
            ref = required(required(step, "evidence"), "feasibility")
            report = load_json(file_ref(ctx, ref))
            if not scene_current(ctx, report.get("scene_sha256")) or report.get("step_id") != step["id"]:
                raise Missing("feasibility evidence belongs to another scene or step")
            content = {**step, "evidence": {k: v for k, v in step["evidence"].items() if k != "feasibility"}}
            digest = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
                                              ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            if report.get("step_sha256") != digest:
                raise Missing("feasibility evidence belongs to another step revision")
            covered = required(report, "coverage")
            if required(covered, "actions_complete") is not True or required(covered, "key_pose_indices") != list(range(len(step["key_poses"]))):
                raise Missing("feasibility coverage incomplete")
            robots = nonempty(report, "robots")
            expected = {p.get("robot") for p in step["key_poses"]}
            if None in expected and len(models) == 1:
                expected = set(models)
            if not expected <= robots.keys() or not robots.keys() <= models.keys():
                raise Missing("feasibility robot coverage does not match plan/model")
            # Validate identities before accepting any report-derived failure.
            for name, envelope in robots.items():
                model = models[name]
                if not model["matches"] or required(envelope, "model_sha256") != model["sha256"]:
                    raise Missing("feasibility model identity mismatch")
            problems, unresolved = [], []
            def collect(fn):
                rows = guarded("TSK-04", "scene/" + step["id"], "model", lambda: (fn(), [])[1])
                unresolved.extend(row["reason"] for row in rows)
            for name, envelope in robots.items():
                model = models[name]
                for field, limited, bounds in (("joints", "limited", "range"), ("actuators", "ctrllimited", "ctrlrange")):
                    def check_field():
                        rows = {r["name"]: r for r in model[field]}
                        values = required(envelope, field)
                        if set(values) != set(rows):
                            unresolved.append("feasibility envelope must cover model " + field)
                        for key in rows.keys() & values.keys():
                            row = rows[key]
                            def check_coordinate():
                                if field == "joints" and row["type"] not in (2, 3):
                                    raise Missing("non-scalar joint envelope unsupported")
                                interval = values[key]
                                if len(interval) != 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in interval):
                                    raise Missing("invalid feasibility envelope")
                                lo, hi = interval
                                if lo > hi:
                                    raise Missing("reversed feasibility envelope")
                                if row[limited] and not row[bounds][0] <= lo <= hi <= row[bounds][1]:
                                    problems.append(name + "/" + key)
                            collect(check_coordinate)
                    collect(check_field)
            envelope_status = "fail" if problems else "unknown" if unresolved else "pass"
            def check_conditions():
                conditions = nonempty(report, "conditions")
                kinds = set()
                for condition in conditions:
                    def check_condition():
                        kinds.add(required(condition, "kind"))
                        nonempty(condition, "reason")
                        file_ref(ctx, required(condition, "evidence"))
                        status = required(condition, "status")
                        if status == "fail":
                            problems.append(condition["reason"])
                        else:
                            unresolved.append("condition " + str(status) + ": no supported content checker; " + condition["reason"])
                    collect(check_condition)
                if kinds != {"execution", "precondition"}:
                    unresolved.append("execution constraints and preconditions must be accounted for")
            if phase == "all":
                collect(check_conditions)
            else:
                unresolved.append("condition declarations deferred until after trial")
            status = "fail" if problems else "unknown" if unresolved else "pass"
            return [V("TSK-04", "scene/" + step["id"], status, "model",
                measure={"exceeded_or_failed": problems, "unresolved": unresolved,
                         "static_envelope_consistency": envelope_status,
                         "condition_declarations": report.get("conditions"),
                         "scope": "declared envelopes vs bound IR only; source measurements, action coverage and condition semantics unverified"},
                evidence=ref)]
        verdicts += guarded("TSK-04", "scene/" + step["id"], "model", check_step)
    return verdicts


def trace_check(ctx, data, item):
    try:
        return _trace_check(ctx, data, item)
    except KeyError as exc:
        raise Missing(f"{item}: missing field {exc.args[0]}") from exc


def _trace_check(ctx, data, item):
    raw = plan(ctx, data)
    if item == "TRC-03":
        if not any(s.get("student_hint") for s in raw["steps"]):
            return [V(item, "revision", "n/a", "model", reason="plan has no student_hint")]
        review = required(data, "hint_review")
        good = review["plan_id"] == data["plan"]["plan_id"] and review["actor"] == "recon"
        flags = required(review, "flags")
        return result(item, "revision", good, {"flags": flags}, "model", "semantic flags are informational")
    video = evidence(ctx, "video")
    index = frame_index(ctx, video)
    if item == "TRC-01":
        objects = {o.name for o in ctx.objects}
        issues = []
        for step in raw["steps"]:
            at = f"step {step.get('id')}"
            for frame in nonempty(step, "keyframes"):
                match = index.get((frame["frame"], frame["sha256"]))
                if not (match and match["t_s"] == frame["t_s"] and match["video_sha256"] == raw["video"]["sha256"]):
                    issues.append(f"{at}: keyframe {frame['frame']} (sha256, t_s) does not resolve to the input video index")
            shots = {s["camera"] for s in nonempty(step, "sim_shots")}
            frames = {f["camera"] for f in step["keyframes"]}
            if shots != frames:
                issues.append(f"{at}: sim_shots cameras {sorted(map(str, shots))} differ from keyframe cameras {sorted(map(str, frames))}")
            for pose in nonempty(step, "key_poses"):
                if pose["frame"].split("/")[0] not in objects:
                    issues.append(f"{at}: key pose frame {pose['frame']!r} is not a scene object")
            nonempty(step, "done_when")
        return result(item, "revision", not issues, {"issues": issues} if issues else None, "model", issues[0] if issues else None)
    reuse.event_ids(ctx)  # the trajectory is read here, as before
    hashes = {sha for _, sha in index}

    def recorded(source):  # a frame hash or a trajectory event id
        return source in hashes or (isinstance(source, str) and reuse.event(ctx, source))
    issues = []
    def get(row, field, path, non_empty=False):
        try:
            return (nonempty if non_empty else required)(row, field)
        except (Missing, KeyError, TypeError, AttributeError) as exc:
            raise Missing(f"{path}.{field}: {exc}") from exc

    def tagged(row, path, inferred=False):
        level = get(row, "level", path)
        if level not in LEVELS:
            issues.append({"field": path + ".level", "reason": "expected measured, observed, inferred, prior or assumed"})
        elif not (recorded(row.get("source")) or bool(row.get("cue"))):
            issues.append({"field": path + ".source", "reason": "source is not a recorded event/frame hash and cue is empty"})
        if inferred and level != "inferred":
            issues.append({"field": path + ".level", "reason": "must be inferred"})

    for i, step in enumerate(raw["steps"]):
        path = f"plan.steps[{i}] (step {step.get('id', i)})"
        ev = get(step, "evidence", path, True)
        for field in ("done_when", "key_poses", "sim_shots"):
            tagged(get(ev, field, path + ".evidence"), path + ".evidence." + field)
    for obj in ctx.objects:
        path = f"object {obj.name}.params"
        for name, row in get(obj.sidecar or {}, "params", f"object {obj.name}", True).items():
            tagged(row, f"{path}[{name!r}]")
    tagged(get(video, "camera_evidence", "video"), "video.camera_evidence", True)
    for i, row in enumerate(get(video, "scale", "video", True)):
        tagged(row, f"video.scale[{i}]", True)
    for i, row in enumerate(get(video, "comparisons", "video", True)):
        path = f"video.comparisons[{i}]"
        tagged(get(row, "mask", path), path + ".mask", True)
    reason = None if not issues else f"{issues[0]['field']}: {issues[0]['reason']}"
    return result(item, "revision", not issues, {"issues": issues}, "model", reason)



def _trial_skipped(ctx):
    try:
        data = evidence(ctx, "task")
    except Missing:
        return None
    return (data.get("stage_skipped") or {}).get("trial")


def run(ctx, phase="all"):
    started = time.monotonic()
    verdicts = []
    skipped_trial = _trial_skipped(ctx) if phase == "all" else None
    def check(item, target, fn):
        return guarded(item, target, "model" if item.startswith(("TRC", "RUL")) else "ars",
                       lambda: fn(evidence(ctx, "task")))
    for item in ("ROB-01", "ROB-02", "ROB-03"):
        robots = ctx.scene.get("robots", [])
        if not robots:
            verdicts.append(V(item, "scene", "unknown", "ars", reason="no robot instances"))
        for robot in robots:
            verdicts += check(item, "scene/" + robot["name"], lambda data, robot=robot, item=item: robot_check(ctx, data, robot, item))
    measured = None
    try:
        found, measured = cameras.run(ctx)
    except Missing as exc:
        found = [V(item, "scene", "unknown", "ars", reason=str(exc)) for item in ("ROB-06", "CAM-03")]
    except Exception as exc:  # a checker crash is not a pass
        found = [V(item, "scene", "unknown", "ars", reason=f"checker error: {type(exc).__name__}: {exc}")
                 for item in ("ROB-06", "CAM-03")]
    verdicts += found
    if phase == "all":
        verdicts += check("RUL-01", "scene", lambda data: rules_check(ctx, data))
    for item in (("TSK-01", "TSK-03") if phase == "all" else ()):
        if skipped_trial:
            verdicts.append(V(item, "scene", "n/a", "ars", reason=skipped_trial))
        else:
            verdicts += check(item, "scene", lambda data, item=item: task_check(ctx, data, item))
    if phase == "all":  # RBS at the seal, synchronously (rubric v2 decision 4); n/a without a trial
        rbs = ({item["id"] for item in ctx.items if item["id"].startswith("RBS-")}
               - set(ctx.rubric.not_applicable(ctx.ws.profile)))
        if skipped_trial:
            verdicts += [V(i, "scene", "n/a", "ars", reason=skipped_trial) for i in sorted(rbs) if i != "RBS-05b"]
            verdicts += probes.run(ctx, rbs & {"RBS-05b"}, lambda: evidence(ctx, "task"))
        else:
            verdicts += probes.run(ctx, rbs, lambda: evidence(ctx, "task"))
    verdicts += check("TSK-04", "scene", lambda data: feasibility_check(ctx, data, "pre-trial" if skipped_trial else phase))
    if phase == "all" and replays(getattr(ctx.ws, "profile", None) or "video-task"):
        for item in ("ROB-05", "TSK-06"):
            verdicts += check(item, "scene", lambda data, item=item: base_check(ctx, data, item))
    for item in (("TRC-01", "TRC-02", "TRC-03") if phase == "all" else ()):
        verdicts += check(item, "revision", lambda data, item=item: trace_check(ctx, data, item))
    preconditions = None
    if phase == "pre-trial":
        try:
            data = evidence(ctx, "task")
        except Missing:
            data = {}
        try:
            preconditions = task_preconditions(ctx, data)
        except Exception as exc:  # a crashed probe is a failed precondition, not a pass
            preconditions = [f"task.json precondition check crashed: {type(exc).__name__}: {exc}"]
    details = {"evidence": str(ctx.run_dir / "inputs" / "task.json"), "outcome_fields": OUTCOME_FIELDS,
               "rules": [v for v in verdicts if v["id"].startswith("RUL")],
               "note": "rules also gate TSK-01.", **({"cameras": measured} if measured else {})}
    return write_module(ctx, "task", verdicts, details, started, preconditions=preconditions), verdicts
