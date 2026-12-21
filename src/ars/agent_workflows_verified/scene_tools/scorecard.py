"""scorecard: rubric item x target table from checker verdicts and user reviews, plus quality-vs-cost.

  main([--scene S], rubric)            write scorecard.json/.md/.html for HEAD and print the summary
  main([--scene S, --failing], rubric) print every fail cell, then warning/hint unknowns grouped by item and reason
  main([..., --id PHY-01,ROB-03], rubric)  print only these items' rows
  The agent's checks command calls it with its rubric; there is no command line of its own.

Rules: a missing verdict is unknown; n/a needs a reason; every item takes checker verdicts only (rubric v2: every item
has a checker). Levels: warning, hint, report (rubric/loader.py); nothing in the card blocks.
For eval tasks it also writes <task>/final/index.html, report.json and articulation-checks.json.
"""
import argparse
import html
import json
import os
import shutil
import sys
from pathlib import Path

from ars.agent_workflows_verified.checks.scope import scoped
from ars.agent_workflows_verified.scene_tools.workspace import ReconError, Workspace, dirty, dump_json, head, load_json, now_iso, tree_of

ORDER = {"fail": 0, "unknown": 1, "pass": 2, "n/a": 3}
LEVELS = ("measured", "observed", "inferred", "prior", "assumed")
# Rubric item levels (rubric/loader.py LEVELS): none blocks; a report item's numbers are never a failure.
RUBRIC_LEVELS = ("warning", "hint", "report")
# Optional fields of a rubric item (human2sim rubric records) that say how to repair a fail or unknown; short() prints them.
HINTS = ("fix", "doc", "knowledge")
LABEL = {"warning": "WARNING", "hint": "HINT", "report": "REPORT"}
NO_VERDICT = "no checker verdict for this commit"
BUDGET = 4000  # bytes of the short view
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")


def _worst(values):
    values = [v for v in values if v != "n/a"]
    if not values:
        return "n/a"
    return min(values, key=lambda v: ORDER[v])


def _targets(scope, objects):
    if scope == "scene":
        return ["scene"]
    if scope in ("revision", "run"):
        return ["revision"]
    return objects or ["(no object)"]


def _sidecars(ws, scene):
    out = {}
    names = {o["name"] for o in scene.get("objects", [])}
    for path in sorted((ws.root / "evidence").glob("*.json")):
        try:
            data = load_json(path)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("object") in names:
            out[data["object"]] = data
    return out


def _cost(ws, run_dir):
    events = ws.events()
    agents = [e for e in events if e["kind"] == "agent"]
    rec = [e for e in events if e["kind"] in ("script", "edit")]
    checks = 0.0
    for path in (run_dir / "verdicts").glob("*.json"):
        checks += float(load_json(path).get("elapsed_s") or 0.0)
    cost = {"agent_runs": len(agents), "rec_events": len(rec),
            "retries": sum(1 for e in rec if e.get("status") in ("failed", "rejected", "input_modified")),
            "commits": sum(1 for e in rec if e.get("commit")), "checker_compute_s": round(checks, 1)}
    if agents:
        last = agents[-1]
        cost.update({k: last.get("usage", {}).get(k) for k in TOKEN_FIELDS})
        cost.update(wall_time_s=last.get("wall_time_s"), agent_events=last.get("event_count"), turns=last.get("turns"),
                    runner=last.get("runner"), model=last.get("model"))
    else:
        cost.update({k: None for k in TOKEN_FIELDS}, wall_time_s=None, agent_events=None, turns=None,
                    note="no agent run recorded for this scene (unknown, not 0)")
    return cost


def build(ws, phase="all", rubric=None):
    """`rubric`: the calling agent's (items, not_applicable, thresholds; rubric.loader.ForChecks)."""
    if rubric is None:
        raise ReconError("the scorecard judges with the calling agent's rubric (driver.checks --profile <id>)")
    if dirty(ws.root):
        raise ReconError("the scorecard binds to a commit: commit or discard changes first")
    commit, tree = head(ws.root), tree_of(ws.root)
    items = rubric.items()
    profile = ws.config.get("profile", {"id": "video-task"})["id"]
    not_applicable = rubric.not_applicable(profile)
    run_dir = ws.run_dir(commit)
    scene = load_json(ws.scene_json)
    objects = [o["name"] for o in scene.get("objects", [])]
    verdicts, ignored, scopes, preconditions = [], [], [], []
    for path in sorted((run_dir / "verdicts").glob("*.json")):
        if path.name.endswith(".pre-trial.json") != (phase == "pre-trial"):
            continue
        data = load_json(path)
        if data.get("tree") != tree:
            ignored.append(str(path))
            continue
        verdicts += [{**v, "file": str(path)} for v in data["verdicts"]]
        scopes += [data["scope"]["out"]] if data.get("scope") else []
        preconditions += [{"module": data["module"], "problem": p, "file": str(path)} for p in data.get("preconditions", [])]
    # objects every checker run left outside the task-relevant set (checks/scope.py)
    out_of_scope = {k: v for k, v in scopes[0].items() if all(k in s for s in scopes)} if scopes else {}
    void = []  # user reviews no longer judge items (rubric v2: every item has a checker); listed as void
    for e in ws.events():
        if e["kind"] == "review" and e.get("status") == "ok":
            void.append({"seq": e["seq"], "id": e["id"], "why": "reviews do not judge rubric v2 items"})
    overlays = run_dir / "overlays" / "index.json"
    sidecars = _sidecars(ws, scene)
    cells = []
    for item in items:
        for target in _targets(item["scope"], objects):
            cell = {"id": item["id"], "level": item["level"], "impact": item["impact"], "chapter": item["chapter"],
                    "target": target, **{k: item[k] for k in HINTS if k in item}}
            na_reason = not_applicable.get(item["id"], item.get("na_reason"))
            if na_reason:
                cell.update(verdict="n/a", reason=na_reason)
            elif target in out_of_scope and scoped(item["id"]):
                cell.update(verdict="n/a", reason=out_of_scope[target])
            else:
                found = [v for v in verdicts if v["id"] == item["id"] and (v["target"] == target or v["target"].startswith(target + "/"))]
                if not found:
                    cell.update(verdict="unknown", reason=NO_VERDICT)
                else:
                    worst = _worst([v["verdict"] for v in found])
                    # a fail/unknown cell explains its first failing part; an n/a cell keeps the checker's n/a reason
                    keep = ("fail", "unknown") if worst != "n/a" else ("n/a",)
                    cell.update(verdict=worst, evidence=sorted({v["file"] for v in found}),
                                checker_level=sorted({v["level"] for v in found}),
                                reason=next((v.get("reason") or json.dumps(v.get("measure"))[:200] for v in found
                                             if v["verdict"] in keep and (v.get("reason") or worst != "n/a")), None),
                                parts=[{k: v.get(k) for k in ("target", "verdict", "measure", "threshold", "reason", "report")
                                       if k != "report" or v.get(k)} for v in found])
            cells.append(cell)
    # Parameter evidence levels and limitations from every object's sidecar (reported; the old DLV-03 cell is retired)
    counts = {k: 0 for k in LEVELS}
    limitations = []
    for name in objects:
        side = sidecars.get(name, {})
        for value in (side.get("params") or {}).values():
            if isinstance(value, dict) and value.get("level") in counts:
                counts[value["level"]] += 1
        limitations += [f"{name}: {x}" for x in side.get("limitations") or []]
    # PHY-02b robot rest-hold drift: measured per robot and device, never blocking
    for v in verdicts:
        if v["id"] == "PHY-02b" and isinstance(v.get("measure"), dict):
            limitations += [f"robot {robot}: rest-hold drift {row['max_displacement_mm']:.2f} mm / {row['max_rotation_deg']:.2f} deg "
                            f"on {v['measure'].get('device')} (PHY-02b, measured, not blocking)"
                            for robot, row in sorted((v["measure"].get("robot_drift") or {}).items())]
    # Measured numbers with no threshold (a verdict row's `report`, CAM-01 reprojection)
    limitations += [f"{v['id']} {v['target']}: {v['report']}" for v in verdicts if v.get("report")]
    task_relative = Path(os.path.relpath(run_dir / "inputs" / "task.json", ws.root)).as_posix()
    for cell in cells:
        cell["needs"] = NEEDS.get(cell["id"], "").replace("inputs/task.json", task_relative)
        if cell["target"] in objects:
            cell["needs"] = cell["needs"].replace("<object>", cell["target"])
    order = {i["id"]: n for n, i in enumerate(items)}
    cells.sort(key=lambda c: (order.get(c["id"], 999), c["target"]))
    if phase == "pre-trial":
        from ars.agent_workflows_verified.checks import pre_trial
        cells = [c for c in cells if c["id"] in pre_trial(profile)]
    summary = {lvl: {v: sum(1 for c in cells if c["level"] == lvl and c["verdict"] == v) for v in ORDER} for lvl in RUBRIC_LEVELS}
    from ars.agent_workflows_verified.checks.seal import level_fails
    summary["warnings"] = level_fails(rubric, verdicts, "warning")
    summary["hints"] = level_fails(rubric, verdicts, "hint")
    card = {"schema": "scene-recon.scorecard.v1", "generated_at": now_iso(), "scene_id": ws.config["scene_id"],
            "commit": commit, "tree": tree, "ars_candidate": ws.config["ars"]["candidate"],
            "profile": profile, "targets": objects, "out_of_scope": out_of_scope, "summary": summary,
            "preconditions": preconditions, "cells": cells, "evidence_levels": counts, "limitations": limitations,
            "ignored_verdict_files": ignored, "void_reviews": void, "overlays": str(overlays) if overlays.exists() else None,
            "cost": _cost(ws, run_dir),
            "notes": ["Model-level results (level=model) are not ARS-level results.",
                      "Tool success does not mean quality passed; unknown means not checked.",
                      "The frontend's view-only mode is not enforced until ARS provides a switch (dependency D8)."]}
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = "scorecard.pre-trial" if phase == "pre-trial" else "scorecard"
    dump_json(run_dir / (stem + ".json"), card)
    (run_dir / (stem + ".md")).write_bytes(markdown(card).encode("utf-8"))
    (run_dir / (stem + ".html")).write_bytes(page(card, run_dir, "overlays").encode("utf-8"))
    if phase == "all" and ws.config.get("eval_task"):
        deliver(ws, card, run_dir, rubric)
    return card, run_dir


def quality_cost_line(card):
    s, c = card["summary"]["warning"], card["cost"]
    h = card["summary"]["hint"]
    tok = "/".join("?" if c.get(k) is None else str(c[k]) for k in TOKEN_FIELDS)
    wall = "?" if c.get("wall_time_s") is None else f"{c['wall_time_s']:.0f}s"
    return (f"warning pass={s['pass']} fail={s['fail']} unknown={s['unknown']} n/a={s['n/a']}"
            f" | hint fail={h['fail']} unknown={h['unknown']} | agent tokens in/cached/out/reasoning={tok}"
            f" wall={wall} turns={c.get('turns') if c.get('turns') is not None else '?'} | retries={c['retries']} commits={c['commits']}"
            f" checker={c['checker_compute_s']}s")


def markdown(card):
    lines = [f"# Scorecard {card['scene_id']} @ {card['commit'][:12]}", "",
             f"tree `{card['tree']}` · ARS candidate `{card['ars_candidate']}`", "",
             "## Quality vs cost", "", quality_cost_line(card), "",
             "| Item | Level | Impact | Target | Verdict | Reason / measure |", "|---|---|---|---|---|---|"]
    if card.get("preconditions"):
        lines[-2:-2] = ["## Failed preconditions", "", *[f"- {p['problem']}" for p in card["preconditions"]], ""]
    if reported := card["summary"].get("warnings"):
        lines[-2:-2] = ["## Warnings (failed; the agent decides)", "", *[f"- {v['id']} {v['target']}: {v.get('reason') or v.get('measure')}" for v in reported], ""]
    for c in card["cells"]:
        reason = (c.get("reason") or "").replace("|", "/").replace("\n", " ")[:160]
        lines.append(f"| {c['id']} | {c['level']} | {c.get('impact', '')} | {c['target']} | **{c['verdict']}** | {reason} |")
    lines += ["", "## Evidence levels", "", json.dumps(card["evidence_levels"]), "", "## Limitations", ""]
    lines += [f"- {x}" for x in card["limitations"]] or ["- (none listed)"]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in card["notes"]]
    return "\n".join(lines) + "\n"


def page(card, run_dir, img_dir, header=""):
    esc = html.escape
    color = {"pass": "#1b7f3b", "fail": "#b3261e", "unknown": "#8a6d00", "n/a": "#666"}
    rows = "".join(f"<tr><td>{esc(c['id'])}</td><td>{c['level']}</td><td>{c.get('impact', '')}</td><td>{esc(c['target'])}</td>"
                   f"<td style='color:{color[c['verdict']]};font-weight:600'>{c['verdict']}</td><td>{esc(str(c.get('reason') or ''))[:220]}</td></tr>"
                   for c in card["cells"])
    views = ""
    if card.get("overlays") and Path(card["overlays"]).exists():
        index = load_json(card["overlays"])
        for v in index["views"]:
            meta = (f"frame_id {v['frame_id']} · source: {esc(index['source'])} · {v['resolution'][0]}×{v['resolution'][1]}"
                    f" (original {v['original_resolution'][0]}×{v['original_resolution'][1]}, {esc(v['derived_transform'])})"
                    f" · cameras.json {v['cameras_sha256'][:12]} · revision {card['commit'][:12]} · chosen by: {v['selected_by']}")
            views += (f"<figure><div class='pair'><img src='{img_dir}/{v['photo']}' alt='photo {v['frame_id']}'>"
                      f"<img src='{img_dir}/{v['overlay']}' alt='overlay {v['frame_id']}'></div><figcaption>{meta}</figcaption></figure>")
        views = (f"<h2>Same view compared (original | overlay)</h2><p>{esc(index['rule'])} Usable views: {index.get('qualifying_frames')}, "
                 f"not rendered: {index.get('not_rendered')}. Green: geometry edges of the model; red: scan points in the object area.</p>" + views)
    s = card["summary"]
    reported = "".join(f"<li>{esc(v['id'])} {esc(v['target'])}: {esc(str(v.get('reason') or v.get('measure')))}</li>"
                       for v in s.get("warnings", []))
    reported = f"<h2>Warnings (failed; the agent decides)</h2><ul>{reported}</ul>" if reported else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Scorecard {esc(card['scene_id'])}</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px;max-width:1400px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:3px 6px;text-align:left;vertical-align:top}}.pair{{display:flex;gap:6px}}
.pair img{{width:50%;height:auto}}figure{{margin:12px 0}}figcaption{{color:#444;font-size:12px}}.banner{{padding:8px;background:#fff3cd;border:1px solid #e0c36b}}</style>
{header}<h1>Scorecard {esc(card['scene_id'])} @ {card['commit'][:12]}</h1>
<p>tree {card['tree']} · ARS candidate {card['ars_candidate']}</p>
<p class="banner">warning: pass {s['warning']['pass']} · fail {s['warning']['fail']} · unknown {s['warning']['unknown']} · n/a {s['warning']['n/a']}; hint: fail {s['hint']['fail']} · unknown {s['hint']['unknown']}. No entry blocks.
An unchecked entry is unknown; a model-level result is not an ARS-level result; a tool that ran is not a quality pass.</p>
<p>Quality vs cost: {esc(quality_cost_line(card))}</p>
{reported}{views}<h2>Entries</h2><table><tr><th>Item</th><th>Level</th><th>Impact</th><th>Target</th><th>Verdict</th><th>Reason / measure</th></tr>{rows}</table>
</html>"""


def deliver(ws, card, run_dir, rubric):
    """Eval deliverables under <task>/final: index.html (A), report.json, articulation-checks.json."""
    task = Path(ws.config["eval_task"]["root"])
    final = task / "final"
    comp = final / "comparisons"
    comp.mkdir(parents=True, exist_ok=True)
    if card.get("overlays"):
        for v in load_json(card["overlays"])["views"]:
            for key in ("photo", "overlay"):
                shutil.copyfile(run_dir / "overlays" / v[key], comp / v[key])
    mj = run_dir / "details" / "mj.json"
    ars = run_dir / "details" / "ars.json"
    joints = []
    try:
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.checks.model import ObjectModel
        ctx = Context(str(ws.root), rubric)
        for obj in ctx.objects:
            om = ObjectModel(obj)
            for j in om.joints:
                target = f"{obj.name}/{j['name']}"
                results = {c["id"]: c["verdict"] for c in card["cells"] if c["target"] == obj.name}
                parts = {c["id"]: [p for p in c.get("parts", []) if p["target"] == target] for c in card["cells"] if c["target"] == obj.name}
                joints.append({"object": obj.name, "link": j["body"], "joint": j["name"], "type": "hinge" if j["type"] == 3 else "slide",
                               "axis_local": om.model.jnt_axis[j["id"]].tolist(), "range": j["range"],
                               "unit": "rad" if j["type"] == 3 else "m", "initial": j["closed"],
                               "interaction_via_ars": {"status": "unknown", "blocked_by": "D3: no ARS command sets or drives a passive joint"},
                               "model_level": {k: parts.get(k) for k in ("ART-06", "ART-07", "ART-08", "ART-08b", "ART-10a")},
                               "ars_level": {k: parts.get(k) for k in ("ART-10b", "ART-10c")}, "object_items": results})
    except Exception as exc:  # the delivery still states what is missing
        joints.append({"error": f"{type(exc).__name__}: {exc}"})
    dump_json(final / "articulation-checks.json", {"schema": "scene-recon.articulation-checks.v1", "commit": card["commit"],
                                                   "status": "INCOMPLETE: ARS interaction blocked (D3); joint checks are model-level plus one ARS rest run per joint",
                                                   "joints": joints, "details": [str(mj), str(ars)]})
    blend = final / "blender" / "scene.blend"
    blender_status = ({"status": "delivered, not reviewed", "path": str(blend),
                       "reason": "section 3.B is checked by a person; render.py export-blender prints what a reopened file contains"}
                      if blend.is_file() else
                      {"status": "not done", "reason": "no final/blender/scene.blend (render.py export-blender, then copy scene.blend there)"})
    report = {"schema": "scene-recon.eval-report.v1", "generated_at": now_iso(), "scene": ws.config["scene_id"],
              "status": "PARTIAL / not finished", "deliverables": {
                  "A_html": {"status": "done", "path": str(final / "index.html")},
                  "B_blender": blender_status,
                  "C_ars_interactive_articulation": {"status": "unknown", "reason": "blocked by D3: no public ARS command operates passive joints"}},
              "identity": {"commit": card["commit"], "tree": card["tree"],
                           "ars_candidate": card["ars_candidate"], "inputs_manifest_sha256": ws.config["inputs"]["manifest_sha256"],
                           "scene_root": str(ws.root)},
              "summary": card["summary"], "cost": card["cost"],
              "failures_and_unknowns": [{k: c.get(k) for k in ("id", "target", "verdict", "reason")} for c in card["cells"]
                                        if c["verdict"] in ("fail", "unknown") and c["level"] != "report"],
              "notes": card["notes"]}
    dump_json(final / "report.json", report)
    header = (f"<p class='banner'><b>Status: not finished / partly finished.</b> A (this page) is ready; B (Blender scene) " + ("<a href='blender/scene.blend'>is delivered</a>, not reviewed by a person; " if blend.is_file() else "is not finished; ") +
              f"C (interactive check of each articulation in ARS) is blocked by D3 and recorded as unknown. ARS scene: <a href='ars/scene.json'>ars/scene.json</a> · "
              f"<a href='report.json'>report.json</a> · <a href='articulation-checks.json'>articulation-checks.json</a></p>")
    (final / "index.html").write_bytes(page(card, run_dir, "comparisons", header).encode("utf-8"))


def failing(card, detail_path=None):
    """Show at most 25 bounded lines plus a real detail path; retain all cells in JSON. Labels by level: WARNING, HINT,
    REPORT (a report item's fail is a number, not a failure)."""
    def compact(value, limit):
        text = " ".join(str(value).split())
        return text if len(text) <= limit else text[:limit - 3] + "..."
    lines, unknown = [quality_cost_line(card)], {}
    shortened = False
    for c in card["cells"]:
        raw_reason = c.get("reason") or ""
        reason = compact(raw_reason, 110)
        shortened |= len(" ".join(raw_reason.split())) > 110
        target = compact(c["target"], 60)
        shortened |= len(" ".join(c["target"].split())) > 60
        if c["verdict"] == "fail":
            label = LABEL.get(c.get("level"), "WARNING")
            details = []
            for part in c.get("parts", []):
                measure = part.get("measure")
                issues = measure.get("issues", []) if isinstance(measure, dict) else []
                details += [f"{compact(part['target'], 40)}: {compact(i['field'], 90)}: {compact(i['reason'], 90)}" for i in issues]
                shortened |= any(len(" ".join(str(value).split())) > limit for i in issues
                                 for value, limit in ((part["target"], 40), (i["field"], 90), (i["reason"], 90)))
            if details:
                for detail in details[:6]:
                    lines.append(f"{label:7} {c['id']:7} {detail}")
                if len(details) > 6 or any(len(d) > 220 for d in details[:6]):
                    shortened = True
            else:
                lines.append(f"{label:7} {c['id']:7} {target}: {reason}")
        elif c["verdict"] == "unknown" and c["level"] in ("warning", "hint"):
            unknown.setdefault((c["id"], reason), []).append(target)
    for (item, reason), targets in unknown.items():
        shown = ", ".join(targets[:3]) + (f" +{len(targets) - 3} more" if len(targets) > 3 else "")
        lines.append(f"UNKNOWN {item:7} x{len(targets)} [{shown}]: {reason}")
    shortened |= len(lines) > 25
    shortened |= any(len(" ".join(line.split())) > 280 for line in lines[:25])
    lines = [compact(line, 280) for line in lines[:25]]
    if shortened:
        refs = [str(detail_path)] if detail_path is not None else [
            path for cell in card["cells"] for path in cell.get("evidence", [])]
        lines.append(f"  ... full diagnostics in {refs[0]}" if refs else
                     "  ... full diagnostics in scorecard cells (no file path supplied)")
    return "\n".join(lines)


NEEDS = {'ARS-01': 'scene.json:objects[].pack',
 'ARS-02': 'scene.json:objects',
 'ARS-03': 'scene.json:objects,robots',
 'ARS-04': '.recon/workspace.json:ars.src',
 'ART-01': '',
 'ART-03a': 'evidence/<object>.json:parts',
 'ART-04': 'evidence/<object>.json:parts',
 'ART-05a': 'evidence/<object>.json:parts',
 'ART-06': 'scene.json:objects',
 'ART-07': '.recon/workspace.json:inputs.scan;scene.json:objects',
 'ART-17': 'scene.json:objects',
 'ART-08': 'evidence/<object>.json:parts',
 'ART-10a': 'scene.json:objects[].pack',
 'ART-10b': 'scene.json:objects[].pack',
 'ART-11': 'evidence/<object>.json:params.*.{level,cue}',
 'ART-12': 'evidence/<object>.json:params.*.level',
 'ART-13': 'evidence/<object>.json:openings;evidence/video.json:comparisons,cameras,indexes,frames',
 'ART-14': 'evidence/<object>.json:openings;evidence/video.json:frames,indexes',
 'ART-15': 'scene.json:behavior;scene.json:objects[].pack',
 'ART-16': 'scene.json:behavior;scene.json:objects[].pack',
 'CAM-01': 'evidence/video.json:correspondences,cameras,camera_evidence,frames,indexes',
 'CAM-02': 'evidence/video.json:scale,frames,indexes',
 'CAM-03': 'scene.json:camera_rig;cameras/<id>.png',
 'COL-01': 'evidence/<object>.json:visual_only',
 'COL-02': 'scene.json:objects[].pack',
 'COL-05': 'scene.json:objects[].pack',
 'COL-06': 'evidence/<object>.json:parts',
 'EFF-10': 'scene.json:softs,fba_coupling;evidence/<soft>.json:params.young',
 'FRM-01': '.recon/workspace.json:inputs.scan;scene.json:ground_height',
 'FRM-03': 'scene.json:objects[].{name,pack}',
 'GEN-01': 'runs/<scene>/replay-<tree12>.json:status,final_tree',
 'GEN-02': 'evidence/<object>.json:params.*.level',
 'GEN-03a': 'evidence/<object>.json:params.*.{source,uncertainty,uncertainty_m,uncertainty_deg}',
 'GEN-04': '.recon/workspace.json:inputs.{manifest,manifest_sha256}',
 'GEN-05': '.recon/workspace.json:ground_truth',
 'GEN-06': '.recon/workspace.json:output_root;scene.json:objects',
 'GEO-03': '.recon/workspace.json:inputs.{scan,cameras};scene.json:objects',
 'GEO-04': 'evidence/<object>.json:support;scene.json:ground_height',
 'HUM-01': 'evidence/video.json:embodiment.human;scene.json:objects',
 'HUM-02': 'evidence/video.json:embodiment.{mapping,idle},frames;scene.json:robots',
 'HUM-03': 'evidence/video.json:embodiment.bases,frames;scene.json:robots,objects',
 'HUM-04': 'evidence/video.json:embodiment.outcome,frames,indexes;task.json:goal',
 'HUM-05': 'evidence/video.json:embodiment.cameras,frames;scene.json:camera_rig',
 'INV-01': '',
 'INV-04': '',
 'PHY-01': 'scene.json:objects,ground_height',
 'PHY-02a': 'scene.json:objects,robots,ground_height',
 'PHY-02b': 'scene.json:objects[].pack',
 'PHY-03': 'evidence/<object>.json:params.*.{level,material}',
 'PHY-04': 'scene.json:objects,robots;evidence/<object>.json:static_reason',
 'PHY-05': 'evidence/<object>.json:params.*.{level,material}',
 'PHY-07': 'evidence/<object>.json:deformation',
 'PHY-11': 'scene.json:objects,robots,ground_height',
 'ROB-01': 'inputs/task.json:robots.*.{prepare,ir};scene.json:robots[].pack',
 'ROB-02': 'inputs/task.json:robots.*.assembly',
 'ROB-03': 'inputs/task.json:robots.*.initial_contacts',
 'ROB-05': 'inputs/task.json:replay.report;report:base',
 'ROB-06': 'scene.json:camera_rig,robots;cameras/<id>.png',
 'TRC-01': 'inputs/task.json:plan;evidence/video.json:frames,indexes',
 'TRC-02': 'evidence/<object>.json:params;evidence/video.json:camera_evidence,scale,comparisons',
 'TRC-03': 'inputs/task.json:plan,hint_review.{plan_id,actor,flags}',
 'TSK-01': 'inputs/task.json:plan,driver_trial,rule_reasons;scene.json:rules,constraints',
 'TSK-06': 'inputs/task.json:replay.report;report:base',
 'TSK-03': 'inputs/task.json:plan,trials;scene.json:robots',
 'TSK-04': 'inputs/task.json:plan,robots.*.ir',
 'VIS-01': 'evidence/video.json:frames,indexes,comparisons,cameras',
 'VIS-04': 'evidence/look/<object>.json:materials,assign',
 'VIS-05': 'scene.json:objects[].pack',
 'VIS-07': 'scene.json:objects,robots'}


def needs(cell):
    return cell.get("needs", NEEDS.get(cell["id"], ""))


def _compact(value, limit=120):
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"), default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _measured(cell):
    """` measured=.. threshold=..` of a cell's first failing part, when it has them and the reason is not the measure."""
    part = next((p for p in cell.get("parts", []) if p.get("verdict") == cell["verdict"]), {})
    out = "" if part.get("measure") is None or not part.get("reason") else f" measured={_compact(part['measure'])}"
    return out + ("" if part.get("threshold") is None else f" threshold={_compact(part['threshold'], 80)}")


def short(card, detail_path="scorecard.json", phase="all", ids=None):
    """Counts, then one WARNING or HINT row per fail group (by the item's level) and one row per unknown group, then
    one REPORT row per fail group of report items (numbers, never counted as fails) and per measured part with no
    threshold (its `report`); none of them blocks (rubric v2). An item whose rubric
    record has `fix`/`doc` (HINTS) gets them on the next lines, once per item.
    At most BUDGET bytes."""
    from collections import Counter
    from ars.agent_workflows_verified.checks import pre_trial
    items = pre_trial(card.get("profile", "video-task"))
    cells = [c for c in card["cells"] if (phase == "all" or c["id"] in items) and (not ids or c["id"] in ids)]
    info = [c for c in cells if c.get("level") == "report"]  # numbers only: their fails are REPORT rows, not counted
    cells = [c for c in cells if c.get("level") != "report"]
    counts = Counter(c["verdict"] for c in cells)
    preconditions = card.get("preconditions", [])
    lines = [" ".join(f"{v}={counts[v]}" for v in ("pass", "fail", "unknown", "n/a"))
             + (f" report={sum(c['verdict'] == 'fail' for c in info)}" if info else "")
             + (f" precondition_fail={len(preconditions)}" if preconditions else "")]
    failures, unknowns, hints, notes = {}, {}, {}, {}
    for c in info:
        if c["verdict"] == "fail":
            reason = " ".join(str(c.get("reason") or "checker failure").split())
            if any(k in c for k in HINTS):
                hints.setdefault(c["id"], [f"  {k}: {c[k]}" for k in HINTS if k in c])
            notes.setdefault((c["id"], reason), dict(targets=[], measured=_measured(c)))["targets"].append(c["target"])
    for c in cells:
        reason = " ".join(str(c.get("reason") or "checker failure").split())
        hint = needs(c)
        # an unknown without a checker verdict (its module did not run) needs the module run, not the item's fix
        if (c["verdict"] == "fail" or c["verdict"] == "unknown" and c.get("reason") != NO_VERDICT) and any(k in c for k in HINTS):
            hints.setdefault(c["id"], [f"  {k}: {c[k]}" for k in HINTS if k in c])
        if c["verdict"] == "fail":
            failures.setdefault((c["id"], reason, hint), dict(targets=[], measured=_measured(c),
                                                              label=LABEL.get(c.get("level"), "WARNING")))["targets"].append(c["target"])
        elif c["verdict"] == "unknown":
            if "not set" in reason and "threshold" in reason:
                reason, hint = "threshold not set", ""
            elif c["id"] in ("TSK-01", "TSK-03") and reason in ("missing trials", "no trials evidence"):
                reason = "needs trial"
            elif reason.startswith("not judged: "):
                reason, hint = "not judged yet (checker ships later; not yours)", ""
            else:
                reason = reason[:100]
            group = unknowns.setdefault((reason, hint), dict(count=0, ids=[]))
            group["count"] += 1
            group["ids"] += [] if c["id"] in group["ids"] else [c["id"]]
    # A failed precondition (checks/task.py task_preconditions) stops the trial before any rubric item matters.
    rows = [([f"FAIL precondition {p['module']}: {' '.join(p['problem'].split())[:600]}"], None) for p in preconditions]
    for (item, reason, hint), group in failures.items():
        shown = ",".join(str(t)[:28] for t in group["targets"][:2])
        rows.append(([f"{group['label']} {item} x{len(group['targets'])} [{shown}]: {reason[:100]}{group['measured']}"
                      + (f" needs: {hint}" if hint else "")], [item]))
    fail_groups = len(rows)
    rows += [([f"UNKNOWN {reason}: {group['count']} [{','.join(group['ids'][:8])}]" + (f" needs: {hint}" if hint else "")],
              group["ids"]) for (reason, hint), group in unknowns.items()]
    rows += [([f"REPORT {item} x{len(group['targets'])} [{','.join(str(t)[:28] for t in group['targets'][:2])}]: "
               f"{reason[:100]}{group['measured']}"], [item]) for (item, reason), group in notes.items()]
    rows += [([f"REPORT {c['id']} [{str(p['target'])[:28]}]: {' '.join(str(p['report']).split())[:300]}"], None)
             for c in cells + info for p in c.get("parts", []) if p.get("report")]
    shown_hints = set()
    for row, ids in rows:  # each item's fix or documentation follows its first row
        for i in ids or ():
            if i in hints and i not in shown_hints:
                shown_hints.add(i)
                row += [f"  {i} {line.strip()}" if len(ids) > 1 else line for line in hints[i]]
    # Keep the detail reference and truncation counts inside the same byte budget.
    reference = f"full: {detail_path}"
    if len(reference.encode()) > 512:
        reference = f"full: {Path(detail_path).name} (run directory)"
    kept = 0
    for row, _ in rows:
        reserve = f"remaining fail groups={max(0, fail_groups-kept)} unknown groups={len(rows)-max(kept, fail_groups)}"
        if len(("\n".join(lines + row + [reserve, reference]) + "\n").encode()) > BUDGET:
            break
        lines += row
        kept += 1
    if kept < len(rows):
        lines.append(f"remaining fail groups={max(0, fail_groups-kept)} unknown groups={len(rows)-max(kept, fail_groups)}")
    lines.append(reference)
    return "\n".join(lines)


def main(argv=None, rubric=None):
    parser = argparse.ArgumentParser(prog="scorecard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--phase", choices=("all", "pre-trial"), default="all")
    parser.add_argument("--failing", action="store_true")
    parser.add_argument("--id", help="comma-separated rubric item ids")
    args = parser.parse_args(argv)
    try:
        card, run_dir = build(Workspace.find(args.scene), args.phase, rubric)
    except ReconError as exc:
        print(f"scorecard: {exc}", file=sys.stderr)
        sys.exit(2)
    if args.verbose:
        print(markdown(card))
    else:
        print(short(card, run_dir / ("scorecard.pre-trial.json" if args.phase == "pre-trial" else "scorecard.json"), args.phase,
                    [i for i in (args.id or "").split(",") if i]))

