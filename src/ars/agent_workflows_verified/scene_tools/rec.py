"""rec: scene revisions as Git commits plus a replayable trajectory.

  rec init    create a scene repository (ARS-loadable from its first commit) and pin inputs and env
  rec script  run a Python script in the scene, commit any change, record it
  rec edit    commit hand edits as a recorded patch
              (both then render the changed objects' modelling frames and print their scan deviation; --no-check skips)
  rec note    record a note; rec review records a user verdict bound to the current tree
  rec replay  rebuild the scene in a new workspace and compare tree hashes step by step
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.base.contracts.scene.repo import git_command
from ars.base.contracts.scene.repo import resolve_reference
from ars.agent_workflows_verified.scene_tools.workspace import (AUTHOR, PACKAGE_DIR, RECON_DIR, SCHEMA, SCHEMA_V1, TAIPEI, ReconError,
                                                         Workspace, checked_root, dirty, dump_json, git, head, load_json,
                                                         now_iso, run_ars, source_checkout, tree_of)

ANCHOR = "scene_anchor"


def _inside(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _input_stats(root):
    """Cheap change detector for the read-only inputs: (size, mtime_ns) of every file."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): (s.st_size, s.st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file() for s in [p.stat()]}


def _initial_scene(ground):
    # ARS rejects a scene without entities, and statics need a body; a 2 cm box on the
    # ground keeps revision 0 loadable until the first object is added. The implicit ground
    # plane stays on (SceneConfig default) so nothing falls forever; ars_scene_set_ground
    # turns it off only with a reason.
    return {"schema_version": 1, "solver": "mujoco", "control_hz": 100, "substeps": 2,
            "solver_iterations": 50, "contact_gap": 0, "ground_height": ground,
            "bodies": [{"name": ANCHOR, "position": [0.0, 0.0, ground + 0.01], "half_extents": [0.01, 0.01, 0.01]}]}


def ars_load(ws):
    """ARS load gate: `ars run --steps 0` on cpu against the committed scene."""
    commit = head(ws.root)
    run_dir = ws.output_root / "gate" / commit[:12]
    eager = ["--eager"] if load_json(ws.scene_json).get("fba") is not None else []  # FBA refuses the control-step CUDA graph
    ok, parsed, out, err = run_ars(ws, ["run", str(ws.scene_json), "--device", "cpu", "--steps", "0",
                                        "--candidate", ws.config["ars"]["candidate"], *eager], run_dir)
    detail = (parsed or {}).get("error") or ((err.strip() or out.strip()).splitlines() or ["no output"])[-1]
    return ok, {"ok": ok, "stdout": ws.blob(out), "stderr": ws.blob(err), "error": None if ok else detail}


def gated_commit(ws, message):
    """Commit everything; undo the commit if ARS cannot load it. Returns (commit, tree, gate) or Nones. Refuses a
    scene.json naming paths no commit holds, or changed files naming paths seal cannot pack (base.contracts.scene.repo),
    as SceneRepo.commit does."""
    from ars.base.contracts.scene.repo import RULE, package_refusal, reference_errors
    scene = load_json(ws.scene_json) if ws.scene_json.is_file() else None
    errors = reference_errors(ws.root, scene) if scene is not None else []
    if errors:  # refused like an unloadable revision: the caller records the event, the changes stay for fixing
        return None, None, {"ok": False, "stdout": ws.blob(""), "stderr": ws.blob(""),
                            "refused": "this revision names scene references no commit can hold",
                            "error": "; ".join(errors) + ". " + RULE}
    git(ws.root, "add", "-A")
    changed = [name for name in git(ws.root, "diff", "--cached", "--name-only", "-z").split("\0") if name]
    if not changed:
        return None, None, None
    parent = head(ws.root)
    refusal = package_refusal(ws.root, scene, changed, scene_file=ws.scene_json.name) if scene is not None else None
    if refusal:
        git(ws.root, *(("reset", "-q") if parent else ("rm", "-q", "-r", "--cached", ".")))
        return None, None, {"ok": False, "stdout": ws.blob(""), "stderr": ws.blob(""),
                            "refused": "this revision names paths seal cannot pack", "error": refusal}
    git(ws.root, *AUTHOR, "commit", "-q", "--no-verify", "-m", message)
    ok, gate = ars_load(ws)
    if not ok and any(code in (gate["error"] or "") for code in ("WinError 32", "WinError 5")):
        # a sharing violation / access denied in ARS's atomic run writer (another process had the file open) says
        # nothing about the scene; judge it once more
        first = gate["error"]
        ok, gate = ars_load(ws)
        gate["first_attempt_error"] = first
    if not ok:
        if parent:
            git(ws.root, "reset", "-q", "--soft", parent)
            git(ws.root, "reset", "-q")
        else:
            git(ws.root, "update-ref", "-d", "HEAD")
            git(ws.root, "rm", "-q", "-r", "--cached", ".")
        return None, None, gate
    from ars.base.contracts.agent.recon_log import build_feedback
    commit = head(ws.root)
    gate["GEN-07"] = build_feedback(ws.root, commit, git)
    if not parent:
        gate["GEN-07"]["stage"] = "driver seed (before agent work)"
    return commit, tree_of(ws.root), gate


def _rejection(gate):
    return (gate.get("refused") or "ARS cannot load this revision") + f"; nothing committed (changes kept): {gate['error']}"


def _refresh_view(ws):
    try:
        from ars.agent_workflows_verified.scene_tools import view
        url = view.refresh_if_running(ws)
        if url:
            print(f"view: {url}")
    except Exception as exc:  # the scene commit stands even if the viewer cannot restart
        print(f"view refresh failed: {exc}")


def changed_objects(ws, parent, commit):
    """Objects a commit touched, in scene order: scene.json entry, pack or source folder, sidecar or look file changed."""
    if not parent or not commit:
        return []
    scene = load_json(ws.scene_json)
    try:
        old = {o["name"]: o for o in json.loads(git(ws.root, "show", f"{parent}:scene.json")).get("objects", [])}
    except (ReconError, ValueError):
        old = {}
    paths = git(ws.root, "diff", "--name-only", parent, commit, "--").splitlines()
    sidecars = {}
    for path in sorted((ws.root / "evidence").glob("*.json")):
        try:
            name = load_json(path).get("object")
        except (ValueError, AttributeError):
            continue
        if isinstance(name, str):
            sidecars.setdefault(name, path.relative_to(ws.root).as_posix())
    out = []
    for item in scene.get("objects", []):
        name = item["name"]
        folders = [Path(item["pack"]).parent.as_posix()]
        try:
            entry = load_json(resolve_reference(ws.scene_json.parent, item["pack"]))["entry"]
            folders.append((Path(item["source_root"]) / Path(entry).parts[0]).as_posix())
        except (OSError, ValueError, KeyError, IndexError):
            pass
        folders = [f.removeprefix("./") for f in folders if f not in ("", ".")]
        look = f"evidence/look/{name}.json"
        touched = any(p in (sidecars.get(name), look) or any(p.startswith(f + "/") for f in folders) for p in paths)
        if touched or old.get(name) != item:
            out.append(name)
    return out


def _commit_check(ws, parent, commit, skip):
    """Print the changed objects' deviation from the scan on their modelling frames; the commit stands regardless."""
    if skip or not commit:
        return
    names = []
    try:
        names = changed_objects(ws, parent, commit)
        if names:
            from ars.agent_workflows_verified.scene_tools import render
            print("\n".join(render.commit_check(ws, names)))
    except Exception as exc:  # a failed check render must not hide a successful commit
        print(f"deviation check failed: {exc}")
    try:
        names = [n for n in names if _sets_contact(ws, n)]
        if names and load_json(ws.scene_json).get("robots"):
            for line in contact_overrides(ws, names):
                print(line)
    except Exception as exc:  # report only
        print(f"contact override check failed: {exc}")


def _sets_contact(ws, name):
    """The object's MJCF sets contact parameters itself (then a robot geom overriding them is worth a report)."""
    item = {o["name"]: o for o in load_json(ws.scene_json).get("objects", [])}.get(name)
    if item is None:
        return False
    entry = resolve_reference(ws.scene_json.parent, item["source_root"]) / load_json(resolve_reference(ws.scene_json.parent, item["pack"]))["entry"]
    return any(re.search(r"\b(condim|friction|solref|solimp|priority)=", p.read_text(errors="replace"))
               for p in entry.parent.rglob("*.xml"))


def contact_overrides(ws, names):
    """Lines for the changed objects' geoms whose contacts use a robot geom's condim/friction/solref/solimp instead of
    their own (MuJoCo: the higher geom priority wins outright)."""
    run_dir = ws.output_root / "gate" / f"{head(ws.root)[:12]}-contacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    script = run_dir / "contact_overrides.json"
    script.write_text(json.dumps([{"schema": "ars.command.v1", "request_id": "contact-overrides", "generation": 0,
                                   "name": "contact_overrides", "payload": {}}]))
    eager = ["--eager"] if load_json(ws.scene_json).get("fba") is not None else []
    ok, parsed, _, err = run_ars(ws, ["commands", str(ws.scene_json), str(script), "--device", "cpu",
                                      "--candidate", ws.config["ars"]["candidate"], *eager], run_dir)
    if not ok:
        return [f"contact override check failed: {((parsed or {}).get('error') or err.strip())[-300:]}"]
    lines = []
    for row in parsed["receipts"][0]["data"]:
        if row["shape"].split("/")[0] in names:
            keys = [k for k in row["own"] if row["own"][k] != row["applied"][k]]
            lines.append(f"  contact params of {row['shape']} are overridden by {', '.join(row['by'][:2])}"
                         + (f" (+{len(row['by']) - 2})" if len(row["by"]) > 2 else "") + ": "
                         + "; ".join(f"{k} {row['own'][k]} -> {row['applied'][k]}" for k in keys))
    return lines


def _recorded_inputs(ws, paths):
    manifest = ws.config["inputs"].get("files", {})
    root = Path(ws.config["inputs"]["root"])
    found = {}
    for value in paths:
        path = Path(value)
        if not path.is_absolute():
            path = ws.root / path
        if not path.is_file():
            continue
        if _inside(path, root):
            rel = path.resolve().relative_to(root.resolve()).as_posix()
            found[str(path)] = manifest.get(rel) or sha256_file(path)
        elif not _inside(path, ws.root):
            found[str(path)] = sha256_file(path)
    return found


def _interpreter():
    return {"path": sys.executable, "version": platform.python_version()}


def _outside_checkout(label, path):
    """Scenes and outputs are data: never inside the ARS source checkout this package runs from."""
    checkout = source_checkout()
    if checkout and _inside(path, checkout):
        raise ReconError(f"{label} {path} is inside the ARS source checkout {checkout}; keep scenes and outputs outside it")


def cmd_init(args):
    from ..profiles import pin
    profile = pin(getattr(args, "profile", "video-task"))
    stamp = datetime.datetime.now(TAIPEI)
    eval_task = None
    if args.eval_root:
        if not (args.purpose and args.scene_id):
            raise ReconError("--eval-root needs --purpose and --scene-id")
        eval_root = Path(args.eval_root).resolve()
        _outside_checkout("eval root", eval_root)
        task_root = eval_root / "tmps" / f"{args.purpose}_{stamp.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
        task_root.mkdir(parents=True, exist_ok=False)
        scene_root, output_root = task_root / "final" / "ars", task_root
        inputs = eval_root / "scenes" / args.scene_id
        manifest = inputs / "manifest.json"
        eval_task = {"root": str(task_root), "purpose": args.purpose, "eval_root": str(eval_root)}
        scene_id = args.scene_id
    else:
        if not (args.scene_root and args.inputs and args.manifest and args.output_root):
            raise ReconError("init needs <scene_root> --inputs --manifest --output-root (or --eval-root mode)")
        scene_root, output_root = Path(args.scene_root).resolve(), Path(args.output_root).resolve()
        inputs, manifest = Path(args.inputs).resolve(), Path(args.manifest).resolve()
        scene_id = args.scene_id or scene_root.name
    if not inputs.is_dir() or not manifest.is_file():
        raise ReconError(f"inputs {inputs} or manifest {manifest} missing")
    if scene_root.exists() and any(scene_root.iterdir()):
        raise ReconError(f"scene root {scene_root} is not empty")
    if _inside(scene_root, inputs) or _inside(inputs, scene_root):
        raise ReconError("scene root and inputs must not contain each other")
    if _inside(output_root, scene_root):
        raise ReconError("output root must be outside the scene repository")
    _outside_checkout("scene root", scene_root)
    _outside_checkout("output root", output_root)
    checked_root(output_root)
    env_path = Path(args.env).resolve()
    env = load_json(env_path)
    ars_head = env.get("ars_candidate") or (git(Path(env["ars_src"]).parent, "rev-parse", "HEAD") if env.get("ars_src") else None)
    if not ars_head:
        raise ReconError("env config needs ars_src (inside a Git checkout) or ars_candidate")

    # Input identity: manifest files keyed by path relative to the inputs root.
    man = load_json(manifest)
    base = manifest.parent
    files = {}
    for item in man["files"]:
        path = (base / item["path"]).resolve()
        if _inside(path, inputs):
            files[path.relative_to(inputs).as_posix()] = item["sha256"]
    cameras = next((str(p) for p in [inputs / "cameras.json", *inputs.glob("*/cameras.json")] if p.is_file()), None)
    scan = None
    if cameras:
        mesh = load_json(cameras).get("source_scan_mesh", {}).get("file")
        scan = str((Path(cameras).parent / mesh).resolve()) if mesh else None

    scene_root.mkdir(parents=True, exist_ok=True)
    git(scene_root, "init", "-q")
    for key, value in (("core.autocrlf", "false"), ("core.safecrlf", "false")):
        git(scene_root, "config", key, value)
    meta = scene_root / RECON_DIR
    meta.mkdir()
    config = {"schema": SCHEMA, "created_at": now_iso(), "scene_id": scene_id,
              "scene_root": str(scene_root), "output_root": str(output_root),
              "inputs": {"root": str(inputs), "manifest": str(manifest), "manifest_sha256": sha256_file(manifest),
                         "cameras": cameras, "scan": scan, "files": files},
              "profile": profile,
              "interpreter": _interpreter(), "env": env, "env_path": str(env_path),
              "ars": {"src": env.get("ars_src"), "candidate": ars_head},
              "ground_truth": [str(Path(p).resolve()) for p in args.ground_truth],
              "eval_task": eval_task, "agent_run": os.environ.get("RECON_AGENT_RUN")}
    dump_json(meta / "workspace.json", config)
    ws = Workspace(scene_root)
    initial = {".gitignore": f"{RECON_DIR}/\n.agent/\n".encode(),
               "scene.json": (json.dumps(_initial_scene(args.ground_height), indent=2) + "\n").encode()}
    for name, data in initial.items():
        (scene_root / name).write_bytes(data)
    if eval_task:
        eval_task["task_json"] = _write_task_json(ws, stamp)
    commit, tree, gate = gated_commit(ws, "init: empty ARS-loadable scene")
    event = ws.append({"kind": "init", "status": "ok" if commit else "rejected", "base": None, "commit": commit,
                       "tree": tree, "blob_refs": {name: ws.blob(data) for name, data in initial.items()},
                       "gate": gate, "interpreter": config["interpreter"], "inputs": {str(manifest): config["inputs"]["manifest_sha256"]},
                       "rationale": "initial scene"})
    if not commit:
        raise ReconError(f"ARS cannot load the initial scene: {gate['error']}")
    result = {"scene_root": str(scene_root), "output_root": str(output_root), "commit": commit, "tree": tree,
              "event": event["seq"], "GEN-07": gate["GEN-07"]}
    if eval_task:
        result["task_root"] = eval_task["root"]
    if env.get("view_python") and env.get("view_port") and not args.no_view:
        from ars.agent_workflows_verified.scene_tools import view
        result["view_url"] = view.start(ws, mode=args.view_mode)
    print(json.dumps(result, indent=1))


def _write_task_json(ws, stamp):
    cfg = ws.config
    task_root = Path(cfg["eval_task"]["root"])
    checkout = source_checkout()
    try:
        repo_head = git(checkout, "rev-parse", "HEAD") if checkout else None
    except ReconError:
        repo_head = None
    tools = {p.relative_to(PACKAGE_DIR).as_posix(): sha256_file(p) for p in sorted(PACKAGE_DIR.rglob("*.py"))}
    task = {"schema": "scene-recon.eval-task.v1", "purpose": cfg["eval_task"]["purpose"],
            "started_at": stamp.isoformat(timespec="seconds"), "timezone": "Asia/Taipei (UTC+08:00)",
            "input": {"scene": cfg["scene_id"], "root": cfg["inputs"]["root"], "manifest": cfg["inputs"]["manifest"],
                      "manifest_sha256": cfg["inputs"]["manifest_sha256"], "read_only": True},
            "scan_mesh_use": "scan used as reconstruction input (decision E4); annotations and held-out views stay evaluation-only",
            "output_root": str(task_root), "scene_root": str(ws.root),
            "tools": {"scene_recon_repo_head": repo_head, "scene_recon_files": tools,
                      "ars_candidate": cfg["ars"]["candidate"],
                      "python": cfg["interpreter"], "git": git(ws.root, "--version")},
            "environment": {"ars_python": cfg["env"].get("real_python") or cfg["env"].get("ars_python"), "ars_src": cfg["env"].get("ars_src"),
                            "host": platform.node(), "platform": platform.platform()}}
    path = task_root / "task.json"
    dump_json(path, task)
    return str(path)


def _check_base(ws, base):
    current = head(ws.root)
    if base and not (current or "").startswith(base):
        raise ReconError(f"stale base: HEAD is {current}, not {base}")
    return current


def _require_clean(ws):
    if dirty(ws.root):
        raise ReconError("scene has uncommitted changes; record them with `rec edit` or discard them first")


def _run_script(ws, script_blob, argv):
    stats = _input_stats(ws.config["inputs"]["root"])
    started = time.monotonic()
    result = subprocess.run([ws.config["interpreter"]["path"], "-B", str(ws.blob_path(script_blob)), *argv],
                            cwd=ws.root, env=ws.script_env(), capture_output=True)
    elapsed = round(time.monotonic() - started, 3)
    modified = stats != _input_stats(ws.config["inputs"]["root"])
    return result, elapsed, modified


def cmd_script(args):
    ws = Workspace.find(args.scene)
    _require_clean(ws)
    base = _check_base(ws, args.base)
    script = Path(args.file).resolve()
    script_blob = ws.blob(script.read_bytes())
    argv = list(args.args[1:] if args.args[:1] == ["--"] else args.args)
    result, elapsed, modified = _run_script(ws, script_blob, argv)
    sys.stdout.write(result.stdout.decode("utf-8", errors="replace"))
    sys.stderr.write(result.stderr.decode("utf-8", errors="replace"))
    event = {"kind": "script", "base": base, "script": script.name, "args": argv, "exit_code": result.returncode,
             "elapsed_s": elapsed, "interpreter": ws.config["interpreter"], "rationale": args.m,
             "inputs": _recorded_inputs(ws, list(args.input) + argv),
             "blob_refs": {"script": script_blob, "stdout": ws.blob(result.stdout), "stderr": ws.blob(result.stderr)}}
    if modified:
        ws.append({**event, "status": "input_modified", "commit": None, "tree": None})
        raise ReconError("the script modified the read-only inputs; nothing committed. Restore the inputs and report it")
    if result.returncode:
        ws.append({**event, "status": "failed", "commit": None, "tree": None})
        raise ReconError(f"script exited {result.returncode}; nothing committed" + ("; the scene is dirty" if dirty(ws.root) else ""))
    commit, tree, gate = gated_commit(ws, args.m or f"script {script.name}")
    if gate and not commit:
        ws.append({**event, "status": "rejected", "commit": None, "tree": None, "gate": gate})
        raise ReconError(_rejection(gate))
    ev = ws.append({**event, "status": "ok", "commit": commit, "tree": tree, "gate": gate})
    print(json.dumps({"event": ev["seq"], "commit": commit, "tree": tree, **({"GEN-07": gate["GEN-07"]} if gate else {})}))
    if commit:
        _refresh_view(ws)
        _commit_check(ws, base, commit, args.no_check)


def cmd_edit(args):
    ws = Workspace.find(args.scene)
    base = _check_base(ws, args.base)
    git(ws.root, "add", "-A")
    # Binary files by full blob id only: the commit (or, for a rejected edit, nothing replays) holds their bytes.
    patch = git(ws.root, "diff", "--cached", "--full-index", binary=True)
    if not patch:
        raise ReconError("no changes to record")
    event = {"kind": "edit", "base": base, "rationale": args.m, "blob_refs": {"patch": ws.blob(patch)}}
    commit, tree, gate = gated_commit(ws, args.m)
    if not commit:
        ws.append({**event, "status": "rejected", "commit": None, "tree": None, "gate": gate})
        raise ReconError(_rejection(gate))
    ev = ws.append({**event, "status": "ok", "commit": commit, "tree": tree, "gate": gate})
    print(json.dumps({"event": ev["seq"], "commit": commit, "tree": tree, **({"GEN-07": gate["GEN-07"]} if gate else {})}))
    _refresh_view(ws)
    _commit_check(ws, base, commit, args.no_check)


def cmd_note(args):
    ws = Workspace.find(args.scene)
    ev = ws.append({"kind": "note", "status": "ok", "base": head(ws.root), "tree": tree_of(ws.root), "rationale": args.m})
    print(json.dumps({"event": ev["seq"]}))


def cmd_review(args):
    ws = Workspace.find(args.scene)
    if not re.fullmatch(r"[A-Z]{3}-\d{2}[a-z]?", args.id):
        raise ReconError(f"not a rubric item id: {args.id}")
    if args.verdict == "n/a" and not args.m:
        raise ReconError("n/a needs a reason (-m)")
    if dirty(ws.root):
        raise ReconError("reviews bind to a committed tree; commit or discard changes first")
    ev = ws.append({"kind": "review", "status": "ok", "id": args.id, "target": args.target, "verdict": args.verdict,
                    "by": args.by, "base": head(ws.root), "tree": tree_of(ws.root), "rationale": args.m})
    print(json.dumps({"event": ev["seq"], "tree": ev["tree"]}))


def _rewrite(value, mapping):
    for old, new in mapping.items():
        value = value.replace(old, new)
    return value


def _replay_step(dst, into, event, mapping, objects=None):
    """Re-apply one recorded mutation; return a failure dict or None. A patch names binary files by full blob id
    only; `git apply` takes their bytes from `objects` (the source repository's object directory)."""
    if event["kind"] == "init":
        for name, digest in event["blob_refs"].items():
            (into / name).write_bytes(dst.blob_path(digest).read_bytes())
    elif event["kind"] == "script":
        argv = [_rewrite(a, mapping) for a in event["args"]]
        result, _, _ = _run_script(dst, event["blob_refs"]["script"], argv)
        if result.returncode:
            return {"reason": f"script exited {result.returncode}", "stderr": result.stderr.decode(errors="replace")[-2000:]}
    else:
        patch = dst.blob_path(event["blob_refs"]["patch"])
        env = {**os.environ, "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(objects)} if objects else None
        applied = subprocess.run([*git_command(into), "apply", "--binary", "--whitespace=nowarn", str(patch)],
                                 capture_output=True, text=True, env=env)
        if applied.returncode:
            return {"reason": "patch does not apply", "stderr": applied.stderr[-2000:]}
    return None


def replay(src, into, output_root=None, gate=False):
    """Rebuild src's history in a new workspace `into`; compare trees after every recorded commit."""
    into = Path(into).resolve()
    if into.exists() and any(into.iterdir()):
        raise ReconError(f"{into} is not empty")
    events = src.events()
    if not events or events[0]["kind"] != "init":
        raise ReconError("trajectory does not start with init")
    stamp = datetime.datetime.now(TAIPEI).strftime("%Y%m%d_%H%M%S")
    out = Path(output_root).resolve() if output_root else src.output_root / "replays" / stamp
    checked_root(out)
    into.mkdir(parents=True, exist_ok=True)
    git(into, "init", "-q")
    for key, value in (("core.autocrlf", "false"), ("core.safecrlf", "false")):
        git(into, "config", key, value)
    (into / RECON_DIR / "blobs").mkdir(parents=True)
    config = {**src.config, "scene_root": str(into), "output_root": str(out), "replay_of": str(src.root)}
    dump_json(into / RECON_DIR / "workspace.json", config)
    dst = Workspace(into)
    for digest in {d for e in events for d in (e.get("blob_refs") or {}).values()}:
        # Raw copy: each blob is verified when its event replays, so a bad blob is located by seq.
        if (src.meta_dir / "blobs" / digest).is_file():
            shutil.copyfile(src.meta_dir / "blobs" / digest, dst.meta_dir / "blobs" / digest)
    mapping = {str(src.root): str(into), str(src.output_root / "work"): str(out / "work")}
    steps, report = 0, {"status": "IDENTICAL", "first_divergence": None}

    def commit(message):
        if gate:
            return gated_commit(dst, message)[:2]
        git(into, "add", "-A")
        if not git(into, "diff", "--cached", "--name-only"):
            return None, None
        git(into, *AUTHOR, "commit", "-q", "--no-verify", "-m", message)
        return head(into), tree_of(into)

    objects = (src.root / git(src.root, "rev-parse", "--git-common-dir")).resolve() / "objects"
    for event in events:
        if event.get("status") != "ok" or event["kind"] not in {"init", "script", "edit"}:
            continue
        try:
            failure = _replay_step(dst, into, event, mapping, objects)
        except ReconError as exc:
            failure = {"reason": str(exc)}
        if failure:
            report = {"status": "DIVERGED", "first_divergence": {"seq": event["seq"], "kind": event["kind"], **failure}}
            break
        _, tree = commit(f"replay seq {event['seq']}")
        steps += 1
        # A step that committed must reproduce its tree; a step that changed nothing must change nothing.
        expected = event.get("tree") if event.get("commit") else None
        if tree != expected:
            report = {"status": "DIVERGED", "first_divergence": {"seq": event["seq"], "kind": event["kind"],
                                                                 "expected_tree": expected, "replayed_tree": tree}}
            break
    final = tree_of(into) if head(into) else None
    src_final = tree_of(src.root) if head(src.root) else None
    if report["status"] == "IDENTICAL" and final != src_final:
        report = {"status": "DIVERGED", "first_divergence": {"seq": None, "reason": "final tree differs from source HEAD"}}
    report.update({"schema": "scene-recon.replay.v1", "source": str(src.root), "into": str(into), "steps": steps,
                   "source_tree": src_final, "final_tree": final, "time": now_iso()})
    if src_final:
        dump_json(src.output_root / "runs" / src.config["scene_id"] / f"replay-{src_final[:12]}.json", report)
    src.append({"kind": "replay", "status": "ok", "base": head(src.root), "tree": src_final, "result": report["status"],
                "rationale": f"replay into {into}"})
    return report


def cmd_replay(args):
    report = replay(Workspace.find(args.scene), args.into, args.output_root, gate=args.gate)
    print(json.dumps(report, indent=1))
    if report["status"] != "IDENTICAL":
        sys.exit(1)


def cmd_video(args):
    from ars.agent_workflows_verified.scene_tools import video
    options = {"t0": args.t0, "t1": args.t1, "count": args.count, "crop": args.crop,
               "max_side": args.max_side, "out": args.out}
    if args.operation == "frames":
        options.update(step_s=args.step_s, f0=args.f0, f1=args.f1)
    path = getattr(video, args.operation)(Workspace.find(args.scene), args.video, **options)
    print(json.dumps({"path": str(path), "tags": {"*": "image-any"}}))


def cmd_colour(args):
    from ars.agent_workflows_verified.scene_tools import video
    regions = {}
    for row in args.region:
        name, sep, box = row.partition("=")
        if not sep or not name:
            raise ReconError(f"--region {row!r}: name=x0,y0,x1,y1")
        if name in regions:
            raise ReconError(f"--region {name} given twice")
        regions[name] = box
    given = {k: v for k, v in (("lux", args.lux), ("white_albedo", args.white_albedo)) if v is not None}
    print(json.dumps(video.colour(args.image, args.white, regions, **given)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rec", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("video", help="build-tier video input (image-any)")
    operations = p.add_subparsers(dest="operation", required=True)
    for operation in ("frames", "strip"):
        v = operations.add_parser(operation)
        v.add_argument("video", help="path relative to the manifest-pinned inputs")
        v.add_argument("--scene")
        v.add_argument("--t0", type=float)
        v.add_argument("--t1", type=float)
        v.add_argument("--crop", help="x0,y0,x1,y1 in percent of the original frame (0-100)")
        v.add_argument("--max-side", type=int, default=256 if operation == "strip" else 1280)
        v.add_argument("--out", help="write the frame folder under this directory; the workspace records nothing")
        if operation == "frames":
            v.add_argument("--f0", type=int, help="first frame (inclusive, zero-based)")
            v.add_argument("--f1", type=int, help="last frame (inclusive, zero-based)")
            sampling = v.add_mutually_exclusive_group(required=True)
            sampling.add_argument("--count", type=int)
            sampling.add_argument("--step-s", type=float)
        else:
            v.add_argument("--count", type=int, default=12)
        v.set_defaults(func=cmd_video)
    v = operations.add_parser("colour", help="object albedo against a white reference in one frame image (image-any)")
    v.add_argument("image", help="a frame image, e.g. one written by rec video frames")
    v.add_argument("--white", required=True, help="x0,y0,x1,y1 pixel box on a white surface")
    v.add_argument("--region", action="append", required=True, help="name=x0,y0,x1,y1 on the object (repeatable)")
    v.add_argument("--lux", type=float, default=None, help="scene illuminance at the white reference (default: ARS display white, 4.52)")
    v.add_argument("--white-albedo", type=float, default=None, help="albedo of the white reference (default 0.78)")
    v.set_defaults(func=cmd_colour)
    p = sub.add_parser("init")
    p.add_argument("scene_root", nargs="?")
    from ..profiles import IDS
    p.add_argument("--profile", choices=IDS, default="video-task")
    p.add_argument("--inputs"); p.add_argument("--manifest"); p.add_argument("--output-root")
    p.add_argument("--scene-id")
    p.add_argument("--eval-root"); p.add_argument("--purpose")
    p.add_argument("--env", required=True, help="machine config JSON kept outside the repository")
    p.add_argument("--ground-height", type=float, default=0.0)
    p.add_argument("--ground-truth", action="append", default=[], help="evaluation-only path the agent must not read")
    p.add_argument("--view-mode", default="view", choices=["view", "edit"])
    p.add_argument("--no-view", action="store_true")
    p.set_defaults(func=cmd_init)
    p = sub.add_parser("script")
    p.add_argument("file"); p.add_argument("args", nargs=argparse.REMAINDER)
    p.add_argument("--base"); p.add_argument("-m", help="rationale"); p.add_argument("--input", action="append", default=[])
    p.add_argument("--scene")
    p.add_argument("--no-check", action="store_true", help="skip the deviation render of changed objects after the commit")
    p.set_defaults(func=cmd_script)
    p = sub.add_parser("edit")
    p.add_argument("-m", required=True); p.add_argument("--base"); p.add_argument("--scene")
    p.add_argument("--no-check", action="store_true", help="skip the deviation render of changed objects after the commit")
    p.set_defaults(func=cmd_edit)
    p = sub.add_parser("note")
    p.add_argument("-m", required=True); p.add_argument("--scene")
    p.set_defaults(func=cmd_note)
    p = sub.add_parser("review")
    p.add_argument("--id", required=True); p.add_argument("--target", required=True)
    p.add_argument("--verdict", required=True, choices=["pass", "fail", "n/a"])
    p.add_argument("--by", required=True); p.add_argument("-m"); p.add_argument("--scene")
    p.set_defaults(func=cmd_review)
    p = sub.add_parser("replay")
    p.add_argument("--into", required=True); p.add_argument("--output-root"); p.add_argument("--scene")
    p.add_argument("--gate", action="store_true", help="also run the ARS load gate on every replayed commit")
    p.set_defaults(func=cmd_replay)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ReconError as exc:
        print(f"rec: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
