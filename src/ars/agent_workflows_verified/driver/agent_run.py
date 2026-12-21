"""agent_run: run an external agent once and record its cost, vendor-neutral.

  agent_run --runner <runner.json> --prompt <file> --cwd <dir> --record <dir> [--scene S | --scene-search DIR]

runner.json lives outside the repository and describes the agent process only:
  {"id": "...", "command": [...], "prompt": "stdin" | "arg" | "file", "env": {...}, "unset_env": [...],
   "events": "jsonl" | "text", "model": "...",
   "usage": {"match": {"type": "..."}, "path": "usage", "fields": {"input_tokens": "...", ...}},
   "turn": {"match": {"type": "..."}}}
In "command", {cwd} is replaced by --cwd, {prompt} by the prompt text ("arg") and {prompt_file} by its path ("file").
The raw event stream is stored as is. Usage that cannot be read is recorded as null (unknown), never 0.
The agent's own rec events carry RECON_ACTOR=agent:<id>; reviews by that actor never count.
"""
import argparse
import json
import os
import signal
import subprocess
import time
import uuid
from pathlib import Path

from ars.agent_workflows_verified.scene_tools.lib import sha256_bytes
from ars.agent_workflows_verified.scene_tools.workspace import RECON_DIR, ReconError, Workspace, dump_json, load_json, now_iso

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")


def _get(value, path):
    for part in [p for p in path.split(".") if p]:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _matches(event, match):
    return isinstance(event, dict) and all(_get(event, k) == v for k, v in (match or {}).items())


def parse_events(raw, runner):
    """Event count, turns and summed usage from a JSONL stream; unknown stays None."""
    events = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    spec = runner.get("usage") or {}
    usage = {k: None for k in FIELDS}
    for event in events:
        if spec and _matches(event, spec.get("match")):
            block = _get(event, spec.get("path", ""))
            for ours, theirs in (spec.get("fields") or {}).items():
                value = _get(block, theirs) if isinstance(block, dict) else None
                if isinstance(value, (int, float)):
                    usage[ours] = (usage.get(ours) or 0) + value
    turns = sum(1 for e in events if _matches(e, (runner.get("turn") or {}).get("match"))) if runner.get("turn") else None
    return {"event_count": len(events) if runner.get("events", "jsonl") == "jsonl" else None, "turns": turns, "usage": usage}


def _find_scenes(root, run_id):
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", "cache", "runs", "work", "blobs", "images", "view", "gate")]
        if Path(base).name == RECON_DIR and "workspace.json" in files:
            try:
                if load_json(Path(base) / "workspace.json").get("agent_run") == run_id:
                    found.append(Path(base).parent)
            except ValueError:
                continue
            dirs[:] = []
    return found



def _trace_config(runner, runner_path, enabled, mapping, watch, cwd, search, overrides=None):
    """Trace settings: the runner "trace" section, overridden by the CLI. On unless switched off."""
    spec = runner.get("trace") or {}
    on = spec.get("enabled", True) if enabled is None else enabled
    if not on:
        return None
    mapping = mapping or spec.get("mapping")
    if isinstance(mapping, str):
        builtin = Path(__file__).with_name("trace") / "mappings" / f"{mapping}.json"
        path = Path(mapping) if Path(mapping).is_absolute() else Path(runner_path).resolve().parent / mapping
        mapping = str(builtin if builtin.is_file() else path)
    roots = list(watch) or list(spec.get("watch") or []) or [search or cwd]
    cfg = {"mapping": mapping, "watch": [str(r) for r in roots], "files": bool(spec.get("files", True)),
           "read_links": bool(spec.get("read_links", True)), "python_hook": bool(spec.get("python_hook", True)),
           "reconcile_s": float(spec.get("reconcile_s", 30.0)), "max_file_bytes": int(spec.get("max_file_bytes", 50_000_000))}
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg


def _pump(stream, sink, on_line):
    for line in iter(stream.readline, b""):
        sink.write(line)
        sink.flush()
        if on_line:
            on_line(line.decode("utf-8", errors="replace"))


def _result_dir(ws):
    """The folder a run's archive is copied into: the eval task root, else the scene output root."""
    task = (ws.config.get("eval_task") or {}).get("root")
    return Path(task) if task else ws.output_root


def run(runner_path, prompt_path, cwd, record, scenes=(), search=None, trace=None, mapping=None, watch=(), trace_options=None, timeout_s=None, rubric=None):
    import shutil
    import threading
    started = time.monotonic()
    if timeout_s is not None and timeout_s <= 0:
        raise ReconError("timeout-s must be positive")
    runner = load_json(runner_path)
    prompt = Path(prompt_path).read_bytes()
    run_id = uuid.uuid4().hex
    record = Path(record).resolve() / run_id
    record.mkdir(parents=True)
    text = prompt.decode("utf-8")
    command = [c.replace("{cwd}", str(cwd)).replace("{prompt_file}", str(Path(prompt_path).resolve()))
               .replace("{prompt}", text if runner.get("prompt") == "arg" else "{prompt}") for c in runner["command"]]
    env = {**os.environ, **runner.get("env", {}), "RECON_ACTOR": f"agent:{runner['id']}", "RECON_AGENT_RUN": run_id}
    for key in runner.get("unset_env", []):
        env.pop(key, None)
    meta = {"schema": "scene-recon.agent-run.v1", "run_id": run_id, "runner": runner["id"], "model": runner.get("model"),
            "runner_sha256": sha256_bytes(Path(runner_path).read_bytes()), "prompt_sha256": sha256_bytes(prompt),
            "cwd": str(cwd), "started_at": now_iso(), "timeout_s": timeout_s}
    tcfg = _trace_config(runner, runner_path, trace, mapping, watch, cwd, search, trace_options)
    store = watcher = mapper = None
    if tcfg:
        from ars.agent_workflows_verified.driver.trace.files import FileRecorder, hook_environment
        from ars.agent_workflows_verified.driver.trace.recorder import Mapping, Store, record_line
        store = Store(record / "trace.sqlite", run_id)
        # Environment overrides are recorded by name only: their values may hold credentials.
        store.run(runner=runner["id"], model=runner.get("model"), started_at=meta["started_at"], cwd=str(cwd), command=command,
                  prompt=text, info={"env_overrides": sorted(runner.get("env", {})), "trace": tcfg})
        mapper = Mapping(tcfg["mapping"])
        spool = record / ".trace_spool" if tcfg["python_hook"] else None
        if spool:
            env = hook_environment(env, spool)
        watcher = FileRecorder(store, tcfg["watch"] if tcfg["files"] else [], spool, tcfg["reconcile_s"], tcfg["max_file_bytes"],
                               record_reads=tcfg["read_links"], record_writes=tcfg["files"], exclude=[record]).start()
        meta["trace"] = str(record / "trace.sqlite")
    dump_json(record / "agent_run.json", {**meta, "status": "RUNNING"})
    timed_out = threading.Event()
    with (record / "events.jsonl").open("wb") as out, (record / "stderr.log").open("wb") as err:
        on_out = on_err = None
        if store:
            def on_out(line):
                record_line(store, mapper, line)

            def on_err(line):
                if line.strip():
                    store.event({"kind": "stderr", "text": line.rstrip()}, None)
        # `with` closes the pipes once the pumps are done
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              stdin=subprocess.PIPE if runner.get("prompt", "stdin") == "stdin" else subprocess.DEVNULL,
                              start_new_session=os.name != "nt") as proc:
            def expire():
                timed_out.set()
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # the process group finished at the deadline

            timer = None
            if timeout_s is not None:
                timer = threading.Timer(max(0, timeout_s - (time.monotonic() - started)), expire)
                timer.start()
            pumps = [threading.Thread(target=_pump, args=(proc.stdout, out, on_out), daemon=True),
                     threading.Thread(target=_pump, args=(proc.stderr, err, on_err), daemon=True)]
            for p in pumps:
                p.start()
            try:
                if runner.get("prompt", "stdin") == "stdin":
                    try:
                        proc.stdin.write(prompt)
                        proc.stdin.close()
                    except BrokenPipeError:
                        if not timed_out.is_set():
                            raise
                code = proc.wait()
                for p in pumps:
                    p.join()
            finally:
                if timer:
                    timer.cancel()
                    timer.join()
    wall = round(time.monotonic() - started, 1)
    raw = (record / "events.jsonl").read_bytes()
    parsed = parse_events(raw.decode("utf-8", errors="replace"), runner)
    summary = {**meta, "status": "TIMEOUT" if timed_out.is_set() else "EXITED",
               "reason": "timeout" if timed_out.is_set() else None, "exit_code": code, "finished_at": now_iso(), "wall_time_s": wall, **parsed}
    if store:
        watcher.stop()
        store.run(finished_at=summary["finished_at"], exit_code=code, wall_time_s=wall, usage=parsed["usage"])
        store.close()
    targets = [Path(s) for s in scenes] + (_find_scenes(search, run_id) if search else [])
    summary["scenes"] = []
    for scene in targets:
        ws = Workspace(scene)
        entry = {"scene": str(scene)}
        if store:
            copy = _result_dir(ws) / "agent_trace" / f"{run_id}.sqlite"
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record / "trace.sqlite", copy)
            entry["trace"] = str(copy)
        during = sum(1 for e in ws.events() if e.get("actor") == f"agent:{runner['id']}")
        event = ws.append({"kind": "agent", "status": "timeout" if timed_out.is_set() else "ok",
                           "reason": summary["reason"], "timeout_s": timeout_s, "actor": "runner", "runner": runner["id"], "model": runner.get("model"),
                           "run_id": run_id, "prompt_sha": meta["prompt_sha256"], "usage": parsed["usage"], "turns": parsed["turns"],
                           "event_count": parsed["event_count"], "wall_time_s": wall, "exit_code": code, "rec_events": during,
                           "record": str(record), "trace": entry.get("trace"),
                           "blob_refs": {"events": ws.blob(raw), "prompt": ws.blob(prompt)}})
        entry.update(event=event["seq"], rec_events=during)
        try:
            from ars.agent_workflows_verified.scene_tools import scorecard
            card, run_dir = scorecard.build(ws, rubric=rubric)  # the agent's rubric (ForChecks)
            entry.update(scorecard=str(run_dir / "scorecard.json"), summary=card["summary"])
        except ReconError as exc:
            entry["scorecard_error"] = str(exc)
        summary["scenes"].append(entry)
    dump_json(record / "agent_run.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agent_run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--record", required=True, help="directory outside the repository for raw streams and summaries")
    parser.add_argument("--timeout-s", type=float, help="total wall-time limit; kills the process tree (debug)")
    parser.add_argument("--scene", action="append", default=[])
    parser.add_argument("--scene-search", help="find scenes created during this run (workspace.json agent_run id)")
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=None,
                        help="record the trace archive (default on, unless the runner config disables it)")
    parser.add_argument("--trace-mapping", help="event mapping JSON: a path, or a built-in name under driver/trace/mappings")
    parser.add_argument("--watch", action="append", default=[], help="directory whose new or changed files are archived")
    parser.add_argument("--trace-files", action=argparse.BooleanOptionalAction, default=None, help="store every modified file (default on)")
    parser.add_argument("--trace-reads", action=argparse.BooleanOptionalAction, default=None, help="keep links to files read (default on)")
    parser.add_argument("--trace-python-hook", action=argparse.BooleanOptionalAction, default=None,
                        help="report file opens from the agent's Python processes (default on)")
    args = parser.parse_args(argv)
    summary = run(args.runner, args.prompt, args.cwd, args.record, args.scene, args.scene_search,
                  args.trace, args.trace_mapping, args.watch,
                  {"files": args.trace_files, "read_links": args.trace_reads, "python_hook": args.trace_python_hook}, timeout_s=args.timeout_s)
    print(json.dumps({k: summary.get(k) for k in ("run_id", "status", "reason", "timeout_s", "exit_code", "wall_time_s", "event_count", "turns", "usage", "trace", "scenes")},
                     indent=1))


if __name__ == "__main__":
    main()
