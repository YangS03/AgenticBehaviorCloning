"""view: show the committed scene in the ARS frontend (`ars editor`) and print its URL.

  view start   [--scene S] [--port P] [--mode view|edit] [--agent-terminal [DIR]] [--agent-env NAME]...
  view refresh [--scene S]      restart on the current commit
  view reload  [--scene S]      reload the running frontend in place on the current commit (no restart)
  view stop    [--scene S]
  view status  [--scene S]

The mode is passed through and recorded. ARS has no read-only/no-history switch yet, so the
`view` mode is a convention that is not enforced; the state file says so.
Every start writes the scene's ARS appearance profile (looks and materials, refs/look.md) into the run
directory and hands it to the editor through ARS_RENDER_APPEARANCE; its materials go first in every ARS renderer of
the scene that models materials (Nyx viewport, designated cameras, recording renders), lit by the scene's lighting.
--agent-terminal turns on the editor's optional agent CLI panel (ARS_AGENT_TERMINAL=1) with DIR as the agent's
working directory (default: the scene root); without it the panel is off (ARS_AGENT_TERMINAL=0). The editor may be
started through WMI, which does not inherit this environment, so the editor command sets every ARS_AGENT_TERMINAL_*
variable of this environment and each variable named with --agent-env (values are read when the editor starts and
appear on its command line). The choice and the names are recorded and kept by refreshes.
After a commit, a running frontend is reloaded in place (ARS scene reload, ars.scene-reload.v1): it builds the new
scene beside the old one, carries the state of unchanged entities over and switches; the editor process, its agent
panel and its pages stay. This also works for a commit made from inside the frontend (by the agent in its panel). If
the scene does not load, the frontend keeps the previous commit and the reason is printed. Only an editor without
scene reload (older ARS) is restarted, and that never from inside it: restarting the frontend ends every process it
started, so such a frontend keeps showing the previous commit until `view refresh` is run from outside.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ars.agent_workflows_verified.scene_tools.workspace import TAIPEI, ReconError, Workspace, checked_root, dump_json, head, load_json, now_iso
from ars.base.contracts.protocol.visual import LOAD_BUDGETS

HTTP_READY = "ars.editor-http-ready.v1"
RELOAD = "ars.scene-reload.v1"
RELOAD_TIMEOUT_S = 900 + LOAD_BUDGETS['startup_total_s']  # the reload waits for running scene reads, then starts a worker
RESTART_CODES = {"RELOAD_UNAVAILABLE", "CHECKPOINTS_UNSUPPORTED"}  # the editor cannot reload: restart instead
AGENT_PREFIX = "ARS_AGENT_TERMINAL_"
INSIDE = "RECON_VIEW_RUN"  # set in the editor process to its run directory; inherited by everything it starts


def _state_path(ws):
    return ws.meta_dir / "view.json"


def _alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    # POSIX: a child that has exited stays a zombie until its parent reaps it, and os.kill(pid, 0) still succeeds
    # on a zombie. The frontend is this process's own child when it was started from here (start/refresh), so reap
    # it first; for any other process read its state (Linux /proc) and count a zombie as gone.
    try:
        reaped, _ = os.waitpid(int(pid), os.WNOHANG)
        if reaped:
            return False
    except ChildProcessError:
        pass  # not a child of this process
    except OSError:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="ascii", errors="replace")
        return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return True


def _spawn(command, env, cwd, stdout, stderr):
    """Start a process that outlives the calling shell (e.g. a remote shell session)."""
    if os.name != "nt":
        with open(stdout, "wb") as out, open(stderr, "wb") as err:
            return subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    start_new_session=True).pid
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    with open(stdout, "wb") as out, open(stderr, "wb") as err:
        try:
            return subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    creationflags=flags | 0x01000000).pid  # CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            pass
    # The parent job forbids breakaway: let WMI create the process outside the job.
    line = subprocess.list2cmdline(command) + f' 1>"{stdout}" 2>"{stderr}"'
    script = (
              "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
              "@{CommandLine=$env:RECON_CMDLINE; CurrentDirectory=$env:RECON_CWD}; Write-Output $r.ProcessId")
    result = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                            env={**env, "RECON_CMDLINE": f'cmd /c "{line}"', "RECON_CWD": str(cwd)})
    pid = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if not pid.isdigit() or pid == "0":
        raise ReconError(f"could not start the frontend detached: {result.stderr.strip()}")
    # WMI environments do not inherit ours: the command line carries everything except PYTHONPATH,
    # so the caller passes PYTHONPATH through the editor command itself (see _command).
    return int(pid)


def _appearance(ws, run_dir):
    """(profile path or None, message): the ARS appearance profile of the scene, written into the run directory."""
    try:
        from ars.agent_workflows_verified.scene_tools import render
        path, profile, expected, notes = render.ars_appearance(ws, Path(run_dir) / "ars_appearance.json")
    except Exception as exc:  # the frontend still starts, with ARS's default materials
        return None, f"appearance profile not written ({type(exc).__name__}: {exc}); ARS default materials are shown"
    return path, f"appearance: {len(profile['materials'])} rules for {len(expected)} shapes ({path})"


def _agent_env(agent_dir, names=()):
    """Editor environment for the agent CLI panel: off unless a working directory is given."""
    if not agent_dir:
        return {"ARS_AGENT_TERMINAL": "0"}
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise ReconError(f"--agent-env: not set in this environment: {', '.join(missing)}")
    out = {k: v for k, v in os.environ.items() if k.upper().startswith(AGENT_PREFIX) and v}
    out.update({n: os.environ[n] for n in names})
    out.update({"ARS_AGENT_TERMINAL": "1", AGENT_PREFIX + "CWD": str(agent_dir)})
    return out


def _command(ws, port, run_dir, appearance=None, agent_dir=None, agent_names=()):
    env = ws.env()
    for key in ("view_python", "ars_python", "ars_src"):
        if not env.get(key):
            raise ReconError(f"env config lacks {key}; the frontend cannot start")
    editor_root = env.get("editor_root") or str(Path(env["ars_src"]) / "ars" / "front" / "editor" / "web")
    cache = checked_root(ws.output_root / "cache")
    # `-c` sets sys.path explicitly so the command works without an inherited PYTHONPATH.
    # The appearance and agent panel variables are set here too: a WMI-started process does not inherit our environment.
    look = f"os.environ['ARS_RENDER_APPEARANCE']={str(appearance)!r};" if appearance else ""
    look += "".join(f"os.environ[{k!r}]={v!r};" for k, v in _agent_env(agent_dir, agent_names).items())
    look += f"os.environ[{INSIDE!r}]={str(run_dir)!r};"
    boot = (f"import os,sys,runpy;{look}sys.path.insert(0,{env['ars_src']!r});sys.argv=['ars']+sys.argv[1:];"
            "runpy.run_module('ars',run_name='__main__')")
    return [env["view_python"], "-B", "-c", boot, "editor", str(ws.scene_json),
            "--worker-python", env.get("real_python") or env["ars_python"], "--device", env.get("view_device", "cpu"),
            "--candidate", ws.config["ars"]["candidate"], "--port", str(port), "--editor-root", editor_root,
            "--output-root", str(run_dir), "--cache-root", str(cache), *ws.script_flags(),
            *(["--eager"] if load_json(ws.scene_json).get("fba") is not None else [])]


def start(ws, mode="view", port=None, wait_s=None, agent_dir=None, agent_names=()):
    """Start the frontend on the committed scene; return the URL. Never asserts a mode."""
    agent_names = list(agent_names or []) if agent_dir else []
    if agent_dir:
        agent_dir = Path(agent_dir).resolve()
        if not agent_dir.is_dir():
            raise ReconError(f"--agent-terminal: {agent_dir} is not a directory")
        _agent_env(agent_dir, agent_names)  # fail before stopping a running frontend
    state = load_json(_state_path(ws)) if _state_path(ws).exists() else {}
    if state and _alive(state.get("pid")):
        if _inside(state):
            raise ReconError("this command runs inside the frontend (e.g. from its agent panel); restarting it would "
                             "end this session. Run view.py from outside the frontend")
        stop(ws)
    env = ws.env()
    port = int(port or state.get("port") or env.get("view_port") or 0)
    if not port:
        raise ReconError("no port: pass --port or set view_port in the env config")
    stamp = datetime.datetime.now(TAIPEI).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = checked_root(ws.output_root / "view" / stamp)
    run_dir.mkdir(parents=True)
    stdout, stderr = run_dir / "editor.out.log", run_dir / "editor.err.log"
    appearance, appearance_note = _appearance(ws, run_dir)
    pid = _spawn(_command(ws, port, run_dir, appearance, agent_dir, agent_names),
                 {**os.environ, **_agent_env(agent_dir, agent_names), "PYTHONDONTWRITEBYTECODE": "1"},
                 run_dir, stdout, stderr)
    url, details, deadline = None, {}, time.monotonic() + 90
    while time.monotonic() < deadline and url is None:
        for line in (stdout.read_text(encoding="utf-8", errors="replace").splitlines() if stdout.exists() else []):
            if HTTP_READY in line:
                details = json.loads(line)
                url = details["url"]
        if url is None and not _alive(pid):
            break
        time.sleep(0.5)
    state = {"schema": "scene-recon.view.v1", "pid": pid, "port": port, "mode": mode,
             "mode_enforced": False, "mode_note": "ARS has no read-only/no-history switch yet (dependency D8)",
             "commit": head(ws.root), "url": url, "run_dir": str(run_dir), "artifact_path": details.get("artifact_path"),
             "started_at": now_iso(), "status": "HTTP_READY" if url else "FAILED",
             "appearance": str(appearance) if appearance else None, "appearance_note": appearance_note,
             "agent_terminal": str(agent_dir) if agent_dir else None, "agent_env": agent_names}
    if url is None:
        state["error"] = (stderr.read_text(encoding="utf-8", errors="replace")[-1500:] if stderr.exists() else "") or "no URL within 90 s"
    dump_json(_state_path(ws), state)
    if url:
        state = status(ws, wait_s=float(env.get("view_wait_s", 20) if wait_s is None else wait_s))
    print(f"frontend ({mode}, not enforced: D8): {url or 'FAILED'} worker={state['status']}"
          + (f" error={state.get('error')}" if state.get("error") else ""))
    print(f"  {appearance_note}")
    if agent_dir:
        print(f"  agent panel: on, working directory {agent_dir}"
              + (f", passing {', '.join(agent_names)}" if agent_names else ""))
    if url is None:
        raise ReconError(f"frontend did not start: {state.get('error')}")
    return url


def status(ws, wait_s=0.0):
    """Update the worker startup status from the editor's own artifacts (READY/FAILED/STARTING)."""
    path = _state_path(ws)
    state = load_json(path)
    artifact = Path(state["artifact_path"]) if state.get("artifact_path") else None
    deadline = time.monotonic() + wait_s
    while True:
        if not _alive(state.get("pid")):
            state["status"] = "STOPPED"
        elif artifact and sorted(artifact.glob("editor-ready*.json")):
            state["status"], state["error"] = "READY", None
        elif artifact and sorted(artifact.glob("startup-failure-*.json")):
            failure = load_json(sorted(artifact.glob("startup-failure-*.json"))[-1])
            state["status"], state["error"] = "WORKER_FAILED", f"{failure.get('error_type')}: {failure.get('error')}"
        else:
            state["status"] = "STARTING"
        if state["status"] != "STARTING" or time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    dump_json(path, state)
    return state


def stop(ws):
    path = _state_path(ws)
    if not path.exists():
        return False
    state = load_json(path)
    pid = state.get("pid")
    if _alive(pid):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            import signal
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
    state.update(status="STOPPED", stopped_at=now_iso())
    dump_json(path, state)
    return True


def _inside(state):
    """True when this process was started (directly or not) by the frontend that ``state`` describes."""
    return bool(state.get("run_dir")) and os.environ.get(INSIDE) == state["run_dir"]


def reload_in_place(ws, state):
    """POST /scene/reload to the running editor; its ars.scene-reload.v1 receipt, or None without that endpoint."""
    import urllib.error
    import urllib.parse
    import urllib.request
    parts = urllib.parse.urlsplit(state.get("url") or "")
    if parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost"}:
        return None
    if state.get("appearance"):  # the new worker reads the appearance profile again: refresh it for this commit
        try:
            from ars.agent_workflows_verified.scene_tools import render
            render.ars_appearance(ws, Path(state["appearance"]))
        except Exception as exc:
            print(f"view: appearance profile not refreshed ({type(exc).__name__}: {exc})")
    request = urllib.request.Request(f"http://{parts.netloc}/scene/reload", method="POST",
                                     data=json.dumps({"carry": "unchanged"}).encode(),
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never through a proxy
    try:
        with opener.open(request, timeout=RELOAD_TIMEOUT_S) as response:
            receipt = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):  # HTTPError (404: no endpoint) is a URLError
        return None
    return receipt if isinstance(receipt, dict) and receipt.get("schema") == RELOAD else None


def _reloaded(ws, state, receipt):
    """Record a reload receipt in view.json; return the URL when the scene switched, else None."""
    error = receipt.get("error") or {}
    state.update(last_reload={"status": receipt.get("status"), "request_id": receipt.get("request_id"),
                              "code": error.get("code"), "at": now_iso(), "timing": receipt.get("timing")})
    if receipt.get("status") == "RELOADED":
        carry = receipt.get("carry") or {}
        state.update(commit=head(ws.root), status="READY", error=None)
        dump_json(_state_path(ws), state)
        print(f"view: reloaded in place in {(receipt.get('timing') or {}).get('total_s', 0.):.1f} s "
              f"(unchanged {len(carry.get('unchanged', []))}, moved {len(carry.get('moved', []))}, "
              f"changed {len(carry.get('changed', []))}, new {len(carry.get('new', []))}, removed {len(carry.get('removed', []))})")
        return state.get("url")
    dump_json(_state_path(ws), state)
    print(f"view: scene reload {receipt.get('status')} ({error.get('code')}: {error.get('message')}); "
          "the frontend keeps showing the previous scene")
    return None


def refresh_if_running(ws):
    """Show the new commit in a running frontend: reload it in place, else restart it; return its URL or None."""
    path = _state_path(ws)
    if not path.exists():
        return None
    state = load_json(path)
    if not _alive(state.get("pid")):
        return None
    receipt = reload_in_place(ws, state)
    if receipt is not None and (receipt.get("error") or {}).get("code") not in RESTART_CODES:
        return _reloaded(ws, state, receipt)
    if _inside(state):
        print("view: not restarted (this commit came from inside the frontend, e.g. its agent panel; a restart would "
              "end that session, and this frontend cannot reload in place). It shows the previous commit until "
              "view.py refresh is run from outside.")
        return None
    return start(ws, mode=state.get("mode", "view"), port=state.get("port"), agent_dir=state.get("agent_terminal"),
                 agent_names=state.get("agent_env") or [])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="view", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "refresh", "reload", "stop", "status"])
    parser.add_argument("--scene"); parser.add_argument("--port", type=int)
    parser.add_argument("--mode", choices=["view", "edit"])
    parser.add_argument("--agent-terminal", nargs="?", const="", metavar="DIR",
                        help="start: turn on the editor's agent CLI panel, working in DIR (default: the scene root)")
    parser.add_argument("--agent-env", action="append", default=[], metavar="NAME",
                        help="with --agent-terminal: also pass this environment variable to the editor (repeatable)")
    args = parser.parse_args(argv)
    try:
        ws = Workspace.find(args.scene)
        if args.action == "start":
            agent = None if args.agent_terminal is None else (args.agent_terminal or ws.root)
            start(ws, mode=args.mode or "view", port=args.port, agent_dir=agent, agent_names=args.agent_env)
        elif args.action == "refresh":
            prior = load_json(_state_path(ws)) if _state_path(ws).exists() else {}
            if args.agent_terminal is None:
                agent, names = prior.get("agent_terminal"), args.agent_env or prior.get("agent_env") or []
            else:
                agent, names = args.agent_terminal or ws.root, args.agent_env
            start(ws, mode=args.mode or prior.get("mode", "view"), port=args.port or prior.get("port"),
                  agent_dir=agent, agent_names=names)
        elif args.action == "reload":
            state = load_json(_state_path(ws)) if _state_path(ws).exists() else {}
            if not _alive(state.get("pid")):
                raise ReconError("no running frontend to reload; use view start")
            receipt = reload_in_place(ws, state)
            if receipt is None:
                raise ReconError("the running frontend has no scene reload (older ARS); use view refresh")
            if _reloaded(ws, state, receipt) is None:
                sys.exit(3)
        elif args.action == "stop":
            print("stopped" if stop(ws) else "not running")
        else:
            print(json.dumps(status(ws), indent=1))
    except ReconError as exc:
        print(f"view: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
