"""Run the fixed checkers on the committed scene, print a short per-module summary, then the scorecard --failing view.

  main([--scene S] [--only static,mj,scan,ars,overlay,video,task,final] [--no-scorecard] [--id PHY-01,ROB-03]], rubric)
      --id: only the modules that write these items, and only their scorecard rows. The agent's checks command
      (driver/checks.py) calls it with its rubric; there is no command line of its own.
      --world-request DEVICE prints the editor worker's check world job of this run (JSON, or null) and runs nothing;
      --world-results DIR uses that job's results (checks/world.py); --world-job JSON ({dir, device, **request}) uses
      the results of that job while the worker still runs it. The ars_checks tool passes --world-request, then --world-job.

Verdicts go to <output root>/runs/<scene>/<commit>/verdicts/<module>.json, details to details/<module>.json.
"""
from ars.base.process.watched import emit_progress
import argparse
import json
import sys
import time

from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.checks import MODULES, module_items, pre_trial, reuse, world as check_world
from ars.agent_workflows_verified.checks.common import Context, summary
from ars.agent_workflows_verified.scene_tools.workspace import ReconError

# Rows a module writes beside its MODULE_ITEMS (checks/final.py's seal-time GEN-06 and COL-01): --id runs it too.
ALSO_WRITES = {"final": frozenset({"COL-01", "GEN-06"})}


def checker_module(name):
    """Checker modules load lazily (mj needs MuJoCo, scan needs trimesh): only the ones asked for are imported."""
    if name == "static":
        from ars.agent_workflows_verified.checks import static as module
    elif name == "mj":
        from ars.agent_workflows_verified.checks import mj as module
    elif name == "scan":
        from ars.agent_workflows_verified.checks import scan as module
    elif name == "ars":
        from ars.agent_workflows_verified.checks import ars as module
    elif name == "overlay":
        from ars.agent_workflows_verified.checks import overlay as module
    elif name == "video":
        from ars.agent_workflows_verified.checks import video as module
    elif name == "task":
        from ars.agent_workflows_verified.checks import task as module
    elif name == "final":
        from ars.agent_workflows_verified.checks import final as module
    else:
        raise ValueError(f"unknown checker module {name}")
    return module


def run(scene=None, only=MODULES, quiet=False, phase="all", rubric=None, progress=None, reuse_verdicts=False,
        world=None, world_request=None, world_job=None):
    """`rubric`: the calling agent's rubric (Context; required). `progress(line)` gets the commit and scene root the
    run is bound to when it starts, then each module's summary line as soon as the module ends. `reuse_verdicts` keeps a module's verdict file (this commit's, or another commit's copied
    here) when its reuse record still matches (checks/reuse.py) instead of running the module again. `world_request`
    (a device): print the check world job and run nothing; `world`: the directory of its results; `world_job`: that
    job ({dir, device, **request}) while the worker still runs it; with `reuse_verdicts` the job leaves out the
    modules that will be reused."""
    if phase not in ("all", "pre-trial"):
        raise ValueError("unknown check phase")
    ctx = Context(scene, rubric)
    profile = ctx.ws.config.get("profile", {"id": "video-task"})["id"]
    # Pre-trial runs every module holding a profile pre_trial item in full (task keeps its pre-trial branch) and keeps
    # only those items.
    items = pre_trial(profile)
    if phase == "pre-trial":
        only = [name for name in only if module_items()[name] & items and name in profiles.load(profile)["checks"]]
    ctx.modules = only
    ctx.phase = phase
    ctx.pre_trial = items if phase == "pre-trial" else None
    suffix = ".pre-trial" if phase == "pre-trial" else ""
    if world_request is not None:
        if reuse_verdicts:  # the worker's check world serves only the modules that will run
            ctx.modules = [name for name in only if (name == 'ars' and 'probe_s' in ctx.thresholds.get('ARS-03', {}))
                           or reuse.find(ctx, name, suffix) is None]
        print(json.dumps(check_world.request(ctx, world_request)))
        return ctx
    if world is not None:
        ctx.world = check_world.load(world, ctx)
        if ctx.world is None:
            print("checks: world results not for this commit: subprocess lanes", file=sys.stderr, flush=True)
    elif world_job is not None:
        ctx.world = check_world.running(world_job, ctx)
        if ctx.world is None:
            print("checks: world job not for this commit: subprocess lanes", file=sys.stderr, flush=True)
    if progress:
        progress(f"commit {ctx.commit} in {ctx.ws.root}")
    lines = [f"commit {ctx.commit[:12]} tree {ctx.tree[:12]}  outputs: {ctx.run_dir}"]
    for name in only:
        module, started = checker_module(name), time.monotonic()
        found = reuse.find(ctx, name, suffix) if reuse_verdicts else None
        if found is not None:
            previous, data = found
            if previous.parent.parent != ctx.run_dir:  # another commit's verdicts, its inputs unchanged
                path = reuse.adopt(ctx, name, previous, data, suffix)
                how = f"reused from commit {data['commit'][:12]}: same inputs"
            else:
                path, how = previous, "reused: same commit and inputs"
            if path is not None:
                lines.append(summary(name, data["verdicts"], path, items=ctx.items) + f"  ({how})")
                if progress:
                    progress(f"{lines[-1]}  ({time.monotonic() - started:.0f} s)")
                continue
        batch = sorted(module_items()[name] | ALSO_WRITES.get(name, frozenset())) or [name]
        for item in batch:
            emit_progress(item, 0, 1, started)
        try:
            with reuse.track(ctx):
                path, verdicts = module.run(ctx, phase=phase) if phase != "all" and name == "task" else module.run(ctx)
        except Exception as exc:  # one module crashing leaves its items unknown in the scorecard
            lines.append(f"[{name}] checker crashed: {type(exc).__name__}: {exc}")
            continue
        finally:
            for item in batch:
                emit_progress(item, 1, 1, started)
        if name == "overlay":
            lines.append(f"[overlay] evidence images -> {ctx.run_dir / 'overlays'}")
        else:
            lines.append(summary(name, verdicts, path, items=ctx.items))
        if progress:
            progress(f"{lines[-1]}  ({time.monotonic() - started:.0f} s)")
    if not quiet:
        print("\n".join(lines))
    return ctx


def main(argv=None, rubric=None):
    parser = argparse.ArgumentParser(prog="checks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene")
    parser.add_argument("--phase", choices=("all", "pre-trial"), default="all")
    parser.add_argument("--only", default=",".join(MODULES))
    parser.add_argument("--no-scorecard", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--id", help="comma-separated rubric item ids")
    parser.add_argument("--reuse", action="store_true",
                        help="keep a module's verdicts (of this commit, or of another when it is not bound to one) "
                             "when nothing it read changed (checks/reuse.py)")
    parser.add_argument("--world-request", metavar="DEVICE")
    parser.add_argument("--world-results", metavar="DIR")
    parser.add_argument("--world-job", metavar="JSON", type=json.loads)
    args = parser.parse_args(argv)
    only = [m for m in args.only.split(",") if m]
    unknown = set(only) - set(MODULES)
    if unknown:
        parser.error(f"unknown modules {sorted(unknown)}")
    ids = [i for i in (args.id or "").split(",") if i]
    if ids:
        only = [m for m in only if (module_items()[m] | ALSO_WRITES.get(m, frozenset())) & set(ids)]
        if not only:
            parser.error(f"no checker module writes {ids}")
    try:
        run(args.scene, only, quiet=not (args.no_scorecard or args.verbose), phase=args.phase, rubric=rubric,
            progress=lambda line: print(f"checks: {line}", file=sys.stderr, flush=True), reuse_verdicts=args.reuse,
            world=args.world_results, world_request=args.world_request, world_job=args.world_job)
        if not args.no_scorecard and args.world_request is None:
            from ars.agent_workflows_verified.scene_tools import scorecard
            scorecard.main(["--failing", "--phase", args.phase] + (["--verbose"] if args.verbose else []) + (["--scene", args.scene] if args.scene else [])
                           + (["--id", ",".join(ids)] if ids else []), rubric=rubric)
    except ReconError as exc:
        print(f"checks: {exc}", file=sys.stderr)
        sys.exit(2)

