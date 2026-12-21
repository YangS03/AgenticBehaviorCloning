"""Run each suite entry in a fresh process and retain partial results after a crash."""
from contextlib import closing
from dataclasses import replace
import json
import multiprocessing
import os
import signal
import sys
import time

from ars.base.contracts.protocol.visual import LOAD_BUDGETS
from ars.base.process.watched import kill_tree

from .eval_results import SETUP_FAILED, SETUP_OK, failure, summarize, write_json
from .eval_suite import load

# To prepare a case, before its wall limit starts: the worker start, then OVRTX shaders, over an hour on a first run.
SETUP_S = LOAD_BUDGETS['startup_total_s'] + 7200


def say(text):
    print("ars eval run: " + text, file=sys.stderr, flush=True)


def run_case(agent, case, folder, dry, initial, execute, ready):
    created = time.monotonic()

    def begin():
        """The case is prepared: its wall limit starts now. The agent with its deadline."""
        now = time.monotonic()
        result["preparation_s"] = round(now - created, 3)
        say(f"{folder.name} is ready after {now - created:.0f} s; its limit of {agent.wall_s} s starts now")
        ready.set()
        return replace(agent, deadline=now + agent.wall_s)

    if os.name != "nt":
        os.setsid()
    result = dict(initial)
    try:
        execute(agent, case, folder, dry, result, begin)
    except Exception as exc:
        result.update(verdict="infra_failure", error=failure(type(exc).__name__, exc))
    write_json(folder / "result.json", result)


def run_suite(path, root, dry, execute, camera_renderer=None, thinking_time=None, setup_only=False):
    """One result per case. setup_only (--plumbing-only): no task is attempted, so each verdict is SETUP_OK or SETUP_FAILED,
    whatever ended the case (an error, the wall limit, a crash); `reason` or `error` says which."""
    config, cases = load(path, camera_renderer, thinking_time)
    root.mkdir(parents=True, exist_ok=False)
    results = []
    remaining = config.input_remaining
    say("the first run on a machine compiles the physics (about a minute) and, with OVRTX, the renderer (several minutes); "
        "this does not count against the wall limit")
    for n, case in enumerate(cases, 1):
        folder = root / f"{n:04d}-{case.name}"
        folder.mkdir()
        (folder / "tools.jsonl").touch()
        result = dict(schema="ars.eval-result.v1", id=case.name, folder=folder.name, seed=case.seed,
                      repeat=case.repeat, adapter="none" if setup_only else "replay" if dry else config.adapter,
                      model=None if dry else config.model, effort=None if dry else config.effort,
                      verdict="infra_failure", first_success=None, leaves=None, health=None,
                      video=None, usage=None, tool_calls=0, continuation_nudges=0, gave_up=False)
        if dry:
            result["usage"] = dict(input=0, cached_input=0, output=0)
        say(f"case {n} of {len(cases)}: {case.name}, seed {'default' if case.seed is None else case.seed}, repeat {case.repeat}. "
            f"Preparing the simulation. Results: {folder}")
        started = time.monotonic()
        spawn = multiprocessing.get_context("spawn")
        ready = spawn.Event()
        with closing(spawn.Process(target=run_case, args=(replace(config, input_remaining=remaining), case, folder, dry, result,
                                                          execute, ready))) as process:
            process.start()
            while process.is_alive() and not ready.is_set() and time.monotonic() - started < SETUP_S:
                process.join(.2)
            if ready.is_set():
                process.join(config.wall_s)
            timed_out = process.is_alive()
            if timed_out:
                # The isolated child owns its process group. Its worker also watches the owner pipe.
                if os.name == "nt":
                    kill_tree(process.pid)
                else:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        process.kill()  # child may still be importing, before setsid
                process.join()
            process_failed = bool(process.exitcode)
            receipt = folder / "result.json"
            if receipt.exists():
                result = json.loads(receipt.read_text(encoding="utf-8"))
            if timed_out:
                result.update(**dict(verdict="wall_budget", reason="environment wall limit") if ready.is_set() else
                              dict(verdict="infra_failure", reason=f"not prepared within {SETUP_S} s"))
            elif process_failed:
                result.update(error=f"worker_exit_{process.exitcode}", verdict="infra_failure")
        if setup_only and result["verdict"] != SETUP_OK:
            result["verdict"] = SETUP_FAILED
        result["wall_s"] = round(time.monotonic() - started, 3)
        write_json(folder / "result.json", result)
        say(f"{folder.name}: {result['verdict']} after {result['wall_s']:.0f} s")
        results.append(result)
        abort = None
        if remaining is not None and not dry:
            usage = result["usage"] or {}
            if usage.get("input") is None and result.get("agent_started"):
                abort = "input_usage_unknown"
            else:
                remaining -= usage.get("input") or 0
                if remaining <= 0 or result["verdict"] == "suite_input_budget":
                    abort = "suite_input_budget"
        summarize(root, results, abort)
        if abort:
            break
    print((root / "summary.md").read_text(encoding="utf-8"), flush=True)
    say(f"summary: {root / 'summary.md'}")
    return results
