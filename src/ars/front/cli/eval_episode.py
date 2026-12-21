"""Bind a single isolated evaluation case to the worker and its policy MCP."""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.backend.codex import CodexAppServer
from ars.front.agent_terminal.session.headless import attach_mcp
from contextlib import ExitStack

from .eval_branch import probe_branch
from .eval_agent import CodexAgent, ReplayAgent
from .eval_recording import RecordingGap, control_ticks, join_arms
from .eval_results import SETUP_OK, failure, write_json
from .eval_runner import run_suite, say
from .eval_thinking import OFF, ThinkingClock, parse
from .eval_tools import EpisodeTools


async def solve(env, observation, agent, case, folder, dry, result):
    started = time.monotonic()
    episode = None

    def cameras():
        use = result["camera_renderer"] = env.camera_use()
        result["fingerprint"] = env.fingerprint
        return use

    seen = cameras()

    def budget():
        nonlocal seen
        if seen and not seen["captured"]:   # the first image settles which renderer draws
            seen = cameras()
        step = env._sample()['step'] - (thinking.steps if thinking else 0)   # of the agent's own actions
        episode.action_steps = step
        episode.steps_left = max(0, env.task.max_steps - step) if env.task.max_steps is not None else "uncapped"
        return "budget" if episode.steps_left == 0 else None

    policy = None
    thinking = None if dry or agent.thinking_time == OFF else ThinkingClock(agent.thinking_time, env.task.scene.control_hz)
    if dry:
        if not case.replay or not case.replay.is_file():
            result.update(verdict="replay_unavailable", reason="missing applied control recording")
            return
        if case.replay.suffix == ".npz" and replay_stream(env, case.replay, started, result):
            return
        if case.replay.suffix == ".npz":
            spec = env.spec()
            try:
                mounts = {s["instance"]: s["mount_pose"] for s in env.sites if s["tcp"] == "default"}
                ticks, space = control_ticks(case.replay, spec["limits"], mounts)
            except RecordingGap as exc:
                result.update(verdict="replay_unavailable", reason=str(exc))
                return
            who = dict(robot=spec["robots"][0])
            if len(spec["robots"]) > 1:
                who = dict(arms={f"arm{i}": dict(robot=robot) for i, robot in enumerate(spec["robots"], 1)})
                ticks = join_arms(ticks, who["arms"])
            policy = dict(schema="ars.agent-policy.v1", **who,
                          cameras=spec["cameras"], action_space=space, eef=dict(mode="absolute"))
            result["replay_action_space"] = space
        else:
            ticks = [[call] for call in json.loads(case.replay.read_text(encoding="utf-8"))]
        adapter = ReplayAgent(ticks, env)
    else:
        adapter = CodexAgent(deny_read=(folder.parent.resolve(), env.context.path.resolve(),
                                        Path(env.worker.ready["access_file"]).resolve().parent))

    with (folder / "tools.jsonl").open("a", encoding="utf-8") as log, \
            (folder / "transcript.jsonl").open("a", encoding="utf-8") as transcript:
        def wrap(tools, access):
            nonlocal episode
            tools.clock_runs = thinking is not None
            episode = EpisodeTools(tools, access, log, agent, budget, transcript, thinking)
            return episode

        async with attach_mcp(env, policy=policy, wrap_tools=wrap) as endpoint:
            episode.url, episode.token = endpoint.url, endpoint.token
            episode.workspace = endpoint.workspace
            episode.task_text = observation["instruction"]

            def save_progress():
                result.update(continuation_nudges=episode.nudges, gave_up=episode.verdict == "gave_up",
                              usage=episode.usage, tool_calls=episode.count, solver_wall_s=time.monotonic()-started,
                              **(dict(thinking_time=dict(thinking.record(), action_steps=episode.action_steps)) if thinking else {}))
                write_json(folder / "result.json", result)

            episode.save_progress = save_progress
            try:
                budget()
                result["agent_started"] = not dry
                write_json(folder / "result.json", result)
                async with asyncio.timeout(agent.deadline - time.monotonic()):
                    result["verdict"] = await adapter.solve(episode, agent, endpoint.workspace)
                if result["verdict"] == "infra_failure" and episode.error:
                    result["error"] = episode.error
            except TimeoutError:
                result["verdict"] = "wall_budget"
            finally:
                save_progress()

    cameras()
    status, usage = env._evaluation()
    result["leaves"] = status.leaves
    if status.success:
        step = usage.get('first_success_step', status.step)
        result["first_success"] = dict(step=step, sim_s=step/env.task.scene.control_hz,
                                       wall_s=usage.get('first_success_wall_s', time.monotonic()-started))
    if result["verdict"] == "finished":
        result["verdict"] = "success" if status.success else "unsolved"
    result["health"] = env.health()



def replay_stream(env, samples, started, result):
    """Solvability replay of a recording that holds its applied control stream: re-issue it through the control stack
    of this branch (app.evaluation.control_replay), no agent and no policy tools. False: recorded without one."""
    from ars.app.evaluation.control_replay import run_stream, stream_of
    try:
        stream = stream_of(samples)
    except ValueError as exc:
        result.update(verdict="replay_unavailable", reason=str(exc))
        return True
    if stream is None:
        return False
    result["replay_mode"] = "control_stream"
    status = run_stream(env, samples, stream)
    first = status.step if status.success else None
    if first is not None:
        result["first_success"] = dict(step=first, sim_s=first/env.task.scene.control_hz, wall_s=time.monotonic()-started)
    result["leaves"] = status.leaves
    if status.success:
        result["verdict"] = "success"
    elif status.done:
        result.update(verdict="budget" if status.reason.startswith("budget:") else "failed", reason=status.reason)
    else:
        result.update(verdict="failed", reason="the recorded control stream ended before the Goal was met")
    result["health"] = env.health()
    return True


def execute(agent, case, folder, dry, result, begin):
    result["failure_stage"] = "open"
    with ExitStack() as stack:
        env = stack.enter_context(open_env(case.source, EnvConfig(
            device=case.device, camera_renderer=case.camera_renderer, camera_renderer_default="auto"),
            started=lambda path: say(f"simulation log: {path}")))
        observation, _ = env.reset(case.seed)
        result["start_state"] = env.start_state  # the drawn start; `fallback` when every draw was rejected
        if dry:
            env, observation, _ = stack.enter_context(probe_branch(env, case.source))
        result["fingerprint"] = env.fingerprint
        if not dry and env.spec()["cameras"]:
            env.render()   # compiles the renderer before the agent's time starts
        result.pop("failure_stage")
        agent = begin()
        try:
            asyncio.run(solve(env, observation, agent, case, folder, dry, result))
        except Exception as exc:
            result.update(verdict="infra_failure", error=failure(type(exc).__name__, exc), failure_stage="solve")
        if result["verdict"] == "replay_unavailable":
            return
        cameras = env.spec()["cameras"]
        samples = env._trial("replay_evidence")   # minutes for a long episode, so without the connection's time limit
        scene, cache, device = env.task.scene_path, env.context.cache, env.fingerprint["device"]
    result["episode_verdict"] = result["verdict"]
    write_json(folder / "result.json", result)
    try:
        render_video(samples, scene, cameras, device, cache, folder, result)
    except Exception as exc:
        result.update(verdict="infra_failure", video_error=failure(type(exc).__name__, exc))
        result.setdefault("failure_stage", "render")


def render_video(samples, scene, cameras, device, cache, folder, result):
    """The episode's videos with this host's final-video renderer; on a host without CUDA, which Nyx and OVRTX need,
    with newton_warp on the CPU."""
    import json
    import warp as wp
    from ars.agent_workflows_verified.scene_tools import final_video
    from ars.app.runtime.media.recording import render_recording
    from ars.base.project.loading import load_project
    from ars.base.project.media import Video
    from ars.world.render.registry import host_choice

    device = "cuda:0" if device == "cpu" else device
    if not wp.is_cuda_available():
        names = cameras or ["overview"]
        paths = {name: folder / ("final.mp4" if name == "overview" else f"{name}.mp4") for name in names}
        infos = render_recording(samples, paths, scene=scene, renderer="newton_warp", device="cpu", cache=cache, overlay=False)
        videos = [dict(camera=name, video=path.name, summary=path.name+".json", frames=infos[name]["frames"],
                       status=infos[name]["status"]) for name, path in paths.items()]
        result.update(video=videos[0]["video"], renderer="newton_warp", cameras=names, videos=videos,
                      renderer_note="no CUDA device: drawn on the CPU by newton_warp")
    elif cameras:
        record = final_video.render(scene, samples, folder, render_recording=render_recording,
                                    video_writer=Video, load_project=load_project,
                                    host_choice=host_choice, device=device, cache=cache)
        videos = record["videos"]
        primary = record["tile"] or videos[0]
        note = "; ".join(filter(None, (record["renderer_choice"]["note"], *record["fallback"])))
        result.update(video=primary["video"], renderer=record["renderer"], renderer_note=note,
                      cameras=[v["camera"] for v in videos], videos=videos)
    else:
        path = folder / "final.mp4"
        info = render_recording(samples, path, scene=scene, cameras=["overview"], device=device, cache=cache)
        videos = [dict(camera="overview", video=path.name, summary=path.name+".json",
                       frames=info["frames"], status=info["status"])]
        result.update(video=path.name, renderer=info["renderer"], renderer_note=info["renderer_choice"]["note"],
                      cameras=["overview"], videos=videos)
    for video in videos:
        path = folder / video["summary"]
        info = json.loads(path.read_text(encoding="utf-8"))
        write_json(path, {k: info[k] for k in ("renderer", "video_sha256", "cameras", "size", "fps",
                                               "frames", "duration_s", "content_frames", "status")})
    result["video_status"] = "PASS" if all(v["status"] == "PASS" for v in videos) else "FAIL"


def main(argv):
    parser = argparse.ArgumentParser(prog="ars eval run")
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="run the scripted solvability replay")
    modes.add_argument("--plumbing-only", action="store_true", help="check the environment and policy endpoint; attempts no "
                       "task (verdicts setup_ok, setup_failed)")
    parser.add_argument("--camera-renderer", metavar="ID", help="renderer of the agent's cameras: auto (OVRTX, else Nyx, else "
                        "newton_warp, by host and scene) or a renderer id; wins over the suite's camera_renderer and the "
                        "scene's; auto when none is named")
    parser.add_argument("--thinking-time", metavar="MODE", help="let the simulation go on while the agent thinks: off (the default), "
                        "wall or wall:<factor> for the measured time between two calls, "
                        "tokens:<seconds> per 1000 output tokens; wins over the suite's thinking_time")
    args = parser.parse_args(argv)
    from .eval_suite import renderer
    try:
        renderer(args.camera_renderer)
        if args.thinking_time is not None and parse(args.thinking_time) and (args.dry_run or args.plumbing_only):
            raise ValueError("--thinking-time needs an agent; it does nothing with --dry-run or --plumbing-only")
    except ValueError as exc:
        parser.error(str(exc))
    if not (args.dry_run or args.plumbing_only):
        _, error = CodexAppServer.locate(os.environ)
        if error:
            print(f"ars eval run: Codex CLI not found: {error}. Nothing was run. Install the Codex CLI, or set "
                  "ARS_AGENT_TERMINAL_CODEX to the absolute path of its executable (SETUP.md, section 4.6). "
                  "--plumbing-only and --dry-run need no Codex.", file=sys.stderr)
            return 2
    from .eval_plumbing import plumbing
    rows = run_suite(args.suite, args.output.resolve(), args.dry_run or args.plumbing_only,
                     plumbing if args.plumbing_only else execute, args.camera_renderer, args.thinking_time,
                     setup_only=args.plumbing_only)
    return int(any(r["verdict"] not in ("success", SETUP_OK, "replay_unavailable") for r in rows))
