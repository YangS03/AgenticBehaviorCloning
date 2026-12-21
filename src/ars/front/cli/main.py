"""The `ars` command line: argparse for every subcommand; each command imports its execution dependencies only when it runs."""
import argparse
import json
import os
from pathlib import Path
import sys


def pipeline_ports():
    from ars.base.project.bundle import open_scene
    from ars.base.project.loading import load_project
    from functools import partial
    from types import SimpleNamespace
    from ars.front.agent_terminal.backend.select import kill_tree
    from ars.front.agent_terminal.tools.core import TOOLS
    from ars.front.editor.server import EditorStartup, create_app
    from ars.base.records.artifacts import RunContext
    from ars.app.runtime.session.process import SparePool, current_interpreter, spare_enabled
    from ars.world.render.scene import tessellate
    from ars.app.runtime.session.visual_resources import resource_path
    from ars.base.tasks.definition import TaskError
    from ars.base.project.scene_repo import SceneRepo
    from ars.base.project.bundle import canonical, evidence_identity, import_robot
    from ars.base.project.sealed_scene import read_scene_manifest, read_scene_plan_id, read_scene_rest
    from ars.world.robots.manager import RobotManager
    from ars.base.project.store import ProjectStore
    from ars.world.robots.library.provision import resolve, scene_robot_specs
    from ars.world.robots.parts.provision import draw_record, provision
    from ars.world.robots.bindings import replay_defaults, prepare_ik_inputs
    from ars.world.physics.core.execution.health import grade_records
    from ars.front.agent_terminal.session.session_log import interventions
    from ars.front.agent_terminal.tools.core import command, compose
    from ars.app.evaluation.online import OnlineEvaluator
    from ars.base.project.exec_file import pack_exec
    from ars.base.tasks.definition import Goal
    from ars.base.project.plan import read_plan, read_plan_object
    from ars.base.tasks.goals import goal_moments
    from ars.app.runtime.session.commands import command_class
    from ars.front.agent_terminal.tools.warm_python import interpreter as warm_python
    from ars.world.render.registry import host_choice
    return SimpleNamespace(warm_python=warm_python, renderer_choice=host_choice, kill_tree=kill_tree, tools=TOOLS, EditorStartup=EditorStartup,
        create_app=create_app, RunContext=RunContext, current_interpreter=current_interpreter,
        SparePool=SparePool, spare_enabled=spare_enabled,
        TaskError=TaskError, SceneRepo=SceneRepo, canonical=canonical,
        evidence_identity=partial(evidence_identity, robot_manager=RobotManager),
        import_robot=partial(import_robot, robot_manager=RobotManager), read_scene_manifest=read_scene_manifest, read_scene_plan_id=read_scene_plan_id, read_scene_rest=read_scene_rest,
        ProjectStore=ProjectStore, tessellate=tessellate, resource_path=resource_path, provision_robots=provision, resolve_robots=resolve, draw_record=draw_record,
        replay_defaults=replay_defaults, prepare_ik_inputs=prepare_ik_inputs, grade_records=grade_records,
        # policy_agent rollout: worker commands, TCP poses, hint records, plan-step goals, the .arsexec archive
        worker_command=command, compose_pose=compose, interventions=interventions, OnlineEvaluator=OnlineEvaluator,
        Goal=Goal, pack_exec=pack_exec, open_scene=open_scene, load_project=load_project, scene_robot_specs=scene_robot_specs,
        read_plan=read_plan, read_plan_object=read_plan_object, goal_moments=goal_moments, command_class=command_class)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    command = argv[0] if argv else ""
    if argv[:2] == ["eval", "run"]:
        from .eval_episode import main as eval_suite
        return eval_suite(argv[2:])
    if command == "control-probe":
        from ars.front.cli.control_probe import main as control_probe
        return control_probe(argv[1:])
    if command == "settle-start":
        from ars.front.cli.settle_start import bake
        print(json.dumps(bake(Path(argv[1]), json.loads(argv[3]), argv[2], **json.loads(argv[4]))))
        return 0
    if command == "stability-coupled":
        from ars.front.cli.stability_watch import sealed_coupled
        row = sealed_coupled(Path(argv[1]), argv[2])
        Path(argv[3]).write_text(json.dumps(row))
        return 0
    if command == "stability-watch":
        from ars.front.cli.stability_watch import run
        return run(*argv[1:])
    if command in ("knowledge", "tree"):  # fast path: agent tools call this once per query, so skip the full parser
        from ars.agent_workflows_verified.knowledge.cli import main as knowledge
        return knowledge(argv[1:])
    if command == "docs":  # same fast path; the tool registry is injected (agent_workflows may not import adapters)
        from ars.front.agent_terminal.tools.core import TOOLS
        from ars.agent_workflows_verified.knowledge.where import main as docs
        return docs(argv[1:], registry=TOOLS)
    if command == "checkpoint":  # fast path: format v3 directories only, no physics import
        from ars.base.records.checkpoint.store import main as checkpoint
        return checkpoint(argv[1:])
    if command == "render-view":  # fast path: one WORKBENCH view or section of a scene root (ars_recording_render section)
        from ars.agent_workflows_verified.scene_tools.rendering.section import main as render_view
        return render_view(argv[1:])
    if command == "render-final":  # its own parser: a finished run's final video again, with the seal settings
        from ars.agent_workflows_verified.scene_tools.final_video import child_command, main as render_final
        from ars.base.project.media import Video
        from ars.app.runtime.media.recording import render_recording
        from ars.base.project.loading import load_project
        from ars.world.render.registry import host_choice
        return render_final(argv[1:], render_recording=render_recording, video_writer=Video, load_project=load_project,
                            host_choice=host_choice, part_command=child_command())
    if command == "render-stills":  # fast path: scene-mode final settled stills, side-by-side pairs and contact sheet
        from ars.agent_workflows_verified.scene_tools.final_stills import main as render_stills
        from ars.app.runtime.control.articulation import describe_articulations
        from ars.app.runtime.media.recording import render_recording
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        from ars.world.render.registry import host_choice
        return render_stills(argv[1:], render_recording=render_recording, load_project=load_project,
                             compile_scene=compile_scene, describe_articulations=describe_articulations, host_choice=host_choice)
    if argv[:2] == ["robots", "gripper-checklist"]:  # hidden: part verification worker, request JSON on stdin
        from ars.app.evaluation.robots.gripper_checklist import main as gripper_checklist
        gripper_checklist(json.load(sys.stdin))
        return 0
    parser = argparse.ArgumentParser(prog="ars")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("knowledge", help="query the knowledge tree (see: ars knowledge --help)")
    commands.add_parser("tree", help="any ars.ktree.v2 tree: query, sample, links, impact (see: ars tree --help)")
    commands.add_parser("docs", help="where a tool, tree node or feature is described (see: ars docs where --help)")
    commands.add_parser("checkpoint", help="inspect, verify, diff, prune and export checkpoints/ directories "
                        "(see: ars checkpoint --help)")
    commands.add_parser("render-final", help="render a finished run's final video again as the seal does "
                        "(see: ars render-final --help)")
    commands.add_parser("render-stills", help="render settled final stills, side-by-side pairs and contact sheet "
                        "(see: ars render-stills --help)")
    from ars.front.cli.robots import add_parser as add_robots_parser
    add_robots_parser(commands)
    inputs = commands.add_parser("inputs", help="derive pipeline input directories (dataset converters: examples/converters/real2sim-inputs)")
    input_ops = inputs.add_subparsers(dest="operation", required=True)
    withhold = input_ops.add_parser("withhold-robot", help="a video-replay-compose copy of a converted replay input (robot withheld)")
    withhold.add_argument("input", type=Path)
    withhold.add_argument("--out", type=Path, required=True)
    from ars.agent_workflows_verified.driver.input_edit import add_parsers as add_input_edit_parsers
    add_input_edit_parsers(input_ops)
    replay = commands.add_parser("replay", help="replay a reference recording through an online episode")
    replay.add_argument("scene", type=Path)
    replay.add_argument("reference", type=Path)
    replay.add_argument("--out", type=Path)
    replay.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    pipeline = commands.add_parser("pipeline", help="unattended recon and seal; sealed-scene episodes on request")
    pipeline_ops = pipeline.add_subparsers(dest="operation", required=True)
    pipeline_run = pipeline_ops.add_parser("run")
    pipeline_run.add_argument("--input", type=Path, required=True)
    pipeline_run.add_argument("--run-dir", "--out", dest="out", type=Path, required=True, help="pipeline run directory")
    pipeline_run.add_argument("--episodes", type=int, default=1)
    pipeline_run.add_argument("--gpu", type=int, default=0)
    pipeline_run.add_argument("--budget-file", type=Path)
    pipeline_run.add_argument("--agent-proxy")
    pipeline_run.add_argument("--renderer-preference", choices=("auto", "ovrtx", "nyx"),
                              help="this run's default renderer (sets ARS_RENDERER_PREFERENCE for the run and its "
                                   "tools; default: the host's, else auto = OVRTX where installed and the scene allows)")
    pipeline_run.add_argument("--stages", help="comma-separated ordered prefix of recon,seal,episodes,review,assemble; "
                                                "review may be left out "
                                                "(default: recon,seal; the later ones collect teacher/student episodes)")
    pipeline_run.add_argument("--mode", choices=("full", "scene"), default=None,
                              help="human2sim run mode: full (default: scene + card + goal + plan + trial) or "
                                   "scene (seal right after scene reconstruction with static renders)")
    pipeline_run.add_argument("--reseal", action="store_true",
                              help="bind and seal-gate the last successful trial of a blocked recon stage without an "
                                   "agent session, then run the remaining stages")
    pipeline_run.add_argument("--keep-intermediate", action="store_true", default=None,
                              help="keep intermediate files (check-run copies, caches, worker step data, episode "
                                   "arrays) for debugging; default: removed when the run ends (also ARS_KEEP_INTERMEDIATE=1)")
    pipeline_run.add_argument("--keep-checkpoints", choices=("none", "referenced", "all"), default=None,
                              help="run-end checkpoint retention, independent of --keep-intermediate: none removes "
                                   "every checkpoints/ directory, referenced (default) keeps those an episode outcome "
                                   "names, all keeps everything (also ARS_KEEP_CHECKPOINTS)")
    pipeline_run.add_argument("--session-blobs", action="store_true",
                              help="also pack the agent session blobs into scene.arsrecon (see ars recon pack)")
    profile = commands.add_parser("profile", help="a pipeline run's timing profile (profile.json, written when the run ends)")
    profile_ops = profile.add_subparsers(dest="operation", required=True)
    profile_ops.add_parser("show", help="where one run's time went").add_argument("run", type=Path, help="run directory or profile.json")
    profile_diff = profile_ops.add_parser("diff", help="two runs' profiles side by side")
    profile_diff.add_argument("a", type=Path, help="run directory or profile.json")
    profile_diff.add_argument("b", type=Path, help="run directory or profile.json")
    from ars.front.cli.assets import add_parser as add_assets_parser
    add_assets_parser(commands)
    agent = commands.add_parser("agent", help="agent terminal helpers")
    agent_ops = agent.add_subparsers(dest="operation", required=True)
    agent_rollout = agent_ops.add_parser("rollout", help="collect curated trajectories from a sealed scene")
    agent_rollout.add_argument("--scene", type=Path, required=True)
    agent_rollout.add_argument("--task", type=Path, required=True, help="the task.json a pipeline run writes beside its sealed scene")
    agent_rollout.add_argument("--roles", choices=("teacher", "teacher+student"), default="teacher+student")
    agent_rollout.add_argument("--episodes", type=int, default=1)
    agent_rollout.add_argument("--out", type=Path, required=True)
    agent_rollout.add_argument("--agent-proxy")
    agent_rollout.add_argument("--gpu", type=int, default=0)
    agent_export = agent_ops.add_parser("export", help="export recorded agent sessions and referenced blobs")
    agent_export.add_argument("run_dir", type=Path)
    agent_export.add_argument("--out", type=Path, required=True)
    agent_export.add_argument("--session", type=int)
    agent_policy = agent_ops.add_parser("policy", help="policy session files (ars.agent-policy.v1)")
    policy_ops = agent_policy.add_subparsers(dest="policy_operation", required=True)
    policy_init = policy_ops.add_parser("init", help="write a checked policy file from the shipped template")
    policy_init.add_argument("--scene", type=Path, help="scene JSON: bind its only robot (or --robot among its robots)")
    policy_init.add_argument("--robot", help="robot instance name")
    policy_init.add_argument("--action-space", choices=["eef", "joint"], default="eef")
    policy_init.add_argument("--out", type=Path, required=True, help="new policy file (never overwritten)")
    run = commands.add_parser("run", help="compile, step, save and reset a P1 rigid scene")
    run.add_argument("config", type=Path)
    run.add_argument("--profile", type=Path)
    run.add_argument("--steps", type=int, default=50)
    run.add_argument("--device", required=True)
    run.add_argument("--eager", action="store_true")
    run.add_argument("--candidate", required=True)
    run.add_argument("--output-root", type=Path)
    run.add_argument("--cache-root", type=Path)
    run.add_argument("--step-progress", action="store_true", help="report each completed control step")
    run.add_argument("--bake-start", action="store_true")
    run.add_argument("--checkpoints", action="store_true")
    run.add_argument("--allow-ik-objectives", action="store_true", help="execute scene-declared Python (IK objectives, behaviour scripts)")
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("task", type=Path)
    evaluate.add_argument("--actions", type=Path, required=True)
    evaluate.add_argument("--episodes", type=int, default=1)
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--worlds", type=int, default=0)
    evaluate.add_argument("--device", required=True)
    evaluate.add_argument("--candidate", required=True)
    evaluate.add_argument("--eager", action="store_true")
    evaluate.add_argument("--output-root", type=Path)
    evaluate.add_argument("--cache-root", type=Path)
    trajectories = commands.add_parser("trajectories", help="export expert trajectories")
    trajectory_ops = trajectories.add_subparsers(dest="operation", required=True)
    trajectory_export = trajectory_ops.add_parser("export")
    trajectory_export.add_argument("source", type=Path)
    trajectory_export.add_argument("--out", type=Path, required=True)
    trajectory_export.add_argument("--metadata", type=Path, help="identity/source metadata absent from legacy recordings")

    resets = commands.add_parser("resets", help="build a validated RL reset set (ars.reset-set.v4)")
    reset_ops = resets.add_subparsers(dest="operation", required=True)
    reset_build = reset_ops.add_parser("build", help="replay and procedural reset states for one task")
    reset_build.add_argument("task", type=Path)
    reset_build.add_argument("--spec", type=Path, required=True,
                             help="family counts and parameters, including trajectory and trajectory_grasp sources")
    reset_build.add_argument("--device", required=True)
    reset_build.add_argument("--candidate", required=True)
    reset_build.add_argument("--output-root", type=Path)
    reset_build.add_argument("--cache-root", type=Path)
    reset_build.add_argument("--workers", type=int,
                             help="attempt processes (same set as 1); default: CPU cores up to 16 on cpu, else 1")
    reset_build.add_argument("--progress", type=int, default=100, help="log each quota every N attempts (0: off)")
    reset_build.add_argument("--batch-device", help="check dynamic trajectory rows in batches of worlds on this device "
                             "(e.g. cuda:0; MJWarp); --device stays the CPU builder that makes the candidates")
    reset_build.add_argument("--batch-worlds", type=int, default=512, help="worlds per batch (with --batch-device)")
    reset_build.add_argument("--resume", type=Path, metavar="RUN_DIR",
                             help="continue a stopped build in its run directory (same task and spec): journaled quotas are kept")
    reset_assemble = reset_ops.add_parser("assemble", help="reset_set.json of the rows a stopped build journaled (PARTIAL)")
    reset_assemble.add_argument("run_dir", type=Path, help="the stopped build's run directory (holds parts/)")
    train = commands.add_parser("train", help="PPO (rsl_rl) on a task from a reset set (ars.rl-task.v3)")
    train.add_argument("task", type=Path)
    train.add_argument("--spec", type=Path, required=True)
    train.add_argument("--reset-set", type=Path, required=True)
    train.add_argument("--device", required=True)
    train.add_argument("--candidate", required=True)
    train.add_argument("--worlds", type=int)
    train.add_argument("--iterations", type=int)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--eager", action="store_true")
    train.add_argument("--output-root", type=Path)
    train.add_argument("--cache-root", type=Path)
    # MuJoCo-Warp capacities (ars.app.learning.ppo.capacity): auto = launch probe + growth, grow = growth only, fixed = none
    train.add_argument("--resume", type=Path, help="continue from a checkpoint written by the trainer (model_<it>.pt)")
    train.add_argument("--capacity", choices=("auto", "grow", "fixed"), default="auto")
    train.add_argument("--njmax", type=int, help="start constraint rows per world (no launch probe)")
    train.add_argument("--nconmax", type=int, help="start contact-pool share per world (default: the scene's)")
    train.add_argument("--capacity-margin", type=float, default=1.5)
    train.add_argument("--capacity-probe-worlds", type=int, default=256)
    train.add_argument("--capacity-probe-steps", type=int, default=64)
    # BC warm start (ars.app.learning.ppo.bc): expert (obs, action) pairs, optional JSON overrides of bc.DEFAULTS
    train.add_argument("--init-bc", type=Path, help="BC dataset (.npz): pretrain the actor, then the annealed BC term")
    train.add_argument("--bc-config", type=Path, help="JSON overrides of ars.app.learning.ppo.bc.DEFAULTS")
    # optional periodic evaluation (ars.app.learning.ppo.evaluate): a separate process on --eval-device, results in <run>/eval
    train.add_argument("--eval-device", help="start an evaluator on this device (default: none; start one any time with "
                       "python -m ars.app.learning.ppo.evaluate <run>)")
    train.add_argument("--eval-every", type=int, default=50, help="with --eval-device: evaluate every N-th checkpoint and the last")
    train.add_argument("--eval-worlds", type=int, default=240, help="with --eval-device: evaluation worlds (GROUPS groups of tau)")
    batch = commands.add_parser("commands", help="execute an explicit command script and record receipts")
    batch.add_argument("config", type=Path)
    batch.add_argument("script", type=Path)
    batch.add_argument("--device", required=True)
    batch.add_argument("--candidate", required=True)
    batch.add_argument("--eager", action="store_true")
    batch.add_argument("--output-root", type=Path)
    batch.add_argument("--cache-root", type=Path)
    batch.add_argument("--checkpoints", action="store_true")
    batch.add_argument("--allow-ik-objectives", action="store_true", help="execute scene-declared Python (IK objectives, behaviour scripts)")
    batch.add_argument("--samples", action="store_true", help="also record every control step (commands-samples.npz; ars video <run dir>)")
    worker = commands.add_parser("worker", help="serve a local explicit-step worker")
    worker.add_argument("config",type=Path)
    worker.add_argument("--device",required=True)
    worker.add_argument("--candidate",required=True)
    worker.add_argument("--eager",action="store_true")
    worker.add_argument("--graph-where-supported",action="store_true",help="CUDA graph when the scene supports it, else eager (recorded in config.json)")
    worker.add_argument("--visual-publication",action="store_true")
    worker.add_argument("--output-root",type=Path)
    worker.add_argument("--cache-root",type=Path)
    worker.add_argument("--checkpoints", action="store_true")
    worker.add_argument("--boundary-checkpoints", action="store_true", help="whole-scene checkpoint_save/checkpoint_restore at paused command boundaries; v1 commands unchanged, no undo")
    worker.add_argument("--allow-ik-objectives", action="store_true", help="execute scene-declared Python (IK objectives, behaviour scripts)")
    worker.add_argument("--startup-file", type=Path, help=argparse.SUPPRESS)
    worker.add_argument("--owner-stdin", action="store_true", help="stop when stdin reaches EOF: the owner closed its pipe or exited (WorkerProcess passes it)")
    editor = commands.add_parser("editor", help="launch local Three.js editor with an owned worker")
    editor.add_argument("config", type=Path)
    editor.add_argument("--worker-python", type=Path, required=True)
    editor.add_argument("--device", required=True)
    editor.add_argument("--candidate", required=True)
    editor.add_argument("--eager", action="store_true")
    editor.add_argument("--checkpoints", action="store_true")
    editor.add_argument("--boundary-checkpoints", action="store_true", help="worker boundary checkpoints for segment trials (see ars worker)")
    editor.add_argument("--allow-ik-objectives", action="store_true", help="let the owned worker execute scene-declared Python (IK objectives, behaviour scripts)")
    editor.add_argument("--port", type=int, default=8090)
    editor.add_argument("--editor-root", type=Path)
    editor.add_argument("--output-root", type=Path)
    editor.add_argument("--cache-root", type=Path)
    remote = commands.add_parser("request",help="run an explicit command list on a local worker")
    remote.add_argument("access",type=Path)
    remote.add_argument("script",type=Path)
    record = commands.add_parser("record",help="record state frames at explicit control-step cadence")
    record.add_argument("config",type=Path)
    record.add_argument("--steps",type=int,required=True)
    record.add_argument("--every",type=int,required=True)
    record.add_argument("--device",required=True)
    record.add_argument("--candidate",required=True)
    record.add_argument("--eager",action="store_true")
    record.add_argument("--output-root",type=Path)
    record.add_argument("--cache-root",type=Path)
    record.add_argument("--checkpoints", action="store_true")
    frame = commands.add_parser("frame",help="read and validate a frame or complete record")
    frame.add_argument("path",type=Path)
    frame.add_argument("--record",action="store_true")
    real2sim = commands.add_parser("real2sim", help="explicit Real2Sim operations")
    operations = real2sim.add_subparsers(dest="operation", required=True)
    compare = operations.add_parser("compare", help="compare explicit reference and segmented images")
    for name in ("photo", "render", "seg", "names"):
        compare.add_argument("--" + name, type=Path, required=True)
    compare.add_argument("--key", action="append", default=[])
    compare.add_argument("--frame", type=Path)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output-root", type=Path)
    compare.add_argument("--cache-root", type=Path)
    iterate = operations.add_parser("iterate", help="build and check revisions; print a compact receipt with the full receipt path")
    iterate.add_argument("script", type=Path)
    iterate.add_argument("--worker-python", type=Path, required=True)
    iterate.add_argument("--full-stdout", action="store_true", help="print the full iteration receipt")
    iterate.add_argument("--device", required=True)
    iterate.add_argument("--candidate", required=True)
    iterate.add_argument("--output-root", type=Path)
    iterate.add_argument("--cache-root", type=Path)
    video = commands.add_parser("video", help="render a recorded run to H.264 through the workbench renderers")
    video.add_argument("source", type=Path, nargs="?",
                       help="samples file (ars.samples.v1) or the run directory holding one; omitted: one still of the "
                            "--scene start state (no video), or with --actions the run of that action file")
    video.add_argument("--out", type=Path, required=True)
    video.add_argument("--actions", type=Path, help="action file run on --scene first, then rendered: a command list (ars commands) or an ars eval provider with a task file as --scene")
    video.add_argument("--renderer", help="workbench renderer id, or auto (stills and videos) or check (lighting and look checks): OVRTX where the host and scene allow it, else Nyx (render.registry.choose). Default auto; with --actions nyx_fast")
    video.add_argument("--option", action="append", default=[], metavar="NAME=VALUE", help="renderer option, e.g. spp=32")
    video.add_argument("--camera", action="append", help="overview or a designated camera id, in panel order (default: all)")
    video.add_argument("--extra-camera", action="append", default=[], type=json.loads, metavar="JSON",
                       help="camera-rig row (ars.camera-rig.v1 camera) added for this render only; name it in --camera")
    video.add_argument("--fps", type=int, default=30)
    video.add_argument("--speed", type=float, default=1., help="recorded seconds per video second")
    video.add_argument("--width", type=int, default=640, help="overview panel width")
    video.add_argument("--height", type=int, default=400, help="panel height")
    video.add_argument("--start", type=float, help="video seconds of the recorded timeline")
    video.add_argument("--end", type=float)
    video.add_argument("--still", type=float, action="append", default=[], metavar="SECONDS",
                       help="also save each view at this video second as PNG (repeatable)")
    video.add_argument("--no-video", action="store_true", help="write only the stills and the summary")
    video.add_argument("--scene", type=Path, help="scene file (default: the recording's scene link or revision)")
    video.add_argument("--scene-commit", help="scene repository commit to materialise")
    video.add_argument("--appearance", type=Path, help="appearance profile (default: the recording's, else ARS_RENDER_APPEARANCE)")
    video.add_argument("--view", default="final", choices=("final", "physics"),
                       help="final: the delivery look; physics: every collider in a colour per body, mismatches with "
                            "the final view marked (invisible colliders, shown shapes without a collider), legend")
    video.add_argument("--check-geometry", action="store_true",
                       help="add visual-vs-collision consistency per body (summary 'geometry', warnings only)")
    video.add_argument("--device", help="render device; with --actions also the physics device (default: cuda:0, cpu without a CUDA device)")
    video.add_argument("--cache-root", type=Path)
    for flag, kind, text in (("--output-root", Path, "the run directory's root"), ("--candidate", str, "the run's commit (default: this checkout's HEAD)"),
                             ("--eager", None, "no CUDA graph"), ("--allow-ik-objectives", None, "execute scene-declared Python (IK objectives, behaviour scripts)")):
        video.add_argument(flag, help="with --actions: " + text, **(dict(type=kind) if kind else dict(action="store_true")))
    inspect = commands.add_parser("inspect", help="measure what cameras see of a recorded run (segmentation): visibility, "
                                  "coverage, change, bounds")
    inspect.add_argument("request", type=Path, help="request JSON (ars.app.runtime.media.inspect); goals become moments")
    read = commands.add_parser("read", help="read a P1 state with no GPU libraries")
    read.add_argument("path", type=Path)
    scene = commands.add_parser("scene", help="seal a scene")
    scene_ops = scene.add_subparsers(dest="operation", required=True)
    seal = scene_ops.add_parser("seal", help="seal one revision as a read-only scene file")
    seal.add_argument("recon", type=Path, help="scene repository, recon directory package or .arsrecon")
    seal.add_argument("--trial-outcome", type=Path, help="Embed the successful episode bound by the final plan")
    seal.add_argument("--plan", help="plan JSON path, or a plan_id in the recon")
    seal.add_argument("--commit", required=True, help="Git revision of the scene")
    seal.add_argument("--out", type=Path, help="output .arsscene; named by content id by default")
    recon = commands.add_parser("recon", help="save and unpack a reconstruction process")
    recon_ops = recon.add_subparsers(dest="operation", required=True)
    recon_pack = recon_ops.add_parser("pack", help="incrementally save the Git history, the .agent inputs and recorded sessions")
    recon_pack.add_argument("scene", type=Path, help="scene repository or scene.json")
    recon_pack.add_argument("--out", type=Path, required=True, help="append to this .arsrecon")
    recon_pack.add_argument("--run-dir", type=Path, action="append", default=[], help="run directory of a recorded session; repeatable")
    recon_pack.add_argument("--session-blobs", action="store_true",
                            help="also pack the session blobs (agent/blobs/ of the run: file snapshots, tool arrays, images); not packed by default")
    recon_unpack = recon_ops.add_parser("unpack", help="restore the scene Git repository and inputs from a saved point")
    recon_unpack.add_argument("recon", type=Path, help="recon directory package or .arsrecon")
    recon_unpack.add_argument("--out", type=Path, required=True, help="scene repository directory to create")
    recon_unpack.add_argument("--save", help="saved point id; the newest by default")
    execution = commands.add_parser("exec", help="assemble execution files")
    exec_ops = execution.add_subparsers(dest="operation", required=True)
    replay = exec_ops.add_parser("replay", help="Replay recorded episode commands")
    replay.add_argument("run_dir", type=Path)
    replay.add_argument("--device", choices=("cpu", "cuda"))
    replay.add_argument("--episode", type=int, default=1, help="Episode number in episode ID order (1-based)")
    replay.add_argument("--strict", action="store_true", help="Require matching recorded code")
    replay.add_argument("--from-worker", type=Path, help="Export journal from this episode's worker receipts")
    exec_pack = exec_ops.add_parser("pack", help="pack the run directories of finished episodes")
    exec_pack.add_argument("scene", type=Path, help="linked .arsscene")
    exec_pack.add_argument("--run-dir", type=Path, action="append", required=True)
    exec_pack.add_argument("--out", type=Path, required=True)
    project = commands.add_parser("project", help="pack, unpack and verify project stores")
    project_ops = project.add_subparsers(dest="operation", required=True)
    project_pack = project_ops.add_parser("pack")
    project_pack.add_argument("bundle", type=Path)
    project_pack.add_argument("out", type=Path)
    project_unpack = project_ops.add_parser("unpack")
    project_unpack.add_argument("pack", type=Path)
    project_unpack.add_argument("dest", type=Path)
    project_verify = project_ops.add_parser("verify")
    project_verify.add_argument("path", type=Path)
    project_migrate = project_ops.add_parser("migrate", help="rewrite old-schema packs (.arsrecon/.arsscene/.arsexec) in place")
    project_migrate.add_argument("paths", type=Path, nargs="+")
    dev = commands.add_parser("dev")
    devcommands = dev.add_subparsers(dest="action", required=True)
    devcommands.add_parser("doctor")
    check = devcommands.add_parser("check")
    check.add_argument("--repo", type=Path, required=True)
    check.add_argument("--changed", action="store_true")
    check.add_argument("--update-seams", action="store_true", help="lower the seam ratchet allowlist, the flat-file limits and the structure ratchets to this tree (never raises a count)")
    verify = devcommands.add_parser("verify")
    verify.add_argument("--repo", type=Path, required=True)
    verify.add_argument("--output-root", type=Path)
    verify.add_argument("--cache-root", type=Path)
    smoke = devcommands.add_parser("smoke")
    smoke.add_argument("--repo", type=Path, required=True)
    smoke.add_argument("--device", required=True)
    smoke.add_argument("--output-root", type=Path)
    smoke.add_argument("--cache-root", type=Path)
    prewarm = devcommands.add_parser("prewarm", help="opt-in: compile Warp kernels into the shared kernel cache")
    prewarm.add_argument("--repo", type=Path, help="checkout whose tests/fixtures provide the default scenes")
    prewarm.add_argument("--scene", type=Path, action="append", default=[], help="extra scene (repeatable)")
    prewarm.add_argument("--device", action="append", default=[], help="device for --scene targets (repeatable)")
    prewarm.add_argument("--no-defaults", action="store_true", help="only the --scene targets")
    prewarm.add_argument("--no-render", action="store_true", help="skip the newton_warp camera kernels")
    prewarm.add_argument("--force", action="store_true", help="rerun targets already finished")
    prewarm.add_argument("--kernel-cache-root", type=Path, help="shared cache root (else ARS_KERNEL_CACHE_ROOT or the default)")
    prewarm.add_argument("--background", action="store_true", help="run at below-normal CPU priority")
    prewarm.add_argument("--neighbours", action="store_true", help="also prewarm each --scene with 1 and 2 dummy free boxes added (and one variant above 32 DOF), for the per-DOF-count solver kernels")
    prewarm.add_argument("--wait", type=float, default=0., help="seconds to wait for another prewarm of the same cache to finish (default 0: BUSY at once)")
    prewarm.add_argument("--ovrtx", action="store_true", help="only warm slot-0 of the host OVRTX shader cache (ARS_OVRTX_CACHE_ROOT, else beside the kernel cache, --kernel-cache-root): plain, glass and textured+HDRI passes of the host auto and check renderers, once per OVRTX and driver version")
    prewarm.add_argument("--ovrtx-slots", type=int, default=1, help="with --ovrtx: copy the warmed slot-0 into slots 1..N-1, one per process rendering at once (gate shards, parallel agents)")
    new = devcommands.add_parser("new")
    new.add_argument("kind", choices=["task"])
    new.add_argument("name")
    new.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "inputs" and args.operation != "withhold-robot":
            from ars.agent_workflows_verified.driver.input_edit import cli as input_edit_cli
            return input_edit_cli(args)
        elif args.command == "inputs":
            from ars.agent_workflows_verified.driver.inputs import withhold_robot
            result = withhold_robot(args.input, args.out)
        elif args.command == "video":
            from ars.app.runtime.media.recording import render_recording
            if args.device is None:
                import warp as wp
                wp.init()
                args.device = "cuda:0" if wp.get_cuda_device_count() else "cpu"
            options = {name: value == "true" if value in ("true", "false") else int(value)
                       for name, value in (o.split("=", 1) for o in args.option)}
            settings = dict(options=options, cameras=args.camera, fps=args.fps, speed=args.speed, size=(args.width, args.height),
                            start=args.start, end=args.end, appearance=args.appearance, stills=args.still,
                            video=not args.no_video, view=args.view, check_geometry=args.check_geometry,
                            extra_cameras=args.extra_camera)
            if args.actions is not None:
                from ars.app.evaluation.action_video import run_actions_video
                result = run_actions_video(args, settings)
            else:
                result = render_recording(args.source, args.out, scene=args.scene, scene_commit=args.scene_commit,
                                          renderer=args.renderer or "auto", device=args.device, cache=args.cache_root,
                                          **settings)
        elif args.command == "inspect":
            from ars.base.tasks.goals import goal_moments
            from ars.app.runtime.media.inspect import inspect
            result = inspect(json.loads(args.request.read_text(encoding="utf-8")), goal_moments=goal_moments)
        elif args.command == "replay":
            import asyncio
            from contextlib import redirect_stdout
            from ars.agent_workflows_verified.flows.real2sim.reference_replay import run
            if args.out is None:
                from ars.base.records.artifacts import runtime_root
                data = runtime_root("ARS_DATA_ROOT", "data")
                args.out = Path(data)/"replay"
            with redirect_stdout(sys.stderr):
                result = asyncio.run(run(args.scene, args.reference, args.out, args.device, pipeline_ports()))
        elif args.command == "pipeline":
            from ars.agent_workflows_verified.driver.run import run, select_stages
            stages = select_stages(args.stages)
            if args.renderer_preference:  # the prompt line (ports.renderer_choice) and the tools' `auto` read it
                os.environ["ARS_RENDERER_PREFERENCE"] = args.renderer_preference
            result = run(args.input, args.out, ports=pipeline_ports(), episodes=args.episodes, gpu=args.gpu,
                         budget_file=args.budget_file, agent_proxy=args.agent_proxy, stages=stages, reseal=args.reseal,
                         keep_intermediate=args.keep_intermediate, keep_checkpoints=args.keep_checkpoints,
                         session_blobs=args.session_blobs, mode=args.mode)
            print(json.dumps(result, ensure_ascii=True, indent=2))
            return 0 if result.get("selection_state", result["state"]) == "succeeded" else 1
        elif args.command == "robots":
            if args.operation == "playtest":
                from ars.app.evaluation.robots.playtest import run
                result = run(args.manifest, args.out, device=args.device, scenarios=args.scenarios, rollout=args.rollout, dt=args.dt)
            elif args.operation == "parts" and args.parts_operation == "verify-timestep":
                from ars.app.evaluation.robots.timestep import verify
                record = verify(args.pack, repo=args.repo, source_root=args.source_root, cache=args.cache_root,
                                control_hz=args.control_hz, timesteps=args.timesteps, results_dir=args.results,
                                write_pack=args.write)
                result = {k: v for k, v in record.items() if k != "results"} | {"results": [
                    {k: r[k] for k in ("timestep_s", "substeps", "passed", "regressions")} for r in record["results"]]}
            else:
                from ars.front.cli.robots import dispatch
                result = dispatch(args)
        elif args.command == "assets":
            from ars.front.cli.assets import dispatch
            result = dispatch(args)
        elif args.command == "agent":
            if args.operation == "rollout":
                from ars.agent_workflows_verified.flows.teacher_student.entry import run
                result = run(args.scene, args.task, roles=args.roles, episodes=args.episodes,
                             out=args.out, agent_proxy=args.agent_proxy, gpu=args.gpu, ports=pipeline_ports())
                print(json.dumps(result, indent=2))
                return 0
            if args.operation == "export":
                from ars.front.agent_terminal.session.session_log import export
                result = export(args.run_dir, args.out, args.session)
            else:
                from ars.front.agent_terminal.backend.policy import init_file
                result = init_file(args.out, scene=args.scene, robot=args.robot, action_space=args.action_space)
        elif args.command == "real2sim":
            from ars.base.records.artifacts import RunContext
            context = RunContext.create(task_id="real2sim-" + args.operation, candidate_commit=args.candidate, root=args.output_root, cache=args.cache_root)
            if args.operation == "compare":
                from ars.agent_workflows_verified.scene_tools.comparison import run as compare_run
                result = compare_run(args.photo, args.render, args.seg, args.names, args.key, context, frame_path=args.frame)
                result["artifact_path"] = str(context.path)
            else:
                from ars.agent_workflows_verified.scene_tools.iteration import receipt, run as iterate_run
                from ars.app.runtime.session.process import RevisionWorkers
                result = iterate_run(args.script, context, workers=RevisionWorkers(args.worker_python, context, device=args.device))
                result = receipt(result, context, full_stdout=args.full_stdout)
        elif args.command == "scene":
            from ars.base.project.bundle import seal
            from ars.app.evaluation.recorded_trial import verify as verify_trial
            from ars.world.robots.manager import RobotManager
            from contextlib import redirect_stdout
            with redirect_stdout(sys.stderr):
                result = seal(args.recon, args.commit, robot_manager=RobotManager, out=args.out, plan=args.plan,
                              trial_outcome=args.trial_outcome, validate_trial=verify_trial, validate=_validate_sealed_scene)
        elif args.command == "recon":
            from ars.base.project.bundle import pack_recon, unpack_recon
            if args.operation == "pack":
                result = pack_recon(args.scene, args.out, run_dirs=args.run_dir, session_blobs=args.session_blobs)
            else:
                result = {"scene": str(unpack_recon(args.recon, args.out, save_id=args.save))}
        elif args.command == "exec" and args.operation == "replay":
            from ars.app.evaluation.episode_replay import ReplayError, replay
            try:
                result = replay(args.run_dir, args.episode, args.device, strict=args.strict, from_worker=args.from_worker)
            except ReplayError as error:
                print(json.dumps(dict(status="FAIL", reason=error.reason, error=str(error), **error.details)), file=sys.stderr)
                return 2
        elif args.command == "exec":
            from ars.base.project.exec_file import pack_exec
            result = pack_exec(args.scene, args.out, run_dirs=args.run_dir)
        elif args.command == "project":
            from ars.base.project.store import migrate, pack, unpack, verify
            if args.operation == "pack":
                result = pack(args.bundle, args.out)
            elif args.operation == "unpack":
                result = {"bundle": str(unpack(args.pack, args.dest))}
            elif args.operation == "migrate":
                result = {"packs": [migrate(path) for path in args.paths]}
            else:
                result = verify(args.path)
            print(json.dumps(result))
            return 0 if result.get("ok", True) else 1
        elif args.command == "profile":
            from ars.agent_workflows_verified.driver import run_profile
            print(run_profile.markdown(run_profile.load(args.run)) if args.operation == "show" else
                  run_profile.diff(run_profile.load(args.a), run_profile.load(args.b)))
            return 0
        elif args.command == "read":
            from ars.base.records.state import read_state
            result = read_state(args.path)
        elif args.command == "frame":
            from ars.base.records.frames import read_frame,read_record
            result=read_record(args.path) if args.record else read_frame(args.path)
        elif args.command == "record":
            from ars.base.project.loading import load_project
            load_project(args.config)
            if args.steps<0 or args.every<1:raise ValueError("invalid steps/cadence")
            from ars.base.records.artifacts import RunContext
            from ars.app.runtime.media.record import record
            context=RunContext.create(task_id="record",candidate_commit=args.candidate,root=args.output_root,cache=args.cache_root)
            result=record(args.config,context,device=args.device,steps=args.steps,every=args.every,use_cuda_graph=not args.eager,checkpoints=args.checkpoints)
            result["artifact_path"]=str(context.path)
        elif args.command == "editor":
            from ars.base.records.artifacts import RunContext
            from ars.front.editor.server import serve
            context=RunContext.create(task_id="editor",candidate_commit=args.candidate,root=args.output_root,cache=args.cache_root)
            serve(args.config,context,worker_python=args.worker_python,device=args.device,port=args.port,editor_root=args.editor_root,use_cuda_graph=not args.eager,checkpoints='boundaries' if args.boundary_checkpoints else args.checkpoints,allow_ik_objectives=args.allow_ik_objectives)
            return 0
        elif args.command == "worker":
            from ars.base.project.loading import load_project
            load_project(args.config)
            from ars.base.records.artifacts import RunContext
            from ars.app.runtime.session.worker import serve
            from ars.app.evaluation.trial import Trial
            context=RunContext.create(task_id="worker",candidate_commit=args.candidate,root=args.output_root,cache=args.cache_root)
            graph='auto' if args.graph_where_supported and not args.eager else not args.eager
            result=serve(args.config,context,device=args.device,use_cuda_graph=graph,visual_publication=args.visual_publication,checkpoints='boundaries' if args.boundary_checkpoints else args.checkpoints,allow_ik_objectives=args.allow_ik_objectives,trial=Trial,owner_stdin=args.owner_stdin,startup_file=args.startup_file)
        elif args.command == "request":
            from ars.base.contracts.validate import read_json
            from ars.base.contracts.protocol.commands import Command
            from ars.app.runtime.session.worker_client import WorkerClient
            values=read_json(args.script)
            if not isinstance(values,list) or not values:raise ValueError("nonempty command list required")
            for value in values:Command.from_dict(value)
            with WorkerClient(args.access) as client:
                lease=client.exchange("acquire")
                if lease['status']!='ACQUIRED':raise RuntimeError(lease['status'])
                receipts=[]
                for value in values:
                    response=client.exchange("command",value);receipts.append(response)
                    if response['status']!='APPLIED':raise RuntimeError(str(response))
                client.exchange("release")
            result={"status":"COMPLETE","receipts":receipts}
        elif args.command == "commands":
            from ars.base.contracts.validate import read_json
            from ars.base.contracts.protocol.commands import Command
            from ars.base.project.loading import load_project
            values=read_json(args.script)
            if not isinstance(values,list) or not values:raise ValueError("nonempty command list required")
            for value in values:Command.from_dict(value)
            load_project(args.config)
            from ars.base.records.artifacts import RunContext
            from ars.app.runtime.session.commands import run_commands
            context=RunContext.create(task_id="commands",candidate_commit=args.candidate,root=args.output_root,cache=args.cache_root)
            result=run_commands(args.config,values,context,device=args.device,use_cuda_graph=not args.eager,checkpoints=args.checkpoints,allow_ik_objectives=args.allow_ik_objectives,
                                samples=context.path/"commands-samples.npz" if args.samples else None)
            result["artifact_path"]=str(context.path)
        elif args.command == "trajectories":
            from ars.base.contracts.validate import read_json
            from ars.app.learning.init_state.trajectories import export
            result = dict(trajectories=export(args.source, args.out,
                                             metadata=read_json(args.metadata) if args.metadata else None))
        elif args.command == "resets":
            from ars.base.contracts.validate import read_json
            from ars.base.tasks.definition import load_task
            from ars.base.records.artifacts import RunContext
            from ars.app.learning.init_state.reset_sets import build, default_workers
            from ars.app.learning.init_state.journal import assemble
            import signal
            if args.operation == "assemble":
                result = assemble(args.run_dir)
                result["artifact_path"] = str(args.run_dir)
            else:
                # A stop (SIGTERM) unwinds the build, which assembles the rows journaled so far.
                signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
                task = load_task(args.task)
                context = RunContext.create(task_id="resets-"+task.name, candidate_commit=args.candidate, root=args.output_root, cache=args.cache_root)
                path = args.resume or context.path
                result = build(task, read_json(args.spec), path, device=args.device, cache=context.cache, spec_dir=args.spec.parent,
                               workers=args.workers or default_workers(args.device), progress=args.progress,
                               batch=dict(device=args.batch_device, worlds=args.batch_worlds) if args.batch_device else None,
                               resume=args.resume is not None)
                result["artifact_path"] = str(path)
        elif args.command == "train":
            from ars.base.contracts.validate import read_json
            from ars.base.tasks.definition import load_task
            from ars.base.records.artifacts import RunContext
            from ars.app.learning.ppo.runner import train
            task = load_task(args.task)
            context = RunContext.create(task_id="train-"+task.name, candidate_commit=args.candidate, root=args.output_root, cache=args.cache_root)
            from ars.app.learning.ppo import evaluate as ppo_eval
            ppo_eval.write_inputs(context, task=args.task, spec=args.spec, reset_set=args.reset_set, bc=args.init_bc)
            if args.eval_device:
                import subprocess
                (Path(context.path) / "eval").mkdir(parents=True, exist_ok=True)
                with (Path(context.path) / "eval" / "watch.log").open("w", encoding="utf-8") as log:
                    subprocess.Popen(ppo_eval.command(context.path, device=args.eval_device, every=args.eval_every,
                                                      worlds=args.eval_worlds, parent=os.getpid()),
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                result = train(task, read_json(args.task), read_json(args.spec), args.reset_set, context, device=args.device,
                               worlds=args.worlds, iterations=args.iterations, seed=args.seed, use_cuda_graph=not args.eager,
                               capacity=dict(mode=args.capacity, njmax=args.njmax, nconmax=args.nconmax, margin=args.capacity_margin,
                                             probe_worlds=args.capacity_probe_worlds, probe_steps=args.capacity_probe_steps),
                               resume=args.resume,
                               bc=None if args.init_bc is None else dict(dataset=args.init_bc, config=json.loads(args.bc_config.read_text(encoding="utf-8")) if args.bc_config else None))
            finally:
                if args.eval_device:   # the evaluator evaluates the remaining and the last checkpoint on its own, then exits
                    from ars.app.learning import eval_watch
                    eval_watch.mark_done(context.path)
            result["artifact_path"] = str(context.path)
        elif args.command == "eval":
            from ars.base.tasks.definition import load_task
            from ars.app.evaluation.actions import make_provider
            from ars.base.contracts.validate import read_json
            task = load_task(args.task)
            make_provider(read_json(args.actions), task.scene)
            if args.episodes < 1 or args.workers < 1: raise ValueError("episodes/workers must be positive")
            if args.workers > 1 and args.device != "cpu": raise ValueError("Pool currently supports CPU only")
            if args.worlds < 0 or (args.worlds and args.workers != 1): raise ValueError("Fleet worlds cannot be combined with Pool workers")
            from ars.base.records.artifacts import RunContext
            from ars.app.evaluation.run import run as evaluate_run
            context = RunContext.create(task_id="eval-"+task.name, candidate_commit=args.candidate, root=args.output_root, cache=args.cache_root)
            if args.worlds:
                from ars.app.evaluation.fleet import rollout_fleet
                result = rollout_fleet(task, read_json(args.actions), range(args.episodes), context, device=args.device, num_worlds=args.worlds, use_cuda_graph=not args.eager)
            else:
                result = evaluate_run(args.task, args.actions, range(args.episodes), context, device=args.device, workers=args.workers, use_cuda_graph=not args.eager)
        elif args.command == "run":
            from ars.base.project.loading import load_project as load_config
            load_config(args.config, profile=args.profile)
            if args.steps < 0:
                raise ValueError("steps must be nonnegative")
            from ars.base.records.artifacts import RunContext
            from ars.app.runtime.media.run import run
            context = RunContext.create(task_id="local-run", candidate_commit=args.candidate, root=args.output_root, cache=args.cache_root)
            result = run(args.config, context, device=args.device, steps=args.steps, use_cuda_graph=not args.eager, profile=args.profile, checkpoints="boundaries" if args.bake_start else args.checkpoints, bake_start=args.bake_start, step_progress=args.step_progress, allow_ik_objectives=args.allow_ik_objectives)
            result["artifact_path"] = str(context.path)
        else:
            from ars.front.cli.dev import dispatch
            result = dispatch(args)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0 if result.get("status") not in {"FAIL", "INCOMPLETE"} else 1
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2


def _validate_sealed_scene(path, cache):
    """Run the object contract and the existing CPU scene compiler before publication."""
    from ars.app.evaluation.assets.contract import check
    from ars.base.project.loading import load_project
    from ars.base.contracts.robots.pack import read_manifest
    from ars.world.scene.compiler import compile_scene
    config, _ = load_project(path)
    for item in config.objects:
        manifest, _ = read_manifest(item.pack, item.pack_sha256)
        report = check(item.source_root, manifest["entry"],
                       pack=Path(item.pack).relative_to(item.source_root).as_posix(), load=False)
        if not report["ok"]:
            raise ValueError(json.dumps(report["errors"]))
    from ars.base.records.checkpoint.store import scene_start_device
    device = scene_start_device(config.initial_checkpoint) if config.initial_checkpoint else "cpu"
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=cache)
    execution.close()
