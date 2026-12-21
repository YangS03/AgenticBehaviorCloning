"""ROB-06 wrist cameras and CAM-03 usable designated images, measured in ARS.

ars.app.runtime.media.camera_probe.measure renders every designated camera once with newton_warp at the initial state
and writes <out>/<id>.png (its docstring says what it measures). Through `ars_checks` it runs on the editor worker's
check world (ctx.world: cameras.json there); otherwise one probe in the workspace's ARS candidate (as checks/task.py
runs its probes) compiles the committed scene on CPU and calls it into <run>/cameras/.
"""
from ars.base.process.watched import PROGRESS_STALL_S, watched_run
import json

from ars.agent_workflows_verified.checks.common import Missing, V
from ars.agent_workflows_verified.scene_tools.workspace import load_json

LEVEL = "ars"
NO_RIG = "no designated cameras"

PROBE = """
import json, sys
from contextlib import redirect_stdout
from pathlib import Path
from ars.base.project.loading import load_project
from ars.app.runtime.media.camera_probe import measure
from ars.world.scene.compiler import compile_scene
request = json.load(sys.stdin)
scene = load_project(Path(request['scene']))[0]
with redirect_stdout(sys.stderr):
    execution = compile_scene(scene, device='cpu', use_cuda_graph=False, cache=Path(request['cache']))
try:
    result = measure(execution, scene, request['out'], request['near_m'], request['no_rig'])
finally:
    execution.close()
print(json.dumps(result))
"""


def probe(ctx, near_m, stall_s=PROGRESS_STALL_S):
    found = getattr(ctx, "world", None) and ctx.world.file("cameras.json")  # rendered on the worker's check world
    if found:
        measured = load_json(found)
        if "error" in measured:
            raise Missing(f"ARS camera evidence unavailable: {measured['error']}")
        return measured
    command, env = ctx.ws.ars_command()
    request = dict(scene=str(ctx.ws.scene_json), cache=str(ctx.ws.ars_roots(ctx.run_dir)[1]),
                   out=str(ctx.run_dir / "cameras"), near_m=near_m, no_rig=NO_RIG)
    proc = watched_run([command[0], "-B", "-c", PROBE], input=json.dumps(request), env=env,
                          stall_s=stall_s, relay=True).check_stall()
    if proc.returncode:
        raise Missing(f"ARS camera evidence unavailable: {proc.stderr.strip()[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def wrist_verdicts(scene, measured, gripper_fraction_max):
    """ROB-06: per robot arm, a designated camera on a body rigid with the TCP body whose image shows the TCP and is
    not mostly gripper (pixels nearer than the TCP: the gripper or anything between it and the lens)."""
    robots = [r["name"] for r in scene.get("robots", [])]
    if not robots:
        return [V("ROB-06", "scene", "n/a", LEVEL, reason="no robot instances")]
    if measured.get("unsupported"):  # no rig fails; a scene ARS cannot render camera observations of is n/a
        return [V("ROB-06", "scene/" + name, "fail" if measured["unsupported"] == NO_RIG else "n/a", LEVEL,
                  reason=measured["unsupported"]) for name in robots]
    out = []
    frames = {}
    for arm in measured["arms"]:
        frames.setdefault(arm["instance"], []).append(arm["tcp"])
    for arm in measured["arms"]:
        target = "scene/" + arm["instance"] + (("/" + arm["tcp"]) if len(frames[arm["instance"]]) > 1 else "")
        good = [c for c in arm["cameras"] if c["tcp_in_view"] and c["closer_fraction"] <= gripper_fraction_max]
        if good:
            reason = None
        elif not arm["cameras"]:
            reason = f"no designated camera on a body rigid with the TCP body of site {arm['site']}"
        else:
            reason = "; ".join(f"{c['camera']}: " + ("TCP outside the image" if not c["tcp_in_view"] else
                               f"{c['closer_fraction']:.0%} of the image is nearer than the TCP (gripper or occluder)") for c in arm["cameras"])
        out.append(V("ROB-06", target, "pass" if good else "fail", LEVEL, measure={"site": arm["site"], "cameras": arm["cameras"]},
                     threshold={"gripper_fraction_max": gripper_fraction_max}, reason=reason))
    for name in sorted(set(robots) - set(frames)):
        out.append(V("ROB-06", "scene/" + name, "unknown", LEVEL, reason="no fixed-base TCP frame (ars.world.robots.tcp.descriptors)"))
    return out


def image_verdicts(measured, th):
    """CAM-03: every designated camera image is neither black, featureless nor blocked at the lens."""
    if measured.get("unsupported"):
        return [V("CAM-03", "scene", "n/a", LEVEL, reason=measured["unsupported"])]
    out = []
    for cam in measured["cameras"]:
        problems = []
        if cam["luma_mean"] < th["luma_mean_min"]:
            problems.append(f"black: luma mean {cam['luma_mean']:.3f} < {th['luma_mean_min']}")
        if cam["luma_std"] < th["luma_std_min"]:
            problems.append(f"featureless: luma std {cam['luma_std']:.3f} < {th['luma_std_min']}")
        if cam.get("mount_fraction", 0) > th["near_fraction_max"]:
            problems.append(f"mounted body fills {cam['mount_fraction']:.0%} of the image")
        if cam["near_fraction"] > th["near_fraction_max"]:
            problems.append(f"blocked: {cam['near_fraction']:.0%} of pixels within {th['near_m']} m of the lens")
        out.append(V("CAM-03", "camera/" + cam["id"], "fail" if problems else "pass", LEVEL, evidence=cam["image"],
                     measure={k: cam[k] for k in ("luma_mean", "luma_std", "near_fraction", "hit_fraction", "mount_fraction") if k in cam}, threshold=th,
                     reason="; ".join(problems) or None))
    return out


def run(ctx):
    """ROB-06 and CAM-03 verdicts (callers gate on the rubric version); one probe for both."""
    th = {key: ctx.th("CAM-03", key) for key in ("luma_mean_min", "luma_std_min", "near_m", "near_fraction_max")}
    gripper = ctx.th("ROB-06", "gripper_fraction_max")
    measured = probe(ctx, th["near_m"])
    return wrist_verdicts(ctx.scene, measured, gripper) + image_verdicts(measured, th), measured
