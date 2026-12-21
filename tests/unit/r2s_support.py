"""Synthetic fixtures for scene_recon tests: fake ARS, tiny inputs, env config. No real data."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ARS_TEST_TMP (the ARS test convention) is the temp root for these tests and for the processes they start.
TEST_TMP = os.environ.get("ARS_TEST_TMP")
if TEST_TMP:
    Path(TEST_TMP).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = TEST_TMP
    for _name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[_name] = TEST_TMP

FAKE_ARS = r'''
import hashlib, json, sys, time
from pathlib import Path
args = sys.argv[1:]
if args[0] != "editor":
    print("Warp 1.18.0 initialized:")  # the real ARS stdout carries Warp banners before its JSON
    print("{ not json")
def fail(msg):
    print(json.dumps({"status": "FAIL", "error": "ValueError: " + msg}), file=sys.stderr); sys.exit(2)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
if args[0] == "run":
    scene = Path(args[1]); data = json.loads(scene.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1: fail("schema_version")
    for item in data.get("objects", []):
        pack = (scene.parent / item["pack"]).resolve()
        if not pack.is_file() or hashlib.sha256(pack.read_bytes()).hexdigest() != item["pack_sha256"]:
            fail("robot manifest hash mismatch")
    out = Path(opt("--output-root")) / "runs" / "local-run" / "fake"
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"status": "COMPLETE", "artifact_path": str(out)}))
elif args[0] == "robots":
    print(json.dumps({"status": "PREPARED"}))
elif args[0] == "editor":
    port, root = opt("--port"), Path(opt("--output-root"))
    art = root / "runs" / "editor" / "fake"; art.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"schema": "ars.editor-http-ready.v1", "url": f"http://127.0.0.1:{port}/#token=fake&startup=fake",
                      "artifact_path": str(art)}), flush=True)
    (art / "startup-failure-0000.json").write_text(json.dumps({"error_type": "ValueError", "error": "fake worker digest"}))
    time.sleep(120)
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _make_writable_and_retry(func, path, exc):
    """rmtree error handler: Git writes object files read-only, and Windows will not delete those."""
    if func not in (os.unlink, os.remove, os.rmdir):  # Python 3.12 also reports os.open and os.scandir, which need more
        raise exc if isinstance(exc, BaseException) else exc[1]  # onerror (before 3.12) passes exc_info
    # Add the write bit only: a directory left write-only can no longer be listed, so later attempts fail too.
    os.chmod(path, os.lstat(path).st_mode | stat.S_IWRITE)
    func(path)


def stop_stability_workers(root):
    """Cancel and wait for the rigid stability workers that scene edits under `root` started in this process.

    Every committed edit starts one in the background (ars.base.process.stability); it keeps writing its journal
    under the scene's .git/checks/stability-v8, so deleting the tree while it runs races with it."""
    stability = sys.modules.get("ars.base.process.stability")
    if stability is None:
        return
    root = Path(root).resolve()
    with stability._active_lock:
        workers = [(Path(directory), proc) for directory, (_tree, proc) in stability._active.items()
                   if root in Path(directory).resolve().parents]
    for directory, proc in workers:
        if proc.poll() is None:
            (directory / "generation").write_text("cancelled")  # the supervisor stops its native worker and exits
        proc.wait(timeout=120)


def remove_tree(path, attempts=3):
    """Delete a test tree, read-only files included; raise if it cannot be removed."""
    path = Path(path)
    stop_stability_workers(path)
    handler = ({"onexc": _make_writable_and_retry} if sys.version_info >= (3, 12)
               else {"onerror": _make_writable_and_retry})
    for attempt in range(attempts):
        if not path.exists():
            return
        try:
            shutil.rmtree(path, **handler)
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)  # a process the test started may still be releasing a file
    if path.exists():
        raise OSError(f"test tree not removed: {path}")


class Sandbox:
    """A temp tree outside any checkout: fake ARS (a Git repo), inputs with a manifest, env.json."""

    def __init__(self, scan=None, frames=None):
        self.root = Path(tempfile.mkdtemp(prefix="sr_test_")).resolve()
        ars = self.root / "fake_ars" / "src" / "ars"
        ars.mkdir(parents=True)
        (ars / "__init__.py").write_text("")
        (ars / "__main__.py").write_text(FAKE_ARS)
        repo = self.root / "fake_ars"
        for command in (["init", "-q"], ["add", "-A"],
                        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "fake"]):
            subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(repo), *command], check=True, capture_output=True)
        self.inputs = self.root / "inputs"
        (self.inputs / "images").mkdir(parents=True)
        (self.inputs / "scans").mkdir()
        default = frames is None
        frames = [] if default else frames
        for i, fid in enumerate((0, 147) if default else ()):
            (self.inputs / "images" / f"frame_{fid:06d}.png").write_bytes(b"png" + bytes([i]))
            frames.append({"frame_id": fid, "file": f"images/frame_{fid:06d}.png", "width": 64, "height": 48,
                           "intrinsic_matrix": [[50, 0, 32], [0, 50, 24], [0, 0, 1]],
                           "camera_to_world_opencv": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 3], [0, 0, 0, 1]],
                           "sequence_id": 0})
        if scan is None:
            (self.inputs / "scans" / "scan.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
        else:
            scan.export(str(self.inputs / "scans" / "scan.ply"))
        for f in frames:
            if "image" in f:
                f.pop("image").save(self.inputs / f["file"])
        (self.inputs / "cameras.json").write_text(json.dumps({"frames": frames, "source_scan_mesh": {"file": "scans/scan.ply"}}))
        files = [{"path": p.relative_to(self.inputs).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p.read_bytes())}
                 for p in sorted(self.inputs.rglob("*")) if p.is_file()]
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"schema": "test", "files": files}))
        # The manifest lives next to the inputs in the eval layout; here paths are relative to inputs.
        shutil.move(str(self.manifest), str(self.inputs / "manifest.json"))
        self.manifest = self.inputs / "manifest.json"
        self.out = self.root / "out"
        self.env = self.root / "env.json"
        self.env.write_text(json.dumps({"ars_python": sys.executable, "ars_src": str(repo / "src")}))

    def cleanup(self):
        remove_tree(self.root)

    def script(self, name, body):
        path = self.root / "scripts" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body, encoding="utf-8")
        return path

    def init(self, name="scene", *extra):
        scene = self.root / name
        run_rec("init", str(scene), "--inputs", str(self.inputs), "--manifest", str(self.manifest),
                "--output-root", str(self.out), "--env", str(self.env), "--no-view", *extra)
        return scene


def run_rec(*argv):
    """Run rec in-process; return (exit code, stdout, stderr)."""
    from ars.agent_workflows_verified.scene_tools import rec
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rec.main(list(argv))
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue(), err.getvalue()


# Shared by the unit tests (test_r2s_checks, test_r2s_render) and the real-ARS integration test.
POSITION = (1.0, 0.5, 0.0)
DOOR_TEXTURE = {"path": "evidence/look/tex/two.png", "size": [0.596, 0.534], "offset": [0.5, 0.5]}  # one repeat = the door front


def look_at(eye, target):
    import numpy as np
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    c2w[:3, 3] = eye
    return c2w


def frames():
    from PIL import Image
    out = []
    for fid, eye in ((10, (3.0, 0.5, 0.9)), (20, (2.6, 1.7, 1.3))):
        out.append({"frame_id": fid, "file": f"images/frame_{fid:06d}.png", "width": 320, "height": 240,
                    "intrinsic_matrix": [[250, 0, 160], [0, 250, 120], [0, 0, 1]],
                    "camera_to_world_opencv": look_at(eye, (1.0, 0.5, 0.4)).tolist(),
                    "image": Image.new("RGB", (320, 240), (128, 128, 128))})
    return out


def seal_session(profile):
    """The agent Session the pipeline seals with for a recon profile id (video-human: human2sim a0)."""
    from ars.agent_workflows_verified.driver.session import HUMAN2SIM_BASE, Session
    return Session("video-human-single" if profile == HUMAN2SIM_BASE else profile)


def spot_rows(ctx, obj, base, hz, details):
    """ART-10b/10c rows of one object as checks.ars.run makes them: plan, spot copy, one job per joint."""
    from concurrent.futures import ThreadPoolExecutor
    from ars.agent_workflows_verified.checks import ars
    from ars.agent_workflows_verified.checks.common import guarded
    plan = ars._plan_rows(guarded("ART-10b", obj.name, ars.LEVEL, lambda: ars._spot_plan(ctx, obj, hz)))
    rows = []
    with ThreadPoolExecutor(2) as pool:
        copy = pool.submit(ars._spot_runs, ctx, plan, base, pool) if ars._pending(plan) else None
        for part in ars._spot_parts([plan], [copy]):
            done, runs = part.result()
            rows += done
            details["runs"].update(runs)
    return rows


def spot_answer(work, state):
    """What `ars commands` of a spot answers: the state as initial snapshot and final state.json, no contacts."""
    state = dict(state, joint_q=[0.])
    (work / "state.json").write_text(json.dumps(state))
    joint = dict(label=f"object/{work.name}", q_start=0, q_count=1)
    info = {"entities": [{"joints": [joint]}]}
    return True, {"artifact_path": str(work), "receipts": [{"data": state}, {"data": {"rows": []}}, {"data": info}]}, "", ""


def rubric_for(scene):
    """The rubric the agent's checks command passes to the shared checkers for this workspace's profile."""
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace
    return seal_session(Workspace.find(scene).profile).for_checks()


def seal_cards(profile, verdicts):
    """Session.warning_cards with every seal-gate module run (driver seal.seal_gate): rubric v2, nothing blocks."""
    agent = seal_session(profile)
    ran = [*agent.seal_modules(), *agent.own_modules()]
    return agent.warning_cards(verdicts, ran=ran, modules=ran)


def seal_warnings(profile, verdicts):
    """The warning cards the seal-warnings turn hands the agent (actor agent), worded as `ID: verdict: reason`."""
    from ars.agent_workflows_verified.driver.session import reason_text
    return [reason_text(c) for c in seal_cards(profile, verdicts) if c['actor'] == 'agent']


def seal_unknown(profile, verdicts):
    """The unknown warning cards (agent and framework) of the seal gate."""
    return [c for c in seal_cards(profile, verdicts) if c['verdict'] == 'unknown']


def run_modules(scene, *names):
    from ars.agent_workflows_verified.checks.common import Context
    from ars.agent_workflows_verified.checks.run import checker_module
    ctx = Context(str(scene), rubric_for(scene))
    verdicts = []
    for name in names:
        verdicts += checker_module(name).run(ctx)[1]
    return ctx, verdicts


def texture_png(path, size=64):
    """Upper half red, lower half green (sRGB): shows which way up a texture landed."""
    import numpy as np
    from PIL import Image
    img = np.zeros((size, size, 3), np.uint8)
    img[:size // 2], img[size // 2:] = (200, 30, 30), (30, 200, 30)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    return path
