"""Workspace plumbing shared by rec, checks, scorecard and view: Git, blobs, trajectory, ARS calls."""
from ars.base.process.watched import PROGRESS_STALL_S, stall_message, watched_run
import datetime
import json
import locale
import os
import subprocess
import sys
import time
from pathlib import Path

from ars.agent_workflows_verified.scene_tools.lib import sha256_bytes, sha256_file
from ars.base.contracts.scene.repo import GIT_ENV, git_command

RECON_DIR = ".recon"
SCHEMA_V1, SCHEMA = "scene-recon.workspace.v1", "scene-recon.workspace.v2"
PACKAGE_DIR = Path(__file__).resolve().parent
V1_SCRIPT_COMPAT = PACKAGE_DIR / "_v1_script_compat"  # `recon` -> this package, for scripts recorded by v1 workspaces
V2_SCRIPT_COMPAT = PACKAGE_DIR / "_v2_script_compat"  # real2sim_agent.lib, for scripts recorded before lib moved here
SRC_ROOT = PACKAGE_DIR.parents[2]  # the directory holding the `ars` package: src/ in a checkout, site-packages when installed
AUTHOR = ["-c", "user.name=scene-recon", "-c", "user.email=scene-recon@localhost"]
TAIPEI = datetime.timezone(datetime.timedelta(hours=8), "Asia/Taipei")


class ReconError(Exception):
    """A refusal that the CLI reports as one line and exit code 2."""


def source_checkout():
    """The ARS source checkout this package runs from, or None when it runs from an installed wheel."""
    root = SRC_ROOT.parent
    return root if (root / "pyproject.toml").is_file() and (root / ".git").exists() else None


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _plain(value):
    """numpy scalars and arrays (from measurements) as plain JSON values."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def dump_json(path, value):
    """Write JSON as bytes (no newline translation) and return its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, ensure_ascii=False, default=_plain) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_evidence_file(root, path, sha256):
    """Read-only resolution shared with video checks; paths retain their scene-relative/absolute meaning."""
    path = Path(root) / path
    if not path.is_file():
        raise FileNotFoundError(f"missing evidence file {path}")
    if sha256_file(path) != sha256:
        raise ValueError(f"evidence hash mismatch: {path}")
    return path


def checked_root(path):
    """Mirror of the ARS RunContext rule (artifacts.checked_root): an output root must not sit in a source checkout;
    an empty .git folder (Codex's Linux sandbox mounts one in its writable roots) is not one."""
    path = Path(path)
    if not path.is_absolute():
        raise ReconError(f"output root must be absolute: {path}")
    path = path.resolve()
    for parent in (path, *path.parents):
        git = parent / ".git"
        if (parent / "pyproject.toml").exists() or git.is_file() or (git / "HEAD").exists():
            raise ReconError(f"output root {path} is inside a source checkout ({parent}); ARS would refuse it")
    return path


def git(root, *args, check=True, binary=False, stdin=None, executable=None):
    root = Path(root)
    result = subprocess.run([*git_command(root, executable=executable), *args],
                            input=stdin, capture_output=True, text=not binary)
    if check and result.returncode:
        err = result.stderr if not binary else result.stderr.decode(errors="replace")
        raise ReconError(f"git {' '.join(args)} failed: {err.strip()}")
    return result.stdout.strip() if not binary else result.stdout


def _text(data):
    """Bytes as git(...) returns its output: decoded as subprocess text mode does (locale encoding, universal
    newlines), stripped."""
    if sys.flags.utf8_mode:
        encoding = "utf-8"
    else:
        encoding = getattr(locale, "getencoding", lambda: locale.getpreferredencoding(False))()
    return data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n").strip()


def _batchable(spec):
    """Whether `git cat-file --batch` resolves `<rev>:<path>` or a blob OID as `git show` does: a plain
    repository-relative path (no ./ or ../ part, not absolute, one line) or a full hex object id."""
    if ":" not in spec:
        return len(spec) in (40, 64) and all(c in "0123456789abcdef" for c in spec)
    path = spec.partition(":")[2]
    parts = path.split("/")
    return (bool(path) and "\n" not in spec and "\r" not in spec and not path.startswith("/")
            and not {".", ".."} & set(parts))


def show_many(root, specs):
    """{`<rev>:<path>`: the text `git(root, "show", spec)` returns, or None where it fails}, with one
    `git cat-file --batch` process for all plain specs instead of one `git show` each (raw blob bytes both: `git show`
    of a blob applies no filter or textconv). Specs it cannot batch, or a batch that fails, go through `git show`."""
    specs = list(dict.fromkeys(specs))
    found, rest = {}, [s for s in specs if not _batchable(s)]
    batch = [s for s in specs if _batchable(s)]
    if batch:
        result = subprocess.run([*git_command(root), "cat-file", "--batch"],
                                input="".join(f"{s}\n" for s in batch).encode("utf-8"), capture_output=True)
        out, at, parsed = result.stdout, 0, {}
        try:
            for spec in batch:
                end = out.index(b"\n", at)
                header = out[at:end].split(b" ")
                at = end + 1
                if len(header) == 3 and header[1] in (b"blob", b"tree", b"commit", b"tag"):
                    size = int(header[2])
                    parsed[spec] = ("object", header[1], out[at:at + size])
                    at += size + 1
                else:  # "<spec> missing" / "<spec> ambiguous"
                    parsed[spec] = ("missing", None, None)
        except ValueError:
            parsed = None
        if result.returncode or parsed is None or at != len(out):
            rest += batch
        else:
            for spec, (state, kind, data) in parsed.items():
                if state == "missing":
                    found[spec] = None
                elif kind == b"blob":
                    try:
                        found[spec] = _text(data)
                    except UnicodeDecodeError:  # git show's text-mode decode raises it too: not a JSON file
                        found[spec] = None
                else:  # a tree, commit or tag prints otherwise with git show: ask it
                    rest.append(spec)
    for spec in rest:
        try:
            found[spec] = git(root, "show", spec)
        except (ReconError, UnicodeDecodeError):
            found[spec] = None
    return found


def head(root):
    out = git(root, "rev-parse", "--verify", "-q", "HEAD", check=False)
    return out or None


def tree_of(root, rev="HEAD"):
    return git(root, "rev-parse", f"{rev}^{{tree}}")


def dirty(root):
    return git(root, "--no-optional-locks", "status", "--porcelain", "--untracked-files=all")  # never takes index.lock


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.meta_dir = self.root / RECON_DIR
        self.config = load_json(self.meta_dir / "workspace.json")

    @classmethod
    def find(cls, scene=None):
        start = Path(scene or os.environ.get("RECON_SCENE") or Path.cwd()).resolve()
        for candidate in (start, *start.parents):
            if (candidate / RECON_DIR / "workspace.json").is_file():
                return cls(candidate)
        raise ReconError(f"no scene workspace at or above {start}; pass --scene")

    @property
    def profile(self):
        return self.config.get("profile", {}).get("id", "video-task")

    @property
    def scene_json(self):
        return self.root / "scene.json"

    @property
    def output_root(self):
        return Path(self.config["output_root"])

    def run_dir(self, commit):
        return self.output_root / "runs" / self.config["scene_id"] / commit[:12]

    def blob(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        digest = sha256_bytes(data)
        path = self.meta_dir / "blobs" / digest
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return digest

    def blob_path(self, digest):
        path = self.meta_dir / "blobs" / digest
        if not path.is_file() or sha256_file(path) != digest:
            raise ReconError(f"blob {digest} missing or modified")
        return path

    def events(self):
        path = self.meta_dir / "trajectory.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append(self, event):
        events = self.events()
        event = {"seq": len(events), "time": now_iso(), "actor": os.environ.get("RECON_ACTOR", "user"), **event}
        with (self.meta_dir / "trajectory.jsonl").open("ab") as stream:
            stream.write((json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        if event.get("kind") == "edit" and event.get("status") == "ok":
            from functools import partial
            from ars.base.process.stability import StabilityWatch
            StabilityWatch(self.scene_json, partial(git, self.root)).changed()
        return event

    def env(self):
        return self.config.get("env", {})

    @property
    def v1_scripts(self):
        """Scripts recorded by a v1 workspace may import `recon.lib`."""
        return SCHEMA_V1 in (self.config.get("schema"), self.config.get("created_schema"))

    def cameras_path(self):
        """Prefer supplied input cameras; otherwise read the hash-bound recovered video cameras."""
        original = self.config["inputs"].get("cameras")
        if original:
            from ars.agent_workflows_verified.scene_tools.lib import cameras_uncalibrated
            if not cameras_uncalibrated(load_json(original)):
                return Path(original)
        sidecar = self.root / "evidence" / "video.json"
        if not sidecar.is_file():
            return None
        try:
            data = load_json(sidecar)
            if not isinstance(data, dict) or "object" in data:
                raise ValueError("video evidence must be a scene sidecar")
            if "cameras" not in data:
                return None
            ref = data["cameras"]
            return checked_evidence_file(self.root, ref["path"], ref["sha256"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ReconError(f"invalid recovered cameras in {sidecar}: {exc}") from exc

    def source_frames(self):
        """{frame_id: lib.Frame} of the source cameras (cameras_path, read by lib.load_cameras), each Frame.file the
        absolute path of its image or "" when there is none: an input calibration row names a file under the inputs
        root; a recovered video camera names its frame by frame_id only, whose image is the evidence/video.json
        `indexes` frame (.recon/video) with the sha256 of that frame's frames row."""
        from dataclasses import replace
        from ars.agent_workflows_verified.scene_tools.lib import load_cameras
        from ars.base.contracts.scene.repo import resolve_reference
        path = self.cameras_path()
        if path is None:
            return {}
        original = self.config["inputs"].get("cameras")
        if original and Path(original) == Path(path):
            root = Path(self.config["inputs"]["root"])
            return {fid: replace(f, file=str(root / f.file) if f.file else "") for fid, f in load_cameras(path).items()}
        video = load_json(self.root / "evidence" / "video.json")
        images = {}
        for ref in video.get("indexes") or ():
            try:
                index = resolve_reference(self.root, ref["path"])
                for row in load_json(index).get("frames") or ():
                    images[row["sha256"]] = str(index.parent / row["file"])
            except (OSError, ValueError, KeyError, TypeError):
                continue  # an unreadable index leaves its frames without an image (VID checks report it)
        return {fid: replace(f, file=images.get(f.extra.get("sha256"), ""))
                for fid, f in load_cameras(path, video.get("frames") or ()).items()}

    def script_env(self):
        inputs = self.config["inputs"]
        work = self.output_root / "work"
        work.mkdir(parents=True, exist_ok=True)
        extra = {"RECON_SCENE": str(self.root), "RECON_INPUTS": inputs["root"], "RECON_OUT": str(work),
                 "RECON_CAMERAS": str(self.cameras_path() or ""), "RECON_SCAN": inputs.get("scan") or "",
                 "PYTHONPATH": os.pathsep.join([str(SRC_ROOT), str(V2_SCRIPT_COMPAT)] + ([str(V1_SCRIPT_COMPAT)] if self.v1_scripts else [])),
                 "PYTHONHASHSEED": "0"}
        # An agent trace hook (observation only) stays active in recorded scripts.
        hook = os.environ.get("RECON_TRACE_HOOK_DIR")
        if hook:
            extra["PYTHONPATH"] = hook + os.pathsep + extra["PYTHONPATH"]
        return {**os.environ, **extra}

    def script_flags(self):
        profile = self.config.get("profile", {})
        allowed = self.env().get("behaviour_scripts", profile.get("behaviour_scripts", False))
        return ["--allow-ik-objectives"] if allowed is True else []

    def ars_command(self, *args):
        """Command and environment that run this clone's ARS (PYTHONPATH=<ars src>)."""
        env = self.env()
        if not env.get("ars_python") or not env.get("ars_src"):
            raise ReconError("env config lacks ars_python/ars_src; ARS cannot be called")
        if args and args[0] in {"commands", "run"}:
            args = (*args, *self.script_flags())
        return ([env["ars_python"], "-B", "-m", "ars", *args],
                {**os.environ, "PYTHONPATH": env["ars_src"], "PYTHONDONTWRITEBYTECODE": "1",
                 **({GIT_ENV: env["git"]} if env.get("git") else {})})

    def ars_roots(self, run_dir):
        """ARS output and cache roots, checked before any ARS call."""
        return checked_root(Path(run_dir) / "ars"), checked_root(self.output_root / "cache")


def last_json(text):
    """ARS prints its result JSON last; Warp may print banners before it on stdout."""
    lines = (text or "").splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("{"):
            try:
                value = json.loads("\n".join(lines[i:]))
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return None


def run_ars(ws, args, run_dir, stall_s=PROGRESS_STALL_S, *, wall_s=None):
    """Run `python -m ars <args>` and return (ok, parsed stdout JSON or None, stdout, stderr)."""
    out_root, cache_root = ws.ars_roots(run_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    command, env = ws.ars_command(*args, *(["--step-progress"] if wall_s is not None else []), "--cache-root", str(cache_root),
                                  *(["--output-root", str(out_root)] if args[0] != "robots" else []))
    started = time.monotonic()
    measure = {}
    def progress(event):
        if event.get('stage') == 'step':
            measure['steps_completed'] = event['done']
            if 'stepping_s' in event:
                measure['stepping_s'] = event['stepping_s']
            if 'startup_s' in event:
                measure.update({k: event[k] for k in ('startup_s', 'shared_cache_hit', 'shared_kernel_cache',
                                                       'cached_modules', 'compiled_modules') if k in event})
                measure['startup_s'] = time.monotonic() - started
    result = watched_run(command, env=env, stall_s=stall_s, relay=True, step_budget_s=wall_s, on_progress=progress)
    if wall_s is not None and 'startup_s' not in measure:
        measure.update(startup_s=time.monotonic() - started, steps_completed=0, shared_cache_hit=None)
    if result.ended:
        return False, measure or None, result.stdout, stall_message(result.ended)
    parsed = last_json(result.stdout)
    if parsed and wall_s is not None:
        parsed.update(measure)
    ok = result.returncode == 0 and isinstance(parsed, dict) and parsed.get("status") in {"COMPLETE", "PREPARED"}
    return ok, parsed or measure or None, result.stdout, result.stderr


def candidate(ws):
    return ws.config["ars"]["candidate"]

