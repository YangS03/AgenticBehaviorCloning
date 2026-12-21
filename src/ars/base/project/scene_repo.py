"""Scene repository: scene edits as Git revisions of the scene's own repository (never the ARS source checkout).

A scene repository is a Git working tree whose root holds the scene file (rec workspace v2 layout: ``scene.json``,
``packs/<name>/``, ``<name>/`` model directories with ``source_root: "."``, ``evidence/``, ``evidence/look/``).
This module owns the plumbing build-mode edits share:

- ``SceneRepo.open(scene_json)``: locate the repository and check the layout;
- ``lock()``: one writer at a time (a byte-range lock on ``<git dir>/ars-scene.lock``; the OS releases it when the
  holder dies), honoured by the editor's agent tools and by ``rec``; ``agent_lock()`` is a separate one for writes
  into the git-ignored ``.agent/`` (its size budget), so they never wait for a scene edit's reload;
- ``commit(...)``: ``git add -A`` + one commit with the ARS author and trailers, plus a rec ``edit`` event when the
  repository is a rec workspace (``.recon/workspace.json``), so ``rec replay`` reproduces every tree; it refuses a
  scene whose references a commit cannot hold (``base.contracts.scene.repo``: git-ignored paths such as .agent/) and changed
  files naming paths seal cannot pack (an absolute behaviour script path, for example);
- ``revert(...)``: back out one tool commit with a new commit (no history rewrite);
- ``revisions()`` and ``diff()``: the timeline and a structured diff (entities added/removed/moved/changed, MJCF
  parameter changes, files);
- ``materialise(commit, root)``: a clean detached clone of an older revision for read-only preview;
- ``prepare_agent_dir()``: the git-ignored agent work directory ``.agent/`` (exclude goes in ``git_common_dir`` so
  linked worktrees honour it too);
- ``line_add()`` / ``line_remove()`` / ``merge_preview()`` / ``merge_commit()`` / ``line_sync()``: per-worker linked
  worktrees under ``<scene>/.agent/lines/<id>`` on branch ``line/<id>``, merged via ``scene_merge``.

GEN-07 and trajectory on lines: ``.recon/`` is git-ignored and lives only in the main repository root, so
``workspace()`` is ``None`` on a linked line worktree. Draft commits on a line therefore neither append to main's
``.recon/trajectory.jsonl`` nor emit GEN-07 reminders; main records one ``edit`` event (and GEN-07 feedback) when the
parent accepts the 2-parent merge commit, keeping ``rec replay`` linear on main.

Git is the only dependency; nothing here imports physics or the editor. There is no undo machinery: reverting is
plain Git (``git revert``/``checkout``), a reload then picks up the resulting tree.
"""
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

from ars.base.contracts.scene.repo import git_command
from ars.base.contracts.scene.repo import RULE as REFERENCE_RULE, mjcf_params, package_refusal, reference_errors

AGENT_DIR = ".agent"
AUTHOR_NAME, AUTHOR_EMAIL = "ARS agent", "agent@ars.invalid"
LOCK_NAME = "ars-scene.lock"
AGENT_LOCK_NAME = "ars-agent.lock"
COMMON_LOCK_NAME = "ars-repo.lock"
POSE_KEYS = ("position", "quaternion")
TRAILER = re.compile(r"^(ARS-[A-Za-z-]+):\s*(.*)$")
MATERIALISED_KEEP = 8
RECON_DIR = ".recon"


class SceneRepoError(ValueError):
    """A refusal the caller reports as one line (not a repository, dirty tree, lock busy, git failure)."""


def _run(root, *args, check=True, binary=False, stdin=None, env=None, quiet=False):
    root = Path(root)
    # Byte-exact trees: pack_sha256 hashes manifest bytes, so no newline conversion (rec sets the same locally).
    # Pipes stay binary: text mode on Windows writes each newline of stdin as CR LF, so update-index --index-info
    # read the path "scene.json<CR>" and left scene.json unmerged.
    if isinstance(stdin, str):
        stdin = stdin.encode("utf-8")
    result = subprocess.run([*git_command(root, "-c", "core.autocrlf=false", "-c", "core.safecrlf=false"), *args], input=stdin,
                            capture_output=True, env=env, timeout=120,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if check and result.returncode:
        raise SceneRepoError(f"git {' '.join(args[:3])} failed: {_text(result.stderr).strip()[:400]}")
    if quiet:
        return result.returncode
    return result.stdout if binary else _text(result.stdout).strip()


def _text(data):
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


class _Lock:
    """Exclusive byte-range lock on a persistent file; released by the OS when the process ends."""
    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def acquire(self, timeout):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = open(self.path, "a+b")
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.stream.seek(0)
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.stream.close(); self.stream = None
                    raise SceneRepoError(f"scene repository is locked by a parallel operation ({self.path.name}: another "
                                         "tool call's edit or copy is still running); retry when it finishes") from None
                time.sleep(.05)

    def release(self):
        if self.stream is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close(); self.stream = None


def is_link_or_reparse(path):
    """Whether `path` is a symlink, Windows directory junction, or other NTFS reparse point (no follow)."""
    p = Path(path)
    if p.is_symlink():
        return True
    if hasattr(p, "is_junction") and p.is_junction():
        return True
    try:
        st = os.lstat(p)
    except OSError:
        return False
    return bool(getattr(st, "st_reparse_tag", 0))


def scene_entities(scene):
    """{name: (collection, entry)} for every named entry of a top-level list in a scene document."""
    out = {}
    for key, value in scene.items():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    out[item["name"]] = (key, item)
    return out


class SceneRepo:
    def __init__(self, root, scene_name="scene.json"):
        self.root = Path(root).resolve()
        self.scene_name = scene_name

    # ---------- opening ----------
    @classmethod
    def open(cls, scene_json):
        """The repository whose top level holds `scene_json` (the rec layout); refuses anything else."""
        scene = Path(scene_json).resolve()
        if not scene.is_file():
            raise SceneRepoError(f"scene file {scene} does not exist")
        top = _run(scene.parent, "rev-parse", "--show-toplevel", check=False)
        if not top:
            raise SceneRepoError(f"scene {scene} is not inside a Git repository (build mode needs a scene repository)")
        root = Path(top).resolve()
        if scene.parent != root:
            raise SceneRepoError(f"scene file must sit at the scene repository root {root}, not in {scene.parent}")
        if (root / "pyproject.toml").is_file() and (root / "src" / "ars").is_dir():
            raise SceneRepoError("the scene repository must not be the ARS source checkout")
        return cls(root, scene.name)

    @property
    def scene_json(self):
        return self.root / self.scene_name

    @property
    def git_dir(self):
        return Path(_run(self.root, "rev-parse", "--absolute-git-dir"))

    @property
    def git_common_dir(self):
        raw = _run(self.root, "rev-parse", "--git-common-dir")
        path = Path(raw)
        return (path if path.is_absolute() else (self.root / path)).resolve()

    def git(self, *args, **options):
        return _run(self.root, *args, **options)

    def head(self):
        return _run(self.root, "rev-parse", "--verify", "-q", "HEAD", check=False) or None

    def tree(self, rev="HEAD"):
        return _run(self.root, "rev-parse", f"{rev}^{{tree}}")

    def dirty(self):
        """Tracked or untracked changes (ignored files, e.g. .agent/, excluded): what the prepare check refuses."""
        return _run(self.root, "--no-optional-locks", "status", "--porcelain", "--untracked-files=all")  # no index.lock

    def require_clean(self):
        changes = self.dirty()
        if changes:
            raise SceneRepoError("scene repository has uncommitted changes; commit or discard them first: "
                                 + "; ".join(changes.splitlines()[:5]))

    def scene(self, rev=None):
        """The scene document at `rev` (None: the working tree)."""
        if rev is None:
            return json.loads(self.scene_json.read_text(encoding="utf-8"))
        return json.loads(self.show(rev, self.scene_name))

    def show(self, rev, path):
        return _run(self.root, "show", f"{rev}:{Path(path).as_posix()}")

    # ---------- agent work directory ----------
    def prepare_agent_dir(self):
        """Create `.agent/` and ignore it without touching tracked files (info/exclude); the next tool commit also
        lists it in the tracked .gitignore (ensure_gitignore). Returns the directory."""
        folder = self.root / AGENT_DIR
        if is_link_or_reparse(folder):
            raise SceneRepoError(f"{AGENT_DIR}/ must not be a symlink or reparse point")
        folder.mkdir(exist_ok=True)
        (folder / "records").mkdir(exist_ok=True)
        exclude = self.git_common_dir / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        lines = exclude.read_text(encoding="utf-8").splitlines() if exclude.is_file() else []
        if f"/{AGENT_DIR}/" not in lines and f"{AGENT_DIR}/" not in lines:
            with exclude.open("a", encoding="utf-8") as stream:
                stream.write(("\n" if lines and lines[-1] else "") + f"/{AGENT_DIR}/\n")
        return folder

    def ensure_gitignore(self):
        """Working-tree edit: `.agent/` listed in the scene's .gitignore (part of the edit being committed)."""
        path = self.root / ".gitignore"
        data = path.read_bytes() if path.is_file() else b""
        lines = data.decode("utf-8").splitlines()
        if any(line.strip() in {".agent/", "/.agent/", ".agent"} for line in lines):
            return False
        path.write_bytes(data + (b"" if not data or data.endswith(b"\n") else b"\n") + b".agent/\n")
        return True

    def ignored(self, relative):
        return _run(self.root, "check-ignore", "-q", relative, check=False, quiet=True) == 0

    # ---------- writing ----------
    @contextlib.contextmanager
    def lock(self, timeout=10.):
        held = _Lock(self.git_dir / LOCK_NAME).acquire(timeout)
        try:
            yield
        finally:
            held.release()

    @contextlib.contextmanager
    def agent_lock(self, timeout=10.):
        """One writer of `.agent/` at a time; independent of lock(), which a scene edit holds through its reload."""
        held = _Lock(self.git_dir / AGENT_LOCK_NAME).acquire(timeout)
        try:
            yield
        finally:
            held.release()

    @contextlib.contextmanager
    def common_lock(self, timeout=10.):
        """Exclusive lock in git_common_dir for shared repository operations (worktree add/remove, merge commits)."""
        held = _Lock(self.git_common_dir / COMMON_LOCK_NAME).acquire(timeout)
        try:
            yield
        finally:
            held.release()

    def _author_env(self):
        return {**os.environ, "GIT_AUTHOR_NAME": AUTHOR_NAME, "GIT_AUTHOR_EMAIL": AUTHOR_EMAIL,
                "GIT_COMMITTER_NAME": AUTHOR_NAME, "GIT_COMMITTER_EMAIL": AUTHOR_EMAIL}

    def commit(self, subject, trailers, *, body=None):
        """Stage everything (ignored files excluded) and commit; returns {commit, parent, tree, patch} (patch: the
        diff bytes for the rec event; a binary file appears only by its full blob ids, the commit holds its bytes) or
        None when nothing changed. `trailers` is an ordered {key: value}.
        Refuses a scene.json naming paths no commit holds and changed files naming paths seal cannot pack
        (base.contracts.scene.repo); a refused change stays in the working tree, unstaged."""
        self._invalidate_start()
        self.require_references()
        self.git("add", "-A")
        changed = [name for name in self.git("diff", "--cached", "--name-only", "-z").split("\0") if name]
        if not changed:
            return None
        self.require_packable(changed)
        parent = self.head()
        patch = self.git("diff", "--cached", "--full-index", binary=True)
        lines = [subject.strip().splitlines()[0][:200], ""]
        if body:
            lines += [body.strip(), ""]
        lines += [f"{k}: {v}" for k, v in trailers.items()]
        self.git("commit", "-q", "--no-verify", "-F", "-", stdin="\n".join(lines) + "\n", env=self._author_env())
        result = {"commit": self.head(), "parent": parent, "tree": self.tree(), "patch": patch}
        if self.workspace():
            from ars.base.contracts.agent.recon_log import build_feedback
            result["GEN-07"] = build_feedback(self.root, result["commit"], _run)
        return result

    def _invalidate_start(self):
        from ars.base.contracts.scene.repo import worker_unread
        if b'"initial_checkpoint"' not in self.scene_json.read_bytes() or not self.head():
            return
        scene = self.scene()
        if scene.get('initial_checkpoint') and self.scene('HEAD').get('initial_checkpoint') == scene['initial_checkpoint']:
            changed = self.git('diff', 'HEAD', '--name-only', '-z').split('\0')
            changed += self.git('ls-files', '--others', '--exclude-standard', '-z').split('\0')
            if any(path and not worker_unread(path) for path in changed):
                del scene['initial_checkpoint']
                self.scene_json.write_text(json.dumps(scene, indent=2)+'\n', encoding='utf-8')

    def require_references(self, scene=None):
        """Every scene reference is committed in this repository or outside it (seal reads the commit)."""
        try:
            scene = self.scene() if scene is None else scene
        except ValueError:
            return  # an unparsable scene.json is the load gate's refusal
        errors = reference_errors(self.root, scene)
        if errors:
            raise SceneRepoError("scene references no commit can hold: " + "; ".join(errors) + ". " + REFERENCE_RULE)

    def require_packable(self, names):
        """Seal's package check on the staged `names` (repository-relative); a refusal unstages everything."""
        try:
            scene = self.scene()
        except ValueError:
            return  # an unparsable scene.json is the load gate's refusal
        refusal = package_refusal(self.root, scene, names, scene_file=self.scene_name)
        if refusal:
            if self.head():
                self.git("reset", "-q")
            else:
                self.git("rm", "-q", "-r", "--cached", ".")
            raise SceneRepoError(refusal)

    def revert(self, commit, reason, trailers=None, also=()):
        """Back out `commit` and the earlier commits `also` (newest first: a reload:false batch) with one new commit
        (plain `git revert`, no history rewrite); returns the new commit."""
        self.git("revert", "--no-edit", "--no-commit", commit, *also)
        lines = [f"Revert ARS edit {commit[:12]}: {reason.splitlines()[0][:160]}", "",
                 *(f"This reverts commit {c}." for c in (commit, *also)), "", f"ARS-Reverts: {' '.join((commit, *also))}",
                 "ARS-Gate: rejected"]
        lines += [f"{k}: {v}" for k, v in (trailers or {}).items()]
        self.git("commit", "-q", "--no-verify", "-F", "-", stdin="\n".join(lines) + "\n", env=self._author_env())
        return self.head()

    # ---------- rec trajectory (scene-recon.workspace.v2) ----------
    def workspace(self):
        path = self.root / RECON_DIR / "workspace.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def record_event(self, event, patch):
        """Append one event to .recon/trajectory.jsonl with the patch as a blob, in rec's own format; None outside a
        rec workspace. An edit whose reload gate failed is recorded with status "rejected" (replay skips it)."""
        if event.get("kind") == "edit" and event.get("status") == "ok":
            from ars.base.process.stability import StabilityWatch
            StabilityWatch.for_repo(self).changed()
        config = self.workspace()
        if config is None:
            return None
        meta = self.root / RECON_DIR
        digest = hashlib.sha256(patch).hexdigest()
        blob = meta / "blobs" / digest
        if not blob.exists():
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(patch)
        path = meta / "trajectory.jsonl"
        seq = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) if path.is_file() else 0
        row = {"seq": seq, "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "actor": "agent",
               **event, "blob_refs": {**(event.get("blob_refs") or {}), "patch": digest}}
        with path.open("ab") as stream:
            stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        return row["seq"]

    # ---------- reading ----------
    def revisions(self, limit=20, current=None):
        """Newest first: commit, parent, subject, author, time, trailers, gate (ok | rejected | revert), current."""
        fmt = "%H%x1f%P%x1f%an <%ae>%x1f%cI%x1f%s%x1f%(trailers:only,unfold)%x1e"
        out = self.git("log", f"-n{max(1, min(int(limit), 200))}", f"--format={fmt}") if self.head() else ""
        rows, reverted = [], set()
        for chunk in out.split("\x1e"):
            parts = chunk.strip("\n").split("\x1f")
            if len(parts) < 6:
                continue
            trailers = {}
            for line in parts[5].splitlines():
                match = TRAILER.match(line.strip())
                if match:
                    trailers[match.group(1)] = match.group(2)
            if "ARS-Reverts" in trailers:
                reverted.update(trailers["ARS-Reverts"].split())
            rows.append(dict(commit=parts[0], parent=(parts[1].split() or [None])[0], author=parts[2], time=parts[3],
                             subject=parts[4], trailers=trailers, tool=trailers.get("ARS-Tool")))
        head = self.head()
        for row in rows:
            row["gate"] = "revert" if "ARS-Reverts" in row["trailers"] else "rejected" if row["commit"] in reverted else "ok"
            row["head"] = row["commit"] == head
            row["current"] = row["commit"] == current if current else row["head"]
        return rows

    def diff(self, a="HEAD~1", b="HEAD"):
        """Structured diff of two revisions: entities added/removed/moved/changed by name, MJCF parameter changes of
        the entities in both, and the changed files."""
        a, b = self.git("rev-parse", "--verify", a), self.git("rev-parse", "--verify", b)
        try:
            before = scene_entities(self.scene(a))
        except (SceneRepoError, ValueError):
            before = {}
        after = scene_entities(self.scene(b))
        result = dict(schema="ars.scene-diff.v1", **{"from": a, "to": b}, added=[], removed=[], moved=[], changed=[], params=[])
        for name in sorted(after.keys() - before.keys()):
            result["added"].append(dict(name=name, collection=after[name][0], **{k: after[name][1].get(k) for k in POSE_KEYS if k in after[name][1]}))
        for name in sorted(before.keys() - after.keys()):
            result["removed"].append(dict(name=name, collection=before[name][0]))
        for name in sorted(before.keys() & after.keys()):
            old, new = before[name][1], after[name][1]
            if old == new:
                continue
            rest = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
            if rest <= set(POSE_KEYS):
                result["moved"].append(dict(name=name, before={k: old.get(k) for k in POSE_KEYS}, after={k: new.get(k) for k in POSE_KEYS}))
            else:
                result["changed"].append(dict(name=name, fields=sorted(rest)))
        result["params"] = self.entity_params(a, b, before, after)
        files = self.git("diff", "--name-status", a, b)
        result["files"] = [dict(status=line.split("\t")[0], path=line.split("\t")[-1]) for line in files.splitlines() if line.strip()]
        return result

    def entity_params(self, a, b, before, after):
        """MJCF parameter changes ({entity, param, before, after}) of the entities in both `before` and `after`
        (scene_entities at revisions or trees `a` and `b`). Reads the pack manifests and MJCF entries in two
        `show_many` batches, not four git processes per entity (~0.2 s each on Windows: T31 merges took 70-230 s)."""
        names = sorted(before.keys() & after.keys())
        packs = [(rev, n, side[n][1]["pack"]) for rev, side in ((a, before), (b, after)) for n in names
                 if isinstance(side[n][1].get("pack"), str) and side[n][1].get("source_root") in (".", "./", "")]
        entries = {}
        for (rev, n, _), text in zip(packs, self.show_many((rev, p) for rev, _, p in packs)):
            try:
                doc = json.loads(text) if text is not None else None
            except ValueError:
                doc = None
            entry = doc.get("entry") if isinstance(doc, dict) else None
            if isinstance(entry, str):
                entries[rev, n] = entry
        both = [n for n in names if (a, n) in entries and (b, n) in entries]
        texts = self.show_many([(a, entries[a, n]) for n in both] + [(b, entries[b, n]) for n in both])
        rows = []
        for name, text_a, text_b in zip(both, texts[:len(both)], texts[len(both):]):
            if text_a is None or text_b is None:
                continue
            try:
                pa, pb = mjcf_params(text_a), mjcf_params(text_b)
            except (SceneRepoError, ET.ParseError):
                continue
            for key in sorted(pa.keys() | pb.keys()):
                if pa.get(key) != pb.get(key):
                    rows.append(dict(entity=name, param=key, before=pa.get(key), after=pb.get(key)))
        return rows

    def show_many(self, specs):
        """`show` of many (rev, path) pairs through one `git cat-file --batch`: the text of each, None when it is not
        a file at that revision."""
        specs = [(rev, Path(path).as_posix()) for rev, path in specs]
        if not specs:
            return []
        if any("\n" in f"{rev}{path}" or "\r" in f"{rev}{path}" for rev, path in specs):
            raise SceneRepoError("show_many: a revision or path contains a line break")
        data = self.git("cat-file", "--batch", stdin="".join(f"{rev}:{path}\n" for rev, path in specs), binary=True)
        out, pos = [], 0
        try:
            for _ in specs:
                end = data.index(b"\n", pos)
                header = data[pos:end].rstrip(b"\r").rsplit(b" ", 2)
                pos = end + 1
                if len(header) != 3 or not header[2].isdigit():  # "<name> missing" / "<name> ambiguous"
                    out.append(None)
                    continue
                size = int(header[2])
                if pos + size > len(data):
                    raise ValueError("truncated output")
                out.append(_text(data[pos:pos + size]).strip() if header[1] == b"blob" else None)
                pos += size + 1
        except ValueError as exc:
            raise SceneRepoError(f"git cat-file --batch output could not be read: {exc}") from None
        return out

    # ---------- preview of an older revision ----------
    def materialise(self, commit, root):
        """A clean detached clone of `commit` under `<root>/<commit12>` (reused when present; at most
        MATERIALISED_KEEP kept, least recently used removed). Returns its scene file path."""
        commit = self.git("rev-parse", "--verify", f"{commit}^{{commit}}")
        if commit == self.head() and not self.dirty():
            return self.scene_json
        root = Path(root).resolve()
        if root.is_relative_to(self.root):
            raise SceneRepoError("materialised revisions must live outside the scene repository")
        target = root / commit[:12]
        if not (target / ".git").exists():
            root.mkdir(parents=True, exist_ok=True)
            _run(root, "clone", "-q", "--shared", "--no-checkout", str(self.root), str(target))
            _run(target, "checkout", "-q", "--detach", commit)
        os.utime(target)
        clones = sorted((p for p in root.iterdir() if (p / ".git").exists()), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in clones[MATERIALISED_KEEP:]:
            shutil.rmtree(old, ignore_errors=True)
        return target / self.scene_name

    # ---------- worker lines & 3-way merge ----------
    def line_path(self, worker_id):
        return self.prepare_agent_dir() / "lines" / worker_id

    def line_branch(self, worker_id):
        return f"line/{worker_id}"

    def line_add(self, worker_id, base=None):
        """Create linked worktree `<scene>/.agent/lines/<worker_id>` on branch `line/<worker_id>` from `base` (HEAD)."""
        with self.common_lock():
            path = self.line_path(worker_id)
            branch = self.line_branch(worker_id)
            base_rev = self.git("rev-parse", "--verify", f"{base or 'HEAD'}^{{commit}}")
            path.parent.mkdir(parents=True, exist_ok=True)
            self.git("worktree", "add", "-q", "-b", branch, str(path), base_rev)
        line_repo = SceneRepo.open(path / self.scene_name)
        line_repo.prepare_agent_dir()
        return line_repo

    def line_branch_exists(self, worker_id):
        return self.git("rev-parse", "--verify", "--quiet", f"refs/heads/{self.line_branch(worker_id)}",
                        check=False, quiet=True) == 0

    def line_reattach(self, worker_id):
        """Re-attach a linked worktree `<scene>/.agent/lines/<worker_id>` to an existing branch `line/<worker_id>`."""
        with self.common_lock():
            path = self.line_path(worker_id)
            branch = self.line_branch(worker_id)
            if not self.line_branch_exists(worker_id):
                raise SceneRepoError(f"line branch {branch!r} does not exist")
            if not path.is_dir():
                path.parent.mkdir(parents=True, exist_ok=True)
                self.git("worktree", "add", "-q", str(path), branch)
        line_repo = SceneRepo.open(path / self.scene_name)
        line_repo.prepare_agent_dir()
        return line_repo

    def line_remove(self, worker_id, *, delete_branch=True):
        """Remove linked worktree for `worker_id` and (by default) delete branch `line/<worker_id>`."""
        with self.common_lock():
            path = self.root / AGENT_DIR / "lines" / worker_id
            if path.exists():
                rc = self.git("worktree", "remove", "--force", str(path), check=False, quiet=True)
                if rc != 0:
                    shutil.rmtree(path, ignore_errors=True)
                    self.git("worktree", "prune", check=False, quiet=True)
            else:
                self.git("worktree", "prune", check=False, quiet=True)
            if delete_branch:
                self.git("branch", "-D", self.line_branch(worker_id), check=False, quiet=True)

    def merge_preview(self, theirs_rev, *, resolve=None, scope=None, base=None):
        """Non-mutating 3-way merge preview of `theirs_rev` into HEAD via `git read-tree -m -i --aggressive` + Python JSON
        merge (`base`: see scene_merge.merge_trees)."""
        from .scene_merge import merge_trees
        return merge_trees(self, self.head(), theirs_rev, resolve=resolve, scope=scope, base=base)

    def merge_commit(self, theirs_rev, *, subject, trailers, resolve=None, scope=None,
                     expected_parent=None, expected_tree=None, base=None, preview=None):
        """Commit a 2-parent merge of `theirs_rev` into HEAD via `commit-tree` + `git merge --ff-only`. `preview`: a
        merge_preview answer, used instead of merging again when HEAD, `theirs_rev`, resolve, scope and base are still
        its own (merge_trees is a function of them).
        Refuses if conflicts or reference errors remain, if the working tree is dirty, or if HEAD/tree moved since preview.
        Returns `committed=False, status='nothing to merge'` without committing when the line has no changes over HEAD."""
        from .scene_merge import merge_trees
        with self.common_lock():
            with self.lock():
                self.require_clean()
                mine_sha = self.head()
                if expected_parent is not None and mine_sha != expected_parent:
                    raise SceneRepoError(
                        f"HEAD moved since preview ({expected_parent[:12]} -> {mine_sha[:12]}); re-preview before accepting"
                    )
                theirs_sha = self.git("rev-parse", "--verify", f"{theirs_rev}^{{commit}}")
                request = dict(resolve=dict(resolve or {}), scope=scope, base=base)
                if not (preview and (preview["mine"], preview["theirs"], preview.get("request")) == (mine_sha, theirs_sha, request)):
                    preview = merge_trees(self, mine_sha, theirs_sha, resolve=resolve, scope=scope, base=base)
                if preview["conflicts"]:
                    names = ", ".join(c["entity"] for c in preview["conflicts"][:8])
                    raise SceneRepoError(f"unresolved merge conflicts ({len(preview['conflicts'])}): {names}")
                if preview["errors"]:
                    raise SceneRepoError("merge validation failed: " + "; ".join(preview["errors"][:5]))
                if expected_tree is not None and preview["tree"] != expected_tree:
                    raise SceneRepoError("merge candidate tree changed since preview; re-preview before accepting")
                if preview.get("nothing_to_merge"):
                    return {"commit": mine_sha, "parent": mine_sha, "second_parent": None,
                            "tree": preview["tree"], "patch": b"", "preview": preview,
                            "committed": False, "status": "nothing to merge"}
                lines = [subject.strip().splitlines()[0][:200], ""]
                lines += [f"{k}: {v}" for k, v in (trailers or {}).items()]
                commit_sha = self.git("commit-tree", preview["tree"], "-p", mine_sha, "-p", theirs_sha,
                                      stdin="\n".join(lines) + "\n", env=self._author_env())
                self.git("merge", "--ff-only", "-q", commit_sha)
                patch = self.git("diff", "--full-index", mine_sha, commit_sha, binary=True)
                result = {"commit": commit_sha, "parent": mine_sha, "second_parent": theirs_sha,
                          "tree": preview["tree"], "patch": patch, "preview": preview, "committed": True}
                if self.workspace():
                    from ars.base.contracts.agent.recon_log import build_feedback
                    result["GEN-07"] = build_feedback(self.root, commit_sha, _run)
                return result

    def line_sync(self, main_rev, *, resolve=None, base=None):
        """Merge `main_rev` (parent's HEAD) into this line worktree. Returns {status, commit, main_head, conflicts, diff}.
        With `base` (a merge of this line into main was reverted) it always 3-way merges from `base`: a fast-forward
        would take main's revert and drop the line's work."""
        from .scene_merge import merge_trees
        with self.common_lock():
            with self.lock():
                self.require_clean()
                head = self.head()
                target = self.git("rev-parse", "--verify", f"{main_rev}^{{commit}}")
                if head == target or self.git("merge-base", "--is-ancestor", target, head, check=False, quiet=True) == 0:
                    return dict(status="UP_TO_DATE", commit=head, main_head=target, conflicts=[], diff=None)
                if base is None and self.git("merge-base", "--is-ancestor", head, target, check=False, quiet=True) == 0:
                    self.git("merge", "--ff-only", "-q", target)
                    return dict(status="FAST_FORWARD", commit=target, main_head=target, conflicts=[],
                                diff=self.diff(head, target))
                preview = merge_trees(self, head, target, resolve=resolve, base=base)
                if preview["conflicts"]:
                    return dict(status="CONFLICT", commit=head, main_head=target,
                                conflicts=preview["conflicts"], diff=preview["diff"],
                                whole_resolved=preview["whole_resolved"])
                if preview["errors"]:
                    raise SceneRepoError("line sync validation failed: " + "; ".join(preview["errors"][:5]))
                msg = f"Sync line with main {target[:12]}\n\nARS-Tool: ars_line_sync\nARS-Main: {target}\n"
                commit_sha = self.git("commit-tree", preview["tree"], "-p", head, "-p", target,
                                      stdin=msg, env=self._author_env())
                self.git("merge", "--ff-only", "-q", commit_sha)
                return dict(status="MERGED", commit=commit_sha, main_head=target, conflicts=[], diff=preview["diff"],
                            whole_resolved=preview["whole_resolved"])

    def materialise_tree(self, tree_sha, target_dir):
        """Check out a git tree object `tree_sha` into `target_dir` without touching the working tree or index."""
        target = Path(target_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        index_path = target.parent / f".idx-{tree_sha[:12]}.index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index_path)}
        try:
            self.git("read-tree", tree_sha, env=env)
            self.git("checkout-index", "-a", "-f", f"--prefix={target.as_posix()}/", env=env)
        finally:
            if index_path.exists():
                index_path.unlink(missing_ok=True)
        return target / self.scene_name
