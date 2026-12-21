"""Paths a scene file names, and the rule that keeps a scene revision reproducible.

Seal reads the committed tree (base.project.bundle._portable_scene); the editor, the checks and the driver's live
evidence_identity read the working tree. A path inside the scene repository that Git ignores (the agent work directory
.agent/, any .gitignore match) loads in the working tree but is never committed, so only seal finds it missing. Every
scene commit and live read applies this one rule instead (SceneRepo.commit, rec gated_commit, the scene write tools,
_portable_scene and the recon seal gate).

Seal also refuses any path in a committed file that leaves the repository (package_errors). SceneRepo.commit and rec
gated_commit run that check on the files each commit adds or changes (package_refusal; the scene file and evidence/
records excepted), and the recon seal gate (checks.final GEN-06 revision/package) on every committed file, so such a path is
refused where it is written.
"""
import hashlib
import json
import os
import posixpath
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
import xml.etree.ElementTree as ET
import subprocess

# real2sim GEN-02 parameter attributes (checks/static.py PARAM_ATTRS); the structured diff reports these.
PARAM_ATTRS = ("pos", "quat", "euler", "size", "fromto", "axis", "range", "mass", "density", "friction",
               "damping", "frictionloss", "armature")


def mjcf_params(text):
    """{"<element name>.<attr>": value} of the GEN-02 attributes of named body/geom/joint/site elements, and
    "<body>.inertial.<attr>" for inertials (the sidecar key form)."""
    out = {}

    def walk(node, body):
        for child in node:
            name = child.get("name")
            if child.tag in ("body", "geom", "joint", "site", "inertial"):
                owner = f"{body}.inertial" if child.tag == "inertial" else name
                if owner and (child.tag != "inertial" or body):
                    for attr in PARAM_ATTRS:
                        if attr in child.attrib:
                            out[f"{owner}.{attr}"] = child.attrib[attr]
            walk(child, name if child.tag == "body" else body)
    walk(ET.fromstring(text), None)
    return out


GIT_ENV = "ARS_GIT"  # set by the recon checker for the ARS processes it starts (real2sim Workspace.ars_command)


def git_executable(root):
    """The env.git a scene-recon workspace at or above `root` records, else $ARS_GIT (repositories outside the
    workspace, e.g. robot sources, in the checker's ARS processes), else `git`. PATH is never changed."""
    root = Path(root).resolve()
    for parent in (root, *root.parents):
        meta = parent / ".recon" / "workspace.json"
        if meta.is_file():
            return json.loads(meta.read_text(encoding="utf-8")).get("env", {}).get("git") or "git"
    return os.environ.get(GIT_ENV) or "git"


def git_command(root, *config, executable=None):
    """git argv for a repository ARS creates or reads (scene repo, recon workspace, variant, bundle, asset source):
    executable (default git_executable(root)), trusted path, core.longpaths, then `config` (`-c` pairs), then `-C root`.
    Every such call goes through here (tests/unit/test_git_longpaths.py sweeps src/ars for git argv built elsewhere).

    core.longpaths: Git for Windows otherwise reports tracked files past MAX_PATH as deleted ("Filename too long"), so a
    clean scene tree with deep dependencies/<hash>/... paths looks dirty, and it refuses to write such paths; elsewhere
    the setting does nothing."""
    root = Path(root)
    return [executable or git_executable(root), "-c", f"safe.directory={root.as_posix()}", "-c", "core.longpaths=true",
            *config, "-C", str(root)]


RULE = ("Commit project files inside the scene repository. At seal, framework references must use "
        "${ARS_CATALOGUE_ROOT}/...; Git-ignored paths cannot be sealed. Robot files from the catalogue and asset-library "
        "objects are sealed as sha256 references and read back from their source when the scene opens.")
PACKAGE_RULE = ("Seal packs only files inside the scene repository. Move each file named above into the scene directory "
                "(behaviour scripts: install them with ars_scene_set_rules, see "
                "refs/scene.md#collision-joints-and-deformables), refer to it by a path relative to the file "
                "that names it (framework files: ${ARS_CATALOGUE_ROOT}/..., which seal keeps as sha256 references), "
                "and commit both. A path in an evidence "
                "sidecar: write that field again with ars_scene_write_evidence, which copies the file into evidence/files/.")

EVIDENCE_FILES = "evidence/files/"  # files evidence sidecars cite, copied in by ars_scene_write_evidence (portable_evidence)
# The replay driver's byte copy of the input cameras.json (agent_workflows_verified/driver/replay.py comparisons); the frame files it
# names are copied beside it.
REPLAY_CAMERAS = "evidence/final/replay-inputs/cameras.json"


def worker_unread(name):
    """Whether the running worker never reads this scene file: .gitignore, the reconstruction records (log.md,
    evidence/final/), the evidence sidecars evidence/<name>.json (an old scene's evidence/exceptions.json among them). The worker reads scene.json,
    packs, models and evidence/look/ (render looks) only. A commit that changes nothing else keeps the running revision
    without a reload."""
    parts = name.split('/')
    return (name in ('.gitignore', 'log.md')
            or name.startswith(('evidence/final/', EVIDENCE_FILES))
            or (len(parts) == 2 and parts[0] == 'evidence' and parts[1].endswith('.json')))
# The evidence/video.json fields checkers read (rubric V fields; the human2sim card and contacts read `contacts`). The
# scene scope of ars_scene_write_evidence accepts only these; evidence_identity leaves them out of the physical identity.
VIDEO_EVIDENCE_FIELDS = ("indexes", "cameras", "frames", "correspondences", "scale", "camera_evidence", "comparisons",
                         "embodiment", "contacts")
# Keys whose relative string values in evidence/ records are file paths (package_errors checks them).
EVIDENCE_PATH_KEYS = ("path", "file", "still", "side_by_side", "video", "renders", "hdri", "samples")


VIDEO_STORE = ".recon/video"  # the frames `rec video frames` extracts: one folder per sampling, with its index.json
VIDEO_INDEX_SCHEMA = "scene-recon.video.v1"


class ExtractedFrames:
    """The recon frame store (VIDEO_STORE) of the scene repository at `root`: one folder per sampling, holding the
    frames and the extraction index (index.json, scene-recon.video.v1) that lists each frame's file and sha256. Seal
    staging resolves every evidence reference into the store through this one resolver, whichever evidence file names
    it and however: a {path, sha256} reference, a path without a digest, or a frame_id (an evidence/video.json frames
    row, whose sha256 names the frame). A file's digest is the one its reference gives, else the one its folder's
    index lists; the index itself is the record the extraction wrote (restored from the .arsrecon save)."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.store = self.root / VIDEO_STORE
        self._listed = {}

    @staticmethod
    def locate(value, base):
        """The store path (posix, relative to the scene root) that the reference string `value` names, read from the
        directory `base` (relative to the root) or else from the root, as package_errors reads evidence paths; None
        when it names nothing in the store."""
        text = value.replace("\\", "/")
        if not text or PureWindowsPath(value).drive or text.startswith(("/", "~", "$", "%", "file:")) or "://" in text:
            return None
        for candidate in (posixpath.join(base, text), text):
            path = PurePosixPath(posixpath.normpath(candidate))
            if path.parts[:2] == (".recon", "video") and len(path.parts) > 2 and ".." not in path.parts:
                return path.as_posix()
        return None

    def listed(self, folder):
        """{file name: sha256} that the extraction index of store folder `folder` lists; {} without a readable one."""
        if folder not in self._listed:
            rows = {}
            try:
                index = json.loads((self.root / folder / "index.json").read_bytes())
                if isinstance(index, dict) and index.get("schema") == VIDEO_INDEX_SCHEMA:
                    rows = {row["file"]: row["sha256"] for row in index["frames"]
                            if isinstance(row.get("file"), str) and isinstance(row.get("sha256"), str)}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                rows = {}
            self._listed[folder] = rows
        return self._listed[folder]

    def by_digest(self, digest):
        """The store path of the frame an extraction index lists with sha256 `digest`, or None."""
        for index in sorted(self.store.glob("*/index.json")):
            folder = index.parent.relative_to(self.root).as_posix()
            for name, listed in self.listed(folder).items():
                if listed == digest:
                    return f"{folder}/{name}"
        return None

    def read(self, path, digest=None):
        """The bytes of store path `path`, checked against `digest`, else against its folder's extraction index (an
        index.json is that record itself). ValueError: a path outside the store, a file no digest covers, a missing
        file, or bytes that differ."""
        relative = PurePosixPath(path)
        original = (self.root / relative).resolve()
        if (".." in relative.parts or relative.parts[:2] != (".recon", "video")
                or not original.is_relative_to(self.store.resolve())):
            raise ValueError(f"external video evidence: {path}")
        folder = relative.parent.as_posix()
        expected = digest or self.listed(folder).get(relative.name)
        if expected is None and not (relative.name == "index.json" and self.listed(folder)):
            raise ValueError(f"video evidence {path} is in no extraction index: name a frame `rec video frames` "
                             "extracted, or cite the file as {path, sha256}")
        try:
            raw = original.read_bytes()
        except OSError:
            raise ValueError(f"missing video evidence: {path}") from None
        if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"video evidence hash mismatch: {path}")
        return raw

FRAMEWORK_ROOT = "ARS_CATALOGUE_ROOT"
FRAMEWORK = "${" + FRAMEWORK_ROOT + "}"


def catalogue_roots(root):
    """[(logical path, real path)] that `${ARS_CATALOGUE_ROOT}/...` may resolve into: the catalogue root itself, then
    each Git submodule its .gitmodules declares. A gate runner or worktree may link a submodule (e.g.
    third_party/mujoco_menagerie) to a shared checkout elsewhere; that link target is still the catalogue. Any other
    link out of the catalogue stays an escape."""
    root = Path(root)
    real = root.resolve()
    roots = [(Path(), real)]
    try:
        declared = (real / ".gitmodules").read_text(encoding="utf-8")
    except OSError:
        return roots
    for value in re.findall(r"^\s*path\s*=\s*(.+?)\s*$", declared, re.MULTILINE):
        logical = Path(value)
        if logical.is_absolute() or PureWindowsPath(value).drive or ".." in logical.parts or not logical.parts:
            continue
        target = (real / logical).resolve()
        if not target.is_relative_to(real) and target.is_dir():
            roots.append((logical, target))
    return roots


def _catalogue_path(path, roots):
    """`path` (a real path) as a path relative to the catalogue root, or None outside every catalogue root."""
    for logical, real in reversed(roots):  # a linked submodule before the root
        if path.is_relative_to(real):
            return logical / path.relative_to(real)
    return None


def resolve_reference(base, value):
    path = Path(value)
    if path.parts and path.parts[0] == FRAMEWORK:
        root = os.environ.get(FRAMEWORK_ROOT)
        if not root:
            raise ValueError(f"{value}: {FRAMEWORK_ROOT} is unset")
        resolved = Path(root).resolve().joinpath(*path.parts[1:]).resolve()
        if _catalogue_path(resolved, catalogue_roots(root)) is None:
            raise ValueError(f"{value}: outside {FRAMEWORK_ROOT}")
        return resolved
    return (Path(base) / path).resolve()


def stored_reference(root, path):
    path = Path(path).resolve()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    framework = os.environ.get(FRAMEWORK_ROOT)
    relative = _catalogue_path(path, catalogue_roots(framework)) if framework else None
    if relative is not None:
        return (Path(FRAMEWORK) / relative).as_posix()
    return str(path)


def mesh_collections(scene):
    yield 'cloths', 'surface', scene.get('cloths', [])
    yield 'softs', 'volume', scene.get('softs', [])
    if isinstance(scene.get('cloth_uipc'), dict):
        yield 'cloth_uipc.cloths', 'surface', scene['cloth_uipc'].get('cloths', [])


def scene_references(scene):
    """(where, value, kind, owner) for every path field of a scene document. kind: 'pack' (a pack manifest; its
    directory holds the files seal takes; catalogue files among them are sealed as sha256 references,
    base.project.references), 'source_root' (a model source root) or 'file'; owner is the entry holding the field."""
    if scene.get('initial_checkpoint'):
        yield 'initial_checkpoint', scene['initial_checkpoint'], 'file', scene
    for collection in ("robots", "model_robots", "objects"):
        for i, item in enumerate(scene.get(collection) or []):
            if not isinstance(item, dict):
                continue
            members = [(f"{collection}[{i}]", item)]
            members += [(f"{collection}[{i}].attachments[{j}]", a) for j, a in enumerate(item.get("attachments") or [])
                        if isinstance(a, dict)]
            members += [(f"{collection}[{i}].sensors[{j}]", sensor)
                        for j, sensor in enumerate(item.get("sensors") or [])]
            for where, member in members:
                for field in ("pack", "source_root"):
                    if isinstance(member.get(field), str):
                        yield f"{where}.{field}", member[field], field, member
            objective = (item.get("ik") or {}).get("objective") or {}
            if isinstance(objective.get("path"), str):
                yield f"{collection}[{i}].ik.objective.path", objective["path"], "file", objective
    for collection, field, items in mesh_collections(scene):
        for i, item in enumerate(items or []):
            mesh = item.get(field) if isinstance(item, dict) else None
            if isinstance(mesh, dict) and isinstance(mesh.get("root"), str) and isinstance(mesh.get("path"), str):
                yield f"{collection}[{i}].{field}", (Path(mesh["root"]) / mesh["path"]).as_posix(), "file", mesh
    if isinstance(scene.get("behavior"), str):  # the object behaviour sidecar (base.project.loading.resolve_behavior)
        yield "behavior", scene["behavior"], "file", scene
    environment = (scene.get("lighting") or {}).get("environment") if isinstance(scene.get("lighting"), dict) else None
    if isinstance(environment, dict) and isinstance(environment.get("hdr"), str):  # base.project.loading.resolve_lighting
        yield "lighting.environment.hdr", environment["hdr"], "file", environment


def behavior_script(root, scene):
    """(where, value, path) of the Python script the scene's behaviour names, or None. The script path is relative to
    the sidecar file's directory (to the scene directory for an inline behaviour)."""
    value, base, where = scene.get("behavior"), Path(root), "behavior.script.path"
    if isinstance(value, str):
        try:
            sidecar = resolve_reference(root, value)
            value = json.loads(sidecar.read_bytes())
        except (OSError, ValueError):
            return None  # a missing or unreadable sidecar is reported (scene_references) or refused at load
        base, where = sidecar.parent, f"{scene['behavior']}: script.path"
    script = value.get("script") if isinstance(value, dict) else None
    if not isinstance(script, dict) or not isinstance(script.get("path"), str) or not script["path"]:
        return None
    return where, script["path"], resolve_reference(base, script["path"])


def _closure(root, path, kind, owner):
    """The directory (or file) seal copies for one reference."""
    if kind == "pack":
        return path.parent
    if kind == "source_root":
        # A model source root contributes <source_root>/<model>, the first part of its pack's entry (bundle._copy_pack).
        try:
            manifest = json.loads(resolve_reference(root, owner["pack"]).read_text(encoding="utf-8"))
            return path / Path(manifest["entry"]).parts[0]
        except (OSError, ValueError, KeyError, TypeError, IndexError):  # no model entry: the whole source root
            return path
    return path


def reference_errors(root, scene):
    """One readable line per reference seal could not reproduce from a commit of the repository at `root`:
    a missing path, or a path inside the repository that Git ignores (or with ignored files in its closure). Seal copies
    an outside pack or mesh, but never the behaviour script: that one must lie in the repository."""
    root = Path(root).resolve()
    errors, inside = [], []
    for where, value, kind, owner in scene_references(scene):
        path = resolve_reference(root, value)
        if not path.exists():
            errors.append(f"{where} {value!r} does not exist")
        elif path.is_relative_to(root):  # outside the repository, seal copies it
            closure = _closure(root, path, kind, owner)
            if closure != root:
                inside.append((where, value, closure.relative_to(root).as_posix()))
    script = behavior_script(root, scene)
    if script is not None:
        where, value, path = script
        if not path.is_relative_to(root):
            errors.append(f"{where} {value!r} is outside the scene repository {root}; seal packs only the "
                          "repository, so move the script into it and refer to it relative to the sidecar")
        elif not path.is_file():
            errors.append(f"{where} {value!r} does not exist")
        else:
            inside.append((where, value, path.relative_to(root).as_posix()))
    if not inside:
        return errors
    # One git call per check: scene tools run this on every commit.
    result = subprocess.run([*git_command(root, "-c", "core.quotepath=false"), "ls-files", "--others", "--ignored", "--exclude-standard", "--",
                             *sorted({relative for _, _, relative in inside})],
                            capture_output=True, text=True, encoding="utf-8", timeout=60,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError(f"git ls-files failed in {root}: {result.stderr.strip()[:300]}")
    ignored = result.stdout.splitlines()
    for where, value, relative in inside:
        hits = [name for name in ignored if name == relative or name.startswith(relative + "/")]
        if hits:
            errors.append(f"{where} {value!r} is inside the scene repository {root} but git-ignored "
                          f"({len(hits)} file{'s' if len(hits) > 1 else ''}, e.g. {hits[0]}), so no commit holds it")
    return errors


CITED_EVIDENCE = re.compile(re.escape(EVIDENCE_FILES) + r"([0-9a-f]{16})/")


def cited_evidence(names, read):
    """The evidence/files/<hash16> folders that an evidence sidecar (evidence/<name>.json) among `names` cites;
    read(name) gives a file's bytes. ars_scene_write_evidence copies one folder per cited file, so a folder no sidecar
    names is a stale copy left by a rewritten field."""
    cited = set()
    for name in names:
        parts = Path(name).parts
        if len(parts) == 2 and parts[0] == "evidence" and parts[1].endswith(".json"):
            cited |= set(CITED_EVIDENCE.findall(read(name).decode("utf-8", errors="replace")))
    return cited


def dependency_payload(scene, names, read):
    """Keep content-addressed closures named by this scene: dependencies/<hash>/ that the scene references and
    evidence/files/<hash16>/ that a sidecar cites (cited_evidence; read(name) gives a file's bytes)."""
    names = list(names)
    used = {Path(value).parts[1] for _, value, _, _ in scene_references(scene)
            if len(Path(value).parts) > 1 and Path(value).parts[0] == "dependencies"}
    cited = cited_evidence(names, read)
    for name in names:
        parts = Path(name).parts
        if (len(parts) >= 2 and parts[0] == "dependencies" and len(parts[1]) == 64
                and all(c in "0123456789abcdef" for c in parts[1]) and parts[1] not in used):
            continue
        if len(parts) >= 3 and parts[:2] == ("evidence", "files") and parts[2] not in cited:
            continue
        yield name


def package_errors(root, scene, files, *, scene_fields=True):
    """Validate paths in the committed payload before the packer can copy external dependencies. scene_fields=False
    leaves out the scene document's own path fields (packs, source roots), which seal rewrites (_copy_pack)."""
    root = Path(root).resolve()
    errors = []

    models = set()
    model_formats = {".xml", ".urdf", ".obj", ".mtl", ".gltf"}
    pending = []

    def check(base, value, where, *, directory=False, follow=True):
        normalized = value.replace("\\", "/")
        framework = normalized.split("/", 1)[0] == FRAMEWORK
        if PureWindowsPath(value).drive or normalized.startswith(("/", "~/", "file:", "http://", "https://", "$", "%")) and not framework:
            errors.append(f"{where}: external path {value}")
            return
        try:
            path = resolve_reference(base, normalized)
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            return
        if not framework and not path.is_relative_to(root):  # resolve_reference bounds framework paths
            errors.append(f"{where}: external path {value}")
        elif not directory and not path.exists():
            errors.append(f"{where}: missing path {value}")
        elif follow and path.suffix.lower() in model_formats and path.is_file() and path.is_relative_to(root):
            pending.append(path)

    for where, value, kind, owner in scene_references(scene):
        if scene_fields:
            check(root, value, where)
        if kind == "source_root" and not errors:
            source = resolve_reference(root, value)
            for member in (owner, *owner.get("attachments", [])):
                manifest = resolve_reference(root, member["pack"])
                if not manifest.is_file():
                    continue  # scene_references reports a missing pack separately
                entry = json.loads(manifest.read_bytes()).get("entry")
                if entry:
                    path = (source / entry).resolve()
                    if Path(entry).is_absolute() or not path.is_relative_to(source):
                        errors.append(f"{where}: external pack entry {entry}")
                    elif not path.is_file():
                        errors.append(f"{where}: missing pack entry {entry}")
                    elif path.is_relative_to(root):
                        # Seal re-copies a model into dependencies/<hash>/ and checks only the files its entry loads
                        # there. A model directory elsewhere in the repository stays in the payload, so seal checks
                        # every file in it; the working tree must too.
                        if path.is_relative_to(root / "dependencies"):
                            models.add(source / Path(entry).parts[0])
                        pending.append(path)

    def record(value, key, file):
        if isinstance(value, dict):
            for k, v in value.items():
                record(v, k, file)
                if PureWindowsPath(k).drive or k.startswith(("/", "../")):
                    check(file.parent, k, file.relative_to(root))
        elif isinstance(value, list):
            for v in value:
                record(v, key, file)
        elif isinstance(value, str):
            parts = value.replace("\\", "/").split("/")
            # Record paths use either scene-relative names (evidence/...) or the declaring file's directory.
            base = root if parts[0] == "evidence" else file.parent
            if _external(value) or parts[0] == FRAMEWORK:
                if value:
                    check(base, value, file.relative_to(root))
            elif ((file.is_relative_to(root / "evidence") and key in EVIDENCE_PATH_KEYS)
                  or (file.suffix == ".gltf" and key == "uri" and not value.startswith("data:"))):
                if not (base / value).exists() and (root / value).exists():
                    base = root
                check(base, value, file.relative_to(root))

    # The pack inventory also pins archival source files. Only the entry and assets it loads declare runtime paths.
    def read(name):
        return (root / name).read_bytes() if (root / name).is_file() else b""

    for name in dependency_payload(scene, files, read):
        file = root / name
        if file.is_symlink():
            errors.append(f"{name}: symlink {os.readlink(file)}")
            continue
        if any(file.is_relative_to(model) for model in models):
            continue
        pending.append(file)
    visited = set()
    while pending:
        file = pending.pop()
        if file in visited:
            continue
        visited.add(file)
        name = file.relative_to(root)
        if file.suffix in (".json", ".jsonl", ".gltf"):
            try:
                records = ([json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
                           if file.suffix == ".jsonl" else [json.loads(file.read_bytes())])
            except (UnicodeError, ValueError):
                continue
            for data in records:
                if isinstance(data, dict) and data.get("schema") == "ars.robot-provenance.v1" and file.name == "provenance.json":
                    # Only top-level references are inputs to RobotManager.prepare.
                    for ref in data.get("references", []):
                        check(file.parent, ref["path"], name)
                    continue
                if isinstance(data, dict) and data.get("schema") == "scene-recon.video.v1":
                    # video.file belongs to the pinned input manifest (checks.video.source_frames).
                    data = {**data, "video": {k: v for k, v in (data.get("video") or {}).items() if k != "file"}}
                if file == root / REPLAY_CAMERAS and isinstance(data, dict) and isinstance(data.get("frames"), list):
                    # Each frame's source video belongs to the pinned input manifest (checks.video.source_frames) too;
                    # the copy keeps the calibration bytes and the frame files they name.
                    data = {**data, "frames": [{k: v for k, v in f.items() if k != "video"} if isinstance(f, dict) else f
                                               for f in data["frames"]]}
                if file == root / "plan.json" and isinstance(data, dict) and data.get("schema") == "ars.recon-plan.v1":
                    # Feasibility reports are hashed build-time measurements. Executing a sealed plan uses its Goals and media.
                    for step in data["steps"]:
                        ref = step["evidence"].get("feasibility")
                        if isinstance(ref, dict) and isinstance(ref.get("sha256"), str) and re.fullmatch("[0-9a-f]{64}", ref["sha256"]):
                            ref.pop("path", None)
                record(data, "", file)
        elif file.suffix in (".xml", ".urdf"):
            try:
                xml = ET.parse(file).getroot()
            except ET.ParseError:
                continue
            compiler = xml.find("compiler")
            options = {} if compiler is None else compiler.attrib
            for node in xml.iter():
                for key in ("file", "filename", "meshdir", "texturedir", "assetdir"):
                    if key in node.attrib:
                        directory = options.get("meshdir" if node.tag == "mesh" else "texturedir",
                                                options.get("assetdir", "")) if node.tag in ("mesh", "texture") else ""
                        value = node.attrib[key]
                        # MJCF materials come from the XML. Its OBJ mesh loader reads geometry only.
                        mjcf_mesh = node.tag == "mesh" and key == "file" and Path(value).suffix.lower() == ".obj"
                        check(file.parent / directory, value, name, directory=key.endswith("dir"), follow=not mjcf_mesh)
        elif file.suffix.lower() in (".obj", ".mtl"):
            for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
                directive, _, value = line.strip().partition(" ")
                if directive == "mtllib" or directive.startswith("map_"):
                    if value.strip():
                        check(file.parent, value.strip(), name)
    return sorted(set(errors))


def _external(value):
    """Whether a record string is a path seal resolves outside its file: absolute, `..`, home, URL-like or a variable."""
    parts = value.replace("\\", "/").split("/")
    return bool(PureWindowsPath(value).drive or parts[0] in ("", "..") or ".." in parts
                or value.startswith(("$", "%", "file:", "~/")))


def _path_strings(node, key=""):
    """Strings of a JSON value under EVIDENCE_PATH_KEYS keys, and external ones: the paths package_errors checks."""
    if isinstance(node, dict):
        if node.get("schema") == "scene-recon.video.v1":  # video.file belongs to the pinned input manifest
            node = {**node, "video": {k: v for k, v in (node.get("video") or {}).items() if k != "file"}}
        for k, v in node.items():
            yield from _path_strings(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from _path_strings(v, key)
    elif isinstance(node, str) and node and (key in EVIDENCE_PATH_KEYS or _external(node)):
        yield node


def portable_evidence(root, value, ignored, limit):
    """`value` (an evidence payload) with every file path it names made sealable, the copies to commit and the problems.

    A path is a string under an EVIDENCE_PATH_KEYS key, or any string package_errors calls external (absolute, `..`).
    Relative paths resolve from the scene root, as the checkers read them. A tracked or not yet existing scene path
    stays (an absolute one becomes relative). A file outside the scene, or one Git ignores (`.agent/`; `.recon/video/`
    except in a {path, sha256} reference, which seal restores itself), is copied to
    evidence/files/<sha256[:16]>/<name> together with the files a copied JSON names beside or below itself; its
    {path} reference gets the copy's sha256 (a different given sha256 is a problem). `ignored(relative)` says whether
    Git ignores a scene path; `limit` caps each file in bytes. Returns (value, {scene path: bytes}, [problem])."""
    root = Path(root).resolve()
    copies, problems = {}, []

    def read(path, where):
        if path.stat().st_size > limit:
            problems.append(f"{where}: {path} exceeds {limit // 1024 ** 2} MiB")
            return None
        return path.read_bytes()

    def copy(path, where):
        raw = read(path, where)
        if raw is None:
            return None, None
        digest = hashlib.sha256(raw).hexdigest()
        folder = EVIDENCE_FILES + digest[:16]
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", path.name).lstrip(".") or "file"
        copies[f"{folder}/{name}"] = raw
        if path.suffix.lower() == ".json":
            try:
                named = json.loads(raw)
            except ValueError:
                named = None
            base = path.parent.resolve()
            for text in _path_strings(named):
                if _external(text):
                    problems.append(f"{where}: {path} names {text}; a copied file may name only files beside or below it")
                    continue
                inner = (base / text).resolve()
                if inner.is_file() and inner.is_relative_to(base):
                    data = read(inner, where)
                    if data is not None:
                        copies[f"{folder}/{inner.relative_to(base).as_posix()}"] = data
        return f"{folder}/{name}", digest

    def place(text, key, where, ref):
        if text.replace("\\", "/").split("/")[0] == FRAMEWORK or not (_external(text) or key in EVIDENCE_PATH_KEYS):
            return text, None
        if text.startswith(("$", "%", "file:")):
            problems.append(f"{where}: {text} is not a file path; give the file's own path")
            return text, None
        path = Path(os.path.expanduser(text) if text.startswith("~/") else text)
        path = (path if path.is_absolute() else root / path).resolve()
        if path.is_relative_to(root):
            relative = path.relative_to(root).as_posix()
            restored = ref is not None and "sha256" in ref and relative.startswith(".recon/video/")
            if path.is_file() and not restored and ignored(relative):
                return copy(path, where)
            return (relative if _external(text) else text), None
        if not path.is_file():
            problems.append(f"{where}: {text} is outside the scene and {'not a file' if path.exists() else 'missing'}")
            return text, None
        return copy(path, where)

    def walk(node, key, where):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                here = f"{where}.{k}" if where else str(k)
                if k == "path" and isinstance(v, str):
                    out[k], digest = place(v, k, here, node)
                    if digest is not None and node.get("sha256", digest) != digest:
                        problems.append(f"{here}: {v} has sha256 {digest}, not the given {node['sha256']}")
                    elif digest is not None:
                        out["sha256"] = digest
                elif not (k == "sha256" and "sha256" in out):
                    out[k] = walk(v, k, here)
            return out
        if isinstance(node, list):
            return [walk(v, key, f"{where}[{i}]") for i, v in enumerate(node)]
        if isinstance(node, str):
            return place(node, key, where, None)[0]
        return node

    return walk(value, "", ""), copies, problems


def package_refusal(root, scene, files, *, scene_file):
    """Seal's package_errors for `files` of the scene repository at `root` as one line that says what to do, or None.
    SceneRepo.commit and rec gated_commit pass the files a commit adds or changes. Left to the seal gate (GEN-06):
    the scene file itself (its pack and source paths are reference_errors' rule, and seal rewrites them) and records
    under evidence/ (they cite measurements and extraction outputs the agent may still move into the scene before
    sealing; a trial never loads them)."""
    root = Path(root)
    names = [name for name in files if Path(name) != Path(scene_file) and Path(name).parts[:1] != ("evidence",)
             and ((root / name).is_file() or (root / name).is_symlink())]
    errors = package_errors(root, scene, names, scene_fields=False)
    return f"seal would refuse this revision: {'; '.join(errors)}. {PACKAGE_RULE}" if errors else None
