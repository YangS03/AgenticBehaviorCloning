"""Sealed scenes and append-only reconstruction packs over the project store."""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import io
import json
import os
import re
from pathlib import Path, PureWindowsPath
import shutil
import sys
import tarfile
import tempfile
import time

from ars.base.contracts.scene.repo import RULE as REFERENCE_RULE, EVIDENCE_FILES, EVIDENCE_PATH_KEYS, ExtractedFrames, VIDEO_EVIDENCE_FIELDS, dependency_payload, mesh_collections, package_errors, reference_errors, resolve_reference, scene_references
from ars.base.project.store import PackReader, ProjectStore, pack, unpack
from ars.base.project.scene_repo import SceneRepo, _run
from ars.base.project.plan import plan_files, read_plan, save_plan, validate_plan
from ars.base.contracts.robots.control import DEFAULT_SPEED_FRACTION, UNRECORDED_SPEED_FRACTION
from ars.base.project.sealed_scene import REST_SCHEMA, read_scene_manifest, read_scene_plan_id, read_scene_references


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def _work():
    with tempfile.TemporaryDirectory(prefix="ars-bundle-") as directory:
        yield Path(directory)


def _files(root):
    return {p.relative_to(root).as_posix(): sha(p.read_bytes())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _write_files(root, files):
    for name, data in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _store(path, work, *, durable=True):
    path = Path(path)
    return ProjectStore.open(unpack(path, work / "store") if path.is_file() else path, durable=durable)


@contextmanager
def _phase(name):
    """One stderr line per packing phase with its wall time (the pipeline's commands.log)."""
    started = time.monotonic()
    yield
    print(f"pack_recon: {name}: {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)


GIT_PART = "git"  # the recon store directory with the Git bundles and index.json (a part name, not a git argv)
INPUTS_INDEX = "inputs.json"  # git/inputs.json (ars.recon-inputs.v1): packed files restored from Git on unpack
INPUTS_REF_BYTES = 64 * 1024  # smaller identical files are cheaper to store than to look up


def _git_blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git_blobs(repo):
    """Ids of the blobs of at least INPUTS_REF_BYTES reachable from a ref: the ones the recon Git bundles hold."""
    if not repo.head():
        return set()
    objects = [line.split(" ", 1)[0] for line in repo.git("rev-list", "--objects", "--all").splitlines() if line]
    listed = repo.git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                      stdin="".join(oid + "\n" for oid in objects))
    return {oid for oid, kind, size in (line.split() for line in listed.splitlines())
            if kind == "blob" and int(size) >= INPUTS_REF_BYTES}


def _stage(source, target, name, blobs, refs, skip=()):
    """Copy directory `source` to `target` (hard links where the file system allows), leaving out each file
    byte-identical to one of the Git `blobs` (R2: .agent records the agent also committed, recorder
    snapshots of committed files); refs[name/relative] = {blob, sha256}. unpack_recon writes them back from Git.
    Directories named in `skip` (relative POSIX paths) are left out."""
    target.mkdir(parents=True)
    for file in sorted(Path(source).rglob("*")):
        relative = file.relative_to(source).as_posix()
        if any(relative == part or relative.startswith(part + "/") for part in skip):
            continue
        if file.is_symlink():
            raise ValueError(f"symlink: {file}")
        if not file.is_file():
            continue
        if file.stat().st_size >= INPUTS_REF_BYTES:
            data = file.read_bytes()
            if (oid := _git_blob_id(data)) in blobs:
                refs[f"{name}/{relative}"] = {"blob": oid, "sha256": sha(data)}
                continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(file, destination)
        except OSError:
            shutil.copyfile(file, destination)


def pack_recon(scene, out, *, run_dirs=(), session_blobs=False):
    """Append Git objects, agent inputs and explicitly selected recorder run directories. Only git/ of the previous
    save is read back; the other directories it holds are carried over unchanged (ProjectStore.save carry). Input and
    recorder files byte-identical to a Git blob are listed in git/inputs.json instead of packed (_stage).
    A run's `agent/blobs/` (recorder file snapshots, tool arrays, images) is packed only with session_blobs=True
; the run directory keeps it either way, and the revision record states which was done."""
    repo = SceneRepo.open(Path(scene) / "scene.json" if Path(scene).is_dir() else scene)
    out = Path(out).resolve()
    with _work() as work:
        # The work store is thrown away after pack(): its objects need no fsync (the pack commit is durable).
        with _phase("open pack"):
            store = (_store(out, work, durable=False) if out.exists()
                     else ProjectStore.create(work / "store", "recon", durable=False))
        with repo.lock():
            snapshot = (store.materialize(store.head(), work / "snapshot", only=(GIT_PART,)) if store.head()
                        else work / "snapshot")
            history = snapshot / GIT_PART
            history.mkdir(parents=True, exist_ok=True)
            index_path = history / "index.json"
            old = json.loads(index_path.read_bytes()) if index_path.exists() else {"bundles": [], "tips": []}
            refs = dict(line.split(" ") for line in repo.git("for-each-ref", "--format=%(refname) %(objectname)").splitlines())
            head = repo.head()
            tips = sorted({head, *refs.values()})
            # `--` ends the revisions: an object directory named like a ref ("head" on a case-insensitive disk) is
            # otherwise "both revision and filename" to git.
            revisions = ["--all", "HEAD", *["^" + tip for tip in old["tips"]], "--"]
            bundles = list(old["bundles"])
            with _phase("git bundle"):
                if repo.git("rev-list", "--objects", *revisions):
                    name = f"{len(bundles):06d}.bundle"
                    repo.git("bundle", "create", str(history / name), *revisions)
                    bundles.append(name)
            index = dict(schema="ars.recon-git.v1", head=head, refs=refs, tips=tips, bundles=bundles,
                         head_ref=repo.git("symbolic-ref", "-q", "HEAD", check=False), scene=repo.scene_name,
                         source_root_id=sha(repo.root.as_posix().encode()))
            index_path.write_bytes(canonical(index))
            with _phase("git blob ids"):
                blobs, staged = _git_blobs(repo), {"inputs": (repo.root / ".agent", ())}
            sources = {GIT_PART: history}
            video = repo.root / ".recon/video"
            if video.is_dir():
                sources["video"] = video
            for run in run_dirs:
                run = Path(run).resolve()
                staged["sessions-" + sha(str(run).encode())[:16]] = run / "agent", () if session_blobs else ("blobs",)
                if any(run.glob('episode-*-replay.json')):
                    staged['replays-' + sha(str(run).encode())[:16]] = run, () if session_blobs else ("agent/blobs",)
            listed = history / INPUTS_INDEX
            files = {name: ref for name, ref in (json.loads(listed.read_bytes())["files"] if listed.is_file() else {}).items()
                     if name.split("/", 1)[0] not in staged}  # carried directories keep their references
            for name, (source, skip) in staged.items():
                with _phase(f"stage {name}"):
                    if source.is_dir():
                        _stage(source, work / "staged" / name, name, blobs, files, skip)
                    else:
                        (work / "staged" / name).mkdir(parents=True)
                sources[name] = work / "staged" / name
            listed.write_bytes(canonical(dict(schema="ars.recon-inputs.v1", files=files)))
            store.put_record("ars.recon-revision.v1", {"commit": head, "bundles": bundles,
                                                       "session_blobs": bool(session_blobs) if run_dirs else None})
            with _phase(f"save {', '.join(sorted(sources))}"):
                save_id = store.save(sources, label="recon", carry=True)
            with _phase("pack into " + out.name):
                pack(store, out)
        return {"recon": str(out), "recon_id": store.project_id, "save_id": save_id, "commit": head,
                "session_blobs": bool(session_blobs) if run_dirs else None}


def unpack_recon(recon, dest, *, save_id=None, parts=None):
    """Restore all incremental Git bundles and the inputs at one save. `parts` (e.g. ("video",)) limits the rest to
    those saved directories (seal needs only Git and the video evidence)."""
    dest = Path(dest).resolve()
    with _work() as work:
        store = _store(recon, work)
        snapshot = store.materialize(save_id or store.head(), work / "snapshot",
                                     only=None if parts is None else (GIT_PART, *parts))
        index = json.loads((snapshot / GIT_PART / "index.json").read_bytes())
        dest.mkdir()
        _run(dest, "init", "-q")
        for name in index["bundles"]:
            _run(dest, "bundle", "unbundle", str(snapshot / GIT_PART / name))
        for ref, oid in index["refs"].items():
            _run(dest, "update-ref", ref, oid)
        _run(dest, "checkout", "-q", index["head_ref"].removeprefix("refs/heads/") if index["head_ref"] else index["head"])
        if (snapshot / "inputs").exists():
            shutil.copytree(snapshot / "inputs", dest / ".agent", dirs_exist_ok=True)
        listed = snapshot / GIT_PART / INPUTS_INDEX
        for name, ref in (json.loads(listed.read_bytes())["files"] if listed.is_file() else {}).items():
            top, relative = name.split("/", 1)
            if parts is not None and top not in parts:
                continue
            data = _run(dest, "cat-file", "blob", ref["blob"], binary=True)
            if sha(data) != ref["sha256"] or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError(f"recon file {name}: Git blob {ref['blob']} does not hold sha256 {ref['sha256']}")
            _write_files(dest / ".agent" if top == "inputs" else dest / ".recon" / top, {relative: data})
        if (snapshot / "video").is_dir():
            shutil.copytree(snapshot / "video", dest / ".recon/video", dirs_exist_ok=True)
        for sessions in snapshot.glob("sessions-*"):
            shutil.copytree(sessions, dest / ".recon" / sessions.name, dirs_exist_ok=True)
        for replay in snapshot.glob('replays-*'):
            shutil.copytree(replay, dest / '.recon' / replay.name, dirs_exist_ok=True)
        return dest / index["scene"]


def code_link():
    """The sealing ARS code: Git HEAD plus the launch source-tree digest (tools/launch/ars_runtime.py), equal for a
    checkout and a launch snapshot of it. A snapshot names the clean HEAD it was taken from in git.json."""
    package = Path(__file__).resolve().parents[2]
    root = package.parents[1]
    if package.parent.name == "src" and (root / ".git").exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("ars_launch_runtime", root / "tools" / "launch" / "ars_runtime.py")
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        return {"kind": "ars-code", "id": _run(root, "rev-parse", "HEAD"), "sha256": runtime.checkout_identity(root)["tree_sha256"]}
    try:
        tree = json.loads((package.parent / "identity.json").read_bytes())["tree_sha256"]
        head = json.loads((package.parent / "git.json").read_bytes())["head"]
    except (OSError, ValueError, KeyError):
        raise ValueError(f"ARS runs from {package.parent}, which records no clean Git HEAD (not a launch snapshot of a "
                         "clean checkout); seal from a clean checkout or its launch") from None
    return {"kind": "ars-code", "id": head, "sha256": tree}


def _resolve_input(value, target, source_root_id):
    path = Path(value)
    if not path.is_absolute():
        return resolve_reference(target, value)
    for parent in (path, *path.parents):
        if sha(parent.as_posix().encode()) == source_root_id:
            return target / path.relative_to(parent)
    return path


def _mjcf_mesh_bytes(asset, raw):
    # MJCF assigns geom materials itself. Some upstream OBJs declare a sibling MTL that was never shipped.
    # Keywords are found with bytes.find and kept only at a line start: a (?m)^ regex scans every line, ~15 ms per
    # catalogue mesh when open_scene reads referenced meshes back. Same bytes as dropping
    # (?m)^(?:mtllib|usemtl)[ \t]+[^\n]*\n? lines.
    if asset.suffix.lower() == '.obj' and b'mtllib' in raw:
        libraries = [m.group(1) for m in re.finditer(rb'mtllib[ \t]+([^\r\n]+)', raw)
                     if m.start() == 0 or raw[m.start() - 1] == 10]
        if libraries and all(PureWindowsPath(name).name == name and not (asset.parent/name).exists()
                             for name in (line.decode().strip() for line in libraries)):
            spans = sorted(_material_lines(raw, b'mtllib') + _material_lines(raw, b'usemtl'))
            return b''.join(raw[end:start] for end, (start, _) in zip([0] + [e for _, e in spans], spans)) + raw[spans[-1][1]:]
    return raw


def _material_lines(raw, keyword):
    """(start, end) of each line of `raw` that starts with `keyword` and a space or tab, its newline included."""
    spans, at = [], raw.find(keyword)
    while at >= 0:
        after = at + len(keyword)
        if (at == 0 or raw[at - 1] == 10) and raw[after:after + 1] in (b' ', b'\t'):
            end = raw.find(b'\n', after)
            spans.append((at, len(raw) if end < 0 else end + 1))
        at = raw.find(keyword, at + 1)
    return spans


def _seal_provenance(provenance):
    """Keep source revisions and file digests without paths to the composition machine."""
    refs = provenance.pop('references', [])
    if refs:
        provenance['sealed_source_references'] = [{k: v for k, v in ref.items() if k != 'path'} for ref in refs]
    for part in provenance.get('components', []):
        source = part['source']
        nested = part.get('provenance') or {}
        names = set(source['files'])
        for ref in nested.get('references', []):
            names.update(ref['files'])
        names = sorted(names, key=len, reverse=True)
        for field in ('asset_digests', 'references'):
            if field in source:
                relative = {}
                for path, digest in source[field].items():
                    name = path.replace('\\', '/')
                    match = next((n for n in names if name == n or name.endswith('/' + n)), path)
                    relative[match] = digest
                source[field] = relative
        _seal_provenance(nested)


def _copy_pack(item, target, source_root_id, *, robot_manager, passive=False):
    """Copy the model-local closure and attachment packs sharing its source root."""
    from ars.base.contracts.robots.pack import read_manifest
    from ars.base.contracts.robots.pack import load_pack

    def resolve(value):
        return _resolve_input(value, target, source_root_id)

    members = [item, *item.get("attachments", [])]
    source = resolve(item["source_root"]) if "source_root" in item else None
    files, manifests = {}, []
    for member in members:
        path = resolve(member["pack"])
        raw = path.read_bytes()
        if source is None:
            load_pack(path, member.get("pack_sha256"))
            manifest = json.loads(raw)
            files["definition.json"] = (path.parent / manifest["definition"]).read_bytes()
            manifest["definition"] = "definition.json"
            raw = canonical(manifest)
            name = "manifest.json"
        else:
            manifest, _ = read_manifest(path, member.get("pack_sha256"))
            model = Path(manifest["entry"]).parts[0]
            for file in sorted((source / model).rglob("*")):
                if file.is_symlink():
                    raise ValueError(f"symlink resource: {file}")
                if file.is_file():
                    files[file.relative_to(source).as_posix()] = file.read_bytes()
            name = f"packs/{sha(raw)}/manifest.json"
            if manifest['source'] == 'local_robot':
                import os
                import xml.etree.ElementTree as ET
                provenance = json.loads((path.parent/'provenance.json').read_bytes())
                local = {n: sha(data) for n, data in files.items() if n.startswith(model+'/')}
                if local != provenance['files']:raise ValueError('local robot source hash mismatch')
                references = {}
                if provenance.get('references'):
                    prepared = robot_manager(source, target.parent/'pack-cache').prepare(path, member.get('pack_sha256'), passive=passive)
                    references = prepared.ir.source['references']
                allowed = {str((source/n).resolve()): digest for n,digest in local.items()} | references
                for xml in ([n for n in local if n.endswith('.xml')] if references else []):
                    root = ET.fromstring(files[xml])
                    compiler = root.find('compiler')
                    options = {} if compiler is None else compiler.attrib
                    for node in root.findall('./asset/*'):
                        if 'file' not in node.attrib:continue
                        asset = (source/Path(xml).parent/options.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')/node.get('file')).resolve()
                        content = asset.read_bytes()
                        if allowed.get(str(asset)) != sha(content):raise ValueError('unlisted or changed robot asset')
                        if node.tag == 'mesh':content = _mjcf_mesh_bytes(asset, content)
                        destination = Path(xml).parent/'sealed-assets'/(sha(content)+'-'+asset.name)
                        files[destination.as_posix()] = content
                        if 'name' not in node.attrib:  # MuJoCo names an unnamed asset after its file stem
                            node.set('name', Path(node.get('file')).stem)
                        node.set('file', Path(os.path.relpath(destination, Path(xml).parent)).as_posix())
                    if compiler is not None:
                        compiler.attrib.pop('meshdir', None)
                        compiler.attrib.pop('texturedir', None)
                    files[xml] = ET.tostring(root, encoding='utf-8')
                _seal_provenance(provenance)
                provenance['files'] = {n: sha(data) for n,data in files.items() if n.startswith(model+'/')}
                files[(Path(name).parent/'provenance.json').as_posix()] = canonical(provenance)
            files[(Path(name).parent / manifest["semantics"]).as_posix()] = (path.parent / manifest["semantics"]).read_bytes()
            for sidecar in ("part.json", "controller.json"):
                if (path.parent / sidecar).exists():
                    files[(Path(name).parent / sidecar).as_posix()] = (path.parent / sidecar).read_bytes()
        files[name] = raw
        manifests.append((member, name, sha(raw)))
    key = sha(canonical({name: sha(data) for name, data in files.items()}))
    prefix = Path("dependencies") / key
    _write_files(target / prefix, files)
    for member, name, digest in manifests:
        member["pack"] = (prefix / name).as_posix()
        if "pack_sha256" in member:  # scene objects pin their manifest; robots and their attachments do not
            member["pack_sha256"] = digest
    if source is not None:
        item["source_root"] = prefix.as_posix()


def import_robot(item, root, *, robot_manager):
    """Store a provisioned or composed robot using portable names. A pack outside the repository, or in its
    git-ignored .agent/ (ars_robot_compose output), is copied into dependencies/<key>/."""
    from ars.base.contracts.scene.repo import stored_reference
    from ars.base.project.scene_repo import AGENT_DIR
    for field in ("pack", "source_root"):
        item[field] = stored_reference(root, resolve_reference(root, item[field]))
    if any(Path(item[field]).is_absolute() or Path(item[field]).parts[0] == AGENT_DIR for field in ("pack", "source_root")):
        _copy_pack(item, root, "", robot_manager=robot_manager)


def _copy_video_evidence(source, target):
    """Restore into the staged scene `target`, before package_errors validates it, every file of the recon frame store
    of `source` (ExtractedFrames) that a committed evidence record names: a string under an EVIDENCE_PATH_KEYS key
    (with the sibling sha256 of a {path, sha256} reference, else its folder's extraction index), and a frame_id (the
    evidence/video.json frames rows of that number, by sha256). A frame named without a digest brings the index that
    binds it; a store record named itself (an index, a cameras skeleton) brings the frames its rows list. Every file
    is hash-checked; ValueError names the first one that fails."""
    frames = ExtractedFrames(source)
    copied = set()

    def copy(path, digest=None, *, rows=True):
        if path in copied:
            return
        raw = frames.read(path, digest)
        _write_files(target, {path: raw})
        copied.add(path)
        folder = Path(path).parent
        if digest is None and Path(path).name != "index.json":
            copy((folder / "index.json").as_posix(), rows=False)
        if rows and Path(path).suffix == ".json":
            for row in json.loads(raw).get("frames") or ():
                if isinstance(row, dict) and isinstance(row.get("file"), str) and isinstance(row.get("sha256"), str):
                    if Path(row["file"]).name != row["file"]:
                        raise ValueError(f"invalid extracted frame name: {row['file']}")
                    copy((folder / row["file"]).as_posix(), row["sha256"])

    video = target / "evidence" / "video.json"
    selected = {}
    if video.is_file():
        for row in json.loads(video.read_bytes()).get("frames") or ():
            if isinstance(row, dict) and isinstance(row.get("frame"), int) and isinstance(row.get("sha256"), str):
                selected.setdefault(row["frame"], []).append(row["sha256"])

    def walk(node, base):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in EVIDENCE_PATH_KEYS and isinstance(value, str):
                    path = frames.locate(value, base)
                    if path is not None:
                        digest = node.get("sha256") if key == "path" else None
                        copy(path, digest if isinstance(digest, str) else None)
                elif key == "frame_id" and isinstance(value, int) and not isinstance(value, bool):
                    for digest in selected.get(value, ()):
                        path = frames.by_digest(digest)
                        if path is not None:
                            copy(path, digest)
                walk(value, base)
        elif isinstance(node, list):
            for value in node:
                walk(value, base)

    for file in sorted((target / "evidence").rglob("*.json*")):
        if file.suffix not in (".json", ".jsonl"):
            continue
        text = file.read_text(encoding="utf-8")
        records = [json.loads(line) for line in text.splitlines() if line.strip()] if file.suffix == ".jsonl" else [json.loads(text)]
        for record in records:
            walk(record, file.parent.relative_to(target).as_posix())


def _portable_scene(repo, commit, work, source_root_id, *, robot_manager, live_sources=False, sealing=False):
    """The portable scene tree of `commit` under work/scene and its scene document."""
    materialized = repo.materialise(commit, work / "revisions")
    base = materialized.parent
    target = work / "scene"
    target.mkdir()
    # Archive bytes, not checkout newlines or untracked working files. The process log (RECORDS) stays in the
    # .arsrecon history: a sealed .arsscene never carries the agent's reasoning about the source.
    data = repo.scene(commit)
    archive = _run(base, "archive", commit, binary=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        included = (set(dependency_payload(data, tree.getnames(), lambda name: tree.extractfile(name).read()))
                    if sealing else None)
        for member in tree:
            if member.isfile():
                if member.name in RECORDS or (included is not None and member.name not in included):
                    continue
                _write_files(target, {member.name: tree.extractfile(member).read()})
            elif not member.isdir():
                raise ValueError(f"unsupported scene resource: {member.name}")
    if sealing:
        _copy_video_evidence(repo.root, target)
        problems = package_errors(target, data, (p.relative_to(target) for p in target.rglob("*") if p.is_file()))
        if problems:
            raise ValueError("; ".join(problems))
    # Live and sealed reads agree on what a revision holds: a live read refuses what the commit lacks.
    if live_sources:
        errors = reference_errors(repo.root, data)
    else:
        errors = [f"{where} {value!r} is not in commit {commit[:12]}" for where, value, _, _ in scene_references(data)
                  if (path := _resolve_input(value, target, source_root_id)).is_relative_to(target) and not path.exists()]
    if errors:
        raise ValueError("scene references the commit cannot reproduce: " + "; ".join(errors) + ". " + REFERENCE_RULE)
    for collection in ("robots", "model_robots", "objects"):
        for item in data.get(collection, []):
            if "pack" in item:
                if live_sources:
                    for member in (item, *item.get("attachments", [])):
                        for field in ("pack", "source_root"):
                            if field in member:
                                member[field] = str(resolve_reference(repo.root, member[field]))
                _copy_pack(item, target, "" if live_sources else source_root_id, robot_manager=robot_manager,
                           passive=collection == "objects")
            objective = (item.get("ik") or {}).get("objective")
            if objective:
                path = _resolve_input(objective["path"], repo.root if live_sources else target,
                                      "" if live_sources else source_root_id)
                if live_sources or not path.is_relative_to(target):
                    raw = path.read_bytes()
                    relative = Path("dependencies") / sha(raw) / path.name
                    _write_files(target, {relative.as_posix(): raw})
                    objective["path"] = relative.as_posix()
                else:
                    objective["path"] = path.relative_to(target).as_posix()
    for _, field, items in mesh_collections(data):
        for item in items:
            if isinstance(item.get(field), dict):
                mesh = item[field]
                source = _resolve_input(mesh["root"], repo.root if live_sources else target,
                                        "" if live_sources else source_root_id) / mesh["path"]
                raw = source.read_bytes()
                prefix = Path("dependencies") / sha(raw)
                _write_files(target / prefix, {mesh["path"]: raw})
                mesh["root"] = prefix.as_posix()
    if "model_robots" in data:
        data.setdefault("robots", []).extend(data.pop("model_robots"))
    (target / repo.scene_name).write_bytes(canonical(data))
    return target, data


RECORDS = {'log.md'}           # reconstruction process log (rubric GEN-07): .arsrecon only, never sealed
FINAL_DIR = 'evidence/final/'  # final RTX renders, stills and comparisons (rubric VIS-09, VIS-10)
LOOK_DIR = 'evidence/look/'  # render-only look files (base/contracts/render/look.py); physics never reads them
CAMERAS = 'camera_rig'  # designated cameras (base/contracts/render/camera.py): scene.json's render-only field
LIGHTING = 'lighting'  # scene lights, environment map and exposure (base/contracts/render/appearance.py): render-only
# Entity evidence fields physics and loading never read. deformation: only the PHY-07 checker reads it, so writing it
# after a successful trial keeps the trial (F10).
PROVENANCE = frozenset({'params', 'limitations', 'asset_source', 'deformation'})
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg')


def _look_only(files, scene=None):
    """Names of `files` ({name: path}) that only rendering reads (shared `render_only_paths` helper): look files,
    images cited by look files that no MJCF/URDF model references, and the scene lighting's environment map."""
    from ars.base.contracts.render.look import render_only_paths
    return render_only_paths(files, lambda name: files[name].read_bytes(), scene=scene)


def _look_only_legacy(files, scene=None):
    """Pre-path-resolution basename rule kept for legacy/reseal physical-identity compatibility."""
    hdr = (((scene or {}).get(LIGHTING) or {}).get('environment') or {}).get('hdr')
    hdr = Path(hdr).as_posix() if isinstance(hdr, str) else None
    looks = {name for name in files if name.startswith(LOOK_DIR) and name.endswith('.json')}
    text = ''.join(files[name].read_text(encoding='utf-8', errors='replace') for name in sorted(looks))
    models = ''.join(files[name].read_text(encoding='utf-8', errors='replace') for name in files
                     if name.lower().endswith(('.xml', '.urdf')))
    return looks | ({hdr} & set(files)) | {name for name in files if name.lower().endswith(IMAGE_SUFFIXES)
                                           and json.dumps(name) in text and name.rsplit('/', 1)[-1] not in models}


def evidence_identity(repo, commit, work, *, robot_manager, live_sources=False, legacy=False, legacy_looks=False, prepared=None, scene_transform=None):
    """Portable physical closure, ignoring the entity evidence fields in PROVENANCE, video evidence, the reconstruction
    records (log.md, evidence/final/: the process log and final renders never change physics), render-only look
    files with the textures only they use (`_look_only`), the designated cameras (scene.json camera_rig) and the scene
    lighting (scene.json lighting and its environment map), so camera and light edits after a trial keep it valid. MJCF rgba/material edits still count. The
    agent exception record of scenes built before rubric v2 (evidence/exceptions.json; the exception tool is gone) is
    skipped too, so those scenes keep their identity. Neither do the copies under evidence/files/ (content-addressed: a sidecar field that counts names the copy
    by its hash). `legacy_looks=True` reproduces the pre-path-resolution basename look rule for resealing older runs;
    `legacy=True` additionally includes designated cameras, lighting and video contacts."""
    LOG, EXCEPTIONS = 'log.md', 'evidence/exceptions.json'
    from ars.base.project.scene_repo import scene_entities
    if live_sources:
        repo.require_clean()
        if commit != repo.head():
            raise ValueError("live dependency identity requires current commit")
    Path(work).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=work) as directory:
        snapshot = Path(directory)
        target, scene = _portable_scene(repo, commit, snapshot, sha(repo.root.as_posix().encode()),
                                        robot_manager=robot_manager, live_sources=live_sources)
        provenance = PROVENANCE
        allowed = {f'evidence/{name}.json': provenance for name in scene_entities(scene)}
        if 'video' not in scene_entities(scene):
            allowed['evidence/video.json'] = set(VIDEO_EVIDENCE_FIELDS) - ({'contacts'} if legacy else set())
        files = {}
        paths = {path.relative_to(target).as_posix(): path for path in sorted(target.rglob('*')) if path.is_file()}
        skipped = _look_only_legacy(paths, scene) if (legacy or legacy_looks) else _look_only(paths, scene)
        for name, path in paths.items():
            if (name in RECORDS or name in (EXCEPTIONS, LOG) or name.startswith((FINAL_DIR, EVIDENCE_FILES))
                    or name in skipped):
                continue
            raw = path.read_bytes()
            if name == repo.scene_name and not legacy:
                value = {key: item for key, item in json.loads(raw).items() if key not in (CAMERAS, LIGHTING)}
                raw = canonical(scene_transform(value) if scene_transform else value)
            elif name in allowed:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError('evidence sidecar must be an object')
                if allowed[name] == provenance and value.get('object') != path.stem:
                    raise ValueError('entity evidence identity mismatch')
                if allowed[name] != provenance and 'object' in value:
                    raise ValueError('global video evidence must not have object identity')
                value = {key: item for key, item in value.items() if key not in allowed[name]}
                if allowed[name] == provenance and value.get('object') == path.stem:
                    value.pop('object')
                if not value:
                    continue
                raw = canonical(value)
            files[name] = sha(raw)
        if prepared is not None:
            _source_repositories(target, scene)
            target.rename(prepared)
        return sha(canonical(files))


def same_physics(repo, scene_sha256, work, *, robot_manager):
    """Whether the newest commit whose scene.json bytes have `scene_sha256` has HEAD's physical identity
    (`evidence_identity`): evidence bound to that scene.json survives later camera, look or provenance edits. Both
    sides read the same current external files (object pins, pack_sha256, are in scene.json; robot packs are read as
    they are)."""
    for commit in repo.git('log', '--format=%H', '--', repo.scene_name).split():
        if sha(repo.git('show', f'{commit}:{repo.scene_name}', binary=True)) == scene_sha256:
            return (evidence_identity(repo, commit, Path(work) / 'then', robot_manager=robot_manager)
                    == evidence_identity(repo, repo.head(), Path(work) / 'now', robot_manager=robot_manager))
    return False


def evidence_equivalent(repo, tree, work, *, robot_manager):
    """Prove a prior committed tree differs only in provenance, using immutable local resources."""
    commits = [row.split()[0] for row in repo.git('log', '--format=%H %T').splitlines()
               if len(row.split()) == 2 and row.split()[1] == tree]
    if not commits:
        raise ValueError('trial tree has no ancestor commit')
    previous = commits[0]
    # An old Git tree cannot establish historical bytes of mutable external resources.
    for commit in (previous, repo.head()):
        scene = repo.scene(commit)
        for collection in ('robots', 'model_robots', 'objects'):
            for item in scene.get(collection, []):
                for member in (item, *item.get('attachments', [])):
                    for field in ('pack', 'source_root'):
                        if field in member and not (repo.root / member[field]).resolve().is_relative_to(repo.root):
                            raise ValueError('historical external dependency identity unavailable')
        for collection, field in (('cloths', 'surface'), ('softs', 'volume')):
            for item in scene.get(collection, []):
                value = item.get(field)
                if isinstance(value, dict) and not (repo.root / value['root']).resolve().is_relative_to(repo.root):
                    raise ValueError('historical external dependency identity unavailable')
    return (evidence_identity(repo, previous, Path(work)/'before', robot_manager=robot_manager)
            == evidence_identity(repo, repo.head(), Path(work)/'after', robot_manager=robot_manager))


def _source_repositories(root, data):
    roots = {root}
    for collection in ("robots", "objects"):
        roots.update(root / item["source_root"] for item in data.get(collection, []) if "source_root" in item)
    env = {**os.environ, "GIT_AUTHOR_NAME": "ARS scene", "GIT_COMMITTER_NAME": "ARS scene",
           "GIT_AUTHOR_EMAIL": "scene@ars.invalid", "GIT_COMMITTER_EMAIL": "scene@ars.invalid",
           "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00"}
    for source in sorted(roots, key=lambda p: len(p.parts)):
        _run(source, "init", "-q")
        _run(source, "config", "core.autocrlf", "false")
        _run(source, "add", "--all")
        _run(source, "commit", "-q", "-m", "Sealed scene", env=env)


def seal(recon, commit, *, robot_manager, out=None, plan=None, trial_outcome=None, validate_trial=None, validate):
    """Seal one revision; the entry point supplies asset and engine validation and the RobotManager class."""
    recon = Path(recon).resolve()
    with _work() as work:
        if recon.is_dir() and (recon / "scene.json").is_file():
            repo = SceneRepo.open(recon / "scene.json")
            recon = recon.with_suffix(".arsrecon")
            pack_recon(repo.scene_json, recon)
        else:
            repo = SceneRepo.open(unpack_recon(recon, work / "repo", parts=("video",)))
        store = _store(recon, work)
        commit = repo.git("rev-parse", f"{commit}^{{commit}}")
        index = store.materialize(store.head(), work / "index", only=(f"{GIT_PART}/index.json",)) / GIT_PART / "index.json"
        source_root_id = json.loads(index.read_bytes())["source_root_id"]
        scene, data = _portable_scene(repo, commit, work, source_root_id, robot_manager=robot_manager, sealing=True)
        plan_identity = None
        if plan is not None:
            raw_plan = (json.loads(Path(plan).read_bytes()) if Path(plan).is_file()
                        else read_plan(store, str(plan)))
            if "trial_binding" in raw_plan and trial_outcome is None:
                raise ValueError("plan binds a successful trial: supply --trial-outcome")
            plan_identity = save_plan(store, validate_plan(raw_plan, scene=data))
        trial = None
        if trial_outcome is not None:
            from ars.base.project.trial_evidence import stage_trial
            trial = work / "trial"
            trial_commit, recorded = stage_trial(trial_outcome, read_plan(store, plan_identity) if plan_identity else {}, trial)
            task = json.loads((trial / "task.json").read_bytes())
            if sha(repo.git("show", f"{trial_commit}:{repo.scene_name}", binary=True)) != task["scene_sha256"]:
                raise ValueError("trial task differs from recorded scene revision")
            if trial_commit != commit and (evidence_identity(repo, trial_commit, work / "trial-physics", robot_manager=robot_manager)
                                           != evidence_identity(repo, commit, work / "sealed-physics", robot_manager=robot_manager)):
                raise ValueError("successful trial and sealed revision have different physics")
            validate_trial(trial)
        from ars.base.project.stability import seal_start, apply_recorded_start
        changed, rest = seal_start(repo, commit, work, scene / repo.scene_name, data)
        if trial is not None:
            apply_recorded_start(data, recorded, scene)
        if changed or trial is not None:
            (scene / repo.scene_name).write_bytes(canonical(data))
        source_save = store.head()
        all_files = _files(scene)
        files = {name: all_files[name] for name in dependency_payload(data, all_files, lambda name: (scene / name).read_bytes())}
        problems = package_errors(scene, data, files)
        if problems:
            raise ValueError("; ".join(problems))
        from ars.base.records.checkpoint.store import scene_start_device
        device = scene_start_device(scene / data['initial_checkpoint']) if data.get('initial_checkpoint') else "cpu"
        manifest = dict(schema="ars.scene-manifest.v1", scene=repo.scene_name, commit=commit,
                        config_sha256=files[repo.scene_name], files=files, links=[code_link()],
                        environment={"device": device, "solver": data.get("solver", "xpbd"), "cuda_graph": False,
                                     "default_speed_fraction": DEFAULT_SPEED_FRACTION,
                                     "packages": {name: importlib.metadata.version(name)
                                                  for name in ("newton", "warp-lang", "mujoco")}})
        raw = canonical(manifest)
        scene_file_id = sha(raw)
        _source_repositories(scene, data)
        validate(scene / repo.scene_name, work / "validation")
        name = scene_file_id + ("-" + plan_identity if plan_identity else "") + ".arsscene"
        output = Path(out).resolve() if out else recon.parent / name
        if not output.exists():
            payload = work / "payload"
            for name in files:
                target = payload / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(scene / name, target)
            identity = work / "identity"
            _write_files(identity, {"manifest.json": raw})
            sealed = ProjectStore.create(work / "sealed", "scene")
            sealed.put_record("ars.scene-source.v1", {"scene_file_id": scene_file_id,
                              "recon_id": store.project_id, "save_id": source_save})
            sealed.put_record(REST_SCHEMA, {"scene_file_id": scene_file_id, **rest})
            sources = {"scene": payload, "identity": identity}
            if trial is not None:
                sources["trial"] = trial
            if plan_identity:
                plan_payload = plan_files(store, plan_identity)
                _write_files(work / "plan", plan_payload)
                errors = package_errors(work / "plan", {}, plan_payload)
                if errors:
                    raise ValueError("; ".join(errors))
                _write_files(identity, {"plan.json": canonical({"plan_id": plan_identity})})
                sources["plan"] = work / "plan"
            sealed.save(sources, label="sealed")
            pack(sealed.path, output)
            output.chmod(0o444)
        elif read_scene_manifest(output) != manifest or read_scene_plan_id(output) != plan_identity or read_scene_references(output):
            raise FileExistsError(output)
        elif trial is not None:
            with PackReader(output) as reader:
                for file in trial.iterdir():
                    entry = reader.manifest(reader.head())["entries"].get("trial/" + file.name)
                    with file.open("rb") as stream:
                        if entry is None or entry["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest():
                            raise FileExistsError(output)
        store.put_record("sealed", {"scene_file_id": scene_file_id, "commit": commit, "time": time.time(), "rest": rest})
        save_id = store.save({}, label="sealed", carry=True)
        if recon.is_file():
            pack(store.path, recon)
        return dict(scene_file_id=scene_file_id, plan_id=plan_identity, scene=str(output), recon=str(recon), save_id=save_id, rest=rest)


def open_scene(path, *, dest=None):
    """Materialize a sealed scene in a persistent content cache for editor/worker loading. Referenced files (robot
    meshes, library objects) are read from the catalogue or asset library and checked against the manifest sha256;
    one that cannot be found fails with base.project.references.SceneReferenceError naming its hash and source."""
    from ars.base.records.artifacts import artifact_home
    from ars.base.project.references import read as read_reference
    manifest = read_scene_manifest(path)
    identity = sha(canonical(manifest))
    dest = Path(dest) if dest is not None else artifact_home()["path"] / "scenes" / identity
    scene = dest / manifest["scene"]
    if not (dest / ".git").exists():
        referenced = read_scene_references(path)
        with PackReader(path) as reader:
            for name, digest in manifest["files"].items():
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("scene path must be package-relative")
                if name in referenced:
                    data = read_reference(name, referenced[name], digest)
                else:
                    data = b"".join(reader.read_file(reader.head(), "scene/" + name))
                if sha(data) != digest:
                    raise ValueError(f"scene file hash mismatch: {name}")
                _write_files(dest, {name: data})
        _source_repositories(dest, json.loads(scene.read_bytes()))
        (dest / ".git/sealed-tree").write_text(SceneRepo.open(scene).tree())
    # load_project keeps the speed the scene was sealed with (also written for a copy opened before it was recorded)
    if not (dest / ".git/sealed-speed").exists():
        (dest / ".git/sealed-speed").write_text(json.dumps(
            manifest.get("environment", {}).get("default_speed_fraction", UNRECORDED_SPEED_FRACTION)))
    return scene
