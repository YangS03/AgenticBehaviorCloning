"""Checker context, verdict records and the two-layer output (one-screen summary + detail file)."""
from ars.base.process.watched import emit_progress
import json
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from ars.base.contracts.scene.repo import resolve_reference
from ars.agent_workflows_verified.checks import reuse
from ars.agent_workflows_verified.scene_tools.workspace import ReconError, Workspace, dirty, dump_json, head, load_json, now_iso, tree_of

VERDICTS = ("pass", "fail", "unknown", "n/a")


class Missing(Exception):
    """A threshold that is null or absent: the verdict becomes unknown, never a default."""


class SceneInputError(Exception):
    """The scene's own input (an MJCF, look, camera or evidence file) is invalid: the item fails with the reason. A
    checker error stays an error (unknown)."""


def scene_input(what, fn, *args, **kwargs):
    """`fn(*args, **kwargs)`; what it raises on invalid scene input (MuJoCo/XML/JSON errors, a missing file, ReconError)
    becomes a SceneInputError naming `what`."""
    from xml.etree.ElementTree import ParseError
    try:
        return fn(*args, **kwargs)
    except (ValueError, OSError, ParseError, ReconError) as exc:
        raise SceneInputError(f"{what} is invalid: {type(exc).__name__}: {exc}") from exc


class Unmeasured(Missing):
    """A null threshold that does not apply to this profile until a value is measured (thresholds.json unmeasured):
    the checker reports the measure and judges the rest of the item."""


def plain(record):
    """A plain dict of a Sidecar, read without notes."""
    return {key: dict.__getitem__(record, key) for key in dict.__iter__(record)}


class Sidecar(dict):
    """An object's evidence sidecar. A module run depends on the top-level fields it reads, or on the whole record when
    it walks it (reuse.py: sidecars are outside the module key)."""

    def __init__(self, name, record):
        super().__init__(record)
        self.name = name

    def _field(self, key):
        reuse.note(f"sidecar:{self.name}:{key}", dict.get(self, key))

    def _whole(self):
        reuse.note(f"sidecar:{self.name}", plain(self))

    def get(self, key, default=None):
        self._field(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._field(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._field(key)
        return super().__contains__(key)

    def __iter__(self):
        self._whole()
        return super().__iter__()

    def keys(self):
        self._whole()
        return super().keys()

    def values(self):
        self._whole()
        return super().values()

    def items(self):
        self._whole()
        return super().items()


def noted_sidecar(ctx, name):
    """The value of the note `sidecar:<object>` (the whole record, None without one) or `sidecar:<object>:<field>`."""
    name, _, field = name.partition(":")
    record = next((o.record for o in ctx.objects if o.name == name), None)
    if record is None:
        return None
    return dict.get(record, field) if field else plain(record)


@dataclass
class ObjectInfo:
    name: str
    pack: Path
    manifest: dict
    semantics: dict
    entry: Path
    source_root: Path
    model_dir: str
    position: list
    quaternion: list  # xyzw
    record: dict | None  # the evidence sidecar evidence/<name>.json, as loaded when the check context was made
    sidecar_path: Path | None

    @property
    def sidecar(self):
        """The evidence sidecar (Sidecar); None or an empty one, which callers do not read further, is noted whole."""
        if not self.record:
            reuse.note(f"sidecar:{self.name}", self.record)
        elif not isinstance(self.record, Sidecar):
            self.record = Sidecar(self.name, self.record)
        return self.record

    @sidecar.setter
    def sidecar(self, record):
        self.record = record

    def role_of(self, name):
        return (self.sidecar or {}).get("parts", {}).get(name)

    def names_with_role(self, role):
        return {k for k, v in (self.sidecar or {}).get("parts", {}).items() if v == role}


class Context:
    def __init__(self, scene=None, rubric=None):
        """`rubric`: the calling agent's (items, not_applicable, thresholds, unmeasured; rubric.loader.ForChecks)."""
        if rubric is None:
            raise ReconError("checks judge with the calling agent's rubric: run them through the agent's checks command "
                             "(driver.checks --profile <id>)")
        self.ws = Workspace.find(scene)
        if dirty(self.ws.root):
            raise ReconError("checks bind to a commit: commit (rec script/edit) or discard changes first")
        self._commit, self._tree = head(self.ws.root), tree_of(self.ws.root)
        self.run_dir = self.ws.run_dir(self._commit)
        self.rubric, self.items, self.thresholds = rubric, rubric.items(), rubric.thresholds()
        self.unmeasured = rubric.unmeasured()
        self.scene = load_json(self.ws.scene_json)
        self.objects = [self._object(o) for o in self.scene.get("objects", [])]

    @property
    def commit(self):
        """HEAD; a module that reads it is bound to the commit (reuse.py)."""
        reuse.bind("commit")
        return self._commit

    @property
    def tree(self):
        """HEAD's tree; a module that reads it is bound to the commit (reuse.py)."""
        reuse.bind("tree")
        return self._tree

    @property
    def modules(self):
        """The modules of this check run; a module that reads them depends on them (reuse.py)."""
        reuse.note("modules", self._modules)
        return self._modules

    @modules.setter
    def modules(self, value):
        self._modules = list(value)

    def _object(self, item):
        pack = resolve_reference(self.ws.scene_json.parent, item["pack"])
        source = resolve_reference(self.ws.scene_json.parent, item["source_root"])
        manifest = load_json(pack)
        semantics = load_json(pack.parent / manifest["semantics"])
        sidecar, sidecar_path = None, None
        for path in sorted((self.ws.root / "evidence").glob("*.json")):
            try:
                data = load_json(path)
            except ValueError:
                continue
            if isinstance(data, dict) and data.get("object") == item["name"]:
                sidecar, sidecar_path = data, path
                break
        return ObjectInfo(item["name"], pack, manifest, semantics, source / manifest["entry"], source,
                          Path(manifest["entry"]).parts[0], item["position"], item["quaternion"], sidecar, sidecar_path)

    def th(self, item, key):
        value = self.thresholds.get(item, {}).get(key)
        if value is None and f"{item}.{key}" in self.unmeasured:
            raise Unmeasured(f"{item}.{key}: no measured value yet; reported, not judged, for this profile")
        if value is None:
            raise Missing(f"{item}.{key} is not set in thresholds.json")
        return value


# The n/a reason of a per-joint item on an object without hinge or slide joints: its checker has nothing to measure.
NO_JOINT = "no hinge or slide joint"
UNLIMITED_HINGE = "unlimited hinge (spindle, wheel, fan): no range to check"


def V(id, target, verdict, level, measure=None, threshold=None, evidence=None, reason=None):
    assert verdict in VERDICTS
    return {"id": id, "target": target, "verdict": verdict, "level": level, "measure": measure,
            "threshold": threshold, "evidence": evidence, "reason": reason}


def worst(values):
    """Aggregate verdicts: any fail -> fail; else any unknown -> unknown; else pass (n/a ignored)."""
    values = [v for v in values if v != "n/a"]
    if not values:
        return "n/a"
    return "fail" if "fail" in values else "unknown" if "unknown" in values else "pass"


def checker_error(exc):
    """The unknown-verdict reason for a checker crash: the exception and the innermost frame that raised it, so the
    row names the checker code at fault (a bare "KeyError: 'upper'" does not)."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" (at {Path(frames[-1].filename).name}:{frames[-1].lineno} in {frames[-1].name})" if frames else ""
    return f"checker error: {type(exc).__name__}: {exc}{where}"


# Verdict reasons that name the framework, not the scene: a checker crash (checker_error), a probe
# that failed, an item without a verdict, a check module that wrote no verdicts, a threshold the rubric leaves unset.
# `not judged: ` is a rubric item whose checker ships in a later batch (rubric v2): never a pass, never the agent's.
FRAMEWORK_REASON = re.compile(r"^(?:checker error: |no checker verdict$|check module did not run|not judged: )"
                              r"|is not set in thresholds\.json|threshold not set")


def framework_error(row):
    """Whether a verdict row is a framework error: flagged `framework_error` by its checker (a renderer failure), or
    its reason is a FRAMEWORK_REASON. A framework error is a diagnostic for our bug queue; it never blocks the agent."""
    return bool(row.get("framework_error")) or bool(FRAMEWORK_REASON.search(str(row.get("reason") or "")))


UNSET_THRESHOLD = re.compile(r"is not set in thresholds\.json|threshold not set")


def rerun_error(row):
    """Whether a framework error row may differ on another run of the same inputs (a checker crash, a stall, a device
    this host lacks): its module is never reused (reuse.py). A threshold the rubric leaves unset gives the same row
    every time."""
    return framework_error(row) and (bool(row.get("framework_error"))
                                     or not UNSET_THRESHOLD.search(str(row.get("reason") or "")))


def guarded(id, target, level, fn):
    """Run one check; an Unmeasured threshold (null and listed in thresholds.json unmeasured for this profile) becomes
    n/a (reported only), a Missing threshold or an unexpected error unknown with the reason, invalid scene input
    (SceneInputError) a fail."""
    started = time.monotonic()
    emit_progress(f"{id}/{target}", 0, 1, started)
    try:
        return fn()
    except Unmeasured as exc:  # before Missing: Unmeasured is one
        return [V(id, target, "n/a", level, reason=f"unmeasured threshold: reported only ({exc})")]
    except Missing as exc:
        return [V(id, target, "unknown", level, reason=str(exc))]
    except SceneInputError as exc:
        return [V(id, target, "fail", level, reason=str(exc))]
    except Exception as exc:  # a checker crash is not a pass
        return [V(id, target, "unknown", level, reason=checker_error(exc))]
    finally:
        emit_progress(f"{id}/{target}", 1, 1, started)


def write_module(ctx, module, verdicts, details, started, preconditions=None):
    """Writes the module's verdicts. In place: pre-trial keeps ctx.pre_trial items, and scoped items
    on objects outside the task-relevant set become n/a (checks/scope.py). `preconditions` (a list of problems, not
    rubric items) is recorded when the module checked them; the scorecard fails on any."""
    from ars.agent_workflows_verified.checks import scope
    suffix = ".pre-trial" if getattr(ctx, "phase", "all") == "pre-trial" else ""
    if suffix and getattr(ctx, "pre_trial", None) is not None:
        verdicts[:] = [v for v in verdicts if v["id"] in ctx.pre_trial]
    record = scope.apply(ctx, verdicts)
    out = ctx.run_dir / "verdicts" / f"{module}{suffix}.json"
    detail_path = ctx.run_dir / "details" / f"{module}{suffix}.json"
    dump_json(detail_path, details)
    with reuse.untracked():
        commit, tree = ctx.commit, ctx.tree
    dump_json(out, {"schema": "scene-recon.verdicts.v1", "module": module, "commit": commit, "tree": tree,
                    "generated_at": now_iso(),
                    "elapsed_s": round(time.monotonic() - started, 2), "details": str(detail_path), "verdicts": verdicts,
                    **({"scope": record} if record else {}),
                    **({"reuse": reused} if (reused := reuse.record(ctx, module)) else {}),
                    **({"preconditions": preconditions} if preconditions is not None else {})})
    return out


def summary(module, verdicts, path, limit=12, items=()):
    """At most one screen: counts, then WARNING / HINT lines (fails of warning and hint items, by the item's level in
    `items`; an id it does not name is a warning), UNKNOWN lines (ID, target, one reason), then REPORT lines (fails of
    report items, whose unknowns are left out, and a row's `report`: measured numbers with no threshold, CAM-01).
    Nothing here blocks (rubric v2). After an item's first line, the `fix`, `doc` and `knowledge` of its rubric
    record in `items` (human2sim's records carry them)."""
    hints = {i["id"]: [f"    {k}: {i[k]}" for k in ("fix", "doc", "knowledge") if k in i] for i in items}
    levels = {i["id"]: i["level"] for i in items}
    report = {i for i, level in levels.items() if level == "report"}  # numbers only: a fail shows as REPORT
    shown = lambda v: levels.get(v["id"], "warning") if v["verdict"] == "fail" else v["verdict"]
    counts = {k: sum(shown(v) == k for v in verdicts) for k in ("pass", "warning", "hint", "unknown", "n/a", "report")}
    lines = [f"[{module}] " + " ".join(f"{k}={n}" for k, n in counts.items() if n) + f"  -> {path}"]
    order = {"warning": 0, "hint": 1, "unknown": 2, "report": 3}
    bad = sorted((v for v in verdicts if shown(v) in ("warning", "hint", "report")
                  or v["verdict"] == "unknown" and v["id"] not in report), key=lambda v: order[shown(v)])
    shortened = False
    def compact(value, limit):
        nonlocal shortened
        text = " ".join(str(value).split())
        if len(text) > limit:
            shortened = True
            return text[:limit - 3] + "..."
        return text
    rows, hinted = [], set()
    for v in bad:
        if v["id"] in ("PHY-02a", "PHY-02b") and v.get("reason"):
            rows.append(f"  {shown(v).upper():7} {v['id']:7} {v['target']}: {v['reason']}")
            hinted.add(v["id"])
            continue
        issues = (v.get("measure") or {}).get("issues", []) if isinstance(v.get("measure"), dict) else []
        # an issue is {field, reason} (TRC-02) or one plain line (TRC-01)
        reasons = [f"{compact(i['field'], 75)}: {compact(i['reason'], 95)}" if isinstance(i, dict) else compact(i, 170)
                   for i in issues] or [compact(
            v.get("reason") or (f"measure={json.dumps(v['measure'], separators=(',', ':'))}" if v.get("measure") is not None else ""), 170)]
        target = compact(v["target"], 40)
        rows += [f"  {shown(v).upper():7} {v['id']:7} {target}: {why}" for why in reasons]
    for row in rows[:limit]:
        lines.append(row)
        item = row.split()[1]
        if item not in hinted:
            hinted.add(item)
            lines.extend(hints.get(item, ()))
    lines += [f"  REPORT  {v['id']:7} {compact(v['target'], 40)}: {compact(v['report'], 300)}"
              for v in verdicts if v.get("report")]
    if len(rows) > limit or shortened:
        lines.append(f"  ... full diagnostics ({len(rows)} rows) in {path}")
    return "\n".join(lines)


reuse.NOTES["modules"] = lambda ctx: ctx._modules
def physical_identity(ctx):
    """The scene's physical identity (base.project.bundle.evidence_identity of HEAD), probed once per check run. The
    module run depends on it (reuse.py): it holds evidence/<entity>.json fields, which the module key leaves out."""
    if not hasattr(ctx, "_physical_identity"):
        from ars.agent_workflows_verified.checks.task import probe
        with reuse.untracked():
            ctx._physical_identity = probe(ctx, "physical_identity", scene=str(ctx.ws.scene_json),
                                           work=str(ctx.run_dir / "identity"))
    reuse.note("physical_identity", ctx._physical_identity)
    return ctx._physical_identity


reuse.NOTES["physical_identity"] = physical_identity


def scene_current(ctx, scene_sha256):
    """Whether physics evidence bound to `scene_sha256` still holds: the current scene.json, or a committed one with the
    same physical identity (designated cameras may change after it)."""
    from ars.agent_workflows_verified.checks.task import probe
    from ars.agent_workflows_verified.scene_tools.lib import sha256_file
    if scene_sha256 == sha256_file(ctx.ws.scene_json):
        return True
    known = vars(ctx).setdefault("_scene_identities", {})
    physical_identity(ctx)  # the answer below compares the physical identity of this commit
    if scene_sha256 not in known:
        known[scene_sha256] = probe(ctx, "scene_identity", scene=str(ctx.ws.scene_json), scene_sha256=scene_sha256,
                                    work=str(ctx.run_dir / "scene-identities" / str(scene_sha256)))
    return known[scene_sha256]
reuse.NOTES["sidecar"] = noted_sidecar
