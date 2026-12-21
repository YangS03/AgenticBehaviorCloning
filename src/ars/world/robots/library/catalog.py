"""Read-only catalog over an explicit Menagerie checkout, and the robot pack table (docs/robots/CATALOG.md)."""
import json
from pathlib import Path
from ars.world.assets.sources import contained, source_revision


class RobotCatalog:
    def __init__(self, source_root, revision=None):
        """revision: the checkout's source_revision when the caller already read it (one build's RobotManager)."""
        if not Path(source_root).is_absolute():
            raise ValueError("catalog requires absolute source root")
        self.root = Path(source_root).resolve()
        self.revision = source_revision(self.root) if revision is None else revision

    def list(self):
        result = []
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir() or not (directory / "LICENSE").is_file():
                continue
            entries = sorted(p.name for p in directory.glob("*.xml"))
            if entries:
                result.append({"id": directory.name, "entries": entries, "license": f"{directory.name}/LICENSE", "revision": self.revision, "runtime_status": "NOT_VALIDATED"})
        return result

    def resolve(self, entry):
        path = contained(self.root, entry)
        if path.suffix != ".xml" or not path.is_file():
            raise ValueError("missing explicit MJCF entry")
        if len(Path(entry).parts) < 2:
            raise ValueError("entry must belong to a model directory")
        return path


def pack_source_root(manifest, source=None, *, repo=None, menagerie=None):
    """Resolve a model pack's declared source against the caller's catalogue or Menagerie checkout."""
    from ars.base.records.artifacts import CHECKOUT
    manifest = Path(manifest)
    if source is None:
        source = json.loads(manifest.read_bytes())["source"]
    # bundle._copy_pack stores the MJCF tree alongside packs/<manifest digest>/.
    directory = manifest.parent
    if (directory.parent.name == "packs" and len(directory.name) == 64
            and directory.parent.parent.parent.name == "dependencies"):
        return directory.parent.parent
    if source == "mujoco_menagerie":
        if menagerie is not None:
            return Path(menagerie)
        return (CHECKOUT if repo is None else Path(repo)) / "third_party/mujoco_menagerie"
    return manifest.parent


def library_pack(pack, library=None):
    """The directory of robot pack `pack` in the robot library (content/robots/<category>/<id>): a pack id, or its
    category/id path. `library`: another library root."""
    from ars.base.records.artifacts import CHECKOUT
    root = Path(library) if library is not None else CHECKOUT / "content/robots"
    if (root / pack / "manifest.json").is_file():
        return root / pack
    found = sorted(m.parent for m in root.glob(f"*/{pack}/manifest.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"robot pack {pack!r}: {len(found)} packs of that id under {root}")
    return found[0]


CATALOG_META = Path("docs/robots/catalog.json")
CATALOG_COLUMNS = ("Pack", "Kind", "Source", "License", "Status", "Provision", "Mass kg", "DOF (act/jnt)", "Review",
                   "Datasets")
# A whole or combo pack is provisionable from a task robot line only through a robot-index row
# (content/robots/README.md); one without a row says why in catalog.json "not_provisionable".
PROVISION_KINDS = ("whole robot", "combo")
NOT_PROVISIONABLE = {
    "split_bimanual": "left and right arms are separate packs; an index row references one pack",
    "mobile_base": "the data needs a moving base (S3); the pack fixes it",
    "end_effector_unknown": "the data's end effector is not modelled or not known",
    "validation_failed": "an unfixed acceptance failure blocks use",
    "unvalidated": "no physics acceptance yet; passes the provision checks, gets a row after a playtest",
}


def index_coverage(library, meta):
    """Robot-index entries per catalog pack. Every whole/combo pack has an index row or a not_provisionable
    {reason, detail} with a reason from NOT_PROVISIONABLE, never both; every index row names a catalog pack."""
    from ars.world.robots.library.provision import load_index
    covered, problems = {}, []
    for row in load_index(library):
        if "composition" in row:
            continue
        name = Path(row["pack"]).name if "pack" in row else row["entry"]
        if name not in meta:
            problems.append(f"index row {row['entry']}: pack {name} is not in {CATALOG_META}")
        covered.setdefault(name, []).append(row["entry"])
    for name, entry in sorted(meta.items()):
        why = entry.get("not_provisionable")
        if why is not None:
            if not isinstance(why, dict) or set(why) != {"reason", "detail"} or why["reason"] not in NOT_PROVISIONABLE \
                    or not str(why["detail"]).strip():
                problems.append(f"{name}: not_provisionable needs reason ({', '.join(NOT_PROVISIONABLE)}) and detail")
            if name in covered:
                problems.append(f"{name}: index row {covered[name]} and not_provisionable")
        elif entry["kind"] in PROVISION_KINDS and name not in covered:
            problems.append(f"{name}: {entry['kind']} pack without a robot-index row or not_provisionable")
    if problems:
        raise ValueError("robot provision coverage: " + "; ".join(problems))
    return covered


def pack_catalog(repo, cache_root):
    """One row per robot pack: committed metadata plus mass and DOF compiled from the prepared model."""
    import mujoco
    from ars.world.robots.manager import RobotManager
    from ars.base.contracts.robots.pack import read_manifest
    repo = Path(repo).resolve()
    meta = json.loads((repo / CATALOG_META).read_text(encoding="utf-8"))
    manifests = sorted(
        p.with_name("manifest.json")
        for p in (repo / "content/robots").rglob("part.json")
        if p.with_name("manifest.json").is_file() and not p.with_name("sensor.json").is_file()
    )
    names = {m.parent.name for m in manifests}
    if names != set(meta):
        raise ValueError(f"{CATALOG_META}: missing {sorted(names - set(meta))}, stale {sorted(set(meta) - names)}")
    covered = index_coverage(repo / "content/robots", meta)
    rows = []
    for manifest in manifests:
        configuration, _ = read_manifest(manifest)
        root = pack_source_root(manifest, configuration["source"], repo=repo)
        compiled = mujoco.MjModel.from_xml_path(str(RobotManager(root, cache_root).prepare(manifest).xml))
        rows.append({"pack": manifest.parent.relative_to(repo).as_posix(), "mass_kg": round(float(compiled.body_mass.sum()), 3),
                     "actuators": int(compiled.nu), "joints": int(compiled.njnt), **meta[manifest.parent.name],
                     "index_entries": covered.get(manifest.parent.name, [])})
    return rows


def render_catalog(rows):
    def cell(text):
        return str(text).replace("|", "/").replace("\n", " ")

    def provision(r):
        if r["index_entries"]:
            return ", ".join(f"`{e}`" for e in r["index_entries"])
        return f"no: {r['not_provisionable']['reason']}" if r.get("not_provisionable") else ""
    lines = ["# Robot catalogue", "",
             "> Generated by `ars robots catalog --write docs/robots/CATALOG.md` from [catalog.json](catalog.json) and the compiled models. Do not edit.",
             "", "Which control mode a new scene should use: [recommended controller settings](../../content/robots/README.md#recommended-controller-settings).", "", "| " + " | ".join(CATALOG_COLUMNS) + " |", "|" + "---|" * len(CATALOG_COLUMNS)]
    for r in rows:
        name = Path(r["pack"]).name
        lines.append("| " + " | ".join(cell(c) for c in (
            f"[{name}](../../{r['pack']})", r["kind"], r["source"], r["license"], r["status"], provision(r), f"{r['mass_kg']:.3f}",
            f"{r['actuators']}/{r['joints']}", f"[review](../../{r['review']})" if r["review"] else "",
            ", ".join(r["datasets"]))) + " |")
    return "\n".join(lines) + "\n"
