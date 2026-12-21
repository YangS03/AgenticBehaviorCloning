"""Project-owned model preparation, immutable cache entries and semantic diffs."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import checked_root, atomic_json
from ars.world.assets.build.pack import SOURCE as SCENE_SOURCE
from ars.world.assets.sources import contained, digest, inventory, source_revision
from ars.base.contracts.scene.solver import FREE_CONTACT_DIM, FREE_ANGULAR_FRICTION
from ars.base.contracts.robots.pack import read_manifest
from ars.base.contracts.validate import read_json
from ars.world.robots.library.catalog import RobotCatalog
from ars.world.robots.library.cache import publish, staging_directory
from ars.world.robots.model import PreparedRobot, RobotModelIR, fingerprint


def actuator_limits(manifest_path):
    from ars.base.contracts.robots.parts import validate_part
    path = Path(manifest_path).parent / 'part.json'
    return validate_part(read_json(path)).get('actuator_limits', {}) if path.exists() else {}


def gravity_factors(manifest_path):
    """{joint: factor} of the real controller's gravity feed-forward (the pack's controller.json, base.contracts.robots.controller), for the control stack's joint controller (world.physics.control.joint_controller); {} without one."""
    from ars.base.contracts.robots import controller
    return controller.gravity_factors(controller.load(Path(manifest_path).parent))


class ColliderWarning(UserWarning):
    """A prepared scene object has collision geometry known to trap pressed objects."""


def _check_colliders(ir, passive):
    # Scene objects only; a warning, not a rejection, so existing packs keep loading while they are fixed.
    if not passive:
        return
    import warnings
    from ars.world.robots.colliders import describe, thin_overlaps
    found = thin_overlaps(ir)
    if found:
        warnings.warn(f"object pack {ir.source.get('pack_id')}: stacked or overlapping thin colliders trap objects pressed past half "
                      f"their thickness; use one convex collider per solid part: {describe(found)}", ColliderWarning, stacklevel=3)


def build_manager(managers, source_root, cache):
    """The manager for `source_root` in one build's `managers` table ({source_root: RobotManager}); every manager of the
    table shares one source-revision table, so each Git checkout is checked (clean, HEAD) once per build."""
    if source_root not in managers:
        revisions = next((manager.revisions for manager in managers.values() if manager.revisions is not None), {})
        managers[source_root] = RobotManager(source_root, cache, revisions=revisions)
    return managers[source_root]


class RobotManager:
    def __init__(self, source_root, cache_root, *, revisions=None):
        """revisions: a {checkout root: source_revision} table shared by one build's managers (build_manager); None checks
        the checkout on every use, for a manager that outlives one build."""
        self.source_root = Path(source_root).resolve()
        self.revisions = revisions
        self._catalog = None
        self.cache = checked_root(cache_root) / "robots"
        self.cache.mkdir(parents=True, exist_ok=True)

    @property
    def catalog(self):
        """The Git catalog of an upstream model checkout (clean tree, pinned to its HEAD), opened on first use: a scene
        repository's own models are pinned by content instead, so its working tree may change while they load."""
        if self._catalog is None and (self.source_root / ".git").exists():
            self._catalog = RobotCatalog(self.source_root, self.revision(self.source_root))
        return self._catalog

    def revision(self, root):
        """source_revision(root), read once per build when the manager has a shared table."""
        if self.revisions is None:return source_revision(root)
        root = Path(root).resolve()
        if root not in self.revisions:self.revisions[root] = source_revision(root)
        return self.revisions[root]

    def prepare(self, manifest_path, expected_sha256=None, *, passive=False, initial_joints=None, reference_assets=False, base_mode=None,
                initial_ctrl=None, controller_mode=None):
        """passive=True applies scene-object semantics; including free-body contact defaults. controller_mode: a mode of the
        pack's controller.json instead of the servo of its model (base.contracts.robots.controller.chosen_mode)."""
        from ars.world.robots.importers.mjcf import parse, IMPORTER_VERSION
        from ars.world.robots.validation import validate_semantics
        import mujoco
        manifest, semantics = read_manifest(manifest_path, expected_sha256)
        provenance_path = Path(manifest_path).parent / "provenance.json"
        provenance = read_json(provenance_path) if provenance_path.exists() else {}
        part_path = Path(manifest_path).parent / "part.json"
        base = read_json(part_path).get("base") if not passive and part_path.is_file() else None
        base = base or provenance.get("root_base")
        if base_mode is not None and (base is None or base_mode not in base.get("modes", [base["kind"]])):
            declared = base.get("modes", [base["kind"]]) if base else []
            raise ValueError(f"base mode {base_mode!r} is not declared by the support part (declared modes: {declared})")
        if base:
            semantics = {**semantics, "base": {**base, "kind": base_mode or base["kind"]}}
        entry = manifest["entry"]
        from ars.world.robots.library.references import resolve_references
        references = resolve_references(Path(manifest_path).parent, provenance.get("references", []))
        directory = Path(entry).parts[0]
        if manifest["source"] == "local_robot":
            files = inventory(self.source_root, directory)
            if files != provenance["files"]:
                raise ValueError("local robot source hash mismatch")
            revision = fingerprint({"files": files, "references": references}) if references else fingerprint(files)
        elif manifest["source"] == SCENE_SOURCE:
            # A model the scene repository holds (source_root "."): these file digests fingerprint the model, checked again as each file is copied; no Git state is involved.
            if Path(entry).suffix != ".xml" or entry not in (files := inventory(self.source_root, directory)):
                raise ValueError("missing explicit MJCF entry")
            revision = fingerprint(files)
        else:
            if self.catalog is None: raise ValueError("source must be an explicit Git checkout/submodule")
            if self.revision(self.source_root) != self.catalog.revision:
                raise ValueError("source revision changed; construct a new project manager")
            self.catalog.resolve(entry)
            revision = self.catalog.revision
            files = inventory(self.source_root, directory)
        if reference_assets or references:
            from ars.world.robots.library.references import prepare_references
            return prepare_references(self, manifest_path, manifest, semantics, files, revision,
                                      references, passive, initial_joints, initial_ctrl, controller_mode)
        # Copy a conservative model-local dependency closure, never flatten basenames.
        for name in files:
            if name.endswith(".xml"):
                document = ET.parse(self.source_root / name)
                for element in document.iter():
                    if element.tag == "include":
                        included = contained((self.source_root / name).parent, element.attrib["file"])
                        if not included.is_relative_to(self.source_root / directory):
                            raise ValueError("cross-model include requires an explicit composition")
                    if element.tag in {"mesh", "texture", "hfield", "skin"} and "file" in element.attrib:
                        ref = Path(element.attrib["file"])
                        if ref.is_absolute() or ".." in ref.parts:
                            raise ValueError("external asset paths are unsupported")
        # Menagerie packs keep their historical provenance keys so existing fingerprints stay stable.
        origin = ({"repository": "https://github.com/google-deepmind/mujoco_menagerie"} if manifest["source"] == "mujoco_menagerie"
                  else {"repository": None, "source": manifest["source"]})
        source = {**origin,
                  "revision":revision, "entry": entry, "files": files, "pack_id": manifest["id"],
                  "manifest_sha256": digest(manifest_path),
                  "authored_xml": {n: (self.source_root/n).read_text(encoding="utf-8") for n in files if n.endswith(".xml")}}
        limits = actuator_limits(manifest_path)
        if limits: source['actuator_limits'] = limits
        factors = gravity_factors(manifest_path)
        if factors: source['gravity_factors'] = factors
        if controller_mode is not None:
            from ars.base.contracts.robots import controller
            record = controller.load(Path(manifest_path).parent)
            source['controller_mode'] = {'name': controller_mode, 'record': fingerprint(record)}  # parse resolves it
        key = fingerprint({**({"free_contact": (FREE_CONTACT_DIM, *FREE_ANGULAR_FRICTION)} if passive else {}),
                           **({"initial_joints": initial_joints} if initial_joints else {}),
                           **({"initial_ctrl": initial_ctrl} if initial_ctrl else {}), "source": source, "semantics": semantics, "overrides": manifest.get("overrides", []),
                           "importer": IMPORTER_VERSION, "mujoco": mujoco.__version__})
        target = self.cache / key
        if target.exists():
            ir = RobotModelIR.read(target/"ir.json")
            bundle = read_json(target/"bundle.json")
            if any(digest(contained(target, p)) != sha for p, sha in bundle.items()):
                raise ValueError("prepared model cache was modified")
            validate_semantics(ir, passive=passive)
            _check_colliders(ir, passive)
            return PreparedRobot(ir, target, target/directory/"ars_resolved.xml")
        temporary = staging_directory(self.cache, "prepare")
        try:
            for name, sha in files.items():
                out = temporary/name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.source_root/name, out)
                if digest(out) != sha:
                    raise ValueError("source changed during preparation")
            ir = parse(temporary/entry, source, semantics, manifest.get("overrides", []), initial_joints, passive=passive,
                       initial_ctrl=initial_ctrl, controller_mode=None if controller_mode is None else (controller_mode, record))
            validate_semantics(ir, passive=passive)
            _check_colliders(ir, passive)
            xml = temporary/directory/"ars_resolved.xml"
            if xml.exists():
                raise ValueError("reserved resolved model filename")
            xml.write_text(ir.native["xml"], encoding="utf-8")
            atomic_json(temporary/"ir.json", {"model": ir.to_dict(), "sha256": ir.sha256})
            bundle = {p.relative_to(temporary).as_posix(): digest(p) for p in temporary.rglob("*") if p.is_file()}
            atomic_json(temporary/"bundle.json", bundle)
            if not publish(temporary, target):
                # Another caller published the same content; verify it through the normal path.
                return self.prepare(manifest_path, expected_sha256, passive=passive, initial_joints=initial_joints, base_mode=base_mode,
                                    initial_ctrl=initial_ctrl, controller_mode=controller_mode)
            return PreparedRobot(ir, target, target/directory/"ars_resolved.xml")
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def compose(self, parent, child, *, site=None, name, body=None, pos=None, quat=None):
        from ars.world.robots.composition import compose
        return compose(self.cache, parent, child, site=site, name=name, body=body, pos=pos, quat=quat)

    @staticmethod
    def diff(before, after):
        changes = []
        def walk(a, b, path):
            if isinstance(a, dict) and isinstance(b, dict):
                for key in sorted(a.keys() | b.keys()):
                    walk(a.get(key), b.get(key), path + "/" + key)
            elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    walk(x, y, path + "/" + str(i))
            elif a != b:
                changes.append({"path": path, "before": a, "after": b})
        walk(before.to_dict(), after.to_dict(), "")
        return changes


def compose_attachment(manager, managers, cache, prepared, attachment):
    """Prepare one ModelAttachment (with its own manager, kept in `managers`, when it names its own source root) and
    fix it on `prepared`: at its site, or at its body with its pose (xyzw, converted to MJCF wxyz)."""
    from ars.base.contracts.world_frame import WXYZ_FROM_XYZW
    own = manager
    if attachment.source_root:
        own = build_manager(managers, attachment.source_root, cache)
    child = own.prepare(attachment.pack, attachment.pack_sha256)
    if attachment.body:
        return manager.compose(prepared, child, name=attachment.name, body=attachment.body, pos=attachment.position,
                               quat=[attachment.quaternion[i] for i in WXYZ_FROM_XYZW])
    return manager.compose(prepared, child, site=attachment.site, name=attachment.name)
