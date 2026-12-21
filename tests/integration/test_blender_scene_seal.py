"""A Blender-built object (kind import) and a hand-written MJCF around the same Blender meshes survive the scene
repository commit, the seal and a cold load of the sealed scene from another directory."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

from ars.world.assets.build import blender, pack
from ars.app.evaluation.assets import contract
from ars.world.assets.sources import digest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/soft-goods/blender-assets"
HINGED = """<mujoco model="lid">
  <compiler angle="radian" meshdir="meshes" texturedir="textures"/>
  <asset>{assets}</asset>
  <worldbody>
    <body name="lid_base">
      <freejoint name="lid_free"/>
      <geom name="base_box" type="box" size="0.05 0.05 0.01" density="300" rgba="0.6 0.4 0.2 1"/>
      <geom name="base_vis" type="mesh" mesh="{mesh}" contype="0" conaffinity="0" density="0" group="1"/>
      <body name="lid_flap" pos="0 0 0.02">
        <joint name="flap_hinge" type="hinge" axis="1 0 0" range="0 1.5"/>
        <geom name="flap_box" type="box" size="0.05 0.05 0.005" density="300" rgba="0.6 0.4 0.2 1"/>
        <geom name="flap_vis" type="mesh" mesh="{mesh}" contype="0" conaffinity="0" density="0" group="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
TEXT = {".json", ".xml", ".obj", ".mtl", ".py", ".md", ".txt"}


def build_and_seal(root):
    """Scene repository with both objects, committed as the scene tools do, then sealed; returns the .arsscene path."""
    from ars.world.assets.build.gltf_import import import_asset
    from ars.front.cli.main import _validate_sealed_scene
    from ars.base.project.bundle import canonical, pack_recon, seal
    from ars.world.robots.manager import RobotManager
    from ars.base.project.scene_repo import SceneRepo, _run
    repo = root / "repo"
    agent = repo / ".agent"
    agent.mkdir(parents=True)
    shutil.copyfile(EXAMPLE / "evidence/blender/cushion.py", agent / "cushion.py")
    blender.export(agent, "cushion.py", "export")
    # Hand-written MJCF: the agent converts the Blender GLB and wraps its meshes in its own bodies and joint.
    import_asset(agent / "export/asset.glb", agent / "converted", name="lid", scale=0.5)
    folder = agent / "hinged"
    shutil.copytree(agent / "converted/lid", folder)
    (folder / "lid.xml").unlink()
    meshes = sorted(p.name for p in (folder / "meshes").glob("*.obj"))
    assets = "".join(f'<mesh name="m{k}" file="{name}"/>' for k, name in enumerate(meshes))
    (folder / "lid.xml").write_text(HINGED.format(assets=assets, mesh="m0"), encoding="utf-8")
    specs = {"cushion": {"kind": "import", "dir": str(agent / "export"), "scale": 0.5},
             "lid": {"kind": "mjcf", "dir": str(folder), "entry": "lid.xml", "blender": str(agent / "export")}}
    (repo / ".gitignore").write_bytes(b".agent/\n")
    objects = []
    for k, (name, spec) in enumerate(specs.items()):
        out = agent / "build" / name
        result = pack.build(out, name, spec)
        report = contract.check(out, result["entry"], pack=result["pack"], load=True)
        assert report["ok"], report
        for relative in pack.scene_files(result):
            (repo / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out / relative, repo / relative)
        objects.append(dict(name=name, pack=result["pack"], pack_sha256=result["pack_sha256"], source_root=".",
                            position=[0.3 * k, 0, 0.03 if name == "cushion" else 0.01], quaternion=[0, 0, 0, 1]))
    scene = {"schema_version": 1, "solver": "mujoco", "bodies": [], "objects": objects,
             "statics": [{"name": "plinth", "kind": "box", "position": [0, 0, -0.025], "half_extents": [0.6, 0.3, 0.025]}]}
    (repo / "scene.json").write_bytes(canonical(scene))
    _run(repo, "init", "-q")
    scene_repo = SceneRepo.open(repo / "scene.json")
    scene_repo.commit("Blender objects", {})
    recon = root / "scene.arsrecon"
    pack_recon(repo, recon)
    return Path(seal(recon, scene_repo.head(), out=root / "blender.arsscene", validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"])


def open_and_check(sealed, dest, forbidden=()):
    """Open the sealed scene in `dest`, check every object with load, compile and step it; returns the problems."""
    from ars.base.project.bundle import open_scene
    from ars.base.project.loading import load_project
    from ars.base.contracts.robots.pack import read_manifest
    from ars.world.scene.compiler import compile_scene
    from ars.base.project.sealed_scene import read_scene_manifest
    scene = open_scene(sealed, dest=dest)
    problems = [f"manifest path {name!r}" for name in read_scene_manifest(sealed)["files"]
                if "\\" in name or ":" in name or name.startswith("/") or ".." in name.split("/")]
    host = re.compile(r"[A-Za-z]:[\/][^\s\"']|/data/|/tmp/|/home/|\.agent[\/]")
    for path in sorted(dest.rglob("*")):
        if path.is_file() and ".git" not in path.relative_to(dest).parts and path.suffix.lower() in TEXT:
            text = path.read_text(encoding="utf-8", errors="replace")
            hits = [m.group(0) for m in host.finditer(text)] + [s for s in forbidden if s in text]
            if hits:
                problems.append(f"{path.relative_to(dest).as_posix()}: host path {hits[0]!r}")
    for name in ("cushion", "lid"):
        source = json.loads((dest / f"evidence/{name}.json").read_text(encoding="utf-8")).get("asset_source")
        if not source:
            problems.append(f"{name}: no asset_source")
            continue
        script = source["script"]
        if "\\" in script or Path(script).is_absolute() or not (dest / script).is_file():
            problems.append(f"{name}: script {script!r} is not a scene-relative file")
        elif digest(dest / script) != source["sha256"]:
            problems.append(f"{name}: script sha256 differs from asset_source")
    config, _ = load_project(scene)
    for item in config.objects:
        manifest, _ = read_manifest(item.pack, item.pack_sha256)
        report = contract.check(item.source_root, manifest["entry"],
                                pack=Path(item.pack).relative_to(item.source_root).as_posix(), load=True)
        if not report["ok"]:
            problems.append(f"{item.name}: {report['errors']}")
    execution = compile_scene(config, device="cpu", use_cuda_graph=False, cache=dest.parent / "compile-cache")
    try:
        execution.step(10)
    finally:
        execution.close()
    return problems


class BlenderSceneSealTest(unittest.TestCase):
    def test_sealed_scene_keeps_blender_provenance_and_loads_elsewhere(self):
        try:
            blender.executable()
        except blender.BlenderError as exc:
            self.skipTest(f"needs Blender 4.5 LTS for the export: {exc}")
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
            root = Path(tmp)
            sealed = build_and_seal(root / "build")
            delivered = root / "elsewhere" / "delivered.arsscene"
            delivered.parent.mkdir()
            shutil.copyfile(sealed, delivered)
            shutil.rmtree(root / "build", onerror=lambda f, p, _: (os.chmod(p, 0o700), f(p)))
            self.assertEqual(open_and_check(delivered, root / "elsewhere" / "scene", forbidden=[str(root / "build")]), [])


if __name__ == "__main__":
    # Cross-host check: `seal NEW_DIR` on one host, then `open SCENE NEW_DEST` on the other.
    print(build_and_seal(Path(sys.argv[2]).resolve()) if sys.argv[1] == "seal"
          else open_and_check(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()))
