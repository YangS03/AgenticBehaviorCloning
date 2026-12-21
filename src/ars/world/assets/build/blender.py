"""Run a build agent's bpy script in standalone Blender and stage a GLB import."""
from ars.base.process.blender import blender_threads
from ars.base.process.watched import PROGRESS_STALL_S, watched_run, stall_message
import argparse
import json
import os
from pathlib import Path
import re
import shutil

from ars.base.contracts.env import dependency_environment
from ars.world.assets.sources import contained, digest


class BlenderError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def executable():
    setting = os.environ.get("ARS_BLENDER")
    if not setting:
        env, _ = dependency_environment()
        config = env / "ars-env.json"
        if config.is_file():
            setting = json.loads(config.read_text(encoding="utf-8")).get("blender")
    if not setting or not Path(setting).is_absolute() or not Path(setting).is_file() or not os.access(setting, os.X_OK):
        raise BlenderError("BLENDER_MISSING", "set ARS_BLENDER or ars-env.json blender to the absolute Blender 4.5 LTS executable")
    return setting


def export(workspace, script, directory, *, stall_s=PROGRESS_STALL_S):
    source = contained(workspace, script)
    target = contained(workspace, directory)
    binary = executable()
    if target.exists():
        raise BlenderError("BLENDER_OUTPUT_EXISTS", str(target))
    # A plain mkdir, not tempfile: on Windows mkdtemp's owner-only ACL would follow the files into the export and
    # lock out the ARS process that packs them when it runs as another user than the agent sandbox.
    bundle = target.with_name(f".{target.name}.{os.getpid()}.staging")
    bundle.mkdir(parents=True)
    try:
        model = bundle / "model.py"
        shutil.copyfile(source, model)
        def run(args):
            result = watched_run([binary, *blender_threads(), *args], cwd=bundle, combined=True, stall_s=stall_s, relay=True)
            if result.ended:
                raise BlenderError("BLENDER_STALLED", stall_message(result.ended) + "\n" + result.stdout)
            if result.returncode:
                raise BlenderError("BLENDER_FAILED", f"exit {result.returncode}\n{result.stdout}")
            return result.stdout

        banner = run(["--version"])
        version = re.search(r"^Blender (4\.5\.\d+) LTS\b", banner, re.MULTILINE)
        if not version:
            raise BlenderError("BLENDER_VERSION", f"expected Blender 4.5 LTS\n{banner}")
        log = run(["-b", "--factory-startup", "--python-exit-code", "1", "--python", str(model), "--", "asset.glb"])
        mesh = bundle / "asset.glb"
        if not mesh.is_file():
            raise BlenderError("BLENDER_NO_EXPORT", log)
        record = dict(sha256=digest(model), blender_version=version[1], glb_sha256=digest(mesh))
        if (bundle / "collision").is_dir():
            record["collision_sha256"] = collider_digests(bundle)
        (bundle / "blender.json").write_text(json.dumps(record), encoding="utf-8")
        (bundle / "blender.log").write_text(log, encoding="utf-8")
        bundle.rename(target)
    finally:
        shutil.rmtree(bundle, ignore_errors=True)
    return record


def collider_digests(folder):
    directory = contained(folder, "collision")
    return {p.name: digest(contained(directory, p.name)) for p in sorted(directory.glob("*.obj"))}


def next_step(directory, record):
    """What the CLI prints after an export: where the GLB is and how it becomes a scene object."""
    folder = Path(directory).as_posix()
    return (f"GLB: {folder}/asset.glb (Blender {record['blender_version']}).\n"
            f'Next: ars_asset_check, then ars_scene_add_object, with spec {{"kind":"import","dir":"{folder}"}}. Packing '
            "uses convex collision/*.obj pieces exported by the script when present, otherwise CoACD; the script and Blender version are recorded.\n"
            "Joints or mechanisms: take the model folder ars_asset_check built from that spec, add bodies and joints to "
            f'its MJCF and pass it as {{"kind":"mjcf","dir":...,"entry":...,"blender":"{folder}"}} to keep the provenance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", help="self-contained bpy script relative to the working directory")
    parser.add_argument("directory", help="new export directory relative to the working directory")
    parser.add_argument("--stall-s", type=float, default=PROGRESS_STALL_S)
    args = parser.parse_args()
    try:
        record = export(Path.cwd(), args.script, args.directory, stall_s=args.stall_s)
        print(json.dumps(record))
        print(next_step(args.directory, record))
    except BlenderError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
