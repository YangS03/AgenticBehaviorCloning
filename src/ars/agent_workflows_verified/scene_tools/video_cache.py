"""Completed per-camera segments in a final-render stage's cache."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import tempfile

from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.base.contracts.render.appearance import APPEARANCE_ENV, TEXTURE_SLOTS, load_appearance
from ars.base.contracts.scene.repo import resolve_reference, scene_references

# Paths that may change after a render without changing what it shows: the records, the evidence sidecars and the
# files they cite (renderers read scene.json, packs and evidence/look/ files).
RECORD_CHANGES = re.compile(r"log\.md|evidence/final/.+|evidence/[^/]+\.json|evidence/files/.+")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def camera_keys(scene_json, commit, samples_sha, git):
    scene = json.loads(Path(scene_json).read_text(encoding='utf-8'))
    rig = scene['camera_rig'].copy()
    cameras = rig.pop('cameras')
    scene['camera_rig'] = rig
    entries = git(Path(scene_json).parent, 'ls-tree', '-r', commit).splitlines()
    assets = [entry for entry in entries if (name := entry.partition('\t')[2]) != 'scene.json'
              and not RECORD_CHANGES.fullmatch(name)]
    root = Path(scene_json).parent.resolve()
    external = {}
    for _, value, kind, owner in scene_references(scene):
        path = resolve_reference(root, value)
        if path.is_relative_to(root) and not RECORD_CHANGES.fullmatch(path.relative_to(root).as_posix()):
            continue
        if kind == 'pack':
            path = path.parent
        if kind == 'source_root':
            manifest = json.loads(resolve_reference(root, owner['pack']).read_bytes())
            path = path / Path(manifest['entry']).parts[0]
        files = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
        external[value] = [(p.relative_to(path).as_posix(), sha256_file(p)) for p in files]

    appearance = None
    if profile := os.environ.get(APPEARANCE_ENV):
        appearance = load_appearance(profile)
        if environment := appearance.get('environment'):
            environment['hdr'] = sha256_file(environment['hdr'])
        for material in appearance['materials']:
            for slot in TEXTURE_SLOTS.keys() & material.keys():
                texture = material[slot]
                texture['path'] = sha256_file(texture['path'])
    checkout = Path(__file__).resolve().parents[4]
    if (checkout / '.git').exists():
        build = git(checkout, 'rev-parse', 'HEAD:src/ars', 'HEAD:tools/env', 'HEAD:content')
    else:
        package = Path(__file__).resolve().parents[2]
        build = digest([(p.relative_to(package).as_posix(), sha256_file(p)) for p in sorted(package.rglob('*.py'))])
    look = digest([build, scene, assets, external, samples_sha, appearance, os.environ.get('ARS_RENDER_OVRTX_GLASS')])
    return {row['id']: digest([look, row]) for row in cameras}


def publish(folder, path, summary):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        pending = Path(work) / 'segment'
        pending.mkdir()
        shutil.copyfile(path, pending / 'video.mp4')
        (pending / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        try:
            pending.rename(folder)
        except OSError:
            if not folder.is_dir():  # a concurrent publisher created the immutable directory first
                raise
