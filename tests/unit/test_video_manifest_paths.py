"""Video indexes resolve manifest paths against their declared base, within inputs."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.agent_workflows_verified.checks.video import frame_index
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import dump_json


class VideoManifestPaths(unittest.TestCase):
    def fixture(self, *, external_manifest=True, absolute=False):
        box = tempfile.TemporaryDirectory(prefix='video-manifest-')
        self.addCleanup(box.cleanup)
        root = Path(box.name)
        inputs = root/'inputs'
        workspace = root/'workspace'
        inputs.mkdir();workspace.mkdir()
        source = inputs/'video.mp4'
        source.write_bytes(b'pinned video')
        manifest = (workspace if external_manifest else inputs)/'manifest.json'
        source_path = str(source) if absolute else os.path.relpath(source, manifest.parent)
        dump_json(manifest, dict(files=[dict(path=source_path, sha256=sha256_file(source))]))
        frame = workspace/'frame.png'
        frame.write_bytes(b'pinned frame')
        row = dict(frame=0, t_s=0., sha256=sha256_file(frame), file=frame.name)
        index = workspace/'index.json'
        dump_json(index, dict(schema='scene-recon.video.v1', video=dict(file=source.name,
            sha256=sha256_file(source)), frames=[row]))
        ctx = SimpleNamespace(ws=SimpleNamespace(root=workspace, config=dict(inputs=dict(root=str(inputs),
            manifest=str(manifest), manifest_sha256=sha256_file(manifest)))))
        data = dict(indexes=[dict(path=str(index), sha256=sha256_file(index))], frames=[row])
        return ctx, data, source, manifest, index

    def test_manifest_and_inputs_bases_resolve_same_video(self):
        for external, absolute in [(False, False), (True, False), (True, True)]:
            with self.subTest(external=external, absolute=absolute):
                ctx, data, *_ = self.fixture(external_manifest=external, absolute=absolute)
                self.assertEqual(len(frame_index(ctx, data)), 1)

    def test_same_basename_outside_inputs_is_not_the_declared_video(self):
        ctx, data, source, manifest, index = self.fixture()
        outside = manifest.parent/source.name
        outside.write_bytes(source.read_bytes())
        dump_json(manifest, dict(files=[dict(path=outside.name, sha256=sha256_file(outside))]))
        ctx.ws.config['inputs']['manifest_sha256'] = sha256_file(manifest)
        with self.assertRaisesRegex(ValueError, 'is not an input video'):
            frame_index(ctx, data)
        raw = json.loads(index.read_text())
        raw['video']['file'] = str(outside)
        dump_json(index, raw);data['indexes'][0]['sha256'] = sha256_file(index)
        with self.assertRaisesRegex(ValueError, 'is not an input video'):
            frame_index(ctx, data)

    def test_hashes_and_missing_source_still_refuse(self):
        for broken in ('manifest', 'video', 'frame', 'missing'):
            with self.subTest(broken=broken):
                ctx, data, source, manifest, _ = self.fixture()
                if broken == 'manifest':manifest.write_bytes(manifest.read_bytes()+b' ')
                elif broken == 'video':source.write_bytes(b'changed video')
                elif broken == 'frame':(manifest.parent/'frame.png').write_bytes(b'changed frame')
                else:source.rename(source.with_suffix('.missing'))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    frame_index(ctx, data)

    def test_symlink_into_inputs_cannot_resolve_outside(self):
        ctx, data, source, manifest, _ = self.fixture()
        outside = manifest.parent/'outside.mp4'
        source.rename(outside)
        try:source.symlink_to(outside)
        except OSError as exc:
            if os.name == 'nt' and exc.winerror == 1314:self.skipTest('symlink privilege unavailable: '+str(exc))
            raise
        with self.assertRaisesRegex(ValueError, 'is not an input video'):
            frame_index(ctx, data)

    def test_videos_folder_layout_resolves_and_a_renamed_index_says_which_file(self):
        ctx, data, source, manifest, index = self.fixture(external_manifest=False)
        (source.parent/'videos').mkdir()
        moved = source.rename(source.parent/'videos'/'ego.mp4')
        dump_json(manifest, dict(files=[dict(path='videos/ego.mp4', sha256=sha256_file(moved))]))
        ctx.ws.config['inputs']['manifest_sha256'] = sha256_file(manifest)
        for name, ok in (('videos/ego.mp4', True), ('ego.mp4', False)):
            with self.subTest(file=name):
                raw = json.loads(index.read_text())
                raw['video']['file'] = name
                dump_json(index, raw);data['indexes'][0]['sha256'] = sha256_file(index)
                if ok:
                    self.assertEqual(len(frame_index(ctx, data)), 1)
                    continue
                with self.assertRaisesRegex(ValueError, r"video.file 'ego.mp4' is not an input video \(videos/ego.mp4\)"):
                    frame_index(ctx, data)
