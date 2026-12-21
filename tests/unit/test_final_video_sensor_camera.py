"""The final video's camera sizes (scene_tools.final_video.scene_cameras): a camera mounted on a robot sensor has no
size in its rig row; the injected scene loader resolves it from the sensor spec as the runtime does. No GPU."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.agent_workflows_verified.driver import run_profile
from ars.agent_workflows_verified.scene_tools import final_video
from ars.base.contracts.render.camera import CameraRig
from ars.base.records.samples import write_samples

SPEC = dict(streams={'color': dict(kind='rgb', projection='pinhole', site='lens', fov_deg={'value': [90, 90]},
                                   modes=[dict(width=64, height=48)])})
WORLD = dict(id='overview', model='pinhole', width=32, height=18, intrinsics=dict(fx=20, fy=20, cx=16, cy=9),
             mount=dict(kind='world', position=[0, 0, 1], quaternion=[0, 0, 0, 1]))
SENSOR = dict(id='wrist', mount=dict(kind='sensor', instance='arm', sensor='head', stream='color'))


class SensorCameraSizes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.root = Path(self.tmp.name)
        pack = self.root / 'pack'
        pack.mkdir()
        (pack / 'semantics.json').write_text(json.dumps({'embedded_sensors': {'head': SPEC}}))
        digest = hashlib.sha256((pack / 'semantics.json').read_bytes()).hexdigest()
        (pack / 'manifest.json').write_text(json.dumps(dict(semantics='semantics.json', semantics_sha256=digest)))
        robot = SimpleNamespace(name='arm', pack=pack / 'manifest.json', attachments=[])
        self.scene = dict(camera_rig=dict(schema='ars.camera-rig.v1', cameras=[WORLD, SENSOR]))
        self.scene_json = self.root / 'scene.json'
        self.scene_json.write_text(json.dumps(self.scene))

        def load_project(path):  # the runtime's resolution (SensorCamera.resolve); only the robot pack is a fixture
            rig = json.loads(Path(path).read_text())['camera_rig']
            return SimpleNamespace(camera_rig=CameraRig.from_dict(rig, [robot])), {}
        self.load_project = load_project

    def tearDown(self):
        self.tmp.cleanup()

    def test_sensor_camera_size_from_sensor_spec(self):
        self.assertEqual(final_video.scene_cameras(self.scene, self.load_project, self.scene_json),
                         [('overview', 32, 18), ('wrist', 64, 48)])
        self.assertEqual(final_video.full_video_cameras(self.scene, self.root, self.load_project),
                         [('overview', 32, 18), ('wrist', 64, 48)])
        # without the loader (a check run) the sensor camera's size is unknown, never a KeyError
        self.assertEqual(final_video.scene_cameras(self.scene), [('overview', 32, 18), ('wrist', None, None)])

    def render(self, **options):
        seen = {}

        def render_recording(samples, paths, *, heights, speed, **_):
            seen.update(heights, speed=speed, names=sorted(path.name for path in paths.values()))
            summaries = {}
            for camera, path in paths.items():
                path.write_bytes(b'mp4')
                summary = dict(size=[640, heights[camera]], frames=1, video_sha256='0' * 64, status='PASS',
                               render_fps=1., options=dict(spp=32, denoise=True), samples_sha256='1' * 64, duration_s=1.)
                Path(str(path) + '.json').write_text(json.dumps(summary))
                summaries[camera] = summary
            return summaries
        out = self.root / f'out-{len(list(self.root.glob("out-*")))}'
        write_samples(self.root / 'samples.npz', [dict(time_s=t, generation=0) for t in (0., 1., self.duration)])
        record = final_video.render(self.scene_json, self.root / 'samples.npz', out, render_recording=render_recording,
                           video_writer=None, tile=False, **options)
        self.assertEqual((record['speed'], record['trial_duration_s']), (seen['speed'], self.duration))
        return seen

    duration = 2.

    def test_render_fits_each_camera_with_its_own_size(self):
        real = dict(overview=360, wrist=480, speed=1., names=['overview_x1.mp4', 'wrist_x1.mp4'])
        self.assertEqual(self.render(load_project=self.load_project), real)
        with patch('sys.stderr') as stderr:  # unresolved: the box size, with a warning
            self.assertEqual(self.render(), real)
        self.assertIn('camera wrist has no resolved size', ''.join(str(c) for c in stderr.write.call_args_list))
        self.duration = 633.  # past max_video_s: a time-lapse, its speed in every file name
        self.assertEqual(self.render(load_project=self.load_project),
                         dict(real, speed=5.3, names=['overview_x5.3.mp4', 'wrist_x5.3.mp4']))

    def test_designated_overview_matches_renamed_camera_size(self):
        from ars.base.contracts.render.camera import final_camera_size
        self.assertEqual(final_camera_size('overview', 800, 800), [480, 480])
        self.assertEqual(final_camera_size('overview', 800, 800), final_camera_size('stove', 800, 800))

    def test_missing_video(self):
        self.assertIn('unreadable', final_video.missing_video(self.root))
        (self.root / final_video.DIR).mkdir(parents=True)
        (self.root / final_video.RECORD).write_text(json.dumps(dict(videos=[dict(video='wrist.mp4')])))
        self.assertIn("videos missing: ['wrist.mp4']", final_video.missing_video(self.root))
        (self.root / final_video.DIR / 'wrist.mp4').write_bytes(b'mp4')
        self.assertIsNone(final_video.missing_video(self.root))


class CloneLineEndings(unittest.TestCase):
    def test_manifest_bytes_survive_a_system_autocrlf(self):
        """render-final's own clone of the scene repository keeps the committed bytes (pack_sha256) when the host's
        Git config converts line endings (Git for Windows: system core.autocrlf=true)."""
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            root = Path(folder)
            config = root / 'gitconfig'
            config.write_text('[core]\n\tautocrlf = true\n')
            repo = root / 'scene'
            (repo / 'pack').mkdir(parents=True)
            manifest = b'{\n "schema": "pack"\n}\n'
            (repo / 'pack' / 'manifest.json').write_bytes(manifest)
            (repo / 'scene.json').write_text(json.dumps(dict(camera_rig=dict(schema='ars.camera-rig.v1', cameras=[WORLD]))))
            git = ['git', '-c', 'core.autocrlf=false', '-c', 'user.name=t', '-c', 'user.email=t@t', '-C', str(repo)]
            for args in (['init', '-q'], ['add', '-A'], ['commit', '-q', '-m', 'scene']):
                subprocess.run(git + args, check=True, capture_output=True)
            write_samples(root / "samples.npz", [dict(time_s=0., generation=0), dict(time_s=1., generation=0)])
            seen = {}

            def render_recording(samples, paths, *, scene, heights, **_):
                seen['manifest'] = (Path(scene).parent / 'pack' / 'manifest.json').read_bytes()
                for camera, path in paths.items():
                    path.write_bytes(b'mp4')
                    Path(str(path) + '.json').write_text(json.dumps(dict(
                        size=[640, heights[camera]], frames=1, video_sha256='0' * 64, status='PASS', render_fps=1.,
                        options={}, samples_sha256='1' * 64, duration_s=1.)))
                return {camera: json.loads(Path(str(path) + '.json').read_text()) for camera, path in paths.items()}
            with patch.dict(os.environ, GIT_CONFIG_SYSTEM=str(config), GIT_CONFIG_GLOBAL=str(config)), \
                    redirect_stdout(io.StringIO()):
                plain = root / 'plain'  # the host config does convert: a clone without the override gets CRLF
                subprocess.run(['git', 'clone', '-q', str(repo), str(plain)], check=True, capture_output=True)
                self.assertEqual((plain / 'pack' / 'manifest.json').read_bytes(), manifest.replace(b'\n', b'\r\n'))
                final_video.main([str(repo), '--samples', str(root / 'samples.npz'), '--out', str(root / 'out'),
                                  '--samples-sha256', final_video._sha256(root / 'samples.npz'), '--no-tile'], render_recording=render_recording, video_writer=None)
            self.assertEqual(seen['manifest'], manifest)


class RenderFailureReason(unittest.TestCase):
    def test_last_error_line_of_the_command_log(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            log = Path(folder) / 'commands.log'
            self.assertEqual(run_profile.last_error(log), 'no error line')
            log.write_text("== start\nTraceback (most recent call last):\n  File \"x\", line 50\nKeyError: 'width'\n"
                           "== end: exit 1\n")
            self.assertEqual(run_profile.last_error(log), "KeyError: 'width'")
            with log.open('a') as stream:
                stream.write('{"status": "FAIL", "error": "SceneRepoError: git rev-list failed: fatal: ambiguous\\nUse"}\n'
                             '== end: exit 2\n')
            self.assertEqual(run_profile.last_error(log), 'SceneRepoError: git rev-list failed: fatal: ambiguous Use')


if __name__ == '__main__':
    unittest.main()
