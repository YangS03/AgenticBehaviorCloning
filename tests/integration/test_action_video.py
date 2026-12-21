"""Action file -> video end to end (ars video --actions): run a command script with recorded samples, render with Nyx."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu')


@unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda'),
                     'Nyx SDK and a CUDA device required')
class ActionVideo(unittest.TestCase):
    def test_cli_renders_a_command_script_and_its_run_renders_again(self):
        import av
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        out = root / 'drop.mp4'
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text(encoding='utf-8'))
        s = math.sqrt(.5)  # a designated camera close to the boxes (test_recording_video): optical +z along world +y
        scene['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='front', model='pinhole', width=160, height=120, intrinsics=dict(fx=150., fy=150., cx=79.5, cy=59.5),
            mount=dict(kind='world', position=[.35, -3., .8], quaternion=[-s, 0., 0., s]))])
        (root / 'scene.json').write_text(json.dumps(scene), encoding='utf-8')
        env = dict(os.environ, ARS_DATA_ROOT=str(root / 'data'), ARS_CACHE_ROOT=str(root / 'cache'))
        args = [sys.executable, '-m', 'ars', 'video', '--scene', str(root / 'scene.json'), '--camera', 'front',
                '--actions', str(REPO / 'tests/fixtures/commands.json'), '--out', str(out), '--device', DEVICE,
                '--candidate', '0' * 40, '--fps', '10', '--width', '160', '--height', '120', '--eager']
        done = subprocess.run(args, capture_output=True, text=True, env=env, cwd=REPO, timeout=3600)
        result = json.loads(done.stdout[done.stdout.index('{'):]) if '{' in done.stdout else {}
        self.assertEqual(done.returncode, 0, (result.get('problems'), done.stderr[-2000:]))
        self.assertEqual((result['status'], result['renderer'], result['actions']['status'], result['actions']['samples']),
                         ('PASS', 'nyx_fast', 'COMPLETE', 101))
        with av.open(str(out)) as container:
            frames = [f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
        self.assertEqual(len(frames), result['frames'])
        self.assertGreater(abs(frames[0][40:].astype(int) - frames[len(frames) // 3][40:].astype(int)).mean(), 1.)
        # The run directory is an ordinary recording: ars video renders it again (scene from the -scene.json link).
        from ars.app.runtime.media.recording import render_recording
        again = render_recording(result['actions']['artifact_path'], root / 'again.mp4', renderer='nyx_fast', fps=10, cameras=['front'],
                                 size=(160, 120), device=DEVICE, cache=root / 'cache', video=False, stills=[.5])
        self.assertEqual((again['status'], again['provenance']['used']), ('PASS', 'definition'))


if __name__ == '__main__':
    unittest.main()
