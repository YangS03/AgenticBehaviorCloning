"""front/agent_terminal/tools/camera_fit (ars_camera_fit): source-frame camera poses refined from correspondences (synthetic scenes with a known camera),
the advice for sparse or planar points, held-out and leave-one-out errors, and the out file that compare_frames
[N, "estimated"] reads back; poses the points cannot determine (collinear points) are not reported as solved, and a
point on the camera plane yields no NaN."""
import json
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.front.agent_terminal.tools.camera_fit import fit, fit_frame, intrinsics_problem, project

K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
SIZE = (640, 480)


def look_at(eye, target=(0, 0, 0.25)):
    """OpenCV camera_to_world at `eye` looking at `target` (camera +X right, +Y down, +Z forward; world +Z up)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    c2w[:3, 3] = eye
    return c2w


def camera():
    return look_at([0.5, -1.4, 1.1])


def scene(n=10, planar=False, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-.4, -.4, 0], [.4, .4, .5], (n, 3))
    if planar:
        xyz[:, 2] = 0
    uv, depth = project(K, camera(), xyz)
    assert (depth > 0).all() and (uv > 0).all() and (uv < SIZE).all()
    return [f'p{i}' for i in range(n)], xyz, uv + rng.normal(0, noise, uv.shape)


def pose_error(c2w):
    angle = Rotation.from_matrix(c2w[:3, :3].T @ camera()[:3, :3]).magnitude()
    return np.degrees(angle), np.linalg.norm(c2w[:3, 3] - camera()[:3, 3])


class FitFrameTests(unittest.TestCase):
    def test_recovers_the_pose_from_any_start(self):
        """A perturbed pose, a pose pitched 40 deg away and no pose at all converge on the true camera (1 px noise)."""
        names, xyz, uv = scene()
        perturbed = camera()
        perturbed[:3, :3] = perturbed[:3, :3] @ Rotation.from_euler('xyz', [4, -3, 2], degrees=True).as_matrix()
        perturbed[:3, 3] += [.05, -.04, .03]
        pitched = camera()
        pitched[:3, :3] = pitched[:3, :3] @ Rotation.from_euler('x', -40, degrees=True).as_matrix()
        for start in (perturbed, pitched, None):
            row, c2w = fit_frame(K, start, SIZE, names, xyz, uv)
            self.assertTrue(row['solved'], row)
            degrees, metres = pose_error(c2w)
            self.assertLess(degrees, 0.5)
            self.assertLess(metres, 0.03)  # 1 px noise at about 2 m
            self.assertLess(row['after']['median_px'], 2.0)
            self.assertEqual(row['after']['behind'], 0)
            self.assertTrue(np.allclose(row['camera_to_world_opencv'], c2w, atol=1e-4))
        self.assertGreater(fit_frame(K, pitched, SIZE, names, xyz, uv)[0]['before']['median_px'], 50)

    def test_planar_points_use_the_plane_start(self):
        names, xyz, uv = scene(planar=True)
        row, c2w = fit_frame(K, None, SIZE, names, xyz, uv)
        self.assertTrue(row['solved'])
        self.assertEqual(row['start'], 'plane')
        self.assertLess(pose_error(c2w)[0], 1.0)
        self.assertTrue(any('one plane' in f for f in row['flags']), row['flags'])

    def test_held_out_points_are_not_fitted(self):
        """A held-out point with a 40 px marking error does not pull the pose; its error is reported, as are the
        leave-one-out errors of the fitted points."""
        names, xyz, uv = scene(noise=0.5)
        uv[9] += [40, 0]
        row, c2w = fit_frame(K, camera(), SIZE, names, xyz, uv, held_out={'p9'})
        self.assertEqual((row['fit_points'], row['held_out_points']), (9, 1))
        self.assertEqual([h['point'] for h in row['held_out']], ['p9'])
        self.assertAlmostEqual(row['held_out'][0]['after_px'], 40, delta=3)
        self.assertLess(pose_error(c2w)[0], 0.5)
        self.assertLess(row['leave_one_out']['median_px'], 2.0)
        self.assertEqual(row['residuals'][0]['point'], 'p9')
        self.assertTrue(row['residuals'][0]['held_out'])

    def test_sparse_points_report_errors_and_advice_without_a_fit(self):
        names, xyz, uv = scene(n=2)
        row, c2w = fit_frame(K, camera(), SIZE, names, xyz, uv)
        self.assertIsNone(c2w)
        self.assertFalse(row['solved'])
        self.assertIn('median_px', row['before'])
        self.assertTrue(row['flags'][0].startswith('no pose fit: 2 fit point(s)'), row['flags'])
        row, c2w = fit_frame(K, camera(), SIZE, *scene(n=4))
        self.assertTrue(row['solved'])
        self.assertTrue(any(f.startswith('few points (4)') for f in row['flags']), row['flags'])

    def test_clustered_points_are_flagged(self):
        names, xyz, _ = scene()
        xyz = xyz * 0.05 + [0, 0, 0.25]
        uv, _ = project(K, camera(), xyz)
        row, _ = fit_frame(K, camera(), SIZE, names, xyz, uv)
        self.assertTrue(any('cover' in f for f in row['flags']), row['flags'])

    def test_collinear_points_determine_no_pose(self):
        """Six points on one 3D line (collinear repro, 1 px noise): the camera can roll about the line, so no start is
        offered without a pose, and from a given pose the fit is not solved, has no uncertainty and writes nothing."""
        rng = np.random.default_rng(3)
        xyz = np.array([[0.1, 0.0, 0.1]]) + np.linspace(-0.4, 0.4, 6)[:, None] * np.array([[0.8, 0.5, 0.33]])
        uv, depth = project(K, camera(), xyz)
        self.assertTrue((depth > 0).all())
        uv = uv + rng.normal(0, 1, uv.shape)
        names = [f'p{i}' for i in range(6)]
        row, c2w = fit_frame(K, None, SIZE, names, xyz, uv)
        self.assertIsNone(c2w)
        self.assertFalse(row['solved'])
        self.assertIn('near one line', row['flags'][-1])
        start = camera()
        start[:3, 3] += [0.05, 0.0, 0.0]
        row, c2w = fit_frame(K, start, SIZE, names, xyz, uv)
        self.assertIsNone(c2w)
        self.assertFalse(row['solved'])
        self.assertIsNone(row['uncertainty'])
        self.assertNotIn('camera_to_world_opencv', row)
        self.assertNotIn('leave_one_out', row)
        self.assertTrue(row['flags'][0].startswith('pose not determined'), row['flags'])
        self.assertIn('one line', row['flags'][0])

    def test_a_point_on_or_behind_the_camera_plane_gives_no_nan(self):
        """A point at depth 0 or behind the camera has no pixel: it counts as behind and its error is None, and the
        result serialises without NaN."""
        names, xyz, uv = scene()
        c2w = camera()
        on_plane = c2w[:3, 3] + c2w[:3, 0] * 0.3  # depth exactly 0
        behind = c2w[:3, 3] - c2w[:3, 2] * 0.5
        xyz = np.vstack([xyz, on_plane, behind])
        uv = np.vstack([uv, [320, 240], [320, 240]])
        names = names + ['on_plane', 'behind']
        row, _ = fit_frame(K, c2w, SIZE, names, xyz, uv, held_out={'on_plane', 'behind'})
        json.dumps(row, allow_nan=False)
        self.assertEqual(row['before']['held_out_median_px'], None)
        self.assertEqual([h['before_px'] for h in row['held_out']], [None, None])
        self.assertIsNone(row['held_out'][1]['after_px'])
        self.assertEqual(row['residuals'][0]['point'], 'behind')
        self.assertIsNone(row['residuals'][0]['error_px'])
        self.assertIsNone(row['residuals'][0]['projected'])
        self.assertLess(row['after']['median_px'], 2)

    def test_projection_is_the_cam01_pinhole(self):
        from ars.agent_workflows_verified.scene_tools.lib import project as cam01_project
        _, xyz, _ = scene()
        for a, b in zip(project(K, camera(), xyz), cam01_project(K, camera(), xyz)):
            self.assertTrue(np.allclose(a, b))

    def test_intrinsics_are_checked(self):
        self.assertIsNone(intrinsics_problem({'fx': 600, 'cx': 320, 'cy': 240}))
        for bad in ({'fx': 0, 'cx': 1, 'cy': 1}, {'fx': 600, 'fy': -1, 'cx': 1, 'cy': 1},
                    {'fx': float('inf'), 'cx': 1, 'cy': 1}, {'fx': 600, 'fy': '600', 'cx': 1, 'cy': 1}, {'fx': 600, 'cx': 1}):
            self.assertIsNotNone(intrinsics_problem(bad), bad)


class FitRequestTests(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory(prefix='camera-fit-', dir=_tmp())
        self.addCleanup(box.cleanup)
        self.temp = Path(box.name)

    def request(self, **extra):
        names, xyz, uv = scene()
        wrong = camera()
        wrong[:3, 3] += [0.1, 0, 0]
        cameras = {'schema': 'kept', 'frames': [
            dict(frame_id=3, file='f3.png', width=640, height=480, t_s=0.1, intrinsic_matrix=K.tolist(),
                 camera_to_world_opencv=wrong.tolist()),
            dict(frame_id=7, file='f7.png', width=640, height=480, intrinsic_matrix=K.tolist(),
                 camera_to_world_opencv=wrong.tolist())]}
        path = self.temp / 'cams.json'
        path.write_text(json.dumps(cameras))
        corr = [dict(point=n, xyz=p.tolist(), observations=[dict(frame=3, uv=q.tolist())]) for n, p, q in zip(names, xyz, uv)]
        corr[0]['observations'].append(dict(frame=7, uv=uv[0].tolist()))
        return dict(cameras=str(path), correspondences=corr, **extra)

    def test_out_file_keeps_every_field_and_compare_frames_reads_it(self):
        out = self.temp / 'sub' / 'fitted.json'
        result = fit(self.request(out=str(out)))
        self.assertEqual(result['schema'], 'ars.camera-fit.v1')
        self.assertEqual([r['frame'] for r in result['frames']], [3, 7])
        self.assertTrue(result['frames'][0]['solved'])
        self.assertFalse(result['frames'][1]['solved'])
        self.assertEqual(result['out']['frames'], [3])
        written = json.loads(out.read_text())
        self.assertEqual(written['schema'], 'kept')
        self.assertEqual(written['frames'][0]['t_s'], 0.1)
        self.assertLess(pose_error(np.array(written['frames'][0]['camera_to_world_opencv']))[1], 0.03)
        self.assertGreater(pose_error(np.array(written['frames'][1]['camera_to_world_opencv']))[1], 0.09)
        # committed as the evidence `cameras` file, compare_frames [3, "estimated"] renders the fitted pose
        from ars.front.agent_terminal.tools.source_compare import estimated_cameras
        root = self.temp / 'scene'
        (root / 'evidence' / 'files').mkdir(parents=True)
        (root / 'evidence' / 'files' / 'cams.json').write_bytes(out.read_bytes())
        (root / 'evidence' / 'video.json').write_text(json.dumps({'cameras': {'path': 'evidence/files/cams.json'}}))
        row = estimated_cameras(types.SimpleNamespace(root=root), [3])[3]
        self.assertTrue(np.allclose(row['mount']['position'], camera()[:3, 3], atol=0.03))

    def test_given_intrinsics_and_frame_selection(self):
        result = fit(self.request(frames=[3], intrinsics={'fx': 600, 'cx': 320, 'cy': 240}))
        self.assertEqual([r['frame'] for r in result['frames']], [3])
        self.assertLess(result['frames'][0]['after']['median_px'], 2)
        with self.assertRaisesRegex(ValueError, r'no camera row for frames \[5\]'):
            fit(self.request(frames=[5]))

    def test_the_shared_estimates_reader_refuses_what_cam01_refuses(self):
        """A malformed row or a frame identity that differs from evidence/video.json refuses the file, with the expected
        form (base/contracts/render/camera_estimates.py); a row without an estimate is fitted from given intrinsics."""
        request = self.request()
        data = json.loads(Path(request['cameras']).read_text())
        data['frames'][0]['camera_to_world_opencv'] = (2 * np.eye(4)).tolist()
        Path(request['cameras']).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'not a rotation.*expected'):
            fit(request)
        request = self.request(evidence_frames=[dict(frame=3, t_s=0.5)])
        with self.assertRaisesRegex(ValueError, 'camera frame identity mismatch'):
            fit(request)
        request = self.request(frames=[3], intrinsics={'fx': 600, 'cx': 320, 'cy': 240})
        data = json.loads(Path(request['cameras']).read_text())
        data['frames'][0].update(intrinsic_matrix=None, camera_to_world_opencv=None)
        Path(request['cameras']).write_text(json.dumps(data))
        row = fit(request)['frames'][0]
        self.assertTrue(row['solved'])
        self.assertIn(row['start'], ('dlt', 'plane'))

    def test_partial_rows_unnamed_points_and_no_solved_frame(self):
        """A row with K and no pose is fitted with that K (a DLT or plane start); a malformed width refuses the file; unnamed
        points get one name each; with no frame solved, out writes nothing."""
        request = self.request(frames=[3])
        data = json.loads(Path(request['cameras']).read_text())
        data['frames'][0]['camera_to_world_opencv'] = None
        Path(request['cameras']).write_text(json.dumps(data))
        for point in request['correspondences']:
            point.pop('point')
        result = fit(request)
        row = result['frames'][0]
        self.assertTrue(row['solved'], row)
        self.assertIn(row['start'], ('dlt', 'plane'))  # no given pose
        self.assertEqual(len({r['point'] for r in row['residuals']}), 10)
        self.assertLess(pose_error(np.array(row['camera_to_world_opencv']))[1], 0.03)
        data['frames'][0]['width'] = 0
        Path(request['cameras']).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'frame 3 camera row: width and height'):
            fit(request)
        out = self.temp / 'none.json'
        result = fit(self.request(frames=[7], out=str(out)))
        self.assertFalse(result['frames'][0]['solved'])
        self.assertIsNone(result['out'])
        self.assertFalse(out.exists())


def _tmp():
    import os
    root = os.environ.get('ARS_TEST_TMP')
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
    return root


if __name__ == '__main__':
    unittest.main()
