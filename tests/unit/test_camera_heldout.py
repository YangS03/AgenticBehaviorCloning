"""Source-frame reuse and visual diagnostics retain provenance without mandatory gates."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from ars.agent_workflows_verified.checks import video
from ars.agent_workflows_verified.checks.common import Missing, Unmeasured, guarded
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import dump_json


class CameraHeldOut(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory(prefix='camera-heldout-')
        self.addCleanup(box.cleanup)
        root = Path(box.name)
        source = root/'video.mp4';source.write_bytes(b'pinned source')
        manifest = root/'manifest.json'
        dump_json(manifest, {'files': [{'path': source.name, 'sha256': sha256_file(source)}]})
        scene = root/'scene.json';scene.write_text('{}')
        mask = root/'mask.png';Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(mask)
        np.savez(root/'seg.npz', seg=np.ones((8, 8), dtype=int))
        def ref(name, value=None):
            p = root/name
            if value is not None:dump_json(p, value)
            return {'path': str(p), 'sha256': sha256_file(p)}
        frames = [dict(frame=i, t_s=float(i), file=mask.name, sha256=sha256_file(mask)) for i in range(3)]
        cameras = ref('cameras.json', {'frames': [dict(frame_id=f['frame'], file=mask.name,
            width=8, height=8, intrinsic_matrix=[[4,0,4],[0,4,4],[0,0,1]],
            camera_to_world_opencv=np.eye(4).tolist(), t_s=f['t_s'], sha256=f['sha256']) for f in frames]})
        ws = SimpleNamespace(root=root, scene_json=scene, events=lambda:[{'seq':0}], config={'inputs': {
            'root':str(root), 'manifest':str(manifest), 'manifest_sha256':sha256_file(manifest)}})
        self.ctx = SimpleNamespace(ws=ws, objects=[SimpleNamespace(name='object')], th=lambda item,key: .8 if key=='iou_min' else 1.)
        self.data = dict(indexes=[ref('index.json', {'schema':'scene-recon.video.v1', 'video':{'file':source.name,
            'sha256':sha256_file(source)}, 'frames':frames})], cameras=cameras,
            frames=[dict(f, usage='held_out' if f['frame']==2 else 'fitting', visible=['object'], excluded={}) for f in frames],
            camera_evidence=dict(level='inferred', cue='shared points', source='evt-0'),
            correspondences=[dict(point='center', xyz=[0,0,1], observations=[dict(frame=i,uv=[4,4]) for i in (0,1)])],
            comparisons=[dict(frame=2, object='object', mask=dict(ref('mask.png'),level='inferred',cue='outline'),
                segmentation=ref('seg.npz'), label=1, camera_sha256=cameras['sha256'], scene_sha256=sha256_file(scene),state={})])

    def verdict(self, item):
        fn = ((lambda:video.camera_check(self.ctx,self.data,item)) if item=='CAM-01' else
              (lambda:[video._shape(self.ctx,video.visual_check(self.ctx,self.data,'VIS-01','object')[0])]) if item=='VIS-08' else
              (lambda:video.visual_check(self.ctx,self.data,item,'object')))
        return guarded(item,'scene','model',fn)[0]['verdict']

    def test_disjoint_fitting_and_heldout_can_both_pass(self):
        self.assertEqual(self.verdict('CAM-01'),'pass')
        self.assertEqual(self.verdict('VIS-08'),'pass')  # held-out silhouettes only

    def test_legacy_heldout_observation_can_be_reused(self):
        self.data['correspondences'][0]['observations'].append(dict(frame=2,uv=[4,4]))
        self.assertEqual(self.verdict('CAM-01'),'pass')
        self.assertEqual(self.verdict('VIS-08'),'pass')  # held-out silhouettes only

    def test_roles_do_not_require_every_frame_to_be_fitted(self):
        self.data['frames'][2]['usage']='fitting'
        self.assertEqual(self.verdict('CAM-01'),'pass')
        for f in self.data['frames']:f['usage']='modeling'
        self.assertEqual(self.verdict('CAM-01'),'pass')

    def test_reprojection_reported_and_heldout_camera_identity_still_checked(self):
        self.data['correspondences'][0]['observations'][1]['uv']=[0,0]
        self.assertEqual(self.verdict('CAM-01'),'pass')
        row = video.camera_check(self.ctx, self.data, 'CAM-01')[0]
        self.assertEqual((row['measure']['max_px'], row['measure']['worst_frames'][0]), (round(32**.5, 2), 1))
        self.assertIn('not judged', row['report'])
        self.data['correspondences'][0]['xyz']=[0,0,-1]  # behind the camera: invalid evidence still fails
        self.assertEqual(self.verdict('CAM-01'),'fail')
        self.data['correspondences'][0]['xyz']=[0,0,1]
        self.data['correspondences'][0]['observations'][1]['uv']=[4,4]
        path = Path(self.data['cameras']['path'])
        raw = json.loads(path.read_text());raw['frames'][2]['sha256']='0'*64
        dump_json(path,raw);self.data['cameras']['sha256']=sha256_file(path)
        self.assertEqual(self.verdict('CAM-01'),'unknown')

    def test_agent_style_estimates_without_identity_fields_are_measured(self):
        """M1-H05-one: rows with only frame_id, matrices and size; ARS takes sha256/t_s from video.json frames by
        frame_id, and CAM-01 and compare_frames [N, "estimated"] read the file with the same reader."""
        path = Path(self.data['cameras']['path'])
        raw = json.loads(path.read_text())
        raw['frames'] = [{k: v for k, v in row.items() if k not in ('sha256', 't_s', 'file')} for row in raw['frames']]
        dump_json(path, raw);self.data['cameras']['sha256'] = sha256_file(path)
        self.assertEqual(self.verdict('CAM-01'), 'pass')
        row = video.camera_check(self.ctx, self.data, 'CAM-01')[0]
        self.assertEqual((row['measure']['observations'], row['measure']['median_px']), (2, 0.))
        self.assertIn('median 0.00 px', row['report'])
        from ars.front.agent_terminal.tools.source_compare import estimated_cameras
        root = Path(self.data['cameras']['path']).parent
        (root/'evidence'/'files').mkdir(parents=True)
        (root/'evidence'/'files'/'cams.json').write_text(path.read_text())
        dump_json(root/'evidence'/'video.json', {'cameras': {'path': 'evidence/files/cams.json', 'sha256': '0'*64},
                                                'frames': self.data['frames']})
        self.assertEqual(estimated_cameras(SimpleNamespace(root=root), [0, 2])[2]['id'], 'estimated_2')
        # a stated identity that disagrees is refused by both, and the refusal shows the expected form
        raw['frames'][1]['t_s'] = 9.
        dump_json(path, raw);self.data['cameras']['sha256'] = sha256_file(path)
        (root/'evidence'/'files'/'cams.json').write_text(path.read_text())
        self.assertEqual(self.verdict('CAM-01'), 'unknown')
        from ars.front.agent_terminal.session.common import ToolError
        with self.assertRaises(ToolError) as refused:
            estimated_cameras(SimpleNamespace(root=root), [0])
        self.assertIn('frame 1 estimate: t_s differs', str(refused.exception))
        self.assertIn('Example row: {"frame_id": 0', str(refused.exception))

    def test_null_threshold_preserves_camera_measurements_and_usage(self):
        def unset(item, key):
            raise Missing(f"{item}.{key} is not set in thresholds.json")
        self.ctx.th = unset
        row = video.camera_check(self.ctx, self.data, 'CAM-01')[0]  # CAM-01 has no threshold
        self.assertEqual((row['verdict'], row['threshold'], row['reason']), ('pass', None, None))
        self.assertEqual(row['measure']['errors'], [0., 0.])
        self.assertEqual(row['measure']['used_frames'], [0, 1])
        self.assertEqual(row['measure']['frames_without_observations'], [2])
        self.assertEqual([f['frame'] for f in row['measure']['per_frame']], [0, 1])
        from ars.agent_workflows_verified.checks.common import summary
        self.assertIn('REPORT  CAM-01  scene: reprojection (reported, not judged): median 0.00 px, max 0.00 px over 2 '
                      'observations of 1 points on 2/3 selected frames', summary('video', [row], 'video.json'))
        self.data['scale'] = [dict(source=s, known_m=1., modeled_m=1.1,
            level='inferred', cue=s, uncertainty_m=.1, frames=[2]) for s in ('a', 'b')]
        row = video.camera_check(self.ctx, self.data, 'CAM-02')[0]
        self.assertEqual(row['verdict'], 'unknown')
        self.assertAlmostEqual(row['measure']['errors'][0], 10.)

        def unmeasured(item, key):
            raise Unmeasured(f"{item}.{key}: no measured value yet; reported, not judged, for this profile")
        self.ctx.th = unmeasured  # thresholds.json unmeasured: the error is reported, the sources judged
        row = video.camera_check(self.ctx, self.data, 'CAM-02')[0]
        self.assertEqual((row['verdict'], row['threshold']), ('pass', None))
        self.assertAlmostEqual(row['measure']['errors'][0], 10.)
        self.data['scale'][0]['uncertainty_m'] = -1.
        self.assertEqual(video.camera_check(self.ctx, self.data, 'CAM-02')[0]['verdict'], 'fail')

    def test_partial_visual_diagnostics_survive_null_threshold(self):
        def unset(item, key):
            raise Missing('threshold unconfigured')
        self.ctx.th = unset
        row = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
        self.assertEqual(row['verdict'], 'unknown')
        self.assertEqual(row['measure']['iou'], [1.])
        self.assertEqual([x['frame'] for x in row['measure']['missing']], [0, 1])
        self.assertEqual(row['measure']['comparisons'][0]['frame'], 2)

    def test_invalid_identity_never_becomes_an_accepted_measurement(self):
        row = dict(self.data['comparisons'][0], frame=0, scene_sha256='0'*64)
        self.data['comparisons'].insert(0, row)
        result = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
        self.assertEqual(result['verdict'], 'unknown')
        self.assertEqual(result['measure']['iou'], [1.])
        self.assertEqual(result['measure']['invalid'][0]['frame'], 0)
        self.assertIn('identity mismatch', result['measure']['invalid'][0]['reason'])

    def test_visual_review_without_legacy_group_is_not_independent(self):
        for frame in self.data['frames']: frame['usage'] = 'modeling'
        # rubric v2: VIS-02 is retired; VIS-01 reports the IoU of every selected frame, whatever its usage.
        row = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
        self.assertTrue(row['report_only'])
        self.assertEqual(row['measure']['iou'], [1.])

    def test_unselected_observation_and_empty_evidence_remain_unknown(self):
        self.data['correspondences'][0]['observations'].append(dict(frame=9, uv=[4,4]))
        self.assertEqual(self.verdict('CAM-01'), 'unknown')
        self.data['correspondences'] = []
        self.assertEqual(self.verdict('CAM-01'), 'unknown')
        self.data['comparisons'] = []
        self.assertEqual(self.verdict('VIS-01'), 'unknown')

    def test_missing_comparison_fields_preserve_later_valid_iou(self):
        for key in ('camera_sha256', 'scene_sha256', 'segmentation', 'label'):
            with self.subTest(key=key):
                row = dict(self.data['comparisons'][-1], frame=0)
                row.pop(key)
                self.data['comparisons'] = [row, self.data['comparisons'][-1]]
                result = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
                self.assertEqual(result['verdict'], 'unknown')
                self.assertEqual(result['measure']['iou'], [1.])
                self.assertTrue(any(key in x['reason'] for x in result['measure']['missing']))
        for row in ({'object': 'object'}, {'frame': 0}, None):
            with self.subTest(row=row):
                self.data['comparisons'] = [row, self.data['comparisons'][-1]]
                result = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
                self.assertEqual(result['measure']['iou'], [1.])
                self.assertEqual(result['measure']['invalid'][0]['comparison_index'], 0)

    def test_unreadable_and_missing_segmentation_array_preserve_valid_iou(self):
        path = self.ctx.ws.root / 'broken.npz'
        for broken in (True, False):
            with self.subTest(broken=broken):
                if broken: path.write_bytes(b'not an npz')
                else: np.savez(path, other=np.ones((8, 8)))
                row = dict(self.data['comparisons'][-1], frame=0,
                    segmentation={'path': str(path), 'sha256': sha256_file(path)})
                self.data['comparisons'] = [row, self.data['comparisons'][-1]]
                result = video.visual_check(self.ctx, self.data, 'VIS-01', 'object')[0]
                self.assertEqual(result['verdict'], 'unknown')
                self.assertEqual(result['measure']['iou'], [1.])
                self.assertTrue(result['measure']['invalid'] if broken else result['measure']['missing'])
