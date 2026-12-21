import copy
import unittest

from ars.base.contracts.recording.streams import streams, validate


def small_recording():
    return dict(schema='ars.recording.v2', source=dict(dataset='tiny', url='', revision='main', episode=0, license='mit'),
        robot=dict(description='two joints'), control=dict(t_s=[0., .1]),
        streams=dict(arm=dict(kind='joint_position', role='action', names=['a', 'b'], unit='rad',
                             values=[[0., 1.], [.1, 1.1]], source='action[0:2]')),
        initial=dict(arm=[0., 1.]), principal_camera='cam',
        cameras=dict(cam=dict(video='view_cam.mp4', frames=[], t_s=[])), world_frame='robot base')


class RecordingV2Tests(unittest.TestCase):
    def test_validate(self):
        recording = small_recording()
        validate(recording)
        for value, field in (([0.], 'width'), ([0., float('nan')], 'values')):
            with self.subTest(value=value):
                bad = copy.deepcopy(recording)
                bad['streams']['arm']['values'][1] = value
                with self.assertRaisesRegex(ValueError, field):validate(bad)

    def test_v1_streams(self):
        recording = dict(schema='ars.droid-recording.v1',
            actions=dict(joint_position=[[1., 2.], [3., 4.]], gripper_position=[0., 1.]),
            initial=dict(joint_positions=[.5, 1.5], gripper_position=.25))
        before = copy.deepcopy(recording)
        result = streams(recording)
        self.assertEqual(set(result), {'joint_position', 'gripper'})
        self.assertEqual(result['joint_position']['kind'], 'joint_position')
        self.assertEqual(result['joint_position']['role'], 'action')
        self.assertEqual(result['joint_position']['values'], [[1., 2.], [3., 4.]])
        self.assertEqual(result['joint_position']['initial'], [.5, 1.5])
        self.assertEqual(result['gripper']['kind'], 'gripper')
        self.assertEqual(result['gripper']['values'], [[0.], [1.]])
        self.assertEqual(result['gripper']['initial'], [.25])
        self.assertEqual(recording, before)
