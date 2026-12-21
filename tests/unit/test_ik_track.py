"""Target composition and fixed-frame calibration on a two-link kinematic model."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.world_frame import compose_pose
from ars.world.robots.ik import create_backend
from ars.world.robots.ik.problem import IkProblem
from ars.world.robots.ik.track import compose_delta, fit_transform, pose, track_stream, IDENTITY
from ars.world.robots.bindings import replay_defaults


class IkTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix='ik-track-', dir=os.environ.get('ARS_TEST_TMP')))
        xml = cls.root/'two-link.xml'
        xml.write_text('''<mujoco><compiler angle="radian"/><worldbody>
          <body><joint name="a" axis="0 0 1" range="-3 3"/>
            <geom type="capsule" fromto="0 0 0 1 0 0" size=".02" contype="0" conaffinity="0"/>
            <body pos="1 0 0"><joint name="b" axis="0 0 1" range="-3 3"/>
              <geom type="capsule" fromto="0 0 0 1 0 0" size=".02" contype="0" conaffinity="0"/>
              <site name="tip" pos="1 0 0"/></body></body></worldbody>
          <actuator><position name="a" joint="a" kp="10"/><position name="b" joint="b" kp="10"/></actuator>
          <keyframe><key name="home" qpos=".3 .7"/></keyframe></mujoco>''')
        binding = SimpleNamespace(kinematic_xml=str(xml), ranges={'a':[-3,3], 'b':[-3,3]},
            semantics={'home':'home'}, coordinates={}, mount_pose=IDENTITY)
        cls.problem = IkProblem.from_binding(binding, dict(site='tip', joints=['a','b'],actuators=['a','b']))
        cls.backend = create_backend('local_lm', cls.problem)

    def fk(self, q):
        p, r = self.backend.kin.pose(q)
        return [*p,*r[1:],r[0]]

    def test_track_ready_menagerie_pack(self):
        from ars.world.robots.library.catalog import library_pack
        from ars.world.robots.ik.track import track_file
        pack = library_pack('franka-panda')
        actuators = json.loads((pack / 'semantics.json').read_bytes())['channels']['arm']['actuators']
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            recording, bindings, out = (folder / name for name in ('recording.json', 'bindings.json', 'out.json'))
            recording.write_text(json.dumps(dict(schema='ars.recording.v2', initial={}, world_frame='base',
                robot=dict(description='Panda'), control=dict(t_s=[0]), principal_camera='cam',
                cameras=dict(cam=dict(video='', frames=[], t_s=[])),
                source=dict(dataset='test', url='', revision=1, episode=0, license='test'),
                streams=dict(ee=dict(kind='ee_delta', role='action', frame='base', rotation='axis_angle',
                    unit='m, rad', names=['x','y','z','rx','ry','rz'], source='test', values=[[0]*6])))))
            bindings.write_text(json.dumps(dict(test=dict(bindings=[dict(stream='ee', actuators=actuators,
                ik=dict(tcp='default', source='home', tcp_from_ee=IDENTITY, base_from_frame=IDENTITY))]))))
            report = track_file(pack / 'manifest.json', recording, bindings, 'test', out)
            self.assertEqual(report['tracking']['ee']['status'], 'PASS')
            self.assertEqual(len(json.loads(out.read_bytes())['streams']['ee_ik']['values'][0]), len(actuators))

    def test_delta_composition(self):
        previous = self.fk([.3,.7])
        translation, angles = [.02,-.03,.01], [.1,-.2,.3]
        rx, ry, rz = [Rotation.from_rotvec(np.eye(3)[i]*a) for i,a in enumerate(angles)]
        expected = rz * ry * rx
        delta_rpy = pose([*translation,*angles], 'rpy')
        delta_axis = pose([*translation,*expected.as_rotvec()], 'axis_angle')
        delta_quat = pose([*translation,*expected.as_quat()], 'quat_xyzw')
        for frame in ('base','tcp'):
            result = compose_delta(previous, delta_rpy, frame)
            np.testing.assert_allclose(result, compose_delta(previous, delta_axis, frame), atol=1e-12)
            np.testing.assert_allclose(result, compose_delta(previous, delta_quat, frame), atol=1e-12)
            r0 = Rotation.from_quat(previous[3:])
            p = np.array(previous[:3]) + (translation if frame == 'base' else r0.apply(translation))
            r = expected*r0 if frame == 'base' else r0*expected
            np.testing.assert_allclose(result[:3],p,atol=1e-12)
            self.assertLess((Rotation.from_quat(result[3:]).inv()*r).magnitude(),1e-12)
        # Same rotation-vector components do not mean Euler angles.
        self.assertGreater((Rotation.from_quat(delta_rpy[3:]).inv()*Rotation.from_rotvec(angles)).magnitude(), .01)

    def test_fit_synthetic_fk(self):
        points = [self.fk([a,b]) for a,b in [(.1,.4),(.5,-.2),(-.6,1.),(.9,.6),(-.2,-.5)]]
        transform = pose([.12,-.31,.22,.3,-.2,.7], 'rpy')
        fitted = fit_transform(points,[compose_pose(transform,p) for p in points])
        np.testing.assert_allclose(fitted['transform'][:3],transform[:3],atol=1e-10)
        self.assertLess(fitted['position_rms_m'],1e-10)
        self.assertLess(fitted['orientation_rms_rad'],1e-10)

    def test_tracker_previous_target_and_gate(self):
        start = self.fk(self.problem.home)
        targets = [self.fk([.3+.01*i,.7-.005*i]) for i in range(1,5)]
        deltas=[]
        previous=start
        for target in targets:
            dq = Rotation.from_quat(target[3:])*Rotation.from_quat(previous[3:]).inv()
            deltas.append([*(np.array(target[:3])-previous[:3]),*dq.as_rotvec()])
            previous=target
        recording = dict(initial={'ee_state':start},streams={
            'ee':dict(kind='ee_delta',role='action',frame='base',rotation='axis_angle',unit='m, rad',values=deltas),
            'ee_state':dict(kind='ee_pose',role='state',frame='base',rotation='quat_xyzw',unit='m',values=[start]*4)})
        binding=dict(stream='ee',actuators=['a','b'],ik=dict(tcp='default',tcp_from_ee=IDENTITY,
                     base_from_frame=IDENTITY,source='two-link FK', max_joint_delta={'a':.02,'b':.02}))
        outputs, report = track_stream(recording,binding,self.problem,'local_lm','toy-sha')
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['within_tolerance_fraction'],1.)
        np.testing.assert_allclose(report['targets_in_base'],targets,atol=1e-12)
        self.assertLessEqual(np.max(np.abs([r['joint_delta'] for r in report['residuals']])),.02+1e-12)
        recording['streams']['ee']['values'][1][0] = 5.
        _, report = track_stream(recording,binding,self.problem,'local_lm','toy-sha')
        self.assertEqual(report['status'],'FAIL')
        self.assertEqual(report['consecutive_failure_at'],[2])
        self.assertEqual(report['within_tolerance_fraction'],.25)

    def test_measured_gripper_initial_at_hard_stop(self):
        path=self.root/'replay_bindings.json'
        path.write_text(json.dumps({'toy':dict(bindings=[dict(instance=0,stream='gripper',actuators=['g'],map=[[0,.015],[1,.037]])])}))
        robot=dict(scene=dict(name='arm',pack=str(self.root/'manifest.json')),channels={
            'gripper':dict(kind='gripper',actuators=['g'],servo_joints=['finger'],ranges={'g':[.015,.037]})})
        recording=dict(schema='ars.recording.v2',source=dict(dataset='toy'),initial={'gripper':[1.000153]},
            streams={'gripper':dict(kind='gripper',role='action',names=['g'],values=[[1.]])})
        replay_defaults(dict(robots=[robot]),recording)
        self.assertEqual(robot['scene']['initial_joints']['finger'],.037)
        self.assertEqual(recording['initial']['gripper'],[1.000153])
        self.assertLess(abs(.037-(.015+1.000153*.022)),1e-5)


if __name__ == '__main__':unittest.main()
