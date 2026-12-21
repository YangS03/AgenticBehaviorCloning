"""ars_frames on a scripted frame description: the tree, a subtree, A in B against an independent matrix composition,
tier filtering and the tool-list byte budget. The real worker read is tests/integration/test_agent_frames_scene.py."""
import json
import math
import unittest

import numpy as np

from ars.agent_workflows_verified.blocks import measure
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools
from ars.base.contracts.world_frame import rpy_from_quat
from ars.world.render.cameras import xform_from_matrix

S = math.sqrt(.5)
TOOL_CAP = 700  # bytes of one tool entry (name, description, inputSchema; compact UTF-8 JSON), tool-schema budget


def pose_matrix(pose):
    x, y, z, w = pose[3:]
    m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    m[:3, 3] = pose[:3]
    return m


def quat(axis, angle):
    s = math.sin(angle / 2)
    return [axis[0]*s, axis[1]*s, axis[2]*s, math.cos(angle / 2)]


MOUNT = [0., 1., 0., 0., 0., S, S]  # the arm stands at y = 1, turned 90 deg about z
BODY_Q = [[1., 0., 0., 0., 0., 0., 1.],                          # 0 cab/base
          [1.5, 0., .2, *quat([0, 0, 1], .4)],                    # 1 cab/door (hinge)
          [0., 1., .3, *quat([0, 0, 1], math.pi / 2 + .3)],       # 2 arm/link1 (hinge about z)
          [-.2, 1.1, .5, *quat([.6, 0, .8], .7)],                 # 3 arm/hand (fixed to link1)
          [.4, .2, .1, *quat([1, 0, 0], .2)]]                     # 4 crate (free)
DESCRIPTION = dict(
    schema='ars.frames.v1', units={'length': 'm', 'quaternion': 'xyzw'}, unavailable=[],
    bodies=[dict(label='cab/cab/worldbody/base', parent=-1, joint=dict(label='cab/root', type='free')),
            dict(label='cab/cab/worldbody/base/door', parent=0, joint=dict(label='cab/cab/worldbody/base/door/hinge', type='revolute')),
            dict(label='arm/m/worldbody/link1', parent=-1, joint=dict(label='arm/m/worldbody/link1/j1', type='revolute')),
            dict(label='arm/m/worldbody/link1/hand', parent=2, joint=dict(label='arm/weld', type='fixed')),
            dict(label='crate', parent=-1, joint=dict(label='crate_free_joint', type='free'))],
    robots=[dict(instance='arm', base_body=None, mount_pose=MOUNT)],
    attached=[dict(kind='tcp', label='arm/m/worldbody/link1/hand/tcp', body=3, local=[0., 0., .1, 0., 0., 0., 1.], tcp=['default']),
              dict(kind='site', label='cab/cab/worldbody/base/door/handle', body=1, local=[.4, -.05, 0., 0., 0., 0., 1.]),
              dict(kind='camera', label='wrist', body=3, local=[.02, 0., .05, 1., 0., 0., 0.]),
              dict(kind='camera', label='fixed', body=-1, local=[-1., 0., 2., *quat([0, 1, 0], 2.)]),
              dict(kind='static', label='table', body=-1, local=[2., 0., 0., 0., 0., 0., 1.], reference=[2., 0., 0., 0., 0., 0., 1.])],
    reference_body_q=[[1., 0., 0., 0., 0., 0., 1.], [1.5, 0., 0., 0., 0., 0., 1.], [0., 1., .3, 0., 0., S, S],
                      [0., 1., .5, 0., 0., S, S], [.4, .2, .05, 0., 0., 0., 1.]])
GEOM = dict(kind='geom', label='crate', body=4, local=[0., 0., 0., 0., 0., 0., 1.], type='box')


class Bridge:
    def __init__(self):
        self.reads = []

    async def frames(self, geoms=False):
        self.reads.append(geoms)
        return dict(DESCRIPTION, attached=DESCRIPTION['attached'] + ([GEOM] if geoms else []))

    async def state(self):
        return dict(generation=0, step=12, time_s=.12, body_q=BODY_Q, static_poses={'table': [2.5, 0., 0., 0., 0., 0., 1.]})


def tools():
    async def ask(*_):
        return True
    return ArsTools(Bridge(), ask)


def entry_bytes(entry):
    return len(json.dumps({k: entry[k] for k in ('name', 'description', 'inputSchema')}, ensure_ascii=False,
                          separators=(',', ':')).encode('utf-8'))


class FrameToolTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, arguments=None, access=tags.FULL):
        text, failed = await tools().call('ars_frames', arguments or {}, access)
        self.assertFalse(failed, text)
        return json.loads(text)

    async def test_tree_has_every_frame_with_its_parent_kind_and_joint(self):
        result = await self.call()
        rows = {line.split()[0]: line for line in result['tree']}
        self.assertEqual(set(rows), {'world', 'arm', 'arm/link1', 'arm/hand', 'arm/tcp', 'wrist', 'cab/base', 'cab/door',
                                     'cab/handle', 'crate', 'fixed', 'table'})
        self.assertEqual(result['count'], 12)
        self.assertEqual(result['tree'][0], 'world')
        self.assertEqual(rows['arm'], '  arm robot <world p=0,1,0 q=0,0,0.7071,0.7071')
        self.assertTrue(rows['arm/link1'].startswith('    arm/link1 link <arm p='), rows['arm/link1'])
        self.assertTrue(rows['arm/link1'].endswith(' j=j1:revolute'))
        self.assertNotIn(' j=', rows['arm/hand'])  # fixed joints are not listed
        self.assertTrue(rows['arm/tcp'].startswith('        arm/tcp tcp(default) <arm/hand p=0,0,0.1 q=0,0,0,1'))
        self.assertTrue(rows['cab/door'].startswith('    cab/door body <cab/base'))
        self.assertTrue(rows['crate'].endswith(' j=free'))
        self.assertTrue(rows['table'].startswith('  table static <world p=2.5,0,0'))  # the published static pose
        self.assertTrue(rows['wrist'].startswith('        wrist camera <arm/hand p=0.02,0,0.05 q=1,0,0,0'))
        self.assertEqual((result['state'], result['step'], result['units']['quaternion']), ('live', 12, 'xyzw'))
        self.assertEqual(tags.untagged(result, TOOLS['ars_frames'].fields), [])

    async def test_pose_of_a_in_b_matches_the_matrix_composition(self):
        world = {'arm/hand': pose_matrix(BODY_Q[3]), 'cab/door': pose_matrix(BODY_Q[1]), 'arm': pose_matrix(MOUNT),
                 'crate': pose_matrix(BODY_Q[4])}
        world['arm/tcp'] = world['arm/hand'] @ pose_matrix([0, 0, .1, 0, 0, 0, 1])
        world['wrist'] = world['arm/hand'] @ pose_matrix([.02, 0, .05, 1, 0, 0, 0])
        world['cab/handle'] = world['cab/door'] @ pose_matrix([.4, -.05, 0, 0, 0, 0, 1])
        world['world'] = np.eye(4)
        for a, b, path in [('arm/tcp', 'arm', ['arm/tcp', 'arm/hand', 'arm/link1', 'arm']),
                           ('cab/handle', 'wrist', ['cab/handle', 'cab/door', 'cab/base', 'world', 'arm', 'arm/link1', 'arm/hand', 'wrist']),
                           ('crate', 'world', ['crate', 'world']), ('arm/tcp', 'arm/tcp', ['arm/tcp'])]:
            with self.subTest(a=a, b=b):
                result = await self.call({'a': a, 'b': b})
                expected = np.linalg.inv(world[b]) @ world[a]
                want = xform_from_matrix(expected)
                quaternion = np.array(result['pose']['quaternion']) * np.sign(np.dot(result['pose']['quaternion'], want[3:]))
                np.testing.assert_allclose(result['pose']['position'], want[:3], atol=1e-6)
                np.testing.assert_allclose(quaternion, want[3:], atol=1e-6)
                self.assertAlmostEqual(result['pose']['distance'], float(np.linalg.norm(expected[:3, 3])), places=6)
                self.assertEqual(result['path'], path)
                self.assertEqual(tags.untagged(result, TOOLS['ars_frames'].fields), [])
        result = await self.call({'a': 'arm/m/worldbody/link1/hand/tcp'})  # the full model label, b defaults to world
        self.assertEqual((result['a'], result['b']), ('arm/tcp', 'world'))

    def test_rpy_is_extrinsic_xyz(self):
        roll, pitch, yaw = .3, -.4, 1.2
        rotation = pose_matrix([0, 0, 0, *quat([0, 0, 1], yaw)]) @ pose_matrix([0, 0, 0, *quat([0, 1, 0], pitch)]) \
            @ pose_matrix([0, 0, 0, *quat([1, 0, 0], roll)])
        np.testing.assert_allclose(rpy_from_quat(list(xform_from_matrix(rotation)[3:])), [roll, pitch, yaw], atol=1e-9)

    async def test_subtree_depth_reference_state_and_geoms(self):
        result = await self.call({'under': 'arm', 'depth': 1})
        self.assertEqual([line.split()[0] for line in result['tree']], ['arm', 'arm/link1'])
        self.assertEqual(result['tree'][0].split()[:3], ['arm', 'robot', '<world'])
        result = await self.call({'under': 'arm/link1', 'depth': 0})
        self.assertEqual(len(result['tree']), 1)
        reference = await self.call({'a': 'crate', 'state': 'reference'})
        self.assertEqual(reference['pose']['position'], [.4, .2, .05])
        self.assertNotIn('step', reference)
        self.assertEqual((await self.call({'a': 'table', 'state': 'reference'}))['pose']['position'], [2., 0., 0.])
        tool = tools()
        text, failed = await tool.call('ars_frames', {'under': 'crate', 'geoms': True})
        self.assertFalse(failed, text)
        self.assertEqual(json.loads(text)['tree'], ['crate body <world p=0.4,0.2,0.1 q=0.0998,0,0,0.995 j=free',
                                                    '  crate#geom geom(box) <crate p=0,0,0 q=0,0,0,1'])
        self.assertEqual(tool.bridge.reads, [True])

    async def test_errors_name_the_frames(self):
        text, failed = await tools().call('ars_frames', {'a': 'hand'})
        self.assertTrue(failed)
        self.assertIn("unknown frame 'hand'", text)
        self.assertIn('arm/hand', text)
        for arguments in ({'b': 'arm'}, {'a': 'arm', 'under': 'arm'}):
            text, failed = await tools().call('ars_frames', arguments)
            self.assertTrue(failed, arguments)

    async def test_tiers_build_and_teacher_only(self):
        student = tags.access(3, 'student')
        self.assertNotIn('ars_frames', {t['name'] for t in ArsTools.catalogue(student)})
        text, failed = await tools().call('ars_frames', {}, student)
        self.assertTrue(failed)
        self.assertIn('not available', text)
        self.assertNotIn('arm', text)
        # Tier 3 tags see none of the tree or the pose even if a result reached them.
        full = await self.call({'a': 'crate'})
        kept = tags.filtered(full, TOOLS['ars_frames'].fields, tags.TIER_TAGS[3])
        self.assertNotIn('pose', kept)
        self.assertNotIn('path', kept)
        teacher = tags.access(2, 'teacher')
        self.assertIn('ars_frames', {t['name'] for t in ArsTools.catalogue(teacher)})
        self.assertEqual(await self.call({'a': 'crate'}, teacher), full)

    def test_tool_entry_size(self):
        for access in (tags.FULL, tags.access(2, 'teacher')):
            entry = next(t for t in ArsTools.catalogue(access) if t['name'] == 'ars_frames')
            row = measure('ars_frames', entry_bytes(entry), TOOL_CAP)
            self.assertEqual(row['overrun'], max(0, entry_bytes(entry) - TOOL_CAP))


if __name__ == '__main__':
    unittest.main()
