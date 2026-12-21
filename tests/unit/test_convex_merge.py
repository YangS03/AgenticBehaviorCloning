"""Merging CoACD pieces of a thin convex region (ars.world.assets.collision.convex.merge) so a ball cannot fall through the inner face.

Drops use MuJoCo's own contact defaults (softer than what the ARS runtime writes): they press an 8 mm ball more than
its radius into a 9 mm floor, so every inner face under the floor shows up as a leak."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh

from ars.world.assets.collision import convex
from ars.app.evaluation.assets import contract
from ars.world.assets.build.pack import build

R, FLOOR = 0.008, 0.009


def drop(model, points, start):
    """Final ball centre z for each (x, y) drop of 0.6 s."""
    data, final = mujoco.MjData(model), []
    for x, y in points:
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = [x, y, start]
        mujoco.mj_step(model, data, nstep=300)
        final.append(data.qpos[2])
    return np.array(final)


def slab_model(pieces):
    assets = ''.join(f'<mesh name="p{k}" vertex="{" ".join("%.9g" % v for v in p.vertices.ravel())}"/>' for k, p in enumerate(pieces))
    geoms = ''.join(f'<geom type="mesh" mesh="p{k}"/>' for k in range(len(pieces)))
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><asset>{assets}</asset><worldbody>{geoms}<body name="ball"><freejoint/>'
        f'<geom type="sphere" size="{R}" density="1000"/></body></worldbody></mujoco>')


def fixed_pack_model(entry):
    """The packed object fixed in the world (visual geoms removed) plus a free ball."""
    root = ET.parse(entry).getroot()
    root.find('compiler').set('meshdir', str(entry.parent / root.find('compiler').get('meshdir')))
    body = root.find('worldbody/body')
    for child in list(body):
        if child.tag == 'freejoint' or child.get('contype') == '0':
            body.remove(child)
    ball = ET.SubElement(root.find('worldbody'), 'body', name='ball')
    ET.SubElement(ball, 'freejoint')
    ET.SubElement(ball, 'geom', type='sphere', size=str(R), density='1000')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class MergeTests(unittest.TestCase):
    def test_split_floor_is_merged_and_holds_the_ball(self):
        halves = [trimesh.creation.box([0.5, 1, FLOOR]) for _ in range(2)]
        for sign, half in zip((-1, 1), halves):
            half.apply_translation([sign * 0.25, 0, FLOOR / 2])
        points = [(x, 0) for x in (0, 0.0002, 0.0005)]  # on and next to the inner face, dropped at 1.6 m/s
        split = drop(slab_model(halves), points, 0.15)
        self.assertTrue((split < FLOOR + R - 0.003).all(), split)  # the repro: two pieces let the ball through
        merged = convex.merge(halves)
        self.assertEqual(len(merged), 1)
        np.testing.assert_allclose(drop(slab_model(merged), points, 0.15), FLOOR + R, atol=0.002)

    def test_floor_and_wall_stay_apart(self):
        floor = trimesh.creation.box([0.1, 0.1, FLOOR])
        wall = trimesh.creation.box([0.004, 0.1, 0.07])
        wall.apply_translation([0.048, 0, 0.035 + FLOOR / 2])
        self.assertEqual(len(convex.merge([floor, wall])), 2)


class PackedCupTests(unittest.TestCase):
    def test_ball_dropped_into_packed_mug_stays_inside(self):
        base = os.environ.get('ARS_TEST_TMP')
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix='convex-merge-', dir=base))
        self.addCleanup(contract.remove_tree, temp)
        profile = [[0, 0], [.037, 0], [.042, .07], [.038, .07], [.033, FLOOR], [0, FLOOR]]  # 9 mm bottom, 4 mm wall
        (temp / 'mug').mkdir()
        trimesh.creation.revolve(profile, sections=24).export(temp / 'mug' / 'mug.obj')
        with patch.dict(os.environ, {'ARS_CACHE_ROOT': str(temp / 'cache')}):
            report = build(temp / 'out', 'mug', {'kind': 'mesh', 'dir': str(temp / 'mug')})
        model = fixed_pack_model(temp / 'out' / report['entry'])
        half = 0.033 - R - 0.002
        points = [(x, y) for x in np.linspace(-half, half, 5) for y in np.linspace(-half, half, 5) if np.hypot(x, y) <= half * 1.01]
        for start in (0.1, 0.14):
            with self.subTest(start=start):
                final = drop(model, points, start)
                self.assertTrue((final > FLOOR + R - 0.003).all(), np.round(final * 1e3, 1))


if __name__ == '__main__':
    unittest.main()
