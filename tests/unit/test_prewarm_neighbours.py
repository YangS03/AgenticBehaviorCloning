"""Neighbour kernel prewarm (no GPU): variant counts and the sparse crossing, signatures, dummy boxes, the on-disk
skip check, the ARS_PREWARM_NEIGHBOURS switch and the editor trigger's single flight with one coalesced rerun."""
import json
import os
from pathlib import Path
from queue import Queue
from subprocess import PIPE, Popen
import sys
import tempfile
import unittest
from unittest.mock import patch

from ars.app.runtime import prewarm

ROOT = Path(__file__).resolve().parents[2]


def sizes(nv, nC=None, **values):
    return dict(dict(nv=nv, nC=nC if nC is not None else 3 * nv, is_sparse=nv > 32, solver=2, cone=1, jacobian='auto',
                     iterations=50, ls_iterations=50, njmax=1024, nv_pad=nv), **values)


class NeighbourCounts(unittest.TestCase):
    def test_one_and_two_boxes_plus_the_sparse_crossing(self):
        self.assertEqual(prewarm.neighbour_counts(sizes(15)), [1, 2, 3])   # 15+12 = 27 dense, 15+18 = 33 sparse
        self.assertEqual(prewarm.neighbour_counts(sizes(20)), [1, 2, 3])   # 20+12 = 32 is still dense
        self.assertEqual(prewarm.neighbour_counts(sizes(21)), [1, 2])      # 21+12 = 33 crosses already
        self.assertEqual(prewarm.neighbour_counts(sizes(32)), [1, 2])
        self.assertEqual(prewarm.neighbour_counts(sizes(0)), [1, 2, 6])    # 0+36 is the first count above 32

    def test_no_crossing_when_sparse_or_the_jacobian_is_declared(self):
        self.assertEqual(prewarm.neighbour_counts(sizes(39)), [1, 2])
        self.assertEqual(prewarm.neighbour_counts(sizes(9, jacobian='dense')), [1, 2])
        self.assertEqual(prewarm.neighbour_counts(sizes(9, jacobian='sparse', is_sparse=True)), [1, 2])


class Signatures(unittest.TestCase):
    def test_boxes_shift_nv_and_the_mass_matrix_nonzeros(self):
        base = sizes(15, 50)
        self.assertEqual(prewarm.signature('cuda:0', base, 2), prewarm.signature('cuda:0', sizes(27, 92)))
        self.assertNotEqual(prewarm.signature('cuda:0', base, 1), prewarm.signature('cuda:0', base, 2))
        self.assertNotEqual(prewarm.signature('cuda:0', base), prewarm.signature('cpu', base))
        self.assertNotEqual(prewarm.signature('cuda:0', base), prewarm.signature('cuda:0', sizes(15, 50, cone=0)))
        # njmax, nv_pad and is_sparse follow from the rest (or only select the minor JTDAJ kernel): not in the key.
        self.assertEqual(prewarm.signature('cuda:0', base), prewarm.signature('cuda:0', sizes(15, 50, njmax=2048, nv_pad=16)))

    def test_targets_are_distinct_unrendered_and_point_at_their_base(self):
        base = dict(id='b' * 16, scene='s.json', scene_sha256='0' * 64, device='cuda:0', render=True)
        targets = prewarm.neighbour_targets(base, sizes(15, 50))
        self.assertEqual([t['boxes'] for t in targets], [1, 2, 3])
        self.assertEqual(len({t['id'] for t in targets} | {base['id']}), 4)
        self.assertTrue(all(t['render'] is False and t['base'] == base['id'] for t in targets))
        self.assertEqual(json.loads(targets[2]['signature'])['nv'], 33)

    def test_cached_needs_the_recorded_modules_on_disk(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            versioned = Path(tmp)
            (versioned / 'wp_a_1').mkdir()
            key = prewarm.signature('cuda:0', sizes(21))
            self.assertFalse(prewarm._cached({}, versioned, key))
            self.assertTrue(prewarm._cached(dict(warmed={key: dict(modules=['wp_a_1'])}), versioned, key))
            self.assertTrue(prewarm._cached(dict(warmed={key: dict(modules=[])}), versioned, key))
            self.assertFalse(prewarm._cached(dict(warmed={key: dict(modules=['wp_a_1', 'wp_gone_2'])}), versioned, key))


class DummyBoxes(unittest.TestCase):
    def test_boxes_are_added_with_unique_names_on_the_ground(self):
        from dataclasses import replace
        from ars.base.contracts.scene.geometry import Box
        from ars.base.project.loading import load_project
        config, _ = load_project(ROOT / 'tests/fixtures/drop.json')
        taken = replace(config, bodies=config.bodies + (Box(name='ars_prewarm_box_0', position=(0, 0, 1), half_extents=(.1, .1, .1)),))
        added = prewarm.with_boxes(taken, 2)
        names = [b.name for b in added.bodies]
        self.assertEqual(names[:len(taken.bodies)], [b.name for b in taken.bodies])
        self.assertEqual(names[len(taken.bodies):], ['ars_prewarm_box_1', 'ars_prewarm_box_2'])
        self.assertTrue(all(b.position[2] == config.ground_height + b.half_extents[2] for b in added.bodies[len(taken.bodies):]))
        self.assertEqual(prewarm.with_boxes(config, 0).bodies, config.bodies)


class Switch(unittest.TestCase):
    def test_only_one_is_on_and_it_needs_the_shared_cache(self):
        self.assertFalse(prewarm.neighbours_enabled({}))
        self.assertFalse(prewarm.neighbours_enabled({'ARS_PREWARM_NEIGHBOURS': '0'}))
        self.assertFalse(prewarm.neighbours_enabled({'ARS_PREWARM_NEIGHBOURS': ' '}))
        self.assertTrue(prewarm.neighbours_enabled({'ARS_PREWARM_NEIGHBOURS': '1', 'ARS_SHARED_KERNEL_CACHE': '1'}))
        with self.assertRaisesRegex(ValueError, 'needs ARS_SHARED_KERNEL_CACHE=1'):
            prewarm.neighbours_enabled({'ARS_PREWARM_NEIGHBOURS': '1'})
        with self.assertRaisesRegex(ValueError, 'must be 0 or 1'):
            prewarm.neighbours_enabled({'ARS_PREWARM_NEIGHBOURS': 'on'})


class ControlledPrewarm(prewarm.NeighbourPrewarm):
    def __init__(self, *args):
        super().__init__(*args)
        self.launches = Queue()

    def command(self):
        return [sys.executable, '-I', '-B', '-c', 'import sys; sys.stdin.read()']

    def _start(self, revision):
        pid = super()._start(revision)
        self.launches.put(self.process)
        return pid


class Trigger(unittest.TestCase):
    def test_command_matches_the_launch_prewarm_flags(self):
        command = prewarm.NeighbourPrewarm('py.exe', 'scene.json', 'cuda:0', '.').command()
        self.assertEqual(command[:7], ['py.exe', '-I', '-B', '-m', 'ars', 'dev', 'prewarm'])
        for flag in ('--background', '--no-defaults', '--neighbours'):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index('--scene') + 1], 'scene.json')
        self.assertEqual(command[command.index('--device') + 1], 'cuda:0')
        self.assertNotIn('--no-render', command)  # same target id as the launch prewarm's scene target

    def test_single_flight_with_one_coalesced_rerun(self):
        def start(*args, **kwargs):
            return Popen(*args, **{**kwargs, 'stdin': PIPE})

        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp, \
                patch.object(prewarm.subprocess, 'Popen', side_effect=start):
            trigger = ControlledPrewarm(sys.executable, Path(tmp) / 'scene.json', 'cpu', tmp)
            self.assertIsNotNone(trigger.request(0))
            self.assertIsNone(trigger.request(1))
            self.assertIsNone(trigger.request(2))
            first = trigger.launches.get(timeout=30)
            first.stdin.close()
            first.wait(30)
            second = trigger.launches.get(timeout=30)
            second.stdin.close()
            second.wait(30)
            lines = [json.loads(l) for l in (Path(tmp) / 'prewarm-neighbours.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([(l['n'], l['revision']) for l in lines], [(1, 0), (2, 2)])
            self.assertTrue(all(Path(l['log']).is_file() and Path(l['result']).is_file() for l in lines))
            self.assertIsNone(trigger.pending)
            self.assertIsNotNone(trigger.request(3))
            third = trigger.launches.get(timeout=30)
            third.stdin.close()
            third.wait(30)


if __name__ == '__main__':
    unittest.main()
