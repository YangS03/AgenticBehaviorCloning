"""ars inputs derive | diff | check (agent_workflows_verified/driver/input_edit.py): task.md round trip, derive, refusals, diff, the BOM route."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified.driver import input_edit, session
from ars.agent_workflows_verified.driver.input_edit import InputError, TaskFile, check, derive, diff, write_manifest
from ars.agent_workflows_verified import profiles
from ars.front.cli.main import main

STATEMENT = ['Set up the lathe for drilling and start the drill feed.', *input_edit.START_PROMPT]
SOURCE = ('Source: first-person (egocentric) human video, Example episode 1, cut to 1.0-9.0 s of the 20.0 s episode '
          '(videos/ego.mp4 time 0 = source 1.0 s; re-encoded H.264, 640x480, 30 fps); scene: a shop. The camera moves '
          'with the head and is uncalibrated.')
DRAW = '\n'.join(['profile: video-human-single', *STATEMENT, 'Robots: none given.',
                  'Robot requirements: {"ee": {"class": "hand.dexterous"}}', SOURCE, ''])
NAMED = '\n'.join(['profile: video-human-single', 'Pipette into the tubes as the person does in the video: take the pipette.',
                   *STATEMENT[1:], 'Robots: Unitree G1 humanoid with two Unitree Dex1-1 parallel grippers.', SOURCE, ''])
LABELS = '\n'.join(['profile: video-human-multi', *STATEMENT, 'Robots: none given.', SOURCE,
                    'Labels: labels/steps.json (machine labels).', ''])
CHINESE = '\n'.join(['profile: video-human-single', '把杯子放到托盘上。', '机器人：none given.', SOURCE, ''])
SHAPES = dict(draw=DRAW, named=NAMED, labels=LABELS, chinese=CHINESE)


def make_input(root, task=DRAW, labels=False):
    """A human2sim input in the layout recon_agent/inputs.py write_input gives, with its manifest."""
    root = Path(root)
    for directory in ('videos', 'timestamps', 'frames/ego'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / 'videos/ego.mp4').write_bytes(b'\x00video' * 1000)
    (root / 'timestamps/ego.json').write_text('{"t_s": [0.0, 0.033]}\n', encoding='utf-8')
    for n in (0, 12):
        (root / f'frames/ego/{n}.png').write_bytes(b'png%d' % n)
    (root / 'cameras.json').write_text(json.dumps(dict(frames=[dict(file='frames/ego/0.png'), dict(file='frames/ego/12.png')])),
                                       encoding='utf-8')
    if labels:
        (root / 'labels').mkdir()
        (root / 'labels/steps.json').write_text('[]', encoding='utf-8')
    (root / 'task.md').write_bytes(task.encode('utf-8'))
    write_manifest(root)
    return root


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(['inputs', *map(str, argv)])
    return code, out.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='input-edit-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.root, True)


class RoundTrip(Base):
    def test_every_shape_renders_its_own_bytes(self):
        for name, text in SHAPES.items():
            for data in (text.encode(), b'\xef\xbb\xbf' + text.encode(), text.replace('\n', '\r\n').encode(),
                         text.rstrip('\n').encode()):
                with self.subTest(name=name, data=data[:4]):
                    self.assertEqual(TaskFile.parse(data).render(), data)

    def test_parse_agrees_with_the_pipeline_readers(self):
        from ars.world.robots.library.provision import resolve
        from ars.world.robots.parts import draw, provision
        for name, text in SHAPES.items():
            with self.subTest(name=name):
                task = TaskFile.parse(text.encode())
                self.assertEqual(task.profile, session.select(text))
                spec = resolve(text, None) if task.robots_none() else None
                self.assertEqual(bool(spec and spec.get('open')), task.robots_none())
                with mock.patch('ars.world.robots.parts.index.build'), mock.patch.object(draw, 'requirements', lambda _, w: w):
                    self.assertEqual(provision.draw_spec(text, None, self.root)['requirements'], task.requirements())

    def test_structure(self):
        task = TaskFile.parse(DRAW.encode())
        self.assertEqual(task.statement, STATEMENT)
        self.assertEqual([k for k, _ in task.fields], ['Robots', 'Robot requirements', 'Source'])
        self.assertEqual(task.requirements(), {'ee': {'class': 'hand.dexterous'}})
        self.assertEqual(TaskFile.parse(CHINESE.encode()).get('Robots'), 'none given.')

    def test_refused_shapes(self):
        for text, why in ((DRAW.replace('Robots:', 'Robot:'), 'singular'), (DRAW + 'Robots: none given.\n', 'second Robots'),
                          (DRAW + 'more text\n', 'free text after'), ('Do it.\n' + DRAW, 'line 1 must be'),
                          (DRAW.replace('\n', '\r\n', 2), 'mixes CRLF')):
            with self.subTest(why=why), self.assertRaisesRegex(InputError, why):
                TaskFile.parse(text.encode())


class Manifest(Base):
    def test_sorted_by_the_posix_string_and_verified(self):
        (self.root / 'd').mkdir()
        for name in ('B.png', 'a.png', 'd/x.json', 'd-e.txt'):
            (self.root / name).write_bytes(name.encode())
        self.assertEqual(write_manifest(self.root), 4)
        manifest = (self.root / 'manifest.json').read_text(encoding='utf-8')
        self.assertEqual([f['path'] for f in json.loads(manifest)['files']], ['B.png', 'a.png', 'd-e.txt', 'd/x.json'])
        self.assertTrue(manifest.startswith('{\n "files": [\n  {\n   "path": "B.png",'))
        self.assertEqual(input_edit.verify_manifest(self.root), [])
        (self.root / 'a.png').write_bytes(b'changed')
        (self.root / 'new.txt').write_bytes(b'')
        self.assertEqual(input_edit.verify_manifest(self.root), ['manifest.json does not list new.txt',
                                                                 'manifest.json sha256 of a.png is stale'])

    def test_crlf_manifest_is_valid(self):
        make_input(self.root)
        path = self.root / 'manifest.json'
        path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
        self.assertEqual(input_edit.verify_manifest(self.root), [])


class Check(Base):
    def test_a_written_input_passes(self):
        report = check(make_input(self.root / 'in'), h2s=True)
        self.assertEqual((report['ok'], report['problems'], report['profile']), (True, [], 'video-human-single'))

    def test_problems(self):
        cases = {
            'UTF-8 BOM': lambda r: (r / 'task.md').write_bytes(b'\xef\xbb\xbf' + DRAW.encode()),
            'CRLF': lambda r: (r / 'task.md').write_bytes(DRAW.replace('\n', '\r\n').encode()),
            'singular': lambda r: (r / 'task.md').write_text(DRAW.replace('Robots:', 'Robot:'), encoding='utf-8'),
            'human2sim base': lambda r: (r / 'task.md').write_text(DRAW.replace('video-human-single', 'video-human'), encoding='utf-8'),
            'unknown profile': lambda r: (r / 'task.md').write_text(DRAW.replace('video-human-single', 'video-human-unknown'), encoding='utf-8'),
            'no exact taxonomy id': lambda r: (r / 'task.md').write_text(DRAW.replace('hand.dexterous', 'dexterous'), encoding='utf-8'),
            'need `Robots: none': lambda r: (r / 'task.md').write_text(DRAW.replace('none given.', 'one Franka Panda.'), encoding='utf-8'),
            'no .mp4': lambda r: (r / 'videos/ego.mp4').rename(r / 'videos/ego.avi'),
            'frame file': lambda r: (r / 'frames/ego/12.png').unlink(),
        }
        for why, damage in cases.items():
            with self.subTest(why=why):
                root = make_input(self.root / why.replace(' ', '-').replace('`', '').replace(':', ''))
                damage(root)
                write_manifest(root)
                report = check(root)
                self.assertFalse(report['ok'])
                self.assertTrue(any(why in p for p in report['problems']), report['problems'])
        root = make_input(self.root / 'stale')
        (root / 'videos/ego.mp4').write_bytes(b'other')
        self.assertEqual(check(root)['problems'], ['manifest.json sha256 of videos/ego.mp4 is stale'])

    def test_h2s_flag_refuses_a_real2sim_profile(self):
        root = make_input(self.root / 'in', DRAW.replace('video-human-single', 'video-task-tree'))
        self.assertTrue(check(root)['ok'])
        self.assertIn('not a human2sim profile', check(root, h2s=True)['problems'][0])

    def test_taxonomy_comes_from_the_catalogue_root(self):
        """A launch snapshot holds the ars package only: content/ is under ${ARS_CATALOGUE_ROOT}."""
        tree = self.root / "catalogue/content/robots"
        tree.mkdir(parents=True)
        (tree / 'taxonomy.json').write_text(json.dumps(dict(kind=[dict(id='hand.only_here')], product=[])), encoding='utf-8')
        with mock.patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(tree.parents[1])}):
            self.assertEqual(input_edit._taxonomy()['class'], {'hand.only_here'})

    def test_labels_warn(self):
        report = check(make_input(self.root / 'in', LABELS, labels=True))
        self.assertTrue(report['ok'])
        self.assertIn('legacy Labels', report['warnings'][0])


class Derive(Base):
    def setUp(self):
        super().setUp()
        self.src = make_input(self.root / 'lathe-hand')
        self.before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.src.rglob('*')  if p.is_file()}

    def test_ee_swap(self):
        dst = self.root / 'lathe-gripper'
        result = derive(self.src, dst, dict(robot_ee='gripper.parallel'))
        task = (dst / 'task.md').read_text(encoding='utf-8')
        self.assertEqual(task, DRAW.replace('hand.dexterous', 'gripper.parallel'))
        self.assertEqual(check(dst, h2s=True)['problems'], [])
        self.assertEqual({p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.src.rglob('*') if p.is_file()}, self.before)
        self.assertEqual(os.stat(dst / 'videos/ego.mp4').st_ino, os.stat(self.src / 'videos/ego.mp4').st_ino)
        self.assertEqual((result['linked'], result['copied']), (5, 0))
        self.assertFalse((dst / 'lathe-gripper.derive.json').exists())
        self.assertFalse(Path(str(dst) + '.partial').exists())
        record = json.loads((self.root / 'lathe-gripper.derive.json').read_text(encoding='utf-8'))
        self.assertEqual(record['schema'], 'ars.input-derivation.v1')
        self.assertEqual(record['changes'], [{'op': 'robot-requirements', 'from': {'ee': {'class': 'hand.dexterous'}},
                                              'to': {'ee': {'class': 'gripper.parallel'}}}])
        self.assertIsNone(record['source']['derivation'])
        self.assertEqual(record['output']['manifest_sha256'], input_edit._sha(dst / 'manifest.json'))
        # a second derivation chains the first one's record
        again = self.root / 'lathe-gripper-2'
        derive(dst, again, dict(statement_lines=['Keep the chuck guard closed.'], at=1))
        chained = json.loads(input_edit.sidecar(again).read_text(encoding='utf-8'))
        self.assertEqual(chained['source']['derivation'], record)
        self.assertEqual(TaskFile.parse((again / 'task.md').read_bytes()).statement[1], 'Keep the chuck guard closed.')

    def test_copy_when_links_fail(self):
        with mock.patch.object(os, 'link', side_effect=OSError('cross-device')):
            result = derive(self.src, self.root / 'out', dict(robot_ee='gripper.parallel'))
        self.assertEqual((result['linked'], result['copied']), (0, 5))
        self.assertIn('copied, not hard-linked', result['warnings'][-1])
        self.assertNotEqual(os.stat(self.root / 'out/videos/ego.mp4').st_ino, os.stat(self.src / 'videos/ego.mp4').st_ino)

    def test_refusals(self):
        out = self.root / 'out'
        for edits, why in ((dict(robot_ee='dexterous'), "close: \\['hand.dexterous'"),
                           (dict(robot_ee='gripper.parallel', robots='one Franka Panda.'), 'a named robot takes none'),
                           (dict(robot_requirements='{"ee": {"kind": "hand"}}'), 'takes class and product'),
                           (dict(profile='video-human'), 'base profile'), (dict(colour='red'), 'unknown edits')):
            with self.subTest(why=why), self.assertRaisesRegex(InputError, why):
                derive(self.src, out, edits)
            self.assertFalse(out.exists() or Path(str(out) + '.partial').exists())
        for existing in (out, Path(str(out) + '.partial'), input_edit.sidecar(out)):
            with self.subTest(existing=existing.name):
                existing.mkdir() if existing.suffix != '.json' else existing.write_text('{}')
                with self.assertRaisesRegex(InputError, 'never overwrites'):
                    derive(self.src, out, {})
                shutil.rmtree(existing) if existing.is_dir() else existing.unlink()
        with self.assertRaisesRegex(InputError, 'inside the source'):
            derive(self.src, self.src / 'variant', {})

    def test_stale_source(self):
        (self.src / 'videos/ego.mp4').write_bytes(b'edited in place')
        with self.assertRaisesRegex(InputError, 'stale'):
            derive(self.src, self.root / 'out', {})
        derive(self.src, self.root / 'out', {}, allow_stale_source=True)
        record = json.loads(input_edit.sidecar(self.root / 'out').read_text(encoding='utf-8'))
        self.assertEqual(record['source']['manifest_problems'], ['manifest.json sha256 of videos/ego.mp4 is stale'])

    def test_named_robot_drops_requirements(self):
        derive(self.src, self.root / 'out', dict(robots='1 Franka Panda with Robotiq 2F-85.'))
        task = TaskFile.parse((self.root / 'out/task.md').read_bytes())
        self.assertEqual((task.get('Robots'), task.get('Robot requirements')), ('1 Franka Panda with Robotiq 2F-85.', None))

    def test_bom_crlf_source_is_normalised_and_diff_says_encoding_only(self):
        (self.src / 'task.md').write_bytes(b'\xef\xbb\xbf' + DRAW.replace('\n', '\r\n').encode())
        write_manifest(self.src)
        self.assertFalse(check(self.src)['ok'])
        result = derive(self.src, self.root / 'out', {})
        self.assertEqual((self.root / 'out/task.md').read_bytes(), DRAW.encode())
        self.assertEqual(result['changes'], [{'op': 'encoding', 'from': ['bom', 'crlf'], 'to': 'utf-8, LF'}])
        report = diff(self.src, self.root / 'out')
        self.assertTrue(report['encoding_only'])
        self.assertEqual((report['fields'], report['statement'], report['files']['changed']), ({}, [], ['task.md']))

    def test_drop_labels(self):
        src = make_input(self.root / 'legacy', LABELS.replace(STATEMENT[0], 'Do it as the person does in the video: open, pour.'),
                         labels=True)
        result = derive(src, self.root / 'out', dict(drop_labels=True))
        self.assertFalse((self.root / 'out/labels').exists())
        self.assertIsNone(TaskFile.parse((self.root / 'out/task.md').read_bytes()).get('Labels'))
        self.assertIn('label-style', result['warnings'][0])
        self.assertEqual(check(self.root / 'out')['warnings'], [])

    def test_statement_warning_after_an_ee_swap(self):
        src = make_input(self.root / 'rubik', DRAW.replace(STATEMENT[0], 'Solve the cube with a dexterous robot hand.'))
        result = derive(src, self.root / 'out', dict(robot_ee='gripper.parallel'))
        self.assertIn('still says "hand"', result['warnings'][0])
        quiet = derive(self.src, self.root / 'quiet', dict(robot_ee='gripper.parallel'))  # boilerplate "Hand motions" only
        self.assertEqual(quiet['warnings'], [])


class Cli(Base):
    def test_derive_diff_check_through_main(self):
        src = make_input(self.root / 'lathe-hand')
        spec = self.root / 'edits.json'
        spec.write_text(json.dumps(dict(robot_ee='gripper.parallel', statement_lines=['Leave the guard closed.'])), encoding='utf-8')
        code, out = run_cli('derive', src, self.root / 'a', '--spec', spec)
        self.assertEqual((code, json.loads(out)['linked']), (0, 5))
        code, _ = run_cli('derive', src, self.root / 'b', '--robot-ee', 'gripper.parallel', '--statement-line', 'Leave the guard closed.')
        self.assertEqual(code, 0)
        self.assertEqual(run_cli('diff', self.root / 'a', self.root / 'b')[0], 0)
        self.assertEqual(run_cli('check', '--h2s', self.root / 'a'), (0, f"ok {(self.root / 'a').as_posix()}\n"))
        code, out = run_cli('diff', src, self.root / 'a', '--json')
        report = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(report['fields'], {'Robot requirements': {'from': '{"ee": {"class": "hand.dexterous"}}',
                                                                   'to': '{"ee": {"class": "gripper.parallel"}}'}})
        self.assertEqual(report['statement'][-1], '+Leave the guard closed.')
        self.assertEqual(report['files']['changed'], ['task.md'])
        self.assertEqual(list(report['derivations']), ['b'])
        (self.root / 'a/task.md').write_bytes(b'\xef\xbb\xbf' + (self.root / 'a/task.md').read_bytes())
        code, out = run_cli('check', self.root / 'a')
        self.assertEqual(code, 2)
        self.assertIn('UTF-8 BOM', out)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(run_cli('derive', src, self.root / 'c', '--robot-ee', 'dexterous')[0], 2)
        self.assertIn('hand.dexterous', err.getvalue())


class BomRoute(Base):
    """A UTF-8 BOM before `profile:` (a Windows editor's) must not send a human2sim input to real2sim."""

    def test_select_and_route_ignore_the_bom(self):
        text = '﻿' + DRAW
        self.assertEqual(session.select(text), 'video-human-single')
        agent = session.from_task(text)
        self.assertEqual(agent.id, 'video-human-single')
        self.assertEqual(agent.task_body('﻿' + NAMED), NAMED.split('\n', 1)[1])
        root = make_input(self.root / 'in')
        allowed, override = profiles.route(root, '﻿profile: video-scene\nLook.\n')
        self.assertEqual(override, 'video-scene')


if __name__ == '__main__':
    unittest.main()
