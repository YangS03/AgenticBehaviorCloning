from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import threading

import mujoco as mj
import unittest
import tempfile
from unittest.mock import patch

from ars.base.process.stability import StabilityWatch
from ars.front.agent_terminal.tools.calls import attach
from ars.base.project.bundle import seal
from ars.world.robots.manager import RobotManager
from filelock import FileLock
from ars.base.project.scene_repo import SceneRepo
from ars.world.physics.probes.stability import simulate


LIMITS = {'displacement_max_m': .001, 'rotation_max_deg': .5}
FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def jug():
    model = mj.MjModel.from_xml_path(str(FIXTURES / 'stability_jug.xml'))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    return simulate(model, data, {1: 'floor_jug'}, LIMITS, .001, horizon=10.)


def scene(tmp_path, height, *, second_block=False):
    root = tmp_path / 'scene'
    root.mkdir(exist_ok=True)
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    cfg = json.loads((FIXTURES / 'drop.json').read_text())
    cfg['solver'] = 'mujoco'
    cfg['implicit_ground'] = False
    cfg['statics'] = [dict(name='shelf', kind='box', position=[0,0,-.05], half_extents=[.2,.2,.05])]
    cfg['bodies'] = [dict(cfg['bodies'][0], position=[float(height > .1), 0., height])]
    if second_block:
        cfg['bodies'].append(dict(cfg['bodies'][0], name='crate', position=[2., 0., .5]))
    scene_json = root / 'scene.json'
    scene_json.write_text(json.dumps(cfg))
    repo = SceneRepo.open(scene_json)
    repo.git('add', 'scene.json')
    repo.git('commit', '-qm', 'placement', env=repo._author_env())
    return repo


class StabilityChecks(unittest.TestCase):
    def test_delayed_jug_and_repeatability(self):
        first, repeat = jug(), jug()
        assert first['failure'].startswith('floor_jug tips over near')
        assert first['horizon'] > .5
        assert first['failure'] == repeat['failure']

    def test_spring_joint_drift_and_free_root_tipping(self):
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.mj import _art10, _rest_drift

        model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="base" pos="0 0 .04"><freejoint/><geom type="box" size=".12 .1 .04" mass="2"/>
            <body name="flap" pos="0 0 .08"><joint name="bend" axis="0 1 0" stiffness=".04" damping=".002"/>
              <geom type="box" pos=".04 0 0" size=".04 .02 .005" mass=".02"/></body>
          </body></worldbody></mujoco>""")
        labels = {1: 'prop', 2: 'prop'}
        ctx = SimpleNamespace(th=lambda area, key: {'rest_s': .2, 'slide_drift_max_m': .001,
                                                    'hinge_drift_max_deg': .5}[key])
        joint = dict(name='bend', type=mj.mjtJoint.mjJNT_HINGE)
        scene = SimpleNamespace(m=model, set_state=lambda _: mj.MjData(model),
                                oms={'prop': SimpleNamespace(joints=[joint])},
                                idx={'prop': SimpleNamespace(joints={'bend': 1})})
        drift = _rest_drift(ctx, scene, SimpleNamespace(name='prop'))
        row, = _art10(ctx, joint, 'prop/bend', drift)
        self.assertEqual((row['id'], row['target'], row['verdict']), ('ART-10a', 'prop/bend', 'fail'))
        self.assertGreater(row['measure']['rest_drift'], 2.)
        data = mj.MjData(model)
        stable = simulate(model, data, labels, LIMITS, .001, horizon=.2)
        self.assertIsNone(stable['failure'])
        self.assertGreater(stable['samples'], 1)
        self.assertAlmostEqual(stable['samples'] * 8 * model.opt.timestep, stable['horizon'])
        data.qvel[4] = 30.
        tipped = simulate(model, data, labels, LIMITS, .001, horizon=.2)
        self.assertIn('prop tips over', tipped['failure'])

    def test_stable_scene_silent(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        repo = scene(tmp_path, .1)
        watch = StabilityWatch.for_repo(repo)
        tree, job = watch.start()
        assert job.wait() == 0
        result = watch.wait()
        assert result['tree'] == tree and result['worlds'] == 1
        assert round(result['horizon'], 3) == 10. and result['failure'] is None
        assert attach(repo.scene_json, {}) == {}

    def test_dirty_scene_materialises_in_run_cache(self):
        from ars.front.cli.stability_watch import run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = scene(root, .1)
            watch = StabilityWatch.for_repo(repo)
            watch.generation.write_text('one')
            repo.scene_json.write_text('{}')
            tree = repo.tree()
            work = []
            temporary = tempfile.TemporaryDirectory

            def capture(*args, **kwargs):
                folder = temporary(*args, **kwargs)
                work.append(Path(folder.name))
                return folder

            cache = root / 'cache'
            with patch.dict(os.environ, ARS_CACHE_ROOT=str(cache)), patch.object(tempfile, 'TemporaryDirectory', capture):
                run(repo.scene_json, tree, 'one')
            result = json.loads(watch.record(tree).read_bytes())
            self.assertIn('settled', result)
            self.assertEqual(len(work), 1)
            self.assertTrue(work[0].is_relative_to(cache))
            self.assertFalse(work[0].exists())

    def test_cancel_stops_descendant_before_scratch_cleanup(self):
        from ars.front.cli.stability_watch import run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = scene(root, .1)
            watch = StabilityWatch.for_repo(repo)
            watch.generation.write_text('one')
            # The grandchild holds its writer lock until killed or released by the test.
            (root / 'ars.py').write_text(
                "import subprocess, sys, time\n"
                "from pathlib import Path\n"
                "from filelock import FileLock\n"
                "root, work = Path(__file__).parent, Path(sys.argv[-1])\n"
                "if sys.argv[1] == 'stability-watch':\n"
                "    subprocess.run([sys.executable, __file__, 'writer', str(work)], check=True)\n"
                "else:\n"
                "    with FileLock(root / 'writer.lock'):\n"
                "        (work / 'writing').touch()\n"
                f"        Path({str(watch.generation)!r}).write_text('two')\n"
                "        while not (root / 'stop').exists(): time.sleep(.01)\n")
            lock = FileLock(root / 'writer.lock')
            scratch = []

            class Scratch(tempfile.TemporaryDirectory):
                def __exit__(self, *args):
                    try:
                        with lock.acquire(timeout=0):
                            scratch.append(Path(self.name))
                    finally:
                        super().__exit__(*args)

            try:
                with patch.dict(os.environ, PYTHONPATH=str(root), ARS_CACHE_ROOT=str(root/'cache')), \
                        patch.object(tempfile, 'TemporaryDirectory', Scratch):
                    run(repo.scene_json, repo.tree(), 'one')
            finally:
                (root / 'stop').touch()
                with lock.acquire(timeout=5):
                    pass
            self.assertEqual(watch.generation.read_text(), 'two')
            self.assertEqual(len(scratch), 1)
            self.assertFalse(scratch[0].exists())
            self.assertFalse(watch.record(repo.tree()).exists())

    def test_stop_all_ends_running_checks(self):
        from ars.base.process.stability import stop_all
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = scene(Path(directory.name), 1.)
        watch = StabilityWatch.for_repo(repo)
        tree, job = watch.start()
        stop_all()
        assert job.poll() is not None and not watch.record(tree).exists()
        assert not [p for p in watch.directory.iterdir() if p.is_dir()]  # no scratch clone left behind
        _, again = watch.start()
        assert again is not None and again.wait() == 0 and watch.wait()['failure']

    def test_debounce_seal_wait_and_event(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        repo = scene(tmp_path, .1)
        watch = StabilityWatch.for_repo(repo)
        old, first = watch.start()
        repo = scene(tmp_path, 1., second_block=True)
        new = repo.tree()
        validated = threading.Event()
        output = tmp_path / 'sealed.arsscene'
        with ThreadPoolExecutor(1) as pool:
            with FileLock(str(watch.record(new)) + '.lock'):
                _, second = watch.start()
                assert old != new
                sealing = pool.submit(seal, repo.root, repo.head(), out=output, robot_manager=RobotManager,
                                      validate=lambda *_: validated.set())
                assert not sealing.done() and not watch.record(new).exists()
            sealed = sealing.result()  # waits for the check; its finding is recorded and does not stop the seal
        self.assertEqual(sealed['rest']['verdict'], 'fail')
        self.assertIn('block falls near', sealed['rest']['reason'])
        assert validated.is_set() and output.exists()
        first.wait()
        assert second.wait() == 0
        assert not watch.record(old).exists()
        event = attach(repo.scene_json, {})['stability']
        self.assertEqual(event, sealed['rest']['reason'])
        for line, place in zip(event.splitlines(), ('block falls near (1.00, 0.00, 1.00)', 'crate falls near (2.00, 0.00, 0.50)'), strict=True):
            self.assertRegex(line, '^' + re.escape(place) + r': nothing under it\. It moved \S+ mm \(limit 3 mm\)\.$')
        assert not re.search(r'\d\s*(?:s\b|sec|ms\b)', event)
        assert attach(repo.scene_json, {}) == {}
        assert watch.start() == (new, None)
        assert watch.wait()['failure'] == event

    def test_slow_ladle_tilt_and_spoon_yaw(self):
        for name, dof, damping in [('ladle_left', 3, .01), ('right_spoon', 5, 0)]:
            model = mj.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/><worldbody>
                <body><freejoint/>
                <geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
            data = mj.MjData(model)
            model.dof_damping[0], model.dof_damping[dof] = 2., damping
            data.qvel[0], data.qvel[dof] = .0015, .05
            self.assertIsNone(simulate(model, data, {1: name}, LIMITS, .001, horizon=6.)['failure'], name)

    def test_leg_in_contact_link_frame(self):
        model = mj.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/><worldbody>
            <body name="pad"><freejoint/><geom type="sphere" size=".05" margin=".0001"/></body>
            <body pos=".1 0 0"><freejoint/><geom type="sphere" size=".05"/></body></worldbody></mujoco>''')
        for vertical_speed, slips in ((.02, False), (.05, True)):
            data = mj.MjData(model)
            data.qvel[2], data.qvel[8] = .02, vertical_speed
            result = simulate(model, data, {2: 'leg_one'}, LIMITS, .001, holders=[1], links={1: 'porter'}, horizon=1.5)
            self.assertEqual(bool(result['failure']), slips, result)
            if not slips:
                self.assertGreater(result['robot_drift']['porter']['max_displacement_mm'], 5)

    def test_nonfinite_pose(self):
        model = mj.MjModel.from_xml_path(str(FIXTURES / 'stability_jug.xml'))
        data = mj.MjData(model)
        data.qpos[0] = float('nan')
        self.assertIn('jug has a non-finite pose or velocity: possibly an unconstrained joint', simulate(model, data, {1: 'jug'}, LIMITS, .001, horizon=1.)['failure'])

    def test_pose_edit_reuses_topology_and_revert_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            repo = scene(root, 1.)
            watch = StabilityWatch.for_repo(repo)
            first = watch.wait()
            self.assertFalse(first['model_reused'])
            self.assertEqual(watch.event(), first['failure'])
            scene(root, .1)
            placed = watch.wait()
            self.assertTrue(placed['model_reused'])
            self.assertIsNone(placed['failure'])
            scene(root, 1.)
            self.assertEqual(watch.wait(), first)
            self.assertEqual(watch.event(), first['failure'])
            self.assertIsNone(watch.event())

    def test_soft_support_uses_coupled_record(self):
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.ars import coupled_rest
        with tempfile.TemporaryDirectory() as folder:
            repo = scene(Path(folder), 1.)
            cfg = repo.scene()
            cfg['cloths'] = [{'name': 'sling'}]
            repo.scene_json.write_text(json.dumps(cfg))
            repo.git('commit', '-qam', 'cloth supports block', env=repo._author_env())
            watch = StabilityWatch.for_repo(repo)
            self.assertTrue(watch.wait()['coupled'])
            self.assertIsNone(watch.event())
            state = {'body_names': ['prop/flap', 'prop/base', 'prop/second_root'], 'free_root_bodies': [1, 2],
                     'body_q': [[0, 0, 1, 0, 0, 0, 1] for _ in range(3)]}
            (repo.root/'initial.json').write_text(json.dumps(state))
            ctx = SimpleNamespace(scene=cfg, thresholds={'PHY-02': LIMITS})
            state['body_q'][0] = [.05, 0, 1, .5, 0, 0, .8660254]
            for height, verdict in [(1., 'pass'), (.7, 'fail')]:
                state['body_q'][2][2] = height
                (repo.root/'state.json').write_text(json.dumps(state))
                result = coupled_rest(ctx, {'run50:cpu': dict(ok=True, artifact=repo.root)}, {'cpu': 50})
                self.assertEqual(result['verdict'], verdict)


class FixedHorizon(unittest.TestCase):
    """The rest verdict covers a fixed simulated time, whatever the machine's load."""

    def crate(self):
        """A crate that slides past the prop limit only after two simulated seconds."""
        model = mj.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/><worldbody>
            <body name="crate"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
        data = mj.MjData(model)
        data.qvel[0] = .0014
        return model, data

    def test_verdict_does_not_depend_on_wall_time(self):
        from itertools import count
        results = []
        for tick in (1e-6, .01):  # wall seconds per clock reading: an idle and a loaded machine
            with patch('ars.world.physics.probes.stability.monotonic', side_effect=count(0, tick)):
                results.append(simulate(*self.crate(), {1: 'crate'}, LIMITS, .001, horizon=4., budget=120))
        for result in results:
            self.assertIn('crate slides off', result['failure'])
            self.assertAlmostEqual(result['horizon'], 4.)
            self.assertNotIn('incomplete', result)
        self.assertEqual(results[0]['samples'], results[1]['samples'])

    def test_exhausted_wall_budget_is_incomplete(self):
        from itertools import count
        from ars.base.process.stability import outcome
        for budget, seen in ((60, False), (1000, True)):
            with patch('ars.world.physics.probes.stability.monotonic', side_effect=count()):
                result = simulate(*self.crate(), {1: 'crate'}, LIMITS, .001, horizon=10., budget=budget)
            self.assertIsNone(result['failure'])
            self.assertEqual(result['settled'], {})
            self.assertLess(result['horizon'], 10.)
            verdict, reason = outcome(result)
            self.assertEqual(verdict, 'unknown')
            self.assertIn(f"{result['horizon']:.2f} of 10.00 simulated seconds", reason)
            self.assertEqual('crate slides off' in reason, seen, reason)

    def test_incomplete_check_is_reported_and_run_again(self):
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.stability import verdict
        with tempfile.TemporaryDirectory() as folder:
            repo = scene(Path(folder), .1)
            watch = StabilityWatch.for_repo(repo)
            with patch.dict(os.environ, ARS_CACHE_ROOT=str(Path(folder)/'cache')):
                first = watch.wait()
                self.assertAlmostEqual(first['horizon'], 10., places=3)
                short = dict(first, failure=None, incomplete='rest check incomplete: 1.00 of 10.00 simulated seconds')
                record = watch.record(repo.tree())
                record.write_text(json.dumps(short))
                self.assertIn('1.00 of 10.00', watch.event())
                with patch('ars.agent_workflows_verified.checks.stability._watch',
                           return_value=SimpleNamespace(wait=lambda: short)):
                    row = verdict(SimpleNamespace(tree=repo.tree()), 'PHY-02a', 'mj')
                self.assertEqual((row['verdict'], row['reason']), ('unknown', short['incomplete']))
                self.assertNotIn('incomplete', watch.wait())

    def test_incomplete_result_is_not_cached(self):
        from ars.front.cli import stability_watch
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, ARS_CACHE_ROOT=str(Path(folder)/'cache')):
            repo = scene(Path(folder), .1)
            thresholds = json.loads((stability_watch.RUBRIC_DIR/'thresholds.json').read_text())
            horizons = []
            for i, wall_s in enumerate((0., thresholds['ARS-03']['wall_s'])):
                work = Path(folder)/f'work{i}'
                work.mkdir()
                limits = dict(thresholds, **{'ARS-03': dict(thresholds['ARS-03'], wall_s=wall_s)})
                result, _, _ = stability_watch._rigid(repo, repo.head(), repo.scene(), work,
                                                      stability_watch._cache(StabilityWatch.for_repo(repo)), limits, lambda: False)
                horizons.append(round(result['horizon'], 3))
                self.assertEqual('incomplete' in result, i == 0)
            self.assertEqual(horizons, [0., 10.])


class SealAnswer(unittest.TestCase):
    """What the seal says about the rest check: findings stay visible, diverged physics never seals, an incomplete
    check is neither a pass nor a fail."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def seal(self, repo, record=None, *, coupled=None, name='sealed.arsscene', validate=lambda *_: None):
        """Seal `repo`; `record` replaces the rest record, `coupled` the coupled worker (None: it crashes)."""
        from contextlib import nullcontext
        from types import SimpleNamespace
        self.output = self.root/name
        worker = subprocess.run

        def run(cmd, *args, **kwargs):
            if 'stability-coupled' not in cmd:
                return worker(cmd, *args, **kwargs)
            if coupled is not None:
                Path(cmd[-1]).write_text(json.dumps(coupled))
            else:
                kwargs['stderr'].write(b'ValueError: no such joint')
            return SimpleNamespace(returncode=int(coupled is None))
        replaced = nullcontext() if record is None else patch(
            'ars.base.project.stability.rest_record', return_value=dict(record, tree=repo.tree()))
        with replaced, patch('ars.base.project.stability.subprocess.run', run):
            return seal(repo.root, repo.head(), out=self.output, robot_manager=RobotManager, validate=validate)

    def recorded(self):
        """The rest answers in the sealed scene and in the `sealed` record of its recon."""
        from ars.base.project.sealed_scene import read_scene_rest
        from ars.base.project.store import PackReader
        with PackReader(self.root/'scene.arsrecon') as reader:
            records = [reader.get_record(rid) for save in reader.saves() for rid in reader.manifest(save['id'])['records_added']]
        return read_scene_rest(self.output), [r['body'] for r in records if r['type'] == 'sealed'][-1]['rest']

    def test_finding_and_clean_scene_differ_in_the_answer_and_in_the_file(self):
        found = self.seal(scene(self.root, 1.), name='falling.arsscene')['rest']
        self.assertEqual(self.recorded(), (found, found))
        self.assertEqual((found['verdict'], round(found['horizon_s'], 3)), ('fail', 10.))
        row, = found['findings']
        self.assertEqual((row['object'], row['action']), ('block', 'falls'))
        moved = next(m for m in row['measures'] if m['quantity'] == 'moved')
        self.assertEqual((moved['limit'], moved['unit']), (3., 'mm'))
        self.assertGreater(moved['value'], 1000.)
        self.assertIn(f"moved {moved['value']:g} mm (limit 3 mm)", found['reason'])

        clean = self.seal(scene(self.root, .1), name='resting.arsscene')['rest']
        self.assertEqual(self.recorded(), (clean, clean))
        self.assertEqual((clean['verdict'], clean['reason'], clean['findings']), ('pass', None, []))

    def test_diverged_physics_does_not_seal(self):
        repo = scene(self.root, .1)
        model = mj.MjModel.from_xml_path(str(FIXTURES / 'stability_jug.xml'))
        data = mj.MjData(model)
        data.qpos[0] = float('nan')
        rigid = simulate(model, data, {1: 'jug'}, LIMITS, .001, horizon=1.)
        data.qpos[0], data.qvel[0] = 0., 1e12  # finite at the start, diverges while it rests
        later = simulate(model, data, {1: 'jug'}, LIMITS, .001, horizon=1.)
        coupled = self.coupled_row([0., 0., float('nan')])
        for record, row in ((rigid, None), (later, None), (dict(failure=None, coupled=True), coupled)):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'physics diverges at rest: .*non-finite'):
                self.seal(repo, record, coupled=row)
            self.assertFalse(self.output.exists())

    def test_scene_that_does_not_load_does_not_seal(self):
        with self.assertRaisesRegex(RuntimeError, 'no such mesh'):
            self.seal(scene(self.root, 1.), validate=lambda *_: (_ for _ in ()).throw(RuntimeError('no such mesh')))
        self.assertFalse(self.output.exists())

    def test_incomplete_check_is_its_own_state(self):
        repo = scene(self.root, .1)
        short = dict(failure=None, incomplete='rest check incomplete: 1.00 of 10.00 simulated seconds in 120 s of wall time',
                     findings=[], horizon=1.)
        coupled = dict(failure=None, coupled=True)
        cases = [('wall', short, None, '1.00 of 10.00 simulated seconds'),
                 ('crash', coupled, None, 'did not finish: ValueError: no such joint'),
                 ('absent', coupled, dict(verdict='n/a', reason=None, measure=None), 'did not finish')]
        for name, record, row, reason in cases:
            with self.subTest(case=name):
                rest = self.seal(repo, record, coupled=row, name=name + '.arsscene')['rest']
                self.assertEqual(rest['verdict'], 'incomplete')
                self.assertIn(reason, rest['reason'])
                self.assertEqual(self.recorded(), (rest, rest))

    def coupled_row(self, position):
        """The coupled rest row of one free body that ends its rest at `position`."""
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.ars import coupled_rest
        state = dict(body_names=['vase/base'], free_root_bodies=[0], body_q=[[0, 0, 0, 0, 0, 0, 1]])
        (self.root/'initial.json').write_text(json.dumps(state))
        state['body_q'] = [[*position, 0, 0, 0, 1]]
        (self.root/'state.json').write_text(json.dumps(state))
        return coupled_rest(SimpleNamespace(scene={}, thresholds={'PHY-02': LIMITS}),
                            {'run500:cpu': dict(ok=True, artifact=self.root)}, {'cpu': 500})

    def test_coupled_finding_names_object_value_and_limit(self):
        rest = self.seal(scene(self.root, .1), dict(failure=None, coupled=True), coupled=self.coupled_row([.02, 0., 0.]))['rest']
        self.assertEqual((rest['verdict'], rest['horizon_s']), ('fail', 10.))
        self.assertEqual(rest['findings'], [dict(object='vase', action='slides off', measures=[
            dict(quantity='moved', value=20., limit=6., unit='mm')])])
        self.assertIn('vase slides off', rest['reason'])
        self.assertIn('It moved 20 mm (limit 6 mm).', rest['reason'])
        self.assertEqual(self.recorded(), (rest, rest))


class SettledPose(unittest.TestCase):
    def test_settled_and_relative_quaternions_pass_the_contract(self):
        import numpy as np
        from ars.base.contracts.scene.robots import ModelRobotInstance
        from ars.front.agent_terminal.tools.frame import Frames
        from ars.world.physics.probes.settled_pose import settled_pose
        rng = np.random.default_rng(0)
        cases = rng.normal(size=(500, 4))
        cases /= np.linalg.norm(cases, axis=1)[:, None]
        for q in cases:
            wxyz = np.roll(q, 1)
            pose = settled_pose(np.zeros(3), wxyz, np.zeros(3), wxyz, np.zeros(3), q)
            ModelRobotInstance(name='cup', pack='/pack/manifest.json', pack_sha256='0' * 64, source_root='/pack', **pose)
            self.assertLess(abs(np.square(pose['quaternion']).sum() - 1), 1e-6)
            tree = object.__new__(Frames)
            tree.rows = {'world': dict(world=[0., 0., 0., 0., 0., 0., 1.], parent=None),
                         'cup': dict(world=[0., 0., 0., *q], parent='world')}
            relative, _ = tree.relative('cup', 'world')
            self.assertLess(abs(np.square(relative['quaternion']).sum() - 1), 1e-6)


class PlacementEvidence(unittest.TestCase):
    def test_independent_sliders_merge_and_impact_victim_is_omitted(self):
        names = ['jug', 'cup'] + [f'box{i}' for i in range(9)]
        items = []
        for i, name in enumerate(names):
            x, y = ((.2, 0) if name == 'cup' else (0, i))
            items.append(f'<body name="{name}" pos="{x} {y} .05"><freejoint/>'
                         '<geom type="box" size=".05 .05 .05"/></body>')
        model = mj.MjModel.from_xml_string('<mujoco><default><geom friction="0 0 0"/></default>'
            '<worldbody><geom type="plane" size="5 5 .1"/>'+''.join(items)+'</worldbody></mujoco>')
        data = mj.MjData(model)
        data.qvel[::6] = [.8, 0, *[.04]*9]
        result = simulate(model, data, dict(enumerate(names, 1)), LIMITS, .001, horizon=2.5)
        victim = simulate(model, data, {2: 'cup'}, LIMITS, .001, horizon=2.5)
        self.assertTrue(victim['failure'].startswith('cup '), victim)
        message = result['failure']
        self.assertIn('little sliding friction on floor.', message)
        self.assertIn('jug slides off', message)
        self.assertNotIn('cup', message)
        self.assertIn('box0 slides off', message)
        self.assertEqual(len(message.splitlines()), 9)
        self.assertTrue(message.endswith('+2 more'), message)

    def test_contact_cause_templates(self):
        from ars.world.physics.probes.stability_causes import placement
        model = mj.MjModel.from_xml_string('''<mujoco><worldbody>
            <body name="tray" pos="0 0 .1"><freejoint/><geom type="box" size=".5 .5 .1"/></body>
            <body name="jar" pos="0 0 .25"><freejoint/><geom type="box" size=".03 .03 .05"/>
            <geom type="box" size=".15 .15 .05" contype="0" conaffinity="0"/></body>
            </worldbody></mujoco>''')
        start, end = mj.MjData(model), mj.MjData(model)
        def cause(height, support_shift=0):
            start.qpos[9] = height
            mj.mj_forward(model, start)
            mj.mj_copyData(end, model, start)
            end.xpos[1, 0] += support_shift
            return placement(model, start, end, 2, 0, {}, .001)
        self.assertIn('no supporting contact above tray', cause(.35))
        self.assertIn('starts interpenetrating tray by 5.0 mm', cause(.245))
        self.assertIn('resting on tray, which moves', cause(.24999, .02))
        self.assertIn('collider is narrower than the visual on tray', cause(.24999))
        self.assertIn('slips from tray', placement(model, start, end, 2, 1, {}, .001))
        model.geom_size[2, :2] = .03
        model.geom_aabb[2, 3:5] = .03
        self.assertEqual(cause(.24999), 'unstable contact on tray.')
        end.subtree_com[2, 0] = .5
        self.assertIn('centre of mass leaves its contact base on tray', placement(model, start, end, 2, 0, {}, .001))

    def test_nonfinite_contact_causes(self):
        from ars.world.physics.probes.stability_causes import nonfinite
        model = mj.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="tray"><freejoint/><geom type="box" size=".2 .2 .02" mass="100"/></body>
          <body name="fruit" pos="0 0 .038"><freejoint/><geom type="sphere" size=".02" mass=".01"/></body>
          </worldbody></mujoco>''')
        start = mj.MjData(model)
        end = mj.MjData(model)
        end.qvel[6] = float('nan')
        for height, cause in ((.038, 'deep initial penetration with tray.'), (.03999, 'extreme mass ratio with tray.')):
            start.qpos[9] = height
            mj.mj_forward(model, start)
            self.assertEqual(nonfinite(model, end, {}, start), 'fruit has a non-finite pose or velocity: '+cause)

    def test_fruit_baked_on_add_long_watch_reload_and_seal(self):
        from ars.agent_workflows_verified.scene_tools.lib import write_pack
        from ars.base.project.bundle import open_scene
        from ars.base.project.loading import load_project
        from ars.front.agent_terminal.tools.line_sim import apply_settle
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = scene(root, .1)
            raw = repo.scene()
            raw['bodies'] = []
            raw['statics'] = []
            raw['implicit_ground'] = True
            raw['contact_gap'] = 0
            raw['objects'] = []
            walls = ''.join(f'<geom name="wall{i}" pos="{x} {y} .07" type="box" size="{sx} {sy} .06"/>'
                            for i, (x,y,sx,sy) in enumerate(((.12,0,.01,.12),(-.12,0,.01,.12),
                                                             (0,.12,.12,.01),(0,-.12,.12,.01))))
            for name, parts, z in [('bowl','<freejoint name="bowl_free"/><geom name="base" type="box" size=".13 .13 .015" mass="10"/>'+walls,.015),
                                   ('fruit','<freejoint name="fruit_free"/><geom name="fruit" type="sphere" size=".035"/>',.35)]:
                (repo.root/name).mkdir()
                entry = f'{name}/model.xml'
                (repo.root/entry).write_text(f'<mujoco model="{name}"><worldbody><body name="{name}">{parts}</body></worldbody></mujoco>')
                digest = write_pack(repo.root, name, entry, source="agent")
                raw['objects'].append(dict(name=name, source_root='.', pack=f'packs/{name}/manifest.json',
                                           pack_sha256=digest, position=[0,0,z]))
            repo.scene_json.write_text(json.dumps(raw))
            from ars.front.cli.settle_start import bake
            first = bake(repo.scene_json, ['fruit'], repo.head(), release_height=.4)
            self.assertTrue(first['stable'], first)
            self.assertAlmostEqual(first['positions']['fruit'][2], .065, delta=.002)
            again = bake(repo.scene_json, ['fruit'], repo.head(), release_height=.4)
            self.assertAlmostEqual(first['positions']['fruit'][2], again['positions']['fruit'][2], places=5)
            repo.scene_json.write_text(json.dumps(raw))
            short = apply_settle(repo.scene_json, ['fruit'])
            self.assertAlmostEqual(short['settled']['fruit']['position'][2], .065, delta=.002)
            self.assertAlmostEqual(repo.scene()['objects'][1]['position'][2], .065, delta=.002)
            repo.scene_json.write_text(json.dumps(raw))
            repo.git('add', '.')
            repo.git('commit', '-qm', 'drop into bowl', env=repo._author_env())
            status = StabilityWatch.for_repo(repo).wait()
            self.assertNotIn('coupled', status)
            self.assertIsNone(status['failure'], status)
            self.assertAlmostEqual(status['settled']['fruit']['position'][2], .065, delta=.002)
            self.assertAlmostEqual(load_project(repo.scene_json)[0].objects[1].position[2], .065, delta=.002)
            packed = seal(repo.root, repo.head(), robot_manager=RobotManager, out=root/'fruit.arsscene',
                          validate=lambda *_: None)
            reopened = open_scene(packed['scene'], dest=root/'unpacked')
            self.assertAlmostEqual(json.loads(reopened.read_text())['objects'][1]['position'][2], .065, delta=.002)

    def test_native_retry_and_silent_coupled_fallback(self):
        from unittest.mock import MagicMock, patch
        from ars.front.cli.stability_watch import run
        from ars.agent_workflows_verified.checks.stability import verdict
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            repo = scene(Path(directory), 1)
            watch = StabilityWatch.for_repo(repo)
            tree = repo.tree()
            watch.current.write_text(tree)
            watch.generation.write_text('one')
            proc = MagicMock()
            proc.__enter__.return_value.wait.return_value = 1
            with patch('ars.front.cli.stability_watch.worker_group', return_value=proc) as spawn, \
                    patch('ars.front.cli.stability_watch.SceneRepo.open', return_value=repo), \
                    patch('ars.front.cli.stability_watch.StabilityWatch.for_repo', return_value=watch):
                run(repo.scene_json, tree, 'one')
            self.assertEqual(spawn.call_count, 2)
            self.assertTrue(watch.wait()['coupled'])
            self.assertIsNone(watch.event())
            from ars.base.project.stability import seal_start
            arm = repo.root/'dependencies'/'arm'
            arm.mkdir(parents=True)
            (arm/'arm.xml').write_text('<mujoco/>')
            worker, calls = subprocess.run, []
            def coupled(cmd, *args, **kw):
                if 'stability-coupled' not in cmd:
                    return worker(cmd, *args, **kw)
                calls.append(cmd)  # a robot of an upstream checkout loads only from a Git repository
                self.assertTrue((Path(cmd[-3]).parent/'dependencies'/'arm'/'.git').is_dir())
                Path(cmd[-1]).write_text(json.dumps(dict(reason='block falls near (1.00, 0.00, 1.00): nothing under it.')))
                return SimpleNamespace(returncode=0)
            with patch('ars.base.project.stability.rest_record', return_value=watch.wait()), \
                    patch('ars.base.process.stability.StabilityWatch.for_repo', return_value=watch), \
                    patch('ars.base.project.stability.subprocess.run', side_effect=coupled):
                changed, rest = seal_start(repo, 'f'*40, Path(directory), repo.scene_json,
                                           dict(robots=[dict(source_root='dependencies/arm')]))
                self.assertFalse(changed)
                self.assertEqual(rest['verdict'], 'fail')
                self.assertIn('block falls near', rest['reason'])
                self.assertEqual(len(calls), 1)
            ctx = SimpleNamespace(ws=repo, tree=tree)
            with patch('ars.agent_workflows_verified.checks.stability.StabilityWatch', return_value=watch):
                self.assertIsNone(verdict(ctx, 'PHY-02a', 'mj')['reason'])

    def test_side_contact_on_child_braces_free_root(self):
        from ars.world.physics.probes.stability import support_bodies
        model = mj.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="wall" type="box" pos=".15 0 .5" size=".05 .1 .2"/>
          <body pos="0 0 .5"><freejoint/><geom size=".02"/>
            <body pos=".08 0 0"><joint type="hinge"/><geom size=".021"/></body>
          </body></worldbody></mujoco>''')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self.assertEqual(support_bodies(model, data)[1], {-1})
        data.qpos[0] -= .01
        mj.mj_forward(model, data)
        self.assertNotIn(1, support_bodies(model, data))

    def test_coupled_rest_on_container_or_liquid(self):
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.ars import coupled_rest
        ctx = SimpleNamespace(scene={'implicit_ground': False}, thresholds={'PHY-02': LIMITS})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(filename, z, speed, supports):
                state = dict(body_names=['tool/base'], free_root_bodies=[0],
                             body_q=[[0, 0, z, 0, 0, 0, 1]], body_qd=[[0, 0, speed, 0, 0, 0]],
                             rest_supports={'tool/base': supports})
                (root / filename).write_text(json.dumps(state))
            for support in ('vessel/link', 'fluid'):
                save('initial.json', .8, 0, [support])
                save('state-45.json', .79, 0, [support])
                for speed, partners, verdict in [(0, [support], 'pass'), (.2, [support], 'fail'), (0, [], 'fail')]:
                    save('state.json', .79, speed, partners)
                    row = coupled_rest(ctx, {'run50:cpu': dict(ok=True, artifact=root)}, {'cpu': 50})
                    self.assertEqual(row['verdict'], verdict, row)
                    self.assertEqual(row['measure']['supports']['tool/base']['initial'], [support])

    def test_liquid_spacings_probe_matches_seeding(self):
        # PHY-02b reads liquid spacings in the ARS candidate (checks/task_probe.py), the same values seeding uses.
        import subprocess, sys
        from ars.agent_workflows_verified.checks.task_probe import PROBE
        from ars.base.contracts.scene.particles import parse_particles
        from ars.world.physics.core.particles.seeding import recipe
        particles = [dict(name='water', material='water', fill=dict(container='cup', volume_ml=150)),
                     dict(name='fine', material='water', spacing_m=.004, fill=dict(container='cup', volume_ml=40))]
        done = subprocess.run([sys.executable, '-B', '-c', PROBE], capture_output=True, text=True,
                              input=json.dumps({'operation': 'liquid_spacings', 'particles': particles}))
        expected = {e.name: recipe(e)[1] for e in parse_particles({'particles': particles})['particles']}
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(json.loads(done.stdout), expected)
        self.assertEqual(set(expected), {'water', 'fine'})

    def test_liquid_counterflow_reports_kinetic_energy(self):
        from ars.agent_workflows_verified.checks.coupled_support import soft_lines
        span = dict(name='pool', start=0, end=3)
        for speed, state in ((.02, 'quiet'), (.2, 'flowing')):
            sample = dict(particle_spans=[span], particle_flags=[1, 1, 0],
                          particle_q=[[0, 0, 0]] * 3,
                          particle_qd=[[speed, 0, 0], [-speed, 0, 0], [10, 0, 0]])
            tail = dict(sample, time_s=0.)
            final = dict(sample, time_s=.1, particle_q=[[.01, 0, 0], [-.01, 0, 0], [0, 0, 0]])
            lines, kinetic = soft_lines(tail, tail, final, {'pool': .005})
            self.assertFalse(lines)
            self.assertEqual(kinetic['pool']['state'], state)
            self.assertAlmostEqual(kinetic['pool']['specific_kinetic_energy_j_kg'], .5 * speed**2)
            self.assertIn('material keeps moving', soft_lines(tail, tail, final, {})[0]['pool'])

    def test_coupled_retry(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks.ars import coupled_rest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = dict(body_names=[], body_q=[], particle_q=[[0,0,.1]], particle_qd=[[0,0,0]],
                         particle_spans=[dict(name='drape', start=0, end=1)])
            (root/'initial.json').write_text(json.dumps(state))
            state['particle_q'] = [[0,0,.05]]
            (root/'state.json').write_text(json.dumps(state))
            (root/'state-45.json').write_text(json.dumps(state))
            ctx = SimpleNamespace(scene={'cloths':[dict(name='drape')]}, thresholds={'PHY-02':LIMITS})
            for ok, expected in [(True, 'pass'), (False, 'n/a')]:
                retry = Mock(return_value=(ok, dict(artifact_path=root), '', 'unavailable', None))
                result = coupled_rest(ctx, {}, {'cpu':50}, retry)
                retry.assert_called_once_with('cpu', 50)
                self.assertEqual(result['verdict'], expected)
                self.assertIsNone(result['reason'])
