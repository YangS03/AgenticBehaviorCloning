"""Agent-facing diagnostics at the card, check, tool and revision boundaries."""
import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from PIL import Image

import test_r2s_video_human as hum
from test_scene_repo import git, make_repo
from ars.agent_workflows_verified.checks import mj, run, static, video
from ars.agent_workflows_verified.checks.common import guarded
from ars.agent_workflows_verified.flows.human2sim.checks import card
from ars.agent_workflows_verified.scene_tools.workspace import Workspace
from ars.base.contracts.agent.recon_log import build_feedback
from ars.base.project.plan import canonical_plan, validate_trial_plan
from ars.base.project.store import ProjectStore
from ars.base.project.scene_repo import SceneRepo
from ars.base.tasks.definition import Goal
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.tools.source_cameras import SourceCameraTools
from ars.front.agent_terminal.tools.source_compare import frame_pairs


class ReconstructionFeedback(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_containment_card_and_trial(self):
        region = dict(box=[.1, .2, .3])
        goal = dict(kind='bodies_in_region', subject=['cup'], frame='tray', region=region, lower=1, stat='fraction')
        step = dict(id='load', text='Load the tray.', video=dict(frames=[1]), goal=goal)
        record = dict(schema=card.SCHEMA, statement='Load the tray.', difficulty='Small target.', human_s=3, steps=[step])
        plan_step = dict(id='load', text=step['text'], keyframes=[], sim_shots=[], key_poses=[], evidence={}, done_when=goal)
        plan = dict(schema='ars.recon-plan.v1', task='load', steps=[plan_step], video=dict(fps=1, sha256='0'*64))
        region['position'] = [0, 0, .1]
        self.assertRegex(str(card.form_problems(record, dict(line_words_max=20))), 'load.*goal.*region')
        with self.assertRaisesRegex(ValueError, 'load.*done_when.*region'):
            canonical_plan(plan)
        goal['position'] = region.pop('position')
        self.assertEqual(card.form_problems(record, dict(line_words_max=20)), [])
        store = ProjectStore.create(self.root/"store", "recon")
        initial = store.put_bytes(canonical_plan(plan))
        task = dict(plan_id=initial, scene_sha256='a'*64, goal=card.goals(record)['load'])
        Goal.parse(task['goal'])
        hashes = dict(task_sha256='b'*64, outcome_sha256='c'*64)
        plan['trial_binding'] = dict(plan_id=initial, **hashes)
        def finalize():
            identity = store.put_bytes(canonical_plan(plan))
            return validate_trial_plan(store, identity, task, dict(schema='ars.episode-outcome.v1', state='succeeded'),
                                       scene_sha256=task['scene_sha256'], **hashes)
        self.assertEqual(finalize(), plan)
        goal['lower'] = .5
        with self.assertRaisesRegex(ValueError, 'changed ordered step Goals'):
            finalize()

    def test_joint_bounds(self):
        fixture = hum.Checker()
        fixture.tmp = self.root
        for bounds, widths in [({'lower': .4}, []), ({'upper': .4}, []),
                               ({'lower': .2, 'upper': .4}, [dict(subject='drawer/slide', half_m=.1)])]:
            goal = dict(kind='object_joint', subject='drawer/slide', **bounds)
            Goal.parse(goal)
            row = fixture.verdicts(fixture.ctx(), hum.GOOD, goal)['HUM-04']
            self.assertEqual(row['verdict'], 'pass', row)
            self.assertEqual(row['measure']['joint_widths'], widths)

    def test_robot_inventory(self):
        folder = self.root / 'sealed/packs/arm'
        folder.mkdir(parents=True)
        (folder/'manifest.json').write_text(json.dumps(dict(entry='arm/model.xml', semantics='semantic.json')))
        (folder/'provenance.json').write_text(json.dumps(dict(files={'arm/model.xml': 'a', 'arm/mesh.obj': 'b'})))
        pack = 'sealed/packs/arm/manifest.json'
        tracked = ['scene.json', pack, 'sealed/packs/arm/semantic.json', 'sealed/packs/arm/provenance.json',
                   'sealed/arm/model.xml', 'sealed/arm/mesh.obj', 'sealed/arm/stray.obj']
        ctx = SimpleNamespace(ws=SimpleNamespace(root=self.root, output_root=self.root/'out'), objects=[],
                              scene=dict(robots=[dict(pack=pack, source_root='sealed')]))
        row, = static.inventory(ctx, tracked=lambda: tracked)
        self.assertEqual(row['measure'], ['unreferenced file sealed/arm/stray.obj'])

    def test_evidence_shapes(self):
        fixture = hum.Checker()
        fixture.tmp = self.root
        for key, item in zip(('human','mapping','bases','outcome','cameras'), sorted(hum.HUM)):
            for value in (['bad'], 'bad'):
                with self.subTest(key=key, value=value):
                    data = dict(hum.GOOD, embodiment=dict(hum.GOOD['embodiment'], **{key:value}))
                    row = fixture.verdicts(fixture.ctx(), data)[item]
                    self.assertEqual(row['verdict'], 'fail', row)
                    self.assertIn('embodiment.' + key + ('[0]' if value == ['bad'] and key != 'human' else ''), row['reason'])
        adj = dict(id='omit', kind='drop_step', text='omit', why='incidental', frames=[1], replaces=['c'])
        self.assertRegex(str(card.adjustment_problems(dict(adjustments=[adj]), [], None, {})), 'omit.*replaces')
        with patch.object(video, 'frame_index'):
            row, = guarded('CAM-02','scene','model',lambda: video.camera_check(None,dict(scale=[{}]),'CAM-02'))
            self.assertIn('scale[0].source', row['reason'])
            data = dict(comparisons=[], frames=[dict(frame=0, usage='held_out', visible=[], excluded=[])])
            row, = guarded('VIS-02','scene','model',lambda: video.visual_check(fixture.ctx(), data, 'VIS-02','scene'))
            self.assertIn('excluded', str(row))
            self.assertNotIn('checker error', str(row))
        with patch.object(video, 'cameras', return_value={}):
            row, = guarded('CAM-01','scene','model',lambda: video.camera_check(None,
                           dict(camera_evidence=dict(level='inferred', cue='edges')), 'CAM-01'))
            self.assertIn('camera_evidence.source', row['reason'])

    def test_comparison_black_view(self):
        source = Image.fromarray(np.indices((64,64)).sum(axis=0).astype('uint8')).convert('RGB')
        stills = []
        for view, image in [('inside',Image.new('RGB',(64,64))), ('front',source)]:
            path = self.root/(view+'.png')
            image.save(path)
            stills.append(dict(view=view, time_s=1, path=path))
        rows, _ = frame_pairs({7:(1,source)}, stills, self.root/'comparison.mp4', [(7,None)])
        self.assertRegex(rows[0]['warning'], 'inside.*frame 7.*mostly black')
        self.assertNotIn('warning', rows[1])

    def test_offset_worst_geom(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom name="visual" type="sphere" size=".02"/>'
            '<geom name="matching" type="sphere" size=".02"/><geom name="offset" type="sphere" size=".02" pos=".1 0 0"/>'
            '</worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        measurement = mj.collider_deviation(model, data, [0], [1,2], [1,2], 1e-5, {})
        self.assertEqual(measurement['worst_geom'], 'offset')
        self.assertAlmostEqual(measurement['deviation_m'], .1, delta=.002)
        self.assertGreater(measurement['sample_world_m'][0], .115)

    def test_fit_requires_seed(self):
        tools = SourceCameraTools()
        tools._repo = lambda: SimpleNamespace(root=self.root)
        with self.assertRaisesRegex(ToolError, 'seed.*intrinsics.*pose'):
            asyncio.run(tools.ars_camera_fit(correspondences=[], intrinsics={}))

    def test_seal_run_directory(self):
        ws = Workspace.__new__(Workspace)
        ws.root = self.root/'scene'
        ws.config = dict(output_root=str(self.root/'checks'), scene_id='scene')
        commit = 'a'*40
        episode = self.root/'episode'
        episode.mkdir()
        episode.chmod(0o555)
        self.addCleanup(episode.chmod, 0o755)
        ctx = SimpleNamespace(ws=ws, run_dir=ws.run_dir(commit), commit=commit, tree='b'*40)
        out = io.StringIO()
        with patch.object(run,'Context',return_value=ctx), contextlib.redirect_stdout(out):
            run.run(ws.root, [], rubric=None)
        path = Path(out.getvalue().split('outputs: ')[1].strip())/'inputs/task.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"rule_reasons":{}}')
        self.assertEqual(video.evidence(ctx, 'task'), {'rule_reasons':{}})
        self.assertFalse(list(episode.iterdir()))
        repo = Path(__file__).resolve().parents[2]
        for name in ('docs/architecture/agent-workflows/seal.md','src/ars/agent_workflows_verified/refs/trial.md'):
            guidance = (repo/name).read_text()
            self.assertIn('outputs:', guidance)
            self.assertIn('read-only', guidance)

    def test_missing_builds_and_records(self):
        import shutil
        root = make_repo()
        self.addCleanup(shutil.rmtree, root)
        agent = SceneRepo.open(root/'scene.json').prepare_agent_dir()
        self.assertTrue((agent/'records').is_dir())
        subjects = ['place arm','move fixture','set light']
        for i, subject in enumerate(subjects):
            (root/'edit').write_text(str(i))
            git(root,'add','edit')
            git(root,'commit','-qm',subject)
        (root/'log.md').write_text('## Understanding\nObserved.\n## Build 1\nPlaced arm.\n')
        problems = build_feedback(root,'HEAD',git)['problems']
        for n, rev in [(2,'HEAD~1'),(3,'HEAD')]:
            self.assertIn('Build '+str(n), problems[n-2])
            self.assertIn(git(root,'rev-parse','--short',rev), problems[n-2])
            self.assertIn(subjects[n-1], problems[n-2])
