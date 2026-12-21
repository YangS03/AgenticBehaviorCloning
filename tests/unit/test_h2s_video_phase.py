"""human2sim phase 1, video analysis first (recon_agent/video_analysis.py, pipeline.py Pipeline._video_phase): the
phase-1 prompt, the minimal file and inventory checks, the phase-2 start line, the per-session withheld tool classes and the driver's
phase routing with stand-in editors."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.agent_workflows_verified.driver import run_profile
from ars.agent_workflows_verified.driver.stage import BudgetLimit, Stage, phase_records
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.flows.human2sim.flow import VIDEO_PHASE
from ars.agent_workflows_verified.flows.human2sim.checks import records
from ars.agent_workflows_verified.driver import session
from ars.agent_workflows_verified.flows.human2sim.checks import inventory, video_analysis
from ars.agent_workflows_verified import blocks
from ars.base.contracts.agent import budgets, docs_index
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import ArsTools, rules
from ars.agent_workflows_verified.flows.human2sim import flow as h2s_flow
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow
from ars.agent_workflows_verified.driver import stage as driver_stage

SPEC = dict(status='provisioned', reason='fixture', robots=[dict(scene=dict(name='robot_1', pack='packs/x'))])
GOOD = """## Understanding
The person screws the lid onto the jar. At the end the jar is closed.

## Steps
1. Frames 120-245: the right hand turns the lid three times.
   Contacts: right hand, lid, frames 120-245, the lid goes down.
   End state: The lid sits on the jar.

## Work sites
- One site, frames 0-300.

## Appearance
- One ceiling lamp above the table, warm white; soft shadows; matte wood table.

## Open questions
- The thread pitch is hidden.
"""
INVENTORY = dict(schema=inventory.SCHEMA, objects=[dict(id='jar', role='touched'),
                                                    dict(id='lid', role='driven', parts=[dict(id='rim')])],
                 contacts=[dict(id='c1', object='lid', hand='right'), dict(id='c2', object='lid/rim', hand='left')])


def write_inventory(records_dir, data=INVENTORY):
    path = Path(records_dir) / inventory.NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding='utf-8')
    return path


def temp_dir(test, prefix):
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ.get('ARS_TEST_TMP')))
    test.addCleanup(shutil.rmtree, path, True)
    return path


class AnalysisCheck(unittest.TestCase):
    def setUp(self):
        self.path = temp_dir(self, 'h2s-va-') / video_analysis.NAME
        write_inventory(self.path.parent)

    def check(self, text):
        self.path.write_text(text, encoding='utf-8')
        return video_analysis.problems(self.path)

    def test_good_file_passes(self):
        self.assertEqual(self.check(GOOD), [])

    def test_missing_file(self):
        self.assertEqual(video_analysis.problems(self.path), [f'{self.path} does not exist'])

    def test_each_missing_part_is_named(self):
        self.assertEqual(self.check(GOOD.replace('## Work sites', '## Sites')), ['no `## Work sites` heading'])
        self.assertEqual(self.check(GOOD.replace('## Appearance', '## Look')), ['no `## Appearance` heading'])
        self.assertEqual(self.check(GOOD.replace('The person screws the lid onto the jar. At the end the jar is closed.', '')),
                         ['`## Understanding` is empty'])
        self.assertEqual(self.check(GOOD.replace('Frames 120-245: the', 'The').replace(', frames 120-245', '')),
                         ['step 1 has no frame numbers'])
        self.assertEqual(self.check(GOOD.replace('End state: The lid', 'The lid')), ['step 1 has no `End state:` line'])
        no_steps = GOOD.split('## Steps')[0] + '## Steps\nThe lid is turned.\n\n## Work sites\n- x\n\n## Appearance\n- z\n\n## Open questions\n- y\n'
        self.assertEqual(self.check(no_steps), ['`## Steps` has no numbered step'])

    def test_every_step_is_checked(self):
        two = GOOD.replace('## Work sites', '2. The left hand lets go.\n\n## Work sites')
        self.assertEqual(self.check(two), ['step 2 has no frame numbers', 'step 2 has no `End state:` line'])

    def test_objects_heading_is_not_required(self):
        """human2sim objects live in evidence/inventory.json; the video text asks for five headings."""
        self.assertNotIn('Objects', video_analysis.HEADINGS)
        self.assertNotIn('## Objects', GOOD)

    def test_inventory_problems_come_with_the_analysis(self):
        write_inventory(self.path.parent, dict(INVENTORY, schema='x'))
        self.assertEqual(self.check(GOOD), ["inventory.json: `schema` is 'x', not 'ars.h2s-inventory.v1'"])
        (self.path.parent / inventory.NAME).unlink()
        self.assertEqual(self.check(GOOD), [f'inventory.json: {self.path.parent / inventory.NAME} does not exist'])


class InventoryCheck(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self, 'h2s-inv-')

    def test_the_video_text_example_passes(self):
        text = blocks.render('flows/human2sim/sessions/video.md', None)
        example = text.split('```json\n', 1)[1].split('```', 1)[0]
        self.assertEqual(self.check(example), [])
        self.assertIn(inventory.SCHEMA, text)

    def check(self, data):
        return inventory.problems(write_inventory(self.root, data))

    def test_good_inventory_passes(self):
        self.assertEqual(self.check(INVENTORY), [])
        self.assertEqual(self.check(dict(INVENTORY, contacts=[])), [])

    def test_missing_and_malformed_files(self):
        self.assertEqual(inventory.problems(self.root / inventory.NAME), [f'{self.root / inventory.NAME} does not exist'])
        self.assertTrue(self.check('{"schema": ')[0].startswith('not valid JSON'))
        self.assertEqual(self.check('[]'), ['not a JSON object'])
        self.assertEqual(self.check(dict(schema=inventory.SCHEMA, objects=[])), ['`objects` is not a non-empty list'])

    def test_object_ids_and_roles(self):
        objects = [dict(id='Jar', role='touched'), dict(id='lid', role='driven'), dict(id='lid', role='support'),
                   dict(role='background'), dict(id='cup', role='tool'), 'plate']
        self.assertEqual(self.check(dict(INVENTORY, objects=objects, contacts=[])), [
            "object 'Jar': `id` is not a snake_case name",
            "object 'lid': `id` is used twice",
            'objects[3]: `id` is not a snake_case name',
            "object 'cup': `role` is not one of touched, driven, support, background",
            'objects[5]: `id` is not a snake_case name',
            'objects[5]: `role` is not one of touched, driven, support, background'])

    def test_contacts_name_inventory_objects(self):
        contacts = [dict(id='c1', object='bottle'), dict(id='c2', object='lid/cap'), dict(object='jar/rim'), dict(id='c4')]
        self.assertEqual(self.check(dict(INVENTORY, contacts=contacts)), [
            "contact 'c1': `object` 'bottle' is not an inventory object id",
            "contact 'c2': `object` 'lid/cap' names no part 'cap' of 'lid'",
            "contacts[2]: `object` 'jar/rim' names no part 'rim' of 'jar'",
            "contact 'c4': `object` None is not an inventory object id"])
        self.assertEqual(self.check(dict(INVENTORY, contacts={})), ['`contacts` is not a list'])


class Prompts(unittest.TestCase):
    def setUp(self):
        self.agent = session.Session('video-human-single')

    def video(self):
        return self.agent.video_prompt(inputs_dir='/in', inputs_summary='Task: Close the jar.\nVideo v: 300 frames',
                                       scene_root='/w/scene', analysis='/w/scene/.agent/records/video-analysis.md',
                                       budgets='{"tokens": 50000}')

    def test_phase_one_prompt_has_the_input_and_the_headings_only(self):
        text = self.video()
        for part in ('Close the jar.', '/in', 'Video v: 300 frames', 'rec video strip', 'rec video frames',
                     '/w/scene/.agent/records/video-analysis.md', 'End state:', 'evidence/inventory.json',
                     # the verified video session asks for these five; objects go to inventory.json
                     *(f'`## {h}`' for h in ('Understanding', 'Steps', 'Work sites', 'Appearance', 'Open questions'))):
            self.assertIn(part, text)
        flow = (blocks.ROOT / 'flows/human2sim/FLOW.md').read_text(encoding='utf-8')
        for leak in ('ars_', 'FLOW.md', 'refs/', 'robot_spec', 'rubric', 'task.json', 'HUM-', '{{', '<!--'):
            self.assertNotIn(leak, text)
        self.assertNotIn(flow.splitlines()[0], text)

    def test_understanding_text_has_one_source(self):
        """The whole-video instructions live in the phase-1 prompt; the build flow text points to the file."""
        flow = (blocks.ROOT / 'flows/human2sim/FLOW.md').read_text(encoding='utf-8')
        self.assertNotIn('every action and hand contact', flow)
        self.assertIn('video-analysis.md', flow)
        self.assertIn('every action and hand contact', self.video())

    def test_phase_two_start_line_names_the_analysis(self):
        values = dict(task_text='t', inputs_dir='i', manifest='m', scene_root='/w/scene', output_root='o', env_config='e',
                      robot_spec=SPEC, inputs_summary='{}', budgets={'tokens': 1}, task_path='/w/task.json', handoff_path='/w/handoff.json', plan_store='/w/plan-store', tree_overview='Tree\n- 1 Scene: s')
        text = self.agent.start(temp_dir(self, 'h2s-docs-'), **values)
        self.assertIn(f"Video analysis: `{records.path('/w/scene', video_analysis.NAME)}`", text)
        self.assertIn('edit `video-analysis.md` and log why', text)
        note = self.agent.event('video-analysis-incomplete', state='budget', problems='step 2 has no `End state:` line',
                                path='a.md', prompt='/w/video-analysis.prompt.md')
        text = self.agent.start(temp_dir(self, 'h2s-docs-'), **values, video_analysis='a.md', video_analysis_note=note)
        self.assertIn('Video session stopped early (`budget`: step 2 has no `End state:` line). Finish `a.md` and '
                      '`evidence/inventory.json` per `/w/video-analysis.prompt.md` before building', text)

    def test_real2sim_start_has_no_analysis_line(self):
        values = dict(task_text='t', inputs_dir='i', manifest='m', scene_root='/w/scene', output_root='o', env_config='e',
                      robot_spec=SPEC, inputs_summary='{}', budgets={'tokens': 1}, task_path='/w/task.json', handoff_path='/w/handoff.json', plan_store='/w/plan-store', tree_overview='Tree\n- 1 Scene: s')
        text = session.Session('video-task-tree').start(temp_dir(self, 'r2s-docs-'), **values)
        self.assertNotIn('video-analysis', text)

    def test_build_log_rule_points_to_the_file(self):
        values = dict(task_text='t', inputs_dir='i', manifest='m', scene_root='/w/scene', output_root='o', env_config='e',
                      robot_spec=SPEC, inputs_summary='{}', budgets={'tokens': 1}, task_path='/w/task.json', handoff_path='/w/handoff.json', plan_store='/w/plan-store', tree_overview='Tree\n- 1 Scene: s')
        h2s = self.agent.start(temp_dir(self, 'h2s-docs-'), **values)
        self.assertIn('edit `video-analysis.md` and log why under `## Understanding`', h2s)
        self.assertNotIn('`## Objects`', h2s)  # human2sim objects live in inventory.json
        r2s = session.Session('video-task-tree').start(temp_dir(self, 'r2s-docs-'), **values)
        self.assertIn('`## Objects`', r2s)


class Withheld(unittest.TestCase):
    def test_withheld_classes_are_unlisted_and_refused_with_their_own_message(self):
        access = tags.access(1)._replace(classes=frozenset(), withheld=frozenset(tags.CLASSES))
        self.assertEqual(ArsTools.catalogue(access), [])
        refused = ArsTools.refusal('ars_scene', {}, access)
        self.assertEqual(refused, 'ars_scene: the driver withholds this ARS tool (scene-read) from this session; nothing was changed')
        self.assertIsNone(ArsTools.refusal('ars_scene', {}, tags.access(1)))
        text = rules(access, ars_python='/py')
        self.assertIn('This session has no ARS tools', text)
        self.assertNotIn('ars_scene', text)
        some = tags.access(1)._replace(classes=tags.access(1).classes - {'docs-read'}, withheld=frozenset({'docs-read'}))
        self.assertIn('withholds these ARS tool classes from this session: docs-read', rules(some))


class WithheldService(unittest.IsolatedAsyncioTestCase):
    async def test_service_start_withholds_for_that_session_only(self):
        from ars.front.agent_terminal.session.config import read_config
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from test_agent_tools import FAKE, make_tools
        folder = temp_dir(self, 'h2s-svc-')
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(folder)})
        tools, _, _ = make_tools()
        service = AgentTerminalService(config, {'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}, tools)

        class Backend:  # no Codex process: the session only needs its access and instructions
            def __init__(self, config, argv, emit, ars=None):
                self.ars = ars

            async def start(self):
                pass

            async def close(self):
                pass

        service.classes['codex'], service.located['codex'] = Backend, (['codex'], None)
        service.running = lambda: []
        with self.assertRaisesRegex(ValueError, 'unknown capability classes'):
            await service.start('codex', None, without={'nope'})
        first = await service.start('codex', 1, without='all')
        second = await service.start('codex', 1)
        self.assertEqual((service.sessions[first].access.classes, service.sessions[first].access.withheld),
                         (frozenset(), frozenset(tags.CLASSES)))
        self.assertIn('This session has no ARS tools', service.sessions[first].instructions)
        self.assertEqual(service.sessions[second].access.classes, tags.access(1).classes)
        self.assertEqual(service.sessions[second].access.withheld, frozenset())
        self.assertEqual(service.sessions[first].backend.ars['instructions'], service.sessions[first].instructions)


class Routing(unittest.IsolatedAsyncioTestCase):
    """Pipeline._video_phase and the recon flow with stand-in editor, service and Session pieces."""

    def setUp(self):
        self.root = temp_dir(self, 'h2s-phase-')
        self.scene = self.root / 'workspace/scene'
        self.scene.mkdir(parents=True)
        self.pipeline = object.__new__(Pipeline)
        self.pipeline.agent = session.Session('video-human-single')
        self.pipeline.task_text, self.pipeline.inputs, self.pipeline.ports = 'Close the jar.', self.root / 'in', None
        self.pipeline.limits = budgets.resolve()
        self.stage = Stage(self.root, 'recon', None, self.pipeline.limits)
        self.calls = []

    def editor(self, write=None, tokens=0):
        test = self

        class Service:
            def running(self):return []
            async def interrupt(self, number, if_running=False):test.calls.append(('interrupt', number))
            async def stop(self, number):test.calls.append(('stop', number))

        class Editor:
            identity, service, events = 'ed', Service(), [dict(session=1, kind='error'), dict(session=2, kind='error')]
            stage = self.stage
            turns = 0

            async def start(self, tier, without=()):
                test.calls.append(('start', tier, without))
                return 1

            async def turn(self, session_number, prompt):
                test.calls.append(('turn', prompt[:40]))
                Editor.turns += 1
                self.stage.tokens[('ed', 1, None)] = tokens * Editor.turns
                self.stage.check()
                if write:write(Editor.turns)

            def progress(self):
                path = records.path(test.scene, video_analysis.NAME)
                return path.read_text() if path.is_file() else None

        return Editor()

    def write(self, text):
        path = records.path(self.scene, video_analysis.NAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        write_inventory(path.parent)

    async def phase(self, editor):
        return await h2s_flow.video_session(self.pipeline, self.stage, editor, self.root / 'workspace', self.scene,
                                                dict(inputs_summary='Task: Close the jar.\nVideo v: 300 frames'))

    async def test_complete_phase_withholds_every_class_and_stops_its_session(self):
        editor = self.editor(lambda n: self.write(GOOD), tokens=10)
        record = await self.phase(editor)
        self.assertEqual(record['state'], 'complete')
        self.assertEqual(self.calls[0], ('start', 1, 'all'))
        self.assertTrue(self.calls[1][1].startswith('## Task\nA person performs a task'))
        self.assertEqual(self.calls[-2:], [('interrupt', 1), ('stop', 1)])
        self.assertIs(editor.stage, self.stage)
        self.assertEqual(editor.events, [dict(session=2, kind='error')])
        self.assertEqual(record['usage']['tokens'], 10)
        self.assertEqual(self.stage.tokens[('ed', 1, None)], 10)  # also counted in recon
        prompt = Path(record['prompt']).read_text(encoding='utf-8')
        self.assertIn('Close the jar.', prompt)

    async def test_invalid_file_gets_continue_turns_then_the_build_goes_on(self):
        editor = self.editor(lambda n: self.write(GOOD.replace('End state:', 'Then:')))
        record = await self.phase(editor)
        self.assertEqual(record['state'], 'incomplete')
        self.assertEqual(record['problems'], ['step 1 has no `End state:` line'])
        turns = [c for c in self.calls if c[0] == 'turn']
        self.assertEqual(len(turns), 1 + driver_stage.STALL_TURNS)  # no progress: STALL_TURNS continue turns
        self.assertIn('is incomplete: p', self.pipeline.agent.event('video-analysis-check', path='a', problems='p'))

    async def test_fixed_file_after_a_continue_turn_is_complete(self):
        editor = self.editor(lambda n: self.write(GOOD if n > 1 else '## Understanding\nx\n'))
        self.assertEqual((await self.phase(editor))['state'], 'complete')

    async def test_phase_budget_ends_the_phase_not_the_run(self):
        self.pipeline.limits = budgets.resolve()
        self.pipeline.limits['stages.video_analysis.tokens'] = (5, 'test')
        editor = self.editor(lambda n: None, tokens=10)
        record = await self.phase(editor)
        self.assertEqual(record['state'], 'budget')
        self.assertIn('budget:tokens: used=10 cap=5; limit stages.video_analysis.tokens=5', record['reason'])
        self.assertEqual(record['problems'], [f"{records.path(self.scene, video_analysis.NAME)} does not exist",
                                              f"inventory.json: {records.path(self.scene, inventory.NAME)} does not exist"])
        self.assertEqual(self.calls[-2:], [('interrupt', 1), ('stop', 1)])

    async def test_zero_tokens_skips_the_phase(self):
        self.pipeline.limits['stages.video_analysis.tokens'] = (0, 'test')
        record = await self.phase(self.editor())
        self.assertEqual(record['state'], 'skipped')
        self.assertEqual(self.calls, [])
        self.assertTrue(Path(record['prompt']).is_file())  # the build is told to do it from this prompt

    def test_phase_records_split_the_stage_usage(self):
        phases = {VIDEO_PHASE: dict(state='complete', usage=dict(wall_s=10., tokens=100, turns=2))}
        got = phase_records(phases, dict(wall_s=50., tokens=400, turns=7))
        self.assertEqual(got['build'], dict(usage=dict(wall_s=40., tokens=300, turns=5)))
        self.assertEqual(got[VIDEO_PHASE]['state'], 'complete')

    def test_budget_default(self):
        self.assertEqual(budgets.section(budgets.resolve(), 'stages.video_analysis'),
                         dict(tokens=50000, turns=200, wall_s=None, max_resumes=3))


class Recon(unittest.IsolatedAsyncioTestCase):
    """human2sim's recon runs phase 1 before the build session and before any ARS doc is rendered; real2sim's build
    session (real2sim flow.build_session) has no phase 1."""

    async def build(self, profile):
        root = temp_dir(self, 'h2s-recon-')
        workspace = root / 'workspace'
        workspace.mkdir()
        calls, built = [], {}
        pipe = object.__new__(Pipeline)
        pipe.agent, pipe.route_source = session.Session(profile), 'override'
        pipe.profile = dict(behaviour_scripts=True, plan=False)
        pipe.ports = SimpleNamespace(renderer_choice=lambda ordinal=0: SimpleNamespace(line=lambda: "RENDERER-LINE"))

        async def video_session(run, stage, editor, workspace, scene, values):
            calls.append(('phase1', (workspace / 'agent').exists(), os.environ.get(docs_index.ENV)))
            return dict(state='incomplete', file='a.md', prompt='p.md', problems=['no `## Steps` heading'])

        def recon_prompt(run, profile, values, workspace, store, handoff, profile_values=None):
            calls.append(('render', values.get('video_analysis'), values.get('video_analysis_note', '')[:27]))
            (workspace / 'agent').mkdir(exist_ok=True)
            return 'PROMPT'

        class Editor:
            directory = workspace

            async def start(self, tier, without=(), delegation=None):
                calls.append(('start', tier, without, os.environ.get(docs_index.ENV)))
                built.update(delegation=delegation)
                return 7

            async def build_handoff(self, number, prompt, handoff, fields=()):
                built.update(number=number, prompt=prompt)
                return {}

        @asynccontextmanager
        async def editor(run, stage, scene, cwd, plan=None):
            yield Editor()

        class Built(Exception):
            """Ends the recon after the build handoff."""

        async def recon_workspace(run, stage, **options):
            return workspace, workspace / 'scene', 's', workspace / 'h.json', {}, None

        stage = SimpleNamespace(run_dirs=[])
        with mock.patch.dict(os.environ):
            os.environ.pop(docs_index.ENV, None)
            if pipe.agent.workflow == 'human2sim':
                with mock.patch.multiple(h2s_flow, recon_workspace=recon_workspace, route_choices=mock.Mock(),
                        open_editor=editor, video_session=video_session, recon_prompt=recon_prompt,
                        agent_trials=mock.AsyncMock(side_effect=Built)):
                    with self.assertRaises(Built):
                        await h2s_flow.recon(pipe, stage)
                self.delegation = built['delegation']
                return workspace, stage, calls, built['number'], built['prompt']
            with mock.patch.multiple(r2s_flow, open_editor=editor, recon_prompt=recon_prompt):
                async with AsyncExitStack() as editors:
                    _, number, prompt = await r2s_flow.build_session(pipe, stage, editors, workspace, workspace / 'scene',
                                                                      's', workspace / 'h.json', {})
        return workspace, stage, calls, number, prompt

    async def test_human2sim_runs_phase_one_first(self):
        workspace, stage, calls, number, prompt = await self.build('video-human-single')
        self.assertEqual(calls, [('phase1', False, None), ('render', 'a.md', 'Video session stopped early'),
                                 ('start', 1, (), str(workspace / 'agent'))])
        self.assertEqual((number, prompt), (7, 'PROMPT'))
        self.assertEqual(stage.phases[VIDEO_PHASE]['state'], 'incomplete')
        self.assertIsNotNone(self.delegation)

    async def test_single_worker_build_session_gets_delegation(self):
        # F9: flow.py passes the single-worker variant's delegate config to the build session's start.
        await self.build('video-human-single')
        self.assertTrue(callable(self.delegation['prompt']))
        given = dict(worker_id='w1', branch='b', base='HEAD', brief='x', scope='all', budget_tokens=1, timeout_s=1,
                     result_path='r.json', frames='none', inputs_dir='i', role=None)
        self.assertIn('- Renderer here: RENDERER-LINE', self.delegation['prompt'](given))  # ports.renderer_choice

    async def test_real2sim_keeps_one_session_and_no_phase(self):
        _, stage, calls, number, prompt = await self.build('video-task-tree')
        self.assertEqual([c[0] for c in calls], ['render', 'start'])
        self.assertFalse(hasattr(stage, 'phases'))


class Profile(unittest.TestCase):
    def test_profile_shows_both_phases(self):
        recorder = run_profile.Recorder(clock=lambda: 100.)
        phases = phase_records({VIDEO_PHASE: dict(state='budget', usage=dict(wall_s=10., tokens=100, turns=2, output=100))},
                               dict(wall_s=50., tokens=400, turns=7, output=400))
        summary = dict(stages=dict(recon=dict(state='succeeded', started_at=0., finished_at=50., phases=phases,
                                              usage=dict(tokens=400, turns=7, output=400))))
        out = temp_dir(self, 'h2s-profile-')
        recorder.write(SimpleNamespace(out=out, summary=summary))
        stages = json.loads((out / 'profile.json').read_text(encoding='utf-8'))['stages']
        self.assertEqual(stages['recon/video_analysis']['state'], 'budget')
        self.assertEqual(stages['recon/video_analysis']['output'], 100)
        self.assertEqual(stages['recon/build']['output'], 300)
        self.assertEqual(stages['recon/build']['state'], 'succeeded')
        self.assertIn('recon/build', (out / 'profile.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
