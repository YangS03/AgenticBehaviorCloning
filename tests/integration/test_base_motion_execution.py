import itertools
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene


class BaseMotionTests(unittest.TestCase):
    def test_fixed_base_excludes_wheel_channels(self):
        from ars.world.physics.control.stack import ControlStack
        repo = Path(__file__).resolve().parents[2]
        for pack_id in ("rainbow-rby1a", "galaxea-r1-pro-whole"):
            with self.subTest(pack=pack_id), tempfile.TemporaryDirectory() as cache:
                pack = repo / "content/robots/mobile_manipulators" / pack_id / "manifest.json"
                robot = dict(name="arm", pack=str(pack), source_root=str(pack.parent), pack_sha256=digest(pack), base="fixed")
                config = SceneConfig.from_dict(dict(schema_version=1, solver="mujoco", bodies=[], model_robots=[robot]))
                ex = compile_scene(config, device=os.environ.get("ARS_TEST_DEVICE", "cpu"), use_cuda_graph=False, cache=Path(cache))
                try:
                    binding = ex.model_bindings[0]
                    wheels = binding.semantics["channels"]["base"]["actuators"]
                    self.assertEqual(set(ControlStack.of(ex).joints("arm").names), set(binding.actuators) - set(wheels))
                finally:
                    ex.close()

    def test_chassis_reaches_and_refuses_sweep_and_limit(self):
        repo = Path(__file__).resolve().parents[2]
        for name,mode in [('stanford-tidybot-plus-plus','dynamic_planar'), ('agilex-tracer-v1','physics'),
                          ('agilex-bunker-mini-2','dynamic_planar'), ('neobotix-mpo-700','physics')]:
            with self.subTest(pack=name), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
                root = Path(tmp)
                pack = repo/'content/robots/mobile_bases'/name/'manifest.json'
                ctx = RunContext.create(task_id='base_move',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
                solve = dict(solver_iterations=10) if name == 'neobotix-mpo-700' else {}
                config = SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='mujoco',control_hz=50,substeps=40,
                    statics=[dict(name='barrier',kind='box',position=[.8,0.,.16],half_extents=[.035,.6,.16])],
                    model_robots=[dict(name='pilot',pack=str(pack),source_root=str(pack.parent),
                                       pack_sha256=digest(pack),base=mode)], **solve))
                execution = compile_scene(config,device='cpu',use_cuda_graph=False,cache=ctx.cache)
                service = CommandService(execution,ctx)
                def step(count, before_step, after_step):
                    for i in (itertools.count() if count is None else range(count)):
                        reason = before_step(i)
                        if reason: return reason
                        service.advance_steps(1)
                        reason = after_step(i)
                        if reason: return reason
                service.motion_runner = step
                def move(x,speed,yaw=0.,**options):
                    receipt = service.execute(dict(schema='ars.command.v1',request_id=uuid4().hex,
                        generation=execution.generation,name='base_move',payload=dict(instance='pilot',
                        target=dict(x=x,y=0.,yaw_deg=yaw),speed=dict(lin_m_s=speed),**options)))
                    self.assertEqual(receipt['status'],'APPLIED',receipt)
                    return receipt['data']
                try:
                    self.assertEqual(move(.2,100.)['status'],'limit')
                    blocked = move(1.,.2)
                    self.assertEqual(blocked['status'],'blocked',blocked)
                    self.assertEqual(blocked['sample_range'],[0,0])
                    if name == 'neobotix-mpo-700':
                        service.advance_steps(30)
                        straight = move(.2,.2,timeout_s=30)
                        self.assertEqual(straight['status'],'reached',straight)
                        reached = move(.2,.2,yaw=20.,timeout_s=30)
                    else:
                        reached = move(.2,.2,timeout_s=6)
                    self.assertEqual(reached['status'],'reached',reached)
                    self.assertLess(reached['error']['pos_m'],.01)
                    self.assertGreater(reached['sample_range'][1],0)
                    if name == 'stanford-tidybot-plus-plus':
                        route = move(-.2,.2)
                        self.assertEqual(route['status'],'reached',route)
                finally:
                    service.close()
                    execution.close()

    def test_fixed_floor_object_is_support(self):
        # C4-mobile-sofa: the floor is a scene object without joints (a mocap body in the solver's model) whose tile top
        # is the ground level, with a wall on the same body. Resting on it never blocks; the wall still does.
        import importlib.util
        from unittest.mock import patch
        repo = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location('ex_s1_fixtures', repo/'tests/fixtures/ex_s1_fixtures.py')
        packs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(packs)
        floor = ('<mujoco model="tile_floor"><worldbody><body name="tile_floor">'
                 '<geom name="tiles" type="box" size="3 2 .025" pos="0 0 -.025"/>'
                 '<geom name="wall" type="box" size=".035 .6 .16" pos=".8 0 .16"/></body></worldbody></mujoco>')
        pack = repo/'content/robots/mobile_bases/agilex-tracer-v1/manifest.json'
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            with patch.dict(packs.MODELS, {'t/tile_floor.xml': floor}), \
                    patch.dict(packs.PACKS, {'tile_floor': ('t/tile_floor.xml', {})}):
                fixture = packs.build(root/'packs')
            ctx = RunContext.create(task_id='base_floor',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
            config = SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='mujoco',control_hz=50,substeps=40,
                objects=[packs.instance(fixture,'tile_floor','tile_floor')],
                model_robots=[dict(name='pilot',pack=str(pack),source_root=str(pack.parent),pack_sha256=digest(pack),
                                   base='physics')]))
            execution = compile_scene(config,device='cpu',use_cuda_graph=False,cache=ctx.cache)
            service = CommandService(execution,ctx)
            def step(count, before_step, after_step):
                for i in (itertools.count() if count is None else range(count)):
                    reason = before_step(i)
                    if reason: return reason
                    service.advance_steps(1)
                    reason = after_step(i)
                    if reason: return reason
            service.motion_runner = step
            def move(x):
                receipt = service.execute(dict(schema='ars.command.v1',request_id=uuid4().hex,
                    generation=execution.generation,name='base_move',payload=dict(instance='pilot',
                    target=dict(x=x,y=0.,yaw_deg=0.),speed=dict(lin_m_s=.2),timeout_s=6)))
                self.assertEqual(receipt['status'],'APPLIED',receipt)
                return receipt['data']
            try:
                reached = move(.2)
                self.assertEqual(reached['status'],'reached',reached)
                blocked = move(1.)
                self.assertEqual(blocked['status'],'blocked',blocked)
                self.assertEqual({c['b'] for c in blocked['contacts']},{'tile_floor/tile_floor'})
                self.assertEqual(blocked['reason'],'planned sweep',blocked)
            finally:
                service.close()
                execution.close()

    def test_report_mode_stalls_at_wall(self):
        # on_contact=report: the planned sweep's hit on the barrier is listed, not a refusal; the move executes.
        repo = Path(__file__).resolve().parents[2]
        pack = repo/'content/robots/mobile_bases/agilex-tracer-v1/manifest.json'
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            ctx = RunContext.create(task_id='base_report',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
            config = SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='mujoco',control_hz=50,substeps=40,
                statics=[dict(name='barrier',kind='box',position=[.8,0.,.16],half_extents=[.035,.6,.16])],
                model_robots=[dict(name='pilot',pack=str(pack),source_root=str(pack.parent),pack_sha256=digest(pack),
                                   base='physics')]))
            execution = compile_scene(config,device='cpu',use_cuda_graph=False,cache=ctx.cache)
            service = CommandService(execution,ctx)
            def step(count, before_step, after_step):
                for i in (itertools.count() if count is None else range(count)):
                    reason = before_step(i)
                    if reason: return reason
                    service.advance_steps(1)
                    reason = after_step(i)
                    if reason: return reason
            service.motion_runner = step
            try:
                receipt = service.execute(dict(schema='ars.command.v1',request_id=uuid4().hex,generation=execution.generation,
                    name='base_move',payload=dict(instance='pilot',target=dict(x=1.,y=0.,yaw_deg=0.),speed=dict(lin_m_s=.2),
                                                  on_contact='report')))
                self.assertEqual(receipt['status'],'APPLIED',receipt)
                moved = receipt['data']
                self.assertEqual(moved['status'],'stalled',moved)
                self.assertGreater(moved['sample_range'][1],0)
                self.assertGreater(moved['path_m'],.1)
                hit = [row for row in moved['planned_contacts'] if 'barrier' in row['b']]
                self.assertTrue(hit, moved['planned_contacts'])
                self.assertGreater(hit[0]['path_m'],.3)
                self.assertLess(hit[0]['at']['x'],1.)
            finally:
                service.close()
                execution.close()

    def test_wheel_odometry_resumes_from_checkpoint(self):
        repo = Path(__file__).resolve().parents[2]
        pack = repo/'content/robots/mobile_bases/agilex-tracer-v1/manifest.json'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = RunContext.create(task_id='wheel_checkpoint',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
            config = SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='mujoco',control_hz=50,substeps=40,
                model_robots=[dict(name='pilot',pack=str(pack),pack_sha256=digest(pack),
                                   source_root=str(pack.parent),base='physics')]))
            e = compile_scene(config,device='cpu',use_cuda_graph=False,cache=ctx.cache,checkpoints=True)
            service = CommandService(e,ctx)
            try:
                drive = e.base_drives[0,'pilot']
                state = e.snapshot()
                controls = drive.controls([.1,0.,0.],state['joint_q'],state['joint_qd'],0.,.02)
                action = dict(name='actuators',payload=dict(instance='pilot',values=controls))
                for command, arguments in [('interaction_begin',dict(action=action)),
                                            ('interaction_update',dict(action=action,sequence=0)),('interaction_end',{})]:
                    receipt = service.execute(dict(schema='ars.command.v2',request_id=uuid4().hex,generation=e.generation,
                        name=command,payload=dict(transaction_id='drive',**arguments)))
                    self.assertEqual(receipt['status'],'APPLIED',receipt)
                e.step(10)
                checkpoint = e.capture_checkpoint()
                start = e.snapshot()['model_robots'][0]['base_odometry']
                e.step(10)
                end = e.snapshot()['model_robots'][0]
                self.assertGreater(end['base_odometry']['x'],start['x'])
                e.restore_checkpoint(checkpoint)
                self.assertEqual(e.snapshot()['model_robots'][0]['base_odometry'],start)
                e.step(10)
                restored = e.snapshot()['model_robots'][0]
                for field in ('base_odometry','odometry_twist'):
                    self.assertEqual(restored[field],end[field])
            finally:
                service.close()
                e.close()

    def test_parked_base_brakes_after_object_push(self):
        import json
        import shutil
        import xml.etree.ElementTree as ET
        repo = Path(__file__).resolve().parents[2]
        for name, mode in [('stanford-tidybot-plus-plus', 'dynamic_planar'), ('agilex-tracer-v1', 'physics')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                pack = work/name
                shutil.copytree(repo/'content/robots/mobile_bases'/name, pack)
                manifest = pack/'manifest.json'
                if mode == 'physics':
                    path = pack/json.loads(manifest.read_bytes())['entry']
                    xml = ET.parse(path)
                    for actuator in xml.findall('actuator/velocity'):
                        actuator.tag = 'motor'
                        del actuator.attrib['kv']
                        actuator.set('ctrlrange', actuator.get('forcerange'))
                    xml.write(path)
                    provenance = pack/'provenance.json'
                    info = json.loads(provenance.read_bytes())
                    info['files'][path.relative_to(pack).as_posix()] = digest(path)
                    provenance.write_text(json.dumps(info), encoding='utf8')
                cfg = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=50, substeps=40,
                    bodies=[dict(name='pusher', position=[.5,0.,.16], half_extents=[.08,.12,.15], density=80, friction=.05)],
                    model_robots=[dict(name='base', pack=str(manifest), source_root=str(pack),
                                       pack_sha256=digest(manifest), base=mode)]))
                e = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=work/'cache')
                try:
                    def x():
                        return e.snapshot()['model_robots'][0]['base_pose']['x']
                    e.step(10)
                    start = x()
                    model, data = e.solver.mj_model, e.solver.mj_data
                    import mujoco
                    pusher, = [i for i in range(1, model.nbody) if model.body(i).name.endswith('pusher')]
                    joint = model.body_jntadr[pusher]
                    self.assertEqual(model.jnt_type[joint], mujoco.mjtJoint.mjJNT_FREE)
                    newton_joint = int(e.solver.mjc_jnt_to_newton_jnt.numpy().reshape(-1)[joint])
                    dof = int(e.model.joint_qd_start.numpy()[newton_joint])
                    e.state_0.joint_qd[dof:dof+1].assign([-3.])
                    data.qvel[model.jnt_dofadr[joint]] = -3.
                    e.step(175)
                    braked = x()
                    e.step(100)
                    self.assertGreater(abs(braked-start), .001)
                    self.assertLess(abs(braked-start), .15)
                    self.assertLess(abs(x()-braked), .001)
                finally:
                    e.close()

    def test_fixed_recording_matches_main_file_set(self):
        import asyncio
        import json
        from types import SimpleNamespace
        from ars.front.editor.episode import Episode
        from unittest.mock import AsyncMock
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            episode = Episode(None, pause=AsyncMock(), broadcast=AsyncMock())
            from ars.world.robots.library.catalog import library_pack, pack_source_root
            pack = library_pack('so101') / 'manifest.json'
            source = pack_source_root(pack)
            config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=[],
                model_robots=[dict(name='arm', pack=str(pack), source_root=str(source), pack_sha256=digest(pack))]))
            e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=path/'cache')
            try:
                e.step()
                episode.sample = e.snapshot()
            finally:
                e.close()
            row, = episode.sample['model_robots']
            self.assertFalse({'support_class', 'base_mode', 'base_pose', 'base_twist', 'base_odometry'} & row.keys())
            episode.id, episode.directory = 'fixed', path
            # The worker's trial end (app.evaluation.trial): records the sample, writes the samples and base tracks.
            from ars.base.records.samples import SampleColumns, write_base_tracks, write_columns
            columns = SampleColumns();columns.append(episode.sample)
            def end(*args, **options):
                write_columns(path/'episode-fixed-samples.npz', columns)
                tracks = write_base_tracks(path, 'episode-fixed-samples', columns.samples(('model_robots', 'time_s')))
                return dict(status='READY', data=dict(verdict=None, sample=episode.sample, goal_results={},
                                                      goal_evaluation=None, base_tracks=tracks))
            episode.record_samples, episode.watch = True, SimpleNamespace(exchange=end, close=lambda: None)
            asyncio.run(episode.finish('succeeded', 'success', None, {}))
            self.assertEqual(sorted(p.name for p in path.iterdir() if p.is_file()),
                             ['episode-fixed-outcome.json', 'episode-fixed-samples.npz'])
            expected = dict(schema='ars.episode-outcome.v1', episode_id='fixed', state='succeeded',
                            reason='success', coord=None, usage={})
            self.assertEqual((path/'episode-fixed-outcome.json').read_text(),
                             json.dumps(expected, indent=2) + '\n')
