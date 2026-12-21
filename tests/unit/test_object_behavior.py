"""Object behaviour (behaviour sidecar, script loading, state, opt-in records, object_state goals); runtime in
tests/integration/test_special_objects.py."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.scene.behavior import ObjectBehavior
from ars.base.contracts.scene.config import SceneConfig

SCRIPT = 'API_VERSION = 1\n\n\ndef step(ctx):\n    ctx.state["count"] += 1\n'
BEHAVIOR = dict(schema='ars.object-behavior.v1', state=[dict(name='count', initial=0, lower=0, upper=3)],
                constraints=[dict(id='latch', type='weld', body2='box/lid', active=False),
                             dict(id='gear', type='joint', joint1='box/a', joint2='box/b', polycoef=[0, 2, 0, 0, 0])],
                drives=[dict(joint='box/a', ke=10, kd=1)])


def scene(behavior, **extra):
    return dict(schema_version=1, solver='mujoco', bodies=[dict(name='o', position=[0, 0, 1], half_extents=[.1, .1, .1])],
                behavior=behavior, **extra)


class ObjectBehaviorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / 'b.py').write_bytes(SCRIPT.encode('utf-8'))
        self.script = dict(path=str(self.tmp / 'b.py'), sha256=hashlib.sha256(SCRIPT.encode()).hexdigest(), params={'k': 1})

    def test_contract(self):
        config = SceneConfig.from_dict(scene({**BEHAVIOR, 'script': self.script}))
        self.assertEqual(config, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        self.assertNotIn('behavior', SceneConfig.from_dict(scene(None)).to_dict())
        bad = [dict(state=[dict(name='a'), dict(name='a')]),
               dict(constraints=[dict(id='w', type='weld', body1='box/a')]),
               dict(constraints=[dict(id='j', type='joint', joint1='box/a')]),
               dict(constraints=[dict(id='w', type='slider', body2='box/a')]),
               dict(drives=[dict(joint='box/a', ke=0, kd=1)]),
               dict(script=dict(path='b.py', sha256=self.script['sha256']))]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                SceneConfig.from_dict(scene({**BEHAVIOR, **change}))
        with self.assertRaisesRegex(ValueError, 'MuJoCo'):
            SceneConfig.from_dict({**scene(BEHAVIOR), 'solver': 'featherstone'})

    def test_look(self):
        look = [dict(state='count', levels=[1, 2], shapes='box/*/lid', materials=[{}, {'base_color': [1, 0, 0]}, {'roughness': .2}]),
                dict(state='count', levels=[1], shapes='box/*/foam', visible=[False, True]),
                dict(state='count', levels=[1], light=dict(type='point', position=[0, 0, 1], range=2, color=[1, 1, 1],
                                                           intensity_cd=3), intensity=[0, 1])]
        behavior = ObjectBehavior.from_dict({**BEHAVIOR, 'look': look})
        self.assertEqual(behavior, ObjectBehavior.from_dict(json.loads(json.dumps(behavior.to_dict()))))
        self.assertEqual(behavior.bands({}), (0, 0, 0))
        self.assertEqual(behavior.bands({'count': 1}), (1, 1, 1))
        self.assertEqual(behavior.bands({'count': 2.5}), (2, 1, 1))
        bad = [dict(look[0], state='other'), dict(look[0], levels=[2, 1]), dict(look[0], materials=[{}, {}]),
               dict(look[0], visible=[True, True, True]), dict(look[1], shapes=''), dict(look[2], shapes='box/*/lid'),
               dict(look[1], visible=[0, 1]), dict(look[0], materials=[{}, {}, {'base_color_texture': {'path': 'x.png'}}])]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                ObjectBehavior.from_dict({**BEHAVIOR, 'look': [row]})

    def test_robot_parts_rejected(self):
        arm = [dict(name='box', pack=str(self.tmp / 'packs/arm.json'), pack_sha256='0' * 64, source_root=str(self.tmp / 'packs'))]
        weld = dict(BEHAVIOR, constraints=[dict(id='grip', type='weld', body1='box/hand', body2='o')], drives=[])
        drive = dict(BEHAVIOR, constraints=[], drives=[dict(joint='box/a', ke=10)])
        for behavior in (weld, drive):
            with self.subTest(behavior=behavior), self.assertRaisesRegex(ValueError, 'robot parts'):
                SceneConfig.from_dict(scene(behavior, model_robots=arm))
        SceneConfig.from_dict(scene(BEHAVIOR))  # the same names on an object instance are fine

    def test_script_cannot_push_robots(self):
        from ars.world.physics.effects.common.scene_rules.behavior import Context
        rt = SimpleNamespace(dt=.01, params={}, view=None, robots={'arm'}, body=lambda name: 0, forces={},
                             targets={'box/a': 4}, target_writes={})
        ctx = Context(rt, None, None, 0)
        with self.assertRaisesRegex(ValueError, 'robot'):ctx.apply_force('arm/hand', (0, 0, 1))
        with self.assertRaisesRegex(ValueError, 'declared drive'):ctx.set_target('arm/j1', 0)
        ctx.apply_force('box/lid', (0, 0, 1))
        ctx.set_target('box/a', .5)
        self.assertEqual((rt.forces[0][2], rt.target_writes), (1., {4: .5}))

    def test_sidecar_resolution(self):
        from ars.base.project.loading import resolve_behavior
        (self.tmp / 'scene.json').write_text('{}', encoding='utf-8')
        (self.tmp / 'behavior.json').write_text(json.dumps({**BEHAVIOR, 'script': {'path': 'b.py'}}), encoding='utf-8')
        resolved = resolve_behavior('behavior.json', self.tmp / 'scene.json')
        self.assertEqual(resolved['script']['sha256'], self.script['sha256'])
        self.assertEqual(Path(resolved['script']['path']), self.tmp / 'b.py')
        self.assertTrue(Path(resolved['script']['path']).is_absolute())
        for value, message in [({'script': {'path': '../b.py'}}, 'inside the scene'),
                               ({'script': {'path': 'b.py', 'sha256': '0' * 64}}, 'mismatch'),
                               ('../behavior.json', 'inside the scene')]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                resolve_behavior(value, self.tmp / 'scene.json')
        # The resolved inline form (SceneConfig.to_dict, the scene tools' candidate) keeps its absolute pinned path.
        self.assertEqual(resolve_behavior(resolved, self.tmp / 'build/scene.json')['script'], resolved['script'])

    def test_sidecar_script_outside_scene_is_refused_at_load(self):
        from ars.base.project.loading import resolve_behavior
        scene_dir = self.tmp / 'scene'
        (scene_dir / 'lathe').mkdir(parents=True)
        (scene_dir / 'scene.json').write_text('{}', encoding='utf-8')
        for path in (str(self.tmp / 'b.py'), str(scene_dir / 'lathe/b.py')):  # absolute, outside or inside
            (scene_dir / 'lathe/b.py').write_bytes(SCRIPT.encode('utf-8'))
            (scene_dir / 'lathe/behavior.json').write_text(json.dumps(
                {**BEHAVIOR, 'script': {'path': path, 'sha256': self.script['sha256']}}), encoding='utf-8')
            with self.subTest(path=path), self.assertRaisesRegex(
                    ValueError, r'named in lathe/behavior.json\) must be inside the scene directory .*relative to the '
                                r'sidecar\. Seal packs only files inside the scene repository\. Move each file'):
                resolve_behavior('lathe/behavior.json', scene_dir / 'scene.json')
        (scene_dir / 'lathe/behavior.json').write_text(json.dumps({**BEHAVIOR, 'script': {'path': 'b.py'}}), encoding='utf-8')
        self.assertEqual(resolve_behavior('lathe/behavior.json', scene_dir / 'scene.json')['script']['sha256'],
                         self.script['sha256'])

    def test_script_and_state(self):
        from ars.base.contracts.scene.behavior import Script
        from ars.world.physics.effects.common.scene_rules.behavior import State, load_script
        behavior = ObjectBehavior.from_dict(BEHAVIOR)
        values = np.zeros(1)
        state = State(behavior, values)
        state['count'] = 7
        self.assertEqual(values[0], 3)
        with self.assertRaises(ValueError):state['count'] = float('nan')
        self.assertTrue(callable(load_script(Script(**self.script)).step))
        (self.tmp / 'b.py').write_text(SCRIPT.replace('= 1', '= 2'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256'):load_script(Script(**self.script))
        changed = hashlib.sha256((self.tmp / 'b.py').read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'API_VERSION'):load_script(Script(str(self.tmp / 'b.py'), changed))

    def test_opt_in_records(self):
        from ars.world.robots.ik.records import record_objectives
        config = SceneConfig.from_dict(scene({**BEHAVIOR, 'script': self.script}))
        run = self.tmp / 'run'; run.mkdir()
        written = {}
        context = SimpleNamespace(path=run, write=lambda name, value: written.__setitem__(name, value))
        with self.assertRaisesRegex(ValueError, 'this run does not allow behaviour scripts'):record_objectives(config, context, allowed=False)
        record_objectives(config, context, allowed=True)
        record = written['behavior-script.json']
        self.assertEqual((record['sha256'], record['params']), (self.script['sha256'], {'k': 1}))
        self.assertEqual((run / record['copy']).read_text(encoding='utf-8'), SCRIPT)
        record_objectives(SceneConfig.from_dict(scene(BEHAVIOR)), context, allowed=False)  # no script, no opt-in

    def test_object_state_goal(self):
        from ars.base.records.state import validate_state
        from ars.base.tasks.goals import GoalEvaluator
        from ars.base.tasks.definition import Goal, GoalReferenceError
        bound = SimpleNamespace(bodies=[], objects=[], model_robots=[], robots=[], cloths=[],
                                behavior=ObjectBehavior.from_dict(BEHAVIOR))
        goal = Goal.parse(dict(kind='object_state', subject='count', lower=2, upper=3))
        goal.bind(bound)
        self.assertEqual(Goal.parse(goal.to_dict()), goal)
        self.assertTrue(GoalEvaluator(goal)(dict(object_states={'count': 2.})).success)
        self.assertFalse(GoalEvaluator(goal)(dict(object_states={'count': 1.})).success)
        with self.assertRaisesRegex(GoalReferenceError, r"no such object state.*object states \['count'\]"):
            Goal.parse(dict(kind='object_state', subject='lit', lower=1, upper=1)).bind(bound)
        with self.assertRaisesRegex(ValueError, 'index'):Goal.parse(dict(kind='object_state', subject='count', lower=0, upper=1, index=0))
        state = dict(schema='ars.rigid-state.v1', world_id=0, generation=0, step=0, time_s=0., config_sha256='b' * 64,
                     body_names=['box'], body_q=[[0, 0, 1, 0, 0, 0, 1]], body_qd=[[0] * 6], object_states={'count': 1.})
        validate_state(state)
        for states in ({'count': float('nan')}, ['count'], {'': 1.}):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, 'object'):
                validate_state({**state, 'object_states': states})


if __name__ == '__main__':
    unittest.main()
