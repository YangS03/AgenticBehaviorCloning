"""base.contracts.learning.reset_set and base.contracts.learning.rl_task: engine-free RL specs (ars.reset-set.v4, ars.rl-task.v3)."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import unittest

from ars.base.contracts.learning import reset_set, rl_task
from ars.base.contracts.learning.reset_set import StateLayout, layout_difference, reset_set_sha256, state_row, validate_reset_set
from ars.base.contracts.learning.rl_task import rl_task_sha256, validate_rl_task

SRC = Path(__file__).resolve().parents[2] / 'src/ars'
SHA = '0' * 64
PINNED_SHA = '772224a3efb1928bd4471d021d50d11d7508c0b5b3dd5e991c5188787a4059c5'  # canonical JSON of task() below
NAMES = dict(bodies=['arm/link', 'cube'], joints=[['cube_free', 7, 6], ['arm/j1', 1, 1], ['arm/j2', 1, 1]],
             actuators=['arm/a', 'arm/b'])
LAYOUT = dict(bodies=2, coords=9, dofs=8, actuators=2, names=NAMES)


def manifest():
    index = [dict(id=i, family='replay' if i < 2 else 'reaching', state='dynamic' if i == 0 else 'rest',
                  provenance={'t_s': i * .1}) for i in range(3)]
    return dict(schema='ars.reset-set.v4', scene_sha256=SHA, task_sha256=None, seed=17, layout=dict(LAYOUT),
                families=dict(replay=dict(count=2, params=dict(replay_report=SHA, every_k=1)), reaching=dict(count=1)),
                validation=dict(max_initial_penetration_m=.001, settle_steps=50, finite=True),
                states=dict(path='objects/states.npz', sha256=SHA, count=3), index=index,
                rejections=dict(reaching=dict(penetration=4)))


def snapshot(world=1):
    # The ars.robot-state.v6 record WorldExecution.snapshots() returns for one world: actuator indices are global.
    n = LAYOUT['actuators']
    return dict(schema='ars.robot-state.v6', world_id=world, world_count=4, generation=0, step=3, time_s=.03,
                config_sha256=SHA, body_names=['arm/link', 'cube'], body_q=[[0., 0., .1, 0., 0., 0., 1.], [.5, 0., .025, 0., 0., 0., 1.]],
                body_qd=[[0.] * 6, [1., 0., 0., 0., 0., 0.]], joint_q=list(range(9)), joint_qd=[.5] * 8,
                effectors=[], solver='mujoco',
                model_robots=[dict(instance='arm', model_sha256=SHA, source_revision='f' * 40, coordinates={}, dofs={},
                                   actuators={'b': world * n + 1, 'a': world * n}, inputs={'a': .25, 'b': -.75},
                                   control_semantics={})])


def task():
    return dict(schema='ars.rl-task.v3',
                task=dict(definition=dict(schema='ars.task.v2', name='lift'), dr_spec=None, horizon_steps=600, decimation=10,
                          action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                          observation=dict(actor=dict(tags=['proprio', 'robot-spec'], fields=['joints[].q', 'tcp.pose'],
                                                      history=5, privileged=['world']),
                                           critic=dict(tags=['proprio', 'world'], fields=['joints[].q', 'entities[].pose'])),
                          reward=dict(kind='terms', terms=dict(success=10., progress=0.))),
                init_state=dict(reset_set=SHA, sampler=dict(kind='sgs', T=1.5)),
                method=dict(kind='ppo', budget=dict(iterations=7500, gpu_hours=24, worlds=16384)))


def migrate_tool(name='migrate_rl_task'):
    spec = importlib.util.spec_from_file_location(name, SRC.parents[1] / f'tools/learning/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top_level_imports(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {(n.module if isinstance(n, ast.ImportFrom) else a.name)
            for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in (n.names if isinstance(n, ast.Import) else [n])}


class ResetSetContract(unittest.TestCase):
    def test_modules_import_only_the_standard_library_and_contracts(self):
        for name in ('learning/reset_set', 'learning/rl_task', 'agent/policy'):
            imports = top_level_imports(SRC / f'base/contracts/{name}.py')
            self.assertTrue(all(i.split('.')[0] in {'dataclasses', 'hashlib', 'json', 're'}
                                or i in ('ars.base.contracts.validate', 'ars.base.contracts.agent.policy', 'ars.base.contracts.learning.reset_set') for i in imports), imports)

    def test_layout_widths(self):
        layout = StateLayout(**LAYOUT)
        self.assertEqual([layout.width(c) for c, _, _ in reset_set.COLUMNS], [14, 12, 9, 8, 2])
        self.assertEqual(layout.row_width, 45)
        with self.assertRaises(ValueError):
            StateLayout(bodies=1, coords=-1, dofs=0, actuators=0)

    def test_state_row_is_world_independent(self):
        layout = StateLayout(**LAYOUT)
        rows = [state_row(snapshot(world), layout) for world in (0, 3)]
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(len(rows[0]), layout.row_width)
        self.assertEqual(rows[0][:7], [0., 0., .1, 0., 0., 0., 1.])
        self.assertEqual(rows[0][14:20], [0.] * 6)
        self.assertEqual(rows[0][26:35], [float(i) for i in range(9)])
        self.assertEqual(rows[0][-2:], [.25, -.75])  # ctrl by actuator index: a (0) then b (1)
        with self.assertRaisesRegex(ValueError, 'joint_q'):
            state_row(snapshot(), StateLayout(bodies=2, coords=8, dofs=8, actuators=2))
        bad = snapshot(); bad['body_qd'][1][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'body_qd'):
            state_row(bad, layout)
        with self.assertRaisesRegex(ValueError, 'per-world snapshot'):
            state_row({**snapshot(), 'schema': 'ars.rigid-state.v1'}, layout)

    def test_manifest_roundtrip_and_content_address(self):
        out = validate_reset_set(manifest())
        self.assertEqual(validate_reset_set(out), out)
        self.assertEqual(out['families']['reaching'], dict(count=1, params={}))
        self.assertEqual(out['states']['count'], 3)
        self.assertEqual(reset_set_sha256(manifest()), reset_set_sha256(out))
        self.assertNotEqual(reset_set_sha256(manifest()), reset_set_sha256({**manifest(), 'seed': 18}))

    def test_manifest_rejections(self):
        def broken(edit):
            value = manifest(); edit(value); return value
        cases = {
            'unknown fields': lambda v: v.update(extra=1),
            'schema': lambda v: v.update(schema='ars.reset-set.v0'),
            'migrate_reset_set': lambda v: v.update(schema='ars.reset-set.v1'),
            'upgrade older sets': lambda v: v.update(schema='ars.reset-set.v2'),
            'provenance.time_bin is v2': lambda v: v['index'][0]['provenance'].update(time_bin=0),
            r'tau is in \[0, 1\]': lambda v: v['index'][0]['provenance'].update(tau=1.5, trajectory_id='a'),
            'comes with provenance.trajectory_id': lambda v: v['index'][0]['provenance'].update(tau=.5),
            'state is one of': lambda v: v['index'][1].update(state='settled'),
            r"state is one of \('rest'": lambda v: v['index'][2].pop('state'),
            'families': lambda v: v['families'].update(flying=dict(count=1)),
            'states.count': lambda v: v['states'].update(count=4),
            'one record per state': lambda v: v['index'].pop(),
            'id is the position': lambda v: v['index'][1].update(id=5),
            'differ from the declared counts': lambda v: v['index'][2].update(family='replay'),
            'relative POSIX path': lambda v: v['states'].update(path='../states.npz'),
            'hex SHA-256': lambda v: v['states'].update(sha256='abc'),
            'nonnegative integer': lambda v: v.update(seed=-1),
            'finite must be boolean': lambda v: v['validation'].update(finite=1),
            'rejections': lambda v: v.update(rejections=dict(flying={})),
            'at least one state': lambda v: (v['families'].__setitem__('replay', dict(count=0)),
                                             v['families'].__setitem__('reaching', dict(count=0)),
                                             v['states'].update(count=0), v.__setitem__('index', [])),
        }
        for message, edit in cases.items():
            with self.assertRaisesRegex(ValueError, message, msg=message):
                validate_reset_set(broken(edit))

    def test_v1_sets_migrate(self):
        import numpy as np
        tool = migrate_tool('migrate_reset_set')
        old = manifest()
        old['schema'] = 'ars.reset-set.v1'
        for record in old['index']:
            record.pop('state')
        states = dict(body_qd=np.zeros((3, 12), np.float32), joint_qd=np.zeros((3, 8), np.float32))
        states['joint_qd'][1, 4] = .5   # an expert-state row: moving
        new = tool.migrate(old, states, NAMES)
        self.assertEqual(new['schema'], reset_set.SCHEMA)
        self.assertEqual([r['state'] for r in new['index']], ['rest', 'dynamic', 'rest'])
        self.assertEqual(validate_reset_set(new), new)
        self.assertIs(tool.migrate(new, states), new)
        with self.assertRaisesRegex(ValueError, 'not a reset set'):
            tool.migrate(dict(old, schema='ars.reset-set.v0'), states, NAMES)

    def test_v3_sets_migrate_with_the_simulation_names(self):
        tool = migrate_tool('migrate_reset_set')
        old = manifest()
        old['schema'] = 'ars.reset-set.v3'
        old['layout'] = {k: v for k, v in LAYOUT.items() if k != 'names'}
        with self.assertRaisesRegex(ValueError, 'layout.names is required'):
            validate_reset_set(dict(old, schema=reset_set.SCHEMA))
        with self.assertRaisesRegex(ValueError, 'needs layout names'):
            tool.migrate(old, {})
        new = tool.migrate(old, {}, NAMES)
        self.assertEqual((new['schema'], new['layout']), (reset_set.SCHEMA, LAYOUT))
        self.assertEqual(new['index'], old['index'])
        with self.assertRaisesRegex(ValueError, 'the widths say'):   # names of another simulation
            tool.migrate(old, {}, dict(NAMES, joints=NAMES['joints'][1:]))

    def test_layout_difference_names_the_first_change(self):
        same = StateLayout(**LAYOUT)
        self.assertEqual(layout_difference(same, StateLayout(**copy.deepcopy(LAYOUT))), '')
        swapped = copy.deepcopy(LAYOUT)
        swapped['names']['joints'][1:] = swapped['names']['joints'][:0:-1]
        self.assertIn("joints: reordered from #1 (set 'arm/j1', simulation 'arm/j2')", layout_difference(same, StateLayout(**swapped)))
        renamed = copy.deepcopy(LAYOUT)
        renamed['names']['actuators'][1] = 'arm/c'
        self.assertIn("actuators: the set lacks ['arm/c'], has extra ['arm/b']", layout_difference(same, StateLayout(**renamed)))
        resized = copy.deepcopy(LAYOUT)
        resized['names']['joints'] = [['cube_free', 7, 6], ['arm/j1', 0, 0], ['arm/j2', 2, 2]]
        self.assertIn("'arm/j1' has widths [1, 1] in the set, [0, 0] in the simulation", layout_difference(same, StateLayout(**resized)))
        with self.assertRaisesRegex(ValueError, 'the widths say'):
            StateLayout(**dict(LAYOUT, coords=8))

    def test_v2_binned_sets_migrate_to_tau(self):
        tool = migrate_tool('migrate_reset_set')
        old = manifest()
        old['schema'] = 'ars.reset-set.v2'
        old['families']['replay']['params'].update(bins=20, bin_edges_s=[0., 1.], stride_s=.1)
        for i, record in enumerate(old['index'][:2]):
            record['provenance'] = dict(trajectory_id='a', t_s=i * .5, t_norm=i * .25, time_bin=i * 5, time_bin_equal=i * 5)
        new = tool.migrate(old, {}, NAMES)
        self.assertEqual(new['schema'], reset_set.SCHEMA)
        self.assertEqual([r['provenance'] for r in new['index']],
                         [dict(trajectory_id='a', t_s=0., tau=0.), dict(trajectory_id='a', t_s=.5, tau=.25), {'t_s': .2}])
        self.assertEqual(new['families']['replay']['params'], dict(replay_report=SHA, every_k=1, stride_s=.1))
        self.assertEqual([r['state'] for r in new['index']], [r['state'] for r in old['index']])
        self.assertEqual(validate_reset_set(new), new)


class RLTaskContract(unittest.TestCase):
    def test_ee_delta_contract(self):
        value = task()
        value['task']['action']['arm'] = dict(mode='ee_delta')
        out = validate_rl_task(value)
        self.assertEqual(out['task']['action']['arm']['scale'], list(rl_task.DEFAULT_EE_SCALE))
        self.assertEqual(validate_rl_task(out), out)
        value['task']['action']['arm']['scale'] = [.01] * 6
        self.assertEqual(validate_rl_task(value)['task']['action']['arm']['scale'], [.01] * 6)
        for arm in ({}, {'mode': 'absolute'}, {'mode': 'delta'}, {'mode': 'other'},
                    {'mode': 'ee_delta', 'scale': None}, {'mode': 'ee_delta', 'scale': [1.] * 5},
                    {'mode': 'ee_delta', 'scale': [-.1] * 6}, {'mode': 'ee_delta', 'scale': [1e9] * 6},
                    {'mode': 'ee_delta', 'scale': [.051, .02, .02, .02, .02, .2]},
                    {'mode': 'ee_delta', 'scale': [.02, .02, .02, .02, .02, .301]}):
            value['task']['action']['arm'] = arm
            with self.assertRaisesRegex(ValueError, 'action.arm'):
                validate_rl_task(value)

        value['task']['action']['arm'] = dict(mode='ee_delta', scale=[.05] * 3 + [.3] * 3)
        validate_rl_task(value)
        value['task']['action']['joint'] = dict(scale=[.1] * 7)
        with self.assertRaisesRegex(ValueError, 'action.joint.scale'):
            validate_rl_task(value)

    def test_exploration_options(self):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, _merge
        value = task()
        value['task']['reward']['fault'] = 'abnormal'
        value['task']['action']['arm'] = dict(mode='ee_delta', clip=True)
        out = validate_rl_task(value)
        self.assertNotIn('clip', out['task']['action']['arm'])
        self.assertNotIn('fault', out['task']['reward'])
        value['task']['action']['arm']['clip'] = False
        value['task']['reward']['fault'] = 'truncate'
        out = validate_rl_task(value)
        self.assertIs(out['task']['action']['arm']['clip'], False)
        self.assertEqual(out['task']['reward']['fault'], 'truncate')
        self.assertEqual(validate_rl_task(out), out)
        for section, key in ((value['task']['reward'], 'fault'), (value['task']['action']['arm'], 'clip')):
            old, section[key] = section[key], 0
            with self.assertRaisesRegex(ValueError, key):
                validate_rl_task(value)
            section[key] = old
        cfg = dict(policy=dict(noise_std_type='heteroscedastic'), min_action_std=.02)
        self.assertEqual(_merge(DEFAULT_PPO, cfg)['min_action_std'], .02)
        for bad in (0, True, 3):
            with self.assertRaisesRegex(ValueError, 'min_action_std'):
                _merge(DEFAULT_PPO, dict(cfg, min_action_std=bad))

    def test_tags_are_the_agent_terminal_tags(self):
        from ars.front.agent_terminal.backend.tags import TAGS, TIER_TAGS
        self.assertTrue(set(rl_task.TAGS) <= set(TAGS))
        self.assertEqual(rl_task.POLICY_TAGS, TIER_TAGS[3] - {'meta'})

    def test_defaults_and_roundtrip(self):
        out = validate_rl_task(task())
        self.assertEqual(validate_rl_task(out), out)
        self.assertEqual(out['task']['reward']['terms'], {**rl_task.DEFAULT_REWARD, 'success': 10., 'progress': 0.})
        self.assertEqual(out['task']['reward']['abnormal'], rl_task.DEFAULT_ABNORMAL)
        self.assertEqual(out['init_state']['sampler'], {**rl_task.DEFAULT_SAMPLER, 'T': 1.5})
        self.assertEqual(out['task']['observation']['critic']['history'], 1)
        self.assertEqual(out['task']['observation']['actor']['privileged'], ['world'])
        self.assertEqual(out['method']['config'], {})
        minimal = task()
        minimal['task'] = {k: v for k, v in minimal['task'].items() if k not in ('reward', 'decimation')}
        minimal['task']['definition'] = dict(minimal['task']['definition'], goal=dict(kind='body_axis', subject='cup', index=2,
                                                                                      lower=.1, upper=.2))
        minimal['init_state'] = dict(reset_set=SHA)
        out = validate_rl_task(minimal)
        self.assertEqual((out['task']['decimation'], out['init_state']['sampler'], out['task']['reward']),
                         (1, rl_task.DEFAULT_SAMPLER, dict(kind='sgs', abnormal=rl_task.DEFAULT_ABNORMAL)))
        uniform = validate_rl_task({**task(), 'init_state': dict(reset_set=SHA, sampler=dict(kind='uniform'))})
        self.assertEqual(uniform['init_state']['sampler'], dict(kind='uniform'))
        self.assertEqual(rl_task_sha256(task()), rl_task_sha256(validate_rl_task(task())))
        # The action is the agent terminal's checked policy, defaults filled in from one place.
        from ars.front.agent_terminal.backend.policy import check
        joint = {**task()['task']['action'], 'joint': rl_task.DEFAULT_JOINT}
        self.assertEqual(validate_rl_task(task())['task']['action'], check(joint))
        budget = lambda value: validate_rl_task({**task(), 'method': dict(kind='ppo', budget=value)})['method']['budget']
        self.assertEqual(budget(dict(iterations=1_000_000, gpu_hours=1000, worlds=1)), dict(iterations=1_000_000, gpu_hours=1000., worlds=1))
        unlimited = dict(iterations=None, gpu_hours=None, worlds=8)
        self.assertEqual(budget(unlimited), unlimited)
        self.assertEqual(budget(dict(worlds=8)), unlimited)

    def test_robot_model_access_default_preserves_task_hash(self):
        value = task()
        original = rl_task_sha256(value)
        value['task']['action']['allow_robot_model'] = True
        self.assertEqual(rl_task_sha256(value), original)
        value['task']['action']['allow_robot_model'] = False
        self.assertNotEqual(rl_task_sha256(value), original)

    def test_canonical_sha_is_pinned(self):
        self.assertEqual(rl_task_sha256(task()), PINNED_SHA)

    def test_sampler_is_the_sgs_paper_rule(self):
        value = task()
        self.assertEqual(validate_rl_task(value)['init_state']['sampler'], {**rl_task.DEFAULT_SAMPLER, 'T': 1.5})
        for kind in ('sgs', 'uniform'):  # no per-family weights, no pooled estimates
            for extra in ({'family_weights': {'held_over_goal': 2.}}, {'estimate': 'smoothed'}, {'cell': .005},
                          {'weight': 'frontier'}, {'adr': {}}):
                value['init_state']['sampler'] = dict(kind=kind, **extra)
                with self.assertRaisesRegex(ValueError, 'init_state.sampler'):
                    validate_rl_task(value)

    def test_randomization(self):
        value = task()
        digest = rl_task_sha256(value)
        self.assertNotIn('randomization', validate_rl_task(value)['task'])
        value['task']['randomization'] = None
        self.assertEqual(rl_task_sha256(value), digest)   # absent or null: the task hash is unchanged
        value['task']['randomization'] = dict(
            robot=dict(gravity_comp_scale={'joint2': [.9, 1.1]}, kp_scale=[.8, 1.2], joint_friction_scale={'joint1': [.5, 2]},
                       link_com_m=.01, payload=dict(body='link_6', mass_kg=[0, .2])),
            objects=dict(mass_scale=[.8, 1.2], friction_scale=[.7, 1.3], shape_friction=[dict(shapes='^rod/', mu=[.12, .5])]),
            observation=dict(joint_position_lsb_rad=.0004, joint_position_offset_rad={'joint2': .015}, noise={'joints.qd': .02}),
            action=dict(delay_control_steps=[0, 2]))
        out = validate_rl_task(value)
        self.assertEqual(out['task']['randomization']['objects']['shape_friction'], [dict(shapes='^rod/', mu=[.12, .5])])
        self.assertEqual(out['task']['randomization']['action'], dict(delay_control_steps=[0, 2], redraw='episode'))
        self.assertEqual(out['task']['randomization']['robot']['joint_friction_scale'], {'joint1': [.5, 2.]})
        self.assertEqual(validate_rl_task(out), out)
        self.assertNotEqual(rl_task_sha256(value), digest)
        for block, entry, message in (('robot', dict(kp_scale=[1.2, .8]), 'low <= high'), ('robot', dict(kp_scale=[0, 1]), 'low > 0'),
                                      ('robot', dict(gravity_comp_scale=[.9, 1.1]), 'joint'), ('robot', dict(wind=[1, 2]), 'wind'),
                                      ('robot', dict(payload=dict(body='hand', mass_kg=[-.1, .1])), 'not negative'),
                                      ('objects', dict(size_scale=[.9, 1.1]), 'size_scale'),
                                      ('objects', dict(shape_friction=[dict(shapes='(', mu=[.1, .2])]), 'shapes'),
                                      ('objects', dict(shape_friction=[dict(shapes='rod', mu=[0, .2])]), 'low > 0'),
                                      ('objects', dict(shape_friction=dict(shapes='rod', mu=[.1, .2])), 'a list'),
                                      ('observation', dict(noise={'joints.q': -1}), 'standard deviation'),
                                      ('observation', dict(joint_position_offset_rad=.01), 'largest offset'),
                                      ('action', dict(delay_control_steps=[0, .5]), 'whole control steps'),
                                      ('action', dict(delay_control_steps=[0, 1], redraw='never'), 'redraw')):
            value['task']['randomization'] = {block: entry}
            with self.assertRaisesRegex(ValueError, message):
                validate_rl_task(value)

    def test_fixed_body_pose(self):
        value = task()
        digest = rl_task_sha256(value)
        self.assertNotIn('fixed_body_pose', validate_rl_task(value)['init_state'])
        value['init_state']['fixed_body_pose'] = None
        self.assertEqual(rl_task_sha256(value), digest)   # absent or null: the task hash is unchanged
        value['init_state']['fixed_body_pose'] = [dict(bodies=['board', 'gear_small'], carry=['gear_medium'],
                                                       x_m=[-.05, .05], yaw_deg=[-15, 15])]
        out = validate_rl_task(value)
        self.assertEqual(out['init_state']['fixed_body_pose'], [dict(
            bodies=['board', 'gear_small'], carry=['gear_medium'], pivot_m=None, x_m=[-.05, .05], y_m=[0., 0.],
            yaw_deg=[-15., 15.])])
        self.assertEqual(validate_rl_task(out), out)
        self.assertNotEqual(rl_task_sha256(value), digest)
        for entry, message in ((dict(bodies=[]), 'at least one body'), (dict(bodies=['b', 'b']), 'unique'),
                               (dict(bodies=['b'], x_m=[.1, -.1]), 'low <= high'), (dict(bodies=['b'], pivot_m=[0.]), '2 numbers'),
                               (dict(bodies=['b'], z_m=[0., 1.]), 'z_m')):
            value['init_state']['fixed_body_pose'] = [entry]
            with self.assertRaisesRegex(ValueError, message):
                validate_rl_task(value)
        value['init_state']['fixed_body_pose'] = []
        with self.assertRaisesRegex(ValueError, 'non-empty list'):
            validate_rl_task(value)

    def test_reward_kind(self):
        self.assertEqual({k: v for k, v in rl_task.SGS_REWARD.items() if v}, dict(   # SGS App. A.3.2 Eq. 5
            success=100., abnormal=1., action_l2=1e-5, action_rate=1e-4, joint_vel=1e-4))
        self.assertEqual(rl_task.SGS_PENALTY_CAP, 1e4)
        value = task()
        del value['task']['reward']['kind']   # a weight table without the kind (a document from before reward.kind)
        with self.assertRaisesRegex(ValueError, "explicit task.reward.kind 'terms'"):
            validate_rl_task(value)
        value['task']['reward']['kind'] = 'sgs'   # the paper weights are not overridable
        with self.assertRaisesRegex(ValueError, "explicit task.reward.kind 'terms'"):
            validate_rl_task(value)
        value['task']['reward'] = dict(kind='dense')
        with self.assertRaisesRegex(ValueError, 'task.reward.kind'):
            validate_rl_task(value)
        # a zero-width goal interval (refused by the progress term) and a long episode (refused by the time term)
        value['task']['definition']['goal'] = dict(kind='body_axis', subject='cup', index=0, lower=1., upper=1.)
        value['task']['horizon_steps'] = 10 ** 7
        for reward in ({}, dict(kind='sgs'), dict(fault='truncate'), dict(kind='sgs', abnormal=dict(joint_vel_factor=3.))):
            value['task']['reward'] = reward
            out = validate_rl_task(value)
            expected = dict(kind='sgs', abnormal={**rl_task.DEFAULT_ABNORMAL, **reward.get('abnormal', {})})
            self.assertEqual(out['task']['reward'], dict(expected, fault='truncate') if 'fault' in reward else expected)
            self.assertEqual(validate_rl_task(out), out)
        value['task']['reward'] = dict(kind='terms', terms=dict(progress=0.))   # the weight table's defaults and checks
        with self.assertRaisesRegex(ValueError, r'time \* max_episode_length'):
            validate_rl_task(value)
        value['task']['horizon_steps'] = 600
        value['task']['reward'] = dict(kind='terms')
        with self.assertRaisesRegex(ValueError, 'progress goal'):
            validate_rl_task(value)
        value['task']['reward'] = dict(kind='terms', terms=dict(progress=0.))
        out = validate_rl_task(value)
        self.assertEqual(out['task']['reward'], dict(kind='terms', terms={**rl_task.DEFAULT_REWARD, 'progress': 0.},
                                                     abnormal=rl_task.DEFAULT_ABNORMAL))
        self.assertEqual(validate_rl_task(out), out)

    def test_time_cannot_make_abnormal_profitable(self):
        value = task()
        value['task']['reward']['terms'].update(time=2., abnormal=100.)
        with self.assertRaisesRegex(ValueError, r'time \* max_episode_length'):
            validate_rl_task(value)

    def test_progress_requires_positive_leaf_tolerances(self):
        interval = dict(kind='body_axis', subject='cup', index=0, lower=1., upper=1.)
        pose = dict(kind='relative_pose', subject='cup', frame='world', position=[0., 0., 0.],
                    quaternion=[0., 0., 0., 1.], position_tolerance=.1, angle_tolerance=.1)
        for leaf in (interval, {**pose, 'position_tolerance': 0.}, {**pose, 'angle_tolerance': 0.}):
            value = task()
            value['task']['reward']['terms']['progress'] = 1.
            value['task']['definition']['goal'] = dict(kind='hold_for', seconds=.1, of=[dict(kind='all', of=[leaf])])
            with self.assertRaisesRegex(ValueError, 'progress goal'):
                validate_rl_task(value)
            value['task']['reward']['terms']['progress'] = 0.
            out = validate_rl_task(value)
            self.assertEqual(out['task']['reward']['terms']['reach'], .1)

    def test_old_schemas_are_refused_and_migrated(self):
        tool = migrate_tool()
        for schema in ('ars.rl-task.v1', 'ars.rl-task.v2'):
            with self.assertRaisesRegex(ValueError, 'migrate'):
                validate_rl_task({**task(), 'schema': schema})
        old = dict(schema='ars.rl-task.v1', task=dict(schema='ars.task.v2', name='lift'), reset_set=SHA, dr_spec=None,
                   horizon_steps=600, decimation=10, action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                   observation=dict(actor=dict(tags=['proprio'], fields=['joints.q']), critic=dict(tags=['proprio'], fields=['joints.q'])),
                   reward=dict(terms=dict(success=10.)), sampler=dict(kind='sgs', T=1.5),
                   budget=dict(iterations=7500, gpu_hours=24, worlds=16384), ppo=dict(save_interval=7))
        v1 = validate_rl_task(tool.migrate(old))
        self.assertEqual(v1['task']['reward']['terms'], {**tool.V1_REWARD, 'success': 10.})
        self.assertEqual(v1['task']['reward']['kind'], 'terms')   # an old document keeps its weight-table reward
        self.assertNotIn('mode', v1['task']['action']['gripper'])
        self.assertEqual(v1['task']['observation']['actor']['fields'], ['joints.q'])
        self.assertEqual(v1['method']['config'], {**tool.V1_PPO, 'save_interval': 7})
        self.assertEqual(v1['init_state'], dict(reset_set=SHA, sampler={**rl_task.DEFAULT_SAMPLER, 'T': 1.5}))
        spec = {k: v for k, v in old.items() if k not in ('task', 'reset_set', 'schema')}  # a v2 learning spec
        v2 = tool.migrate(spec)
        self.assertNotIn('definition', v2['task'])
        self.assertEqual(v2['task']['reward'], dict(kind='terms', terms=dict(success=10.)))
        self.assertNotIn('reset_set', v2['init_state'])
        self.assertEqual(v2['task']['observation']['critic']['fields'], ['joints.q', 'action.reference'])
        self.assertEqual(v2['method'], dict(kind='ppo', budget=old['budget'], config=dict(save_interval=7)))
        self.assertIs(tool.migrate(v1), v1)
        # Every rl-task document in the repository is v3.
        files = [p for p in (SRC.parents[1] / 'examples').rglob('*.json') if '"ars.rl-task.v' in p.read_text(encoding='utf-8')]
        self.assertTrue(files)
        for path in files:
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['schema'], rl_task.SCHEMA, path)

    def test_rejections(self):
        def broken(edit):
            value = copy.deepcopy(task()); edit(value); return value
        cases = {
            'unknown fields': lambda v: v.update(curriculum=True),
            'task: unknown fields': lambda v: v['task'].update(sampler={}),
            'ars.task.v1/v2': lambda v: v['task'].update(definition=dict(name='x')),
            'ars.agent-policy.v1': lambda v: v['task']['action'].update(schema='other'),
            'observation.actor.tags': lambda v: v['task']['observation']['actor'].update(tags=['proprio', 'world']),
            'observation.critic.tags': lambda v: v['task']['observation']['critic'].update(tags=['meta']),
            'unique nonempty names': lambda v: v['task']['observation']['actor'].update(fields=['a', 'a']),
            'reward.terms': lambda v: v['task']['reward']['terms'].update(bonus=1.),
            'reward.terms.reach': lambda v: v['task']['reward']['terms'].update(reach=-1.),
            'sampler.t': lambda v: v['init_state']['sampler'].update(t=1.5),
            'sampler.kind': lambda v: v['init_state'].update(sampler=dict(kind='plr')),
            'decimation': lambda v: v['task'].update(decimation=0),
            'budget.gpu_hours': lambda v: v['method']['budget'].update(gpu_hours=0),
            'budget.iterations': lambda v: v['method']['budget'].update(iterations=0),
            'budget.iterations: expected': lambda v: v['method']['budget'].update(iterations=-5),
            'budget.gpu_hours: invalid': lambda v: v['method']['budget'].update(gpu_hours=-1.),
            'budget.gpu_hours: expected': lambda v: v['method']['budget'].update(gpu_hours=float('inf')),
            'budget.worlds': lambda v: v['method']['budget'].update(worlds=None),
            'method.kind': lambda v: v['method'].update(kind='sac'),
            'method.config': lambda v: v['method'].update(config=[]),
            'exceeds the hard cap': lambda v: v['task']['action'].update(joint=dict(mode='delta', max_delta_rad=.3)),
            'controller.kp/kd': lambda v: v['task']['action'].update(controller=dict(kp=10., kd=None)),
            'min < max': lambda v: v['task']['reward'].update(abnormal=dict(workspace=dict(min=[0, 0, 1], max=[1, 1, 1]))),
            'reset_set': lambda v: v['init_state'].update(reset_set=None),
        }
        for message, edit in cases.items():
            with self.assertRaisesRegex(ValueError, message, msg=message):
                validate_rl_task(broken(edit))


if __name__ == '__main__':
    unittest.main()
