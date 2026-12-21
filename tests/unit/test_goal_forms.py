"""Every reader of raw Goal dicts outside the evaluator accepts every Goal form Goal.parse accepts (base.tasks.definition
GOAL_KINDS, in Goal.to_dict form)."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from ars.agent_workflows_verified.checks.common import guarded
from ars.agent_workflows_verified.checks.task import goal_widths, task_check
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.base.contracts.learning import rl_task
from ars.base.tasks.definition import COMBINATOR_KINDS, GOAL_KINDS, Goal

UP = [0., 0., 0., 1.]


def pose(subject, position, tolerance):
    return dict(kind='relative_pose', subject=subject, frame='furniture/furniture/worldbody/furniture',
                position=position, quaternion=UP, position_tolerance=tolerance, angle_tolerance=3.142)


def placed(name, position, z, upright=True):
    """One object of the desk card: on its spot, at its height and (bottles, cylinder) upright."""
    body = f'{name}/{name}/worldbody/{name}'
    leaves = [pose(body, position, .03 if name == 'cloth' else .025),
              dict(kind='body_axis', subject=body, index=2, lower=z-.003, upper=z+.003)]
    if upright:
        leaves.append(dict(kind='object_link_axis', subject=body, index=2, axis=2, lower=.93, upper=1.00001,
                           frame='world'))
    return dict(kind='all', of=leaves)


DESK_GOAL = dict(kind='hold_for', seconds=.3, of=[dict(kind='all', of=[
    dict(kind='all', of=[placed('pink_bottle', [.158, -.26, .792], .792),
                         placed('green_bottle', [.09, -.26, .792], .792)]),
    placed('dark_cylinder', [.105, .137, .74], .74),
    dict(kind='surface_clean', surface='wood_top', threshold=.12),
    dict(kind='surface_clean', surface='wood_top', region='footprint', threshold=.12),
    placed('cloth', [-.091, -.26, .796], .796, upright=False)])])

# One leaf of every Goal leaf kind, in the fields Goal.parse accepts.
EVERY_LEAF = dict(
    body_axis=dict(kind='body_axis', subject='box/body', index=0, lower=.1, upper=.3),
    object_link_axis=dict(kind='object_link_axis', subject='box/body', frame='world', index=2, axis=2, lower=.9,
                          upper=1.),
    relative_pose=pose('box/body', [0., 0., 0.], .02),
    joint=dict(kind='joint', subject='arm', index=1, lower=.1, upper=.3),
    object_joint=dict(kind='object_joint', subject='box/lid', lower=.1, upper=.3),
    object_state=dict(kind='object_state', subject='lamp_on', lower=.5, upper=1.),
    piece_count=dict(kind='piece_count', subject='apple', lower=2, upper=4),
    piece_volume=dict(kind='piece_volume', subject='apple/1', lower=.1, upper=.3),
    surface_clean=dict(kind='surface_clean', surface='panel', region='left', threshold=.2),
    surface_polished=dict(kind='surface_polished', surface='panel', region='left', gloss=.8, fraction=.9),
    display_text=dict(kind='display_text', subject='screen', text='AB'),
    particle_set_axis=dict(kind='particle_set_axis', subject='cloth/all', index=0, frame='world', stat='max',
                           lower=.1, upper=.3),
    particle_set_distance=dict(kind='particle_set_distance', subject='cloth/corner', other='cloth/edge', lower=.1,
                               upper=.3),
    object_joint_velocity=dict(kind='object_joint_velocity', subject='box/lid', lower=.1, upper=.3),
    liquid_volume=dict(kind='liquid_volume', subject='water', container='bowl/body', lower=80., upper=150.),
    particle_load=dict(kind='particle_load', subject='bowl/body', lower=1., upper=2.),
    body_speed=dict(kind='body_speed', subject='box', stat='angular', lower=0., upper=.05),
    beanbag_shape=dict(kind='beanbag_shape', subject='bag', stat='x', lower=.1, upper=.3),
    film_state=dict(kind='film_state', subject='seal', metric='peeled_fraction', lower=.5, upper=1.),
    surface_pattern=dict(kind='surface_pattern', subject='latte', metric='heart_iou', lower=.6, upper=1.),
    surface_canvas=dict(kind='surface_canvas', subject='paper', metric='total_ink', lower=.1, upper=.3),
    cut_angle=dict(kind='cut_angle', subject='carrot', axis=0, index=1, lower=1.4, upper=1.5708),
    piece_aspect=dict(kind='piece_aspect', subject='carrot', index=0, stat='min', lower=3., upper=100.),
    piece_extent=dict(kind='piece_extent', subject='carrot/3', index=2, stat='mean', lower=.008, upper=.012),
    piece_face_angle=dict(kind='piece_face_angle', subject='orange', stat='min', lower=.7, upper=.87),
    contact_force=dict(kind='contact_force', subject='gripper', other='egg', lower=0., upper=5.),
    indentation=dict(kind='indentation', subject='cushion/top', index=2, frame='world', stat='max', lower=.01, upper=.02),
    rod_path=dict(kind='rod_path', subject='rope', points=[[0., 0., 0.], [.5, 0., 0.]], frame='world', stat='max',
                  lower=0., upper=.02),
    rod_end=dict(kind='rod_end', subject='rope', index=1, position=[.5, .1, 0.], frame='world', lower=0., upper=.02),
    rod_route=dict(kind='rod_route', subject='rope', points=[[.1, 0., 0.], [.3, .1, 0.]], position_tolerance=.03,
                   axis=2, frame='world', lower=1., upper=2.),
    rod_twist=dict(kind='rod_twist', subject='rod', lower=-.2, upper=.2),
    point_in_region=dict(kind='point_in_region', subject='spoon/body', points=[[.08, 0., 0.]], frame='dish/body',
                         position=[0., 0., .01], region={'cylinder': [.04, .015]}, axis=2, stat='fraction', lower=.5, upper=1.),
    particles_in_region=dict(kind='particles_in_region', subject='beans', frame='spoon/body', position=[.08, 0., 0.],
                             region={'box': [.02, .015, .01]}, stat='count', lower=20., upper=1e9),
    bodies_in_region=dict(kind='bodies_in_region',subject=['pin','clip'],region={'box':[1,1,1]},stat='count',lower=1,upper=2),
    pieces_in_region=dict(kind='pieces_in_region',subject='apple',region={'box':[1,1,1]},lower=.8,upper=1),
    contact_time=dict(kind='contact_time',subject='brush/head',targets=['tile'],lower=1,upper=3),
    contact_patch_area=dict(kind='contact_patch_area', subject='hand/F0/tip', targets=['part'], lower=.00007, upper=.00009),
    mixing_index=dict(kind='mixing_index',subject='a',other='b',material='particles',grid=[2,1,1],
                      region={'box':[1,1,1]},lower=.7,upper=1),
    crease_angle=dict(kind='crease_angle', subject='paper', other='valley', stat='max', lower=2.0, upper=3.15),
    fold_line_error=dict(kind='fold_line_error', subject='paper', points=[[0.1, 0., 0.], [0.1, 0.2, 0.]], frame='rest', lower=0., upper=0.005),
    fold_alignment=dict(kind='fold_alignment', subject='paper', points=[[0.1, 0., 0.], [0.1, 0.2, 0.]], stat='max', lower=0., upper=0.01),
    sheet_layers=dict(kind='sheet_layers', subject='paper', stat='median', lower=2, upper=4),
    sheet_flatness=dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0., upper=0.015),
    sheet_outline=dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=0.85, upper=1.0),
    python=dict(kind='python', statement='The lamp is on.', obvious='object_states.lamp_on is the lamp switch state.',
                source="def check(s):\n    return s['object_states']['lamp_on'] > .5\n"),
    piece_length=dict(kind='piece_length', subject='rope', lower=.19, upper=.21),
    temperature=dict(kind="temperature", subject="sample", lower=290., upper=300.),
    button_sequence=dict(kind='button_sequence', buttons=['panel/key'], expected=['panel/key'], pressed=.8, released=.2),
    stitch=dict(kind='stitch', subject='floss/count', lower=3, upper=12))


def every_form():
    """Every leaf under every combinator, in the Goal.to_dict form task.json and plan step Goals carry."""
    leaves = list(EVERY_LEAF.values())
    return Goal.parse(dict(kind='hold_for', seconds=.1, of=[dict(kind='all', of=[
        *leaves, dict(kind='once', of=[EVERY_LEAF['surface_clean']]),
        dict(kind='always', of=[EVERY_LEAF['object_link_axis']]),
        dict(kind='during', of=[EVERY_LEAF['object_link_axis'], EVERY_LEAF['particles_in_region'], EVERY_LEAF['point_in_region']])])])).to_dict()


class GoalFormTests(unittest.TestCase):
    def test_every_goal_kind_has_a_leaf_here(self):
        # A new Goal kind fails here until each reader below handles it, not at a seal.
        self.assertEqual(set(EVERY_LEAF) | COMBINATOR_KINDS, GOAL_KINDS)

    def test_one_sided_intervals_round_trip(self):
        for leaf in EVERY_LEAF.values():
            if 'lower' not in leaf:continue
            for keep,omit in [('lower','upper'),('upper','lower')]:
                raw = dict(leaf)
                del raw[omit]
                with self.subTest(kind=raw['kind'],bound=keep):
                    goal = Goal.parse(raw)
                    encoded = json.loads(json.dumps(goal.to_dict(),allow_nan=False))
                    self.assertEqual(Goal.parse(encoded),goal)
                    self.assertEqual(goal_widths(encoded)['goal'],{'kind':raw['kind'],keep:raw[keep]})

    def test_goal_widths_reads_every_form(self):
        widths = goal_widths(every_form())
        leaves = widths
        self.assertEqual(len(leaves), len(EVERY_LEAF) + 5)
        self.assertEqual(leaves['goal.of[0].of[8]'], dict(kind='surface_clean', threshold=.2))
        self.assertEqual(leaves['goal.of[0].of[2]'], dict(position_m=.02, angle_rad=3.142))
        self.assertAlmostEqual(leaves['goal.of[0].of[0]']['half_width'], .1)
        self.assertEqual(leaves[f'goal.of[0].of[{len(EVERY_LEAF)+1}].of[0]']['kind'], 'object_link_axis')

    def test_goal_widths_names_an_unreadable_leaf(self):
        with self.assertRaisesRegex(ValueError, r"goal.of\[0\] is a 'mystery' leaf"):
            goal_widths(dict(kind='all', of=[dict(kind='mystery', subject='box')]))

    def test_desk_task_goal_widths(self):
        goal = Goal.parse(DESK_GOAL).to_dict()
        self.assertEqual(goal, DESK_GOAL)
        widths = goal_widths(goal)
        self.assertEqual(len(widths), 13)
        self.assertEqual(widths['goal.of[0].of[2]'], dict(kind='surface_clean', threshold=.12))
        self.assertEqual(widths['goal.of[0].of[3]'], dict(kind='surface_clean', threshold=.12))
        self.assertAlmostEqual(widths['goal.of[0].of[1].of[1]']['half_width'], .003)

    def test_tsk01_verdict_on_the_desk_goal(self):
        # The replay TSK-01 path reads the same widths; it must judge the outcome, never crash on the Goal form.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        scene, task, outcome = tmp/'scene.json', tmp/'task.json', tmp/'outcome.json'
        scene.write_text('{}')
        task.write_text(json.dumps(dict(scene_sha256=sha256_file(scene), goal=DESK_GOAL)))
        outcome.write_text(json.dumps(dict(schema='ars.episode-outcome.v1', episode_id='desk', state='succeeded',
                                           reason='success', coord={})))
        ctx = SimpleNamespace(ws=SimpleNamespace(profile='video-replay', root=tmp, scene_json=scene))
        data = dict(replay=dict(task=dict(path=task.name, sha256=sha256_file(task)),
                                outcome=dict(path=outcome.name, sha256=sha256_file(outcome))))
        verdict = guarded('TSK-01', 'scene', 'ars', lambda: task_check(ctx, data, 'TSK-01'))[0]
        self.assertEqual(verdict['verdict'], 'pass', verdict['reason'])
        self.assertEqual(verdict['measure']['goal_widths']['goal.of[0].of[2]'], dict(kind='surface_clean', threshold=.12))

    def test_rl_progress_reads_every_form(self):
        rl_task._progress_tolerances(every_form())
        with self.assertRaisesRegex(ValueError, 'progress goal.threshold'):
            rl_task._progress_tolerances(dict(EVERY_LEAF['surface_clean'], threshold=0.))

    def test_checker_crash_names_the_code_that_raised(self):
        def crash():
            return goal_widths(dict(kind='all', of=[dict(kind='body_axis', subject='box', index=2)]))
        reason = guarded('TSK-01', 'scene', 'ars', crash)[0]['reason']
        self.assertRegex(reason, r"^checker error: ValueError: Goal widths: goal.of\[0\] is a 'body_axis' leaf .* "
                                 r"\(at task.py:\d+ in goal_widths\)$")


if __name__ == '__main__':
    unittest.main()
