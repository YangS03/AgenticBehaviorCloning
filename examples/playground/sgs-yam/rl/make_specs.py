"""Write the YAM rl-task specs of the three SGS tasks: rl/<task>/rl-spec-<level>[-board].json.

    python make_specs.py            # rewrites the files next to this script

One table holds the randomisation levels, so the three tasks and the board variants cannot drift apart:

    nominal   no randomisation (the UR5e examples' recipe on the YAM)
    small     close to the real-matched pack: what a careful system identification leaves open
    wide      the literature ranges for sim-to-real of position-controlled arms (README, table)
    heldout   wider than wide; evaluation only, never trained on

Reward: `kind: terms` (progress potential + time + success 100) in every file; `rl-spec-small-board-teacher-sgs.json` is
the board teacher spec with the paper reward instead (`kind: sgs`, SGS App. A.3.2 Eq. 5; nothing else differs).

These are the teacher specs: no joints.qd observation noise at any level. Velocity noise belongs
to the vision student only (sgs-rl/distill.py, distill config `proprio_noise`).

Action (all levels): the control stack's joint_target action (base.contracts.robots.control), arm joints `delta`:
joint_target_k = joint_target_{k-1} + speed limit x policy period x clamp(a, -1, 1), so a = +-1 is full speed; the
gripper is one delta command the same way (its speed limit; RL-SETTINGS 1: every motor is a joint_target delta). `joint.speed_fraction` = yam.SPEED_FRACTION (0.2 of the pack datasheet
speeds), the same value the experts run at (scene robot entry), so the recorded joint_target stream downsampled to the
policy period gives BC labels with |a| <= 1 (bc_build.py). No action.reference observation: delta actions do not use q_ref.

Statistics (`task.statistics`, every file): the object hull of the drop statistic and the stage names of the tau
groups, copied from <task>/profile.json (src tasks.goal.statistics; statistics only, no training change).

`-board` adds the board pose (init_state.fixed_body_pose) and its observation (fixed_body.pose). Reset rows in which
the robot already holds or touches the part need their own board offset (reset set array fixed_body_offset,
sgs-rl/merge_board_rows.py); the plain files train on the nominal board.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from yam import SPEED_FRACTION  # noqa: E402  (one value for the experts and the policy)

ARM = [f'joint{k}' for k in range(1, 7)]
FIELDS = ['joints.q', 'joints.qd', 'tcp.pose', 'goal.subjects', 'goal.error', 'prev_action']
ACTION = {'schema': 'ars.agent-policy.v1', 'robot': 'robot', 'action_space': 'joint',
          'joint': {'mode': 'delta', 'speed_fraction': SPEED_FRACTION}}

#           small          wide           heldout
LEVELS = dict(
    arm_kp=((.9, 1.1), (.7, 1.4), (.6, 1.6)),
    arm_kd=((.8, 1.2), (.5, 2.), (.4, 2.5)),
    gripper_gain=((.8, 1.2), (.5, 2.), (.4, 2.5)),
    force_limit=((.9, 1.1), (.9, 1.1), (.85, 1.15)),
    gravity_comp=((.9, 1.1), (.8, 1.3), (.75, 1.4)),       # joint2-joint4: the joints that carry the arm
    joint_friction=((.9, 1.1), (.5, 2.), (.4, 2.5)),
    joint_damping=((.8, 1.2), (.5, 2.), (.4, 2.5)),
    joint_armature=((1., 1.05), (.8, 1.2), (.7, 1.3)),
    link_mass=((.9, 1.1), (.7, 1.3), (.6, 1.4)),
    link_com_m=(.005, .015, .02),
    payload_kg=((0., .05), (0., .15), (0., .2)),           # on link_6, unknown to the gravity compensation
    encoder_offset_rad=(.015, .05, .06),
    q_noise_rad=(.0058, .029, .035),
    delay=(([0, 1], 'episode'), ([0, 3], 'step'), ([0, 4], 'step')),   # 10 ms control steps
    object_mass=((.8, 1.2), (.5, 1.5), (.4, 1.7)),
    friction=((.8, 1.2), (.5, 1.5), (.4, 1.7)),
    fit_mu=((.2, .3), (.12, .5), (.1, .6)),                # PLA on PLA 0.25; sgs-yam README, fits
    board_xy_m=(.02, .05, .06),
    board_yaw_deg=(5., 15., 18.),
)
ENCODER_LSB_RAD = .00038

BOARD = ['board', 'gear_small', 'gear_large']   # the shared plate carries the two hinged gears in every task

TASKS = dict(
    gear=dict(horizon=7000, init_std=.5, bodies=BOARD, carry=['gear_medium'],
              fits=[r'^(gear_medium/.*/hub\d+|board/.*/shaft_medium)$', r'/tooth\d+$']),
    rod=dict(horizon=4400, init_std=.5, bodies=BOARD, carry=['rod'],
             fits=[r'^(rod/.*/rod|board/.*/hole\d+)$']),
    nut=dict(horizon=8000, init_std=.5, bodies=BOARD, carry=['nut'],
             fits=[r'^(nut/.*/thread\d+|board/.*/stud_(thread\d+|core|pilot))$']),
)


def randomization(task, k):
    level = {name: values[k] for name, values in LEVELS.items()}
    pair = lambda name: list(level[name])
    gains = lambda name: {**{j: pair(name) for j in ARM}, 'gripper': pair('gripper_gain')}
    delay, redraw = level['delay']
    return {
        'robot': {
            'kp_scale': gains('arm_kp'), 'kd_scale': gains('arm_kd'), 'force_limit_scale': pair('force_limit'),
            'gravity_comp_scale': {j: pair('gravity_comp') for j in ARM[1:4]},
            'joint_friction_scale': pair('joint_friction'), 'joint_damping_scale': pair('joint_damping'),
            'joint_armature_scale': pair('joint_armature'), 'link_mass_scale': pair('link_mass'),
            'link_com_m': level['link_com_m'], 'payload': {'body': 'link_6', 'mass_kg': pair('payload_kg')}},
        'objects': {'mass_scale': pair('object_mass'), 'friction_scale': pair('friction'),
                    'shape_friction': [{'shapes': regex, 'mu': pair('fit_mu')} for regex in task['fits']]},
        'observation': {'joint_position_lsb_rad': ENCODER_LSB_RAD,
                        'joint_position_offset_rad': {j: level['encoder_offset_rad'] for j in ARM},
                        'noise': {'joints.q': level['q_noise_rad']}},
        'action': {'delay_control_steps': delay, 'redraw': redraw}}


def spec(task, k, board):
    fields = FIELDS + (['fixed_body.pose'] if board else [])
    out = {
        'schema': 'ars.rl-task.v3',
        'task': {
            'horizon_steps': task['horizon'], 'decimation': 10,
            'action': json.loads(json.dumps(ACTION)),
            'observation': {'actor': {'tags': ['proprio'], 'privileged': ['world'], 'fields': fields},
                            'critic': {'tags': ['proprio', 'world'], 'fields': fields}},
            'reward': {'kind': 'terms', 'terms': {'success': 100., 'progress': 1., 'time': .01, 'reach': 0.}, 'fault': 'truncate'},
            'statistics': task['statistics']},
        'init_state': {'sampler': {'kind': 'sgs'}},
        'method': {'kind': 'ppo', 'budget': {'iterations': None, 'gpu_hours': None, 'worlds': 2048},
                   'config': {'policy': {'noise_std_type': 'heteroscedastic', 'init_noise_std': task.get('init_std', 1.)},
                              'algorithm': {'learning_rate': .0003},
                              'save_interval': 50}}}
    if k is not None:
        out['task']['randomization'] = randomization(task, k)
    if board:
        xy, yaw = LEVELS['board_xy_m'][k], LEVELS['board_yaw_deg'][k]
        out['init_state']['fixed_body_pose'] = [{'bodies': task['bodies'], 'carry': task['carry'], 'x_m': [-xy, xy],
                                                 'y_m': [-xy, xy], 'yaw_deg': [-yaw, yaw]}]
    return out


def teacher(out):
    """The teacher variant (RL-SETTINGS 9): the same spec without any observation noise; the board pose stays observed."""
    out['task']['randomization'].pop('observation')
    return out


def sgs_reward(out):
    """The paper-reward variant: SGS App. A.3.2 Eq. 5 (rl-task reward kind 'sgs') instead of the weight table."""
    out['task']['reward'] = {'kind': 'sgs', 'fault': 'truncate'}
    return out


def main():
    for name, task in TASKS.items():
        profile = json.loads((HERE / name / 'profile.json').read_text(encoding='utf-8'))
        task = dict(task, statistics={k: profile[k] for k in ('object_hull', 'stages')})
        for label, k in (('nominal', None), ('small', 0), ('wide', 1), ('heldout', 2)):
            for board in (False, True) if k is not None else (False,):
                path = HERE / name / f'rl-spec-{label}{"-board" if board else ""}.json'
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(spec(task, k, board), indent=1) + '\n', encoding='utf-8')
                print(path.relative_to(HERE))
        for suffix, variant in (('', teacher), ('-sgs', lambda out: sgs_reward(teacher(out)))):
            path = HERE / name / f'rl-spec-small-board-teacher{suffix}.json'
            path.write_text(json.dumps(variant(spec(task, 0, True)), indent=1) + '\n', encoding='utf-8')
            print(path.relative_to(HERE))


if __name__ == '__main__':
    main()
