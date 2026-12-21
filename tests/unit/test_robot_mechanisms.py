"""Robot mechanisms example (examples/articulated/robot-mechanisms): behaviour-script logic of the tape lock and the
remote keys, the behaviour sidecar, the goals and the object MJCF (no simulation; the robot runs are integration)."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'examples' / 'articulated' / 'robot-mechanisms'


def load(name, *, siblings=()):
    key = f'robot_mechanisms_{name}'
    spec = importlib.util.spec_from_file_location(key, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    bare = {path.stem for path in HERE.glob('*.py')}
    saved_mods = {n: sys.modules.get(n) for n in bare}
    sys.modules[key] = module
    try:
        for s, mod in dict(siblings).items():
            sys.modules[s] = mod
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        for n, old in saved_mods.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
    return module


class Ctx:
    """The parts of the behaviour-script Context the script uses: q(joint), state, params."""
    def __init__(self, sidecar):
        self.state = {row['name']: float(row['initial']) for row in sidecar['state']}
        self.params = sidecar['script']['params']
        self.joints = {}

    def q(self, joint):
        return self.joints.get(joint, 0.)


class RobotMechanismsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mech = load('mechanisms')
        cls.script = load('behavior')
        cls.build = load('build', siblings={'mechanisms': cls.mech})

    def ctx(self):
        return Ctx(self.mech.behavior())

    def press(self, ctx, joint, down):
        ctx.joints[joint] = down
        self.script.step(ctx)
        ctx.joints[joint] = 0.
        self.script.step(ctx)

    def test_lock_button_is_push_push(self):
        ctx, button = self.ctx(), 'tape/lock_button'
        self.script.step(ctx)
        self.assertEqual(ctx.state['tape_locked'], 0)
        ctx.joints[button] = -.0035
        for _ in range(5):                 # holding the button down is one press
            self.script.step(ctx)
        self.assertEqual(ctx.state['tape_locked'], 1)
        ctx.joints[button] = -.002         # between the thresholds: still down
        self.script.step(ctx)
        ctx.joints[button] = -.0035
        self.script.step(ctx)
        self.assertEqual(ctx.state['tape_locked'], 1)
        ctx.joints[button] = 0.
        self.script.step(ctx)
        self.press(ctx, button, -.0035)
        self.assertEqual(ctx.state['tape_locked'], 0)

    def test_tape_length_is_the_sum_of_the_blade_joints(self):
        ctx = self.ctx()
        for k in range(self.mech.BLADE_SEGMENTS):
            ctx.joints[f'tape/blade_{k}'] = .05 if k < 5 else 0.
        ctx.joints['tape/blade_5'] = .0012
        self.script.step(ctx)
        self.assertAlmostEqual(ctx.state['tape_out_mm'], 251.2, places=6)
        ctx.joints.update({f'tape/blade_{k}': -1e-4 for k in range(self.mech.BLADE_SEGMENTS)})
        self.script.step(ctx)
        self.assertEqual(ctx.state['tape_out_mm'], 0.)          # soft-limit undershoot reads as zero

    def test_keys_build_and_submit_a_code(self):
        ctx = self.ctx()
        for key in ('9', 'star', '1', '2', '3', '4', 'hash'):
            self.press(ctx, f'remote/key_{key}', -.0025)
        self.assertEqual(ctx.state['submitted'], 1234)
        self.assertEqual(ctx.state['entry'], 0)
        self.assertEqual(ctx.state['key_presses'], 7)
        self.assertEqual(ctx.state['last_key'], 11)

    def test_a_held_key_is_one_event_and_a_shallow_one_none(self):
        ctx, key = self.ctx(), 'remote/key_5'
        ctx.joints[key] = -.0025
        for _ in range(20):
            self.script.step(ctx)
        ctx.joints[key] = -.0012           # partly released, not above the release threshold
        self.script.step(ctx)
        ctx.joints[key] = -.0025
        self.script.step(ctx)
        self.assertEqual((ctx.state['entry'], ctx.state['key_presses']), (5, 1))
        ctx.joints[key] = 0.
        self.script.step(ctx)
        self.press(ctx, 'remote/key_6', -.0015)          # not down past the press threshold
        self.assertEqual(ctx.state['key_presses'], 1)

    def test_power_toggles_and_entry_is_capped(self):
        ctx = self.ctx()
        self.press(ctx, 'remote/key_power', -.0025)
        self.assertEqual(ctx.state['power_on'], 1)
        for _ in range(9):
            self.press(ctx, 'remote/key_7', -.0025)
        self.assertEqual(ctx.state['entry'], 777777)
        self.press(ctx, 'remote/key_power', -.0025)
        self.assertEqual(ctx.state['power_on'], 0)

    def test_sidecar_parses_and_sequences_each_drawer(self):
        from ars.base.contracts.scene.behavior import ObjectBehavior
        import hashlib
        sidecar = self.mech.behavior()
        script = HERE / 'behavior.py'
        ObjectBehavior.from_dict({**sidecar, 'script': {**sidecar['script'], 'path': str(script),
                                                        'sha256': hashlib.sha256(script.read_bytes()).hexdigest()}})
        locks = {m['id']: m for m in sidecar['mechanisms']}
        for drawer in self.mech.DRAWERS:
            inner, outer = locks[f'{drawer}_inner_waits'], locks[f'{drawer}_outer_waits']
            self.assertEqual((inner['joint'], inner['when']['joint']), (f'cabinet/{drawer}_inner', f'cabinet/{drawer}_outer'))
            self.assertLess(inner['when']['below'], self.mech.STAGE_TRAVEL_M)
            self.assertEqual(outer['when'], dict(joint=f'cabinet/{drawer}_inner', above=self.mech.SEQUENCE_MARGIN_M))
        blade = [m for m in sidecar['mechanisms'] if m['id'].startswith('blade_lock_')]
        self.assertEqual(len(blade), self.mech.BLADE_SEGMENTS)
        self.assertTrue(all(m['when'] == dict(state='tape_locked', above=.5) for m in blade))
        # The brake holds the blade against its spring at full payout; the robot can pull it through.
        spring = self.mech.SPRING_N_PER_M * (self.mech.SEGMENT_TRAVEL_M + self.mech.SPRING_PRELOAD_M)
        self.assertLess(spring, self.mech.LOCK_HOLD_N)

    def test_goals_parse_and_name_scene_joints_and_states(self):
        from ars.base.tasks.definition import Goal
        sidecar = self.mech.behavior()
        states = {row['name'] for row in sidecar['state']}
        for name, (text, raw) in self.build.goals().items():
            with self.subTest(task=name):
                Goal.parse(raw)
                self.assertTrue(text)
                leaves, stack = [], [raw]
                while stack:
                    node = stack.pop()
                    stack.extend(node.get('of', ()))
                    if 'subject' in node:
                        leaves.append(node)
                for leaf in leaves:
                    if leaf['kind'] == 'object_state':
                        self.assertIn(leaf['subject'], states)
                    else:
                        self.assertIn(leaf['subject'], {f'cabinet/{self.build.DRAWER}_outer', f'cabinet/{self.build.DRAWER}_inner'})
        drawer = self.build.goals()['drawer'][1]['of'][0]['of']
        total = sum((leaf['lower'] + leaf['upper']) / 2 for leaf in drawer)
        self.assertAlmostEqual(total, self.build.DRAWER_TARGET_M, delta=.003)

    def test_object_models_compile(self):
        import mujoco
        with tempfile.TemporaryDirectory() as tmp:
            entries = self.mech.write_all(Path(tmp))
            models = {name: mujoco.MjModel.from_xml_path(str(Path(tmp) / entry)) for name, entry in entries.items()}
        cabinet = models['cabinet']
        for drawer in self.mech.DRAWERS:
            for stage in ('outer', 'inner'):
                joint = cabinet.joint(f'{drawer}_{stage}')
                self.assertEqual(int(joint.type[0]), mujoco.mjtJoint.mjJNT_SLIDE)
                self.assertAlmostEqual(float(joint.range[1]), self.mech.STAGE_TRAVEL_M)
                self.assertGreater(float(cabinet.dof_frictionloss[joint.dofadr[0]]), 0.)
        tape = models['tape']
        self.assertEqual(sum(tape.joint(i).name.startswith('blade_') for i in range(tape.njnt)), self.mech.BLADE_SEGMENTS)
        remote = models['remote']
        self.assertEqual(sum(remote.joint(i).name.startswith('key_') for i in range(remote.njnt)), len(self.mech.KEYS))
        for model in models.values():                  # visuals never collide; colliders are boxes and capsules
            for g in range(model.ngeom):
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    self.assertEqual((int(model.geom_contype[g]), int(model.geom_conaffinity[g])), (0, 0))


if __name__ == '__main__':
    unittest.main()
