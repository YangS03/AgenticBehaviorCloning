"""The three mechanisms as object MJCF (passive: joints, springs, limits, colliders) plus the behaviour sidecar.

    cabinet  library card-index cabinet (usdcraft ds_R325_10, Apache-2.0) whose two drawers run on two-stage telescopic
             slides: drawer -> intermediate rail -> cabinet, a slide joint each (`<drawer>_outer`, `<drawer>_inner`).
             Two `lock` mechanisms sequence them like a ball-bearing full-extension slide: the inner stage is held until
             the rail is at its stop, and the rail is held while the inner stage is out (so it closes inner first).
    tape     self-retracting tape measure: the blade is a nested chain of BLADE_SEGMENTS slides (each segment runs out of
             the previous one), every joint sprung back with a preload; a push-push lock button switches a `lock` on
             every blade joint. The script reads the paid-out length and the lock state.
    remote   big-button remote: 13 sprung keys (slide joints, 3 mm travel). The script turns each press (down past
             KEY_DOWN_M, up past KEY_UP_M) into one key event: digits build `entry`, * clears, # submits, power toggles.

Visual meshes: models/cabinet (library record, see models/cabinet/provenance.json) and models/blender (models.py).
Colliders are authored here, one per functional surface (handle bar, hook, keys, button, bodies).
"""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'

# ---- cabinet: library meshes are in the cabinet frame (origin floor centre, front face at y = -0.2, pull along -y).
DRAWERS = {'lower': 'part1', 'upper': 'part2'}
STAGE_TRAVEL_M = 0.17                   # each stage; together 0.34 of the 0.352 m drawer (full extension)
STAGE_FRICTION_N = 0.6                  # ball-bearing rolling resistance of each stage
SEQUENCE_HOLD_N = 40.                   # the hold of the waiting stage (sequencing catch)
SEQUENCE_MARGIN_M = 0.002               # the inner stage is free once the rail is this close to its stop
DRAWER_MASS_KG = 1.6
RAIL_MASS_KG = 0.25
HANDLE = dict(lower=0.0353, upper=0.1593)        # pull bar axis height; bar 11 mm thick, 100 mm wide, 22 mm proud
HANDLE_Y, HANDLE_R, HANDLE_HALF_W = -0.223, 0.0055, 0.05
FRONT_Y = -0.201
# ---- tape measure (housing frame: origin at the centre of the bottom face, the blade leaves at the front, -y).
CASE = (0.040, 0.070, 0.068)
BLADE_SEGMENTS = 12
SEGMENT_TRAVEL_M = 0.05                 # 0.60 m blade; segments are 0.056 m long, so neighbours always overlap
BLADE_TOP_Z = 0.0075
HOOK_REST_GAP_M = 0.0005                # hook back edge to the case front at rest
HOOK_L, HOOK_W, HOOK_H, HOOK_T = 0.030, 0.0275, 0.012, 0.0012
SPRING_N_PER_M = 60.                    # per blade joint: pull = k (payout / segments + preload)
SPRING_PRELOAD_M = 0.025                # 1.5 N to start, ~4 N at 0.5 m
BLADE_DAMPING = 12.                     # per joint: free retraction ~2 m/s
LOCK_HOLD_N = 15.
# The brake is the joint's dry friction (lock mechanism). MuJoCo's default friction impedance (solimp 0.9) on these light
# segments lets the blade creep back under its spring; a near-hard friction row holds it where it is let go.
BRAKE_SOLREF, BRAKE_SOLIMP = '0.005 1', '0.999 0.9999 0.001 0.5 2'
BUTTON = (0.014, 0.022, 0.007)
BUTTON_Y = -0.016
BUTTON_TRAVEL_M = 0.004
BUTTON_PROUD_M = 0.0055                 # the button top stands this far above the case: a press bottoms out above it
BUTTON_DOWN_M, BUTTON_UP_M = -0.003, -0.001
# ---- remote (origin at the centre of its bottom face; keys on top, long axis y).
REMOTE = (0.090, 0.200, 0.020)
REMOTE_MASS_KG = 0.16
KEY = (0.019, 0.017, 0.008)
KEY_SINK_M = 0.004                      # a key stands 4 mm proud of the face
KEY_TRAVEL_M = 0.003
KEY_STIFFNESS = 300.
KEY_DOWN_M, KEY_UP_M = -0.0022, -0.0008
KEYS = {'1': (-0.026, 0.042), '2': (0., 0.042), '3': (0.026, 0.042),
        '4': (-0.026, 0.018), '5': (0., 0.018), '6': (0.026, 0.018),
        '7': (-0.026, -0.006), '8': (0., -0.006), '9': (0.026, -0.006),
        'star': (-0.026, -0.030), '0': (0., -0.030), 'hash': (0.026, -0.030), 'power': (0., 0.075)}
KEY_CODES = {**{d: int(d) for d in '0123456789'}, 'star': 10, 'hash': 11, 'power': 12}

COLOURS = {'grey_steel': '0.253 0.263 0.285 1', 'chrome': '0.71 0.73 0.77 1', 'label': '0.87 0.85 0.75 1',
           'galvanised': '0.62 0.64 0.66 1', 'tape_case': '0.93 0.55 0.06 1', 'rubber': '0.06 0.06 0.065 1',
           'clip': '0.55 0.56 0.58 1', 'blade': '0.96 0.80 0.10 1', 'brass': '0.78 0.62 0.30 1',
           'remote': '0.11 0.115 0.125 1', 'key': '0.82 0.82 0.80 1', 'power': '0.80 0.10 0.08 1', 'print': '0.05 0.05 0.05 1'}
SHINE = {'chrome': ('0.9', '0.4'), 'galvanised': ('0.5', '0.15'), 'brass': ('0.7', '0.25'), 'clip': ('0.6', '0.2')}


def _f(values):
    return ' '.join(f'{v:.6g}' for v in values)


class Model:
    def __init__(self, name):
        self.root = ET.Element('mujoco', model=name)
        ET.SubElement(self.root, 'compiler', angle='radian', meshdir='meshes')
        self.asset = ET.SubElement(self.root, 'asset')
        self.world = ET.SubElement(self.root, 'worldbody')
        self.contact = ET.SubElement(self.root, 'contact')
        self.meshes, self.materials = {}, set()

    def material(self, name):
        if name not in self.materials:
            specular, shininess = SHINE.get(name, ('0.3', '0.3'))
            ET.SubElement(self.asset, 'material', name=name, rgba=COLOURS[name], specular=specular, shininess=shininess)
            self.materials.add(name)
        return name

    def mesh(self, name, file):
        if name not in self.meshes:
            self.meshes[name] = file
            ET.SubElement(self.asset, 'mesh', name=name, file=file.name)
        return name

    def visual(self, body, name, mesh, file, material, pos=(0., 0., 0.), quat=None):
        attrs = dict(name=name, type='mesh', mesh=self.mesh(mesh, file), material=self.material(material),
                     contype='0', conaffinity='0', group='1', density='0', pos=_f(pos))
        if quat is not None:
            attrs['quat'] = _f(quat)
        ET.SubElement(body, 'geom', **attrs)

    def write(self, folder):
        folder = Path(folder)
        (folder / 'meshes').mkdir(parents=True, exist_ok=True)
        for file in self.meshes.values():
            shutil.copyfile(file, folder / 'meshes' / file.name)
        ET.indent(self.root)
        path = folder / f'{self.root.get("model")}.xml'
        path.write_text(ET.tostring(self.root, encoding='unicode') + '\n', encoding='utf-8')
        return path


def box(body, name, centre, half, **extra):
    ET.SubElement(body, 'geom', name=name, type='box', pos=_f(centre), size=_f(half), group='3', **extra)


def cabinet(folder):
    m = Model('cabinet')
    lib = MODELS / 'cabinet'
    body = ET.SubElement(m.world, 'body', name='cabinet')
    m.visual(body, 'shell', 'shell', lib / 'part0_0_powder_coated_grey_steel.obj', 'grey_steel')
    ET.SubElement(body, 'inertial', pos='0 0 0.125', mass='9', diaginertia='0.17 0.12 0.11')
    # Outer walls as colliders (the drawers run inside; contacts between the cabinet and its drawers are excluded).
    for name, centre, half in (('top', (0, 0, .2475), (.15, .2, .0025)), ('bottom', (0, 0, .0025), (.15, .2, .0025)),
                               ('left', (-.1485, 0, .125), (.0015, .2, .125)), ('right', (.1485, 0, .125), (.0015, .2, .125)),
                               ('back', (0, .1985, .125), (.15, .0015, .125))):
        box(body, f'wall_{name}', centre, half)
    for drawer, part in DRAWERS.items():
        meshes = sorted((lib).glob(f'{part}_*.obj'))
        rail = ET.SubElement(body, 'body', name=f'{drawer}_rail')
        ET.SubElement(rail, 'joint', name=f'{drawer}_outer', type='slide', axis='0 -1 0', range=f'0 {STAGE_TRAVEL_M}',
                      damping='4', frictionloss=f'{STAGE_FRICTION_N}', armature='0.05')
        ET.SubElement(rail, 'inertial', pos='0 0 0.1', mass=f'{RAIL_MASS_KG}', diaginertia='0.003 0.0003 0.003')
        bottom = {'lower': 0.0082, 'upper': 0.1318}[drawer]
        # The C channel (open towards +x, running -y from its origin) turned to run into the cabinet, open to the drawer.
        for side in (-1, 1):
            m.visual(rail, f'{drawer}_rail_{"lr"[side > 0]}', 'rail', MODELS / 'blender' / 'rail.obj', 'galvanised',
                     pos=(side * 0.1468, FRONT_Y + 0.008, bottom + 0.041 + (0.028 if side < 0 else 0.)),
                     quat=(0, 0, 0, 1) if side > 0 else (0, 1, 0, 0))
        tray = ET.SubElement(rail, 'body', name=drawer)
        ET.SubElement(tray, 'joint', name=f'{drawer}_inner', type='slide', axis='0 -1 0', range=f'0 {STAGE_TRAVEL_M}',
                      damping='4', frictionloss=f'{STAGE_FRICTION_N}', armature='0.05')
        ET.SubElement(tray, 'inertial', pos=f'0 -0.03 {bottom + 0.055:.4f}', mass=f'{DRAWER_MASS_KG}', diaginertia='0.02 0.012 0.026')
        for file in meshes:
            kind = 'chrome' if 'chrome' in file.name else 'label' if 'label' in file.name else 'grey_steel'
            m.visual(tray, f'{drawer}_{file.stem.split("_", 2)[2]}', file.stem, file, kind)
        box(tray, f'{drawer}_box', (0, (FRONT_Y + 0.151) / 2, bottom + 0.055), (0.144, (0.151 - FRONT_Y) / 2, 0.055))
        zc = HANDLE[drawer]
        ET.SubElement(tray, 'geom', name=f'{drawer}_handle', type='capsule', group='3', friction='1.2 0.02 0.001',
                      fromto=_f((-HANDLE_HALF_W + HANDLE_R, HANDLE_Y, zc, HANDLE_HALF_W - HANDLE_R, HANDLE_Y, zc)), size=f'{HANDLE_R}')
        for side in (-1, 1):
            box(tray, f'{drawer}_post_{"lr"[side > 0]}', (side * 0.045, (FRONT_Y + HANDLE_Y) / 2, zc), (0.004, (FRONT_Y - HANDLE_Y) / 2, 0.004))
        for a, b in (('cabinet', f'{drawer}_rail'), ('cabinet', drawer), (f'{drawer}_rail', drawer)):
            ET.SubElement(m.contact, 'exclude', body1=a, body2=b)
    ET.SubElement(m.contact, 'exclude', body1='lower', body2='upper')
    return m.write(folder)


def tape(folder):
    m = Model('tape')
    blender = MODELS / 'blender'
    cx, cy, cz = CASE
    case = ET.SubElement(m.world, 'body', name='case')
    ET.SubElement(case, 'inertial', pos=f'0 0 {cz / 2}', mass='0.32', diaginertia='0.00025 0.0002 0.0002')
    for part, material in (('tape_case_shell', 'tape_case'), ('tape_case_grip', 'rubber'), ('tape_clip', 'clip'), ('tape_mouth', 'rubber')):
        m.visual(case, part, part, blender / f'{part}.obj', material)
    box(case, 'case_box', (0, 0, cz / 2), (cx / 2, cy / 2, cz / 2))
    button = ET.SubElement(case, 'body', name='button', pos=f'0 {BUTTON_Y} {cz + BUTTON_PROUD_M - BUTTON[2]}')
    ET.SubElement(button, 'joint', name='lock_button', type='slide', axis='0 0 1', range=f'{-BUTTON_TRAVEL_M} 0',
                  stiffness='400', springref='0.001', damping='0.5', armature='0.001')
    ET.SubElement(button, 'inertial', pos=f'0 0 {BUTTON[2] / 2}', mass='0.004', diaginertia='1e-7 1e-7 1e-7')
    m.visual(button, 'button_cap', 'tape_button', blender / 'tape_button.obj', 'rubber')
    box(button, 'button_box', (0, 0, BUTTON[2] / 2), [v / 2 for v in BUTTON])
    # Blade: each segment slides out of the previous one; at rest they all lie under the hook and inside the case.
    rest_front = -cy / 2 - HOOK_REST_GAP_M - HOOK_L
    parent, pos = case, (0., rest_front, BLADE_TOP_Z)
    for k in range(BLADE_SEGMENTS):
        segment = ET.SubElement(parent, 'body', name=f'blade_{k}', pos=_f(pos))
        ET.SubElement(segment, 'joint', name=f'blade_{k}', type='slide', axis='0 -1 0', range=f'0 {SEGMENT_TRAVEL_M}',
                      stiffness=f'{SPRING_N_PER_M}', springref=f'{-SPRING_PRELOAD_M}', damping=f'{BLADE_DAMPING}', armature='0.004',
                      solreffriction=BRAKE_SOLREF, solimpfriction=BRAKE_SOLIMP)
        ET.SubElement(segment, 'inertial', pos='0 0.028 0', mass='0.003', diaginertia='1e-6 1e-7 1e-6')
        m.visual(segment, f'blade_{k}', 'tape_blade', blender / 'tape_blade.obj', 'blade')
        parent, pos = segment, (0., 0., -0.00004)          # a hair lower each: no coplanar faces between segments
    hook = ET.SubElement(parent, 'body', name='hook', pos=f'0 {HOOK_L} 0')
    ET.SubElement(hook, 'inertial', pos=f'0 {-HOOK_L / 2} 0', mass='0.004', diaginertia='3e-7 3e-7 3e-7')
    m.visual(hook, 'hook', 'tape_hook', blender / 'tape_hook.obj', 'brass')
    box(hook, 'hook_box', (0, -HOOK_L / 2, HOOK_T - HOOK_H / 2), (HOOK_W / 2, HOOK_L / 2, HOOK_H / 2), friction='1.2 0.02 0.001')
    for k in range(BLADE_SEGMENTS):
        ET.SubElement(m.contact, 'exclude', body1='case', body2=f'blade_{k}')
    return m.write(folder)


def remote(folder):
    m = Model('remote')
    blender = MODELS / 'blender'
    rx, ry, rz = REMOTE
    body = ET.SubElement(m.world, 'body', name='remote')
    ET.SubElement(body, 'freejoint', name='remote_free')
    ET.SubElement(body, 'inertial', pos=f'0 0 {rz / 2}', mass=f'{REMOTE_MASS_KG}', diaginertia='0.00055 0.00012 0.00065')
    m.visual(body, 'remote_body', 'remote_body', blender / 'remote_body.obj', 'remote')
    box(body, 'remote_box', (0, 0, rz / 2), (rx / 2, ry / 2, rz / 2), friction='0.9 0.01 0.001')
    for key, (x, y) in KEYS.items():
        k = ET.SubElement(body, 'body', name=f'key_{key}', pos=_f((x, y, rz - KEY_SINK_M)))
        ET.SubElement(k, 'joint', name=f'key_{key}', type='slide', axis='0 0 1', range=f'{-KEY_TRAVEL_M} 0',
                      stiffness=f'{KEY_STIFFNESS}', springref='0.001', damping='0.3', armature='0.001')
        ET.SubElement(k, 'inertial', pos=f'0 0 {KEY[2] / 2}', mass='0.002', diaginertia='1e-7 1e-7 1e-7')
        cap = 'key_power' if key == 'power' else 'key_cap'
        m.visual(k, f'cap_{key}', cap, blender / f'{cap}.obj', 'power' if key == 'power' else 'key')
        m.visual(k, f'label_{key}', f'label_{key}', blender / f'label_{key}.obj', 'key' if key == 'power' else 'print')
        box(k, f'key_{key}_box', (0, 0, KEY[2] / 2), [v / 2 for v in KEY])
    return m.write(folder)


def behavior(*, cabinet_name='cabinet', tape_name='tape', remote_name='remote'):
    """The scene's ars.object-behavior.v1 sidecar for the three objects (joint names are scene names)."""
    mechanisms = []
    for drawer in DRAWERS:
        outer, inner = f'{cabinet_name}/{drawer}_outer', f'{cabinet_name}/{drawer}_inner'
        mechanisms += [dict(id=f'{drawer}_inner_waits', type='lock', joint=inner, hold_force=SEQUENCE_HOLD_N,
                            when=dict(joint=outer, below=STAGE_TRAVEL_M - SEQUENCE_MARGIN_M)),
                       dict(id=f'{drawer}_outer_waits', type='lock', joint=outer, hold_force=SEQUENCE_HOLD_N,
                            when=dict(joint=inner, above=SEQUENCE_MARGIN_M))]
    for k in range(BLADE_SEGMENTS):
        mechanisms.append(dict(id=f'blade_lock_{k}', type='lock', joint=f'{tape_name}/blade_{k}', hold_force=LOCK_HOLD_N,
                               when=dict(state='tape_locked', above=.5)))
    state = [dict(name='tape_locked', initial=0, lower=0, upper=1), dict(name='tape_button_down', initial=0, lower=0, upper=1),
             dict(name='tape_out_mm', initial=0, lower=0),
             dict(name='entry', initial=0, lower=0), dict(name='entry_digits', initial=0, lower=0),
             dict(name='submitted', initial=-1, lower=-1), dict(name='last_key', initial=-1, lower=-1, upper=12),
             dict(name='key_presses', initial=0, lower=0), dict(name='power_on', initial=0, lower=0, upper=1)]
    state += [dict(name=f'down_{key}', initial=0, lower=0, upper=1) for key in KEYS]
    params = dict(tape=dict(button=f'{tape_name}/lock_button', blade=[f'{tape_name}/blade_{k}' for k in range(BLADE_SEGMENTS)],
                            down_below_m=BUTTON_DOWN_M, up_above_m=BUTTON_UP_M),
                  keypad=dict(keys={key: dict(joint=f'{remote_name}/key_{key}', code=KEY_CODES[key]) for key in KEYS},
                              down_below_m=KEY_DOWN_M, up_above_m=KEY_UP_M, clear=10, enter=11, power=12, max_digits=6))
    return dict(schema='ars.object-behavior.v1', state=state, mechanisms=mechanisms,
                script=dict(path='behavior.py', params=params))


def write_all(source):
    """Object folders under `source` (one per model). Returns {name: entry xml relative to source}."""
    source = Path(source)
    return {name: write(source / name).relative_to(source).as_posix()
            for name, write in (('cabinet', cabinet), ('tape', tape), ('remote', remote))}


if __name__ == '__main__':
    import sys
    print(json.dumps(write_all(sys.argv[1])))
