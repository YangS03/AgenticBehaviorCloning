"""Checks of a robot pack's controller record (base.contracts.robots.controller) against its model and part sidecar, and
the generated texts: the README section of a pack and the commented template."""
import json
from pathlib import Path

import numpy as np

from ars.base.contracts.robots import controller, controller_doc
from ars.world.robots.actuators.mode import driven

TEMPLATE = 'content/robots/controller.template.json'
TOLERANCE = 1e-4  # relative: MJCF attributes and records are written with six digits


def model_values(mj_model, limits):
    """{field: {joint: value}} of the numbers that are in the model or in part.json as well."""
    from ars.world.robots.actuators import pid
    table = {f: {} for f in ('kp', 'kd', 'ki', 'integral_limit', 'torque', 'speed', 'rotor_inertia', 'joint_friction',
                             'viscous_friction')}
    for joint, a in driven(mj_model).items():
        gear = abs(float(mj_model.actuator_gear[a, 0]))
        if mj_model.actuator_biasprm[a, 1]:
            table['kp'][joint] = -float(mj_model.actuator_biasprm[a, 1]) * gear ** 2
            table['kd'][joint] = -float(mj_model.actuator_biasprm[a, 2]) * gear ** 2
            row = pid.parameters(mj_model, a) if pid.is_pid(mj_model, a) else {'ki': 0., 'imax': None}
            table['ki'][joint] = row['ki'] * gear ** 2
            if row['imax'] is not None:
                table['integral_limit'][joint] = row['imax'] * row['ki'] * gear  # imax bounds the integral of the error
        dof = int(mj_model.joint(joint).dofadr[0])
        table['rotor_inertia'][joint] = float(mj_model.dof_armature[dof])
        table['joint_friction'][joint] = float(mj_model.dof_frictionloss[dof])
        table['viscous_friction'][joint] = float(np.ravel(mj_model.dof_damping[dof])[0])
        if mj_model.actuator_forcelimited[a]:
            table['torque'][joint] = float(np.abs(mj_model.actuator_forcerange[a]).max()) * gear
    for row in limits.values():
        if 'joint' in row and 'max_speed' in row:
            table['speed'][row['joint']] = float(row['max_speed']['value'])
    return table


def differences(data, mj_model, limits):
    """Numbers of a record that the model or part.json contradicts, as text."""
    found, table = [], model_values(mj_model, limits)
    for record in controller.records(data, driven(mj_model)):
        for field, values in controller.modelled(record.data, [j[len(record.prefix):] for j in record.joints]).items():
            for joint, value in values.items():
                there = table[field].get(record.prefix + joint)
                if there is not None and abs(there - value) > TOLERANCE * max(abs(there), abs(value)):
                    found.append(f'{field} {record.prefix + joint}: {value:g} here, {there:g} in the pack; a difference on '
                                 'purpose goes to `simulation`')
    return found


def check_controller(manifest, repo=None):
    """{problems, joints, motor_model, missing} of a pack's controller.json; None without one.
    `motor_model`: whether a scene can switch the motor model on; `missing`: the rows it would need."""
    from ars.world.robots.manager import actuator_limits
    from ars.world.robots.parts.checks import _model
    data = controller.load(Path(manifest).parent)
    if data is None:
        return None
    mj_model, _ = _model(manifest, repo)
    joints = list(driven(mj_model))
    problems = controller.problems_of(data, joints)
    if not problems:
        problems = differences(data, mj_model, actuator_limits(manifest))
        if 'parts' not in data and not problems:
            readme = Path(manifest).parent / 'README.md'
            text = readme.read_text(encoding='utf-8') if readme.is_file() else ''
            if not any(controller_doc.readme_section(data, joints, language) in text for language in controller_doc.WORDS):
                problems = ['README.md does not show this file: run `ars robots controller <manifest> --write`']
    missing = [] if problems else [m for r in controller.records(data, joints) for m in r.missing_for_motors()]
    return dict(problems=problems, joints=joints, motor_model=not problems and not missing, missing=missing,
                modes=controller.selectable_modes(data, joints) if not problems else {},
                recommended=controller.recommendation(data) if not problems else None)


def controller_rows(manifest, repo=None):
    """The `ars robots check` row of the record; [] for a pack without one."""
    result = check_controller(manifest, repo)
    if result is None:
        return []
    return [dict(check='controller', value=len(result['problems']), unit='problems', threshold=0, passed=not result['problems'],
                 level='derived', formula='; '.join(result['problems']) or 'controller.json: units, sources and ranges right, '
                 'equal to model.xml, part.json and README.md')]


def write_readme(manifest, repo=None, language='en'):
    """Put the generated section into the pack's README.md; returns its path."""
    from ars.world.robots.parts.checks import _model
    folder = Path(manifest).parent
    data = controller.load(folder)
    if 'parts' in data:
        raise ValueError(f'{folder / controller.FILE} is the record of a composed robot: the README of each part shows its numbers')
    joints = list(driven(_model(manifest, repo)[0]))
    if problems := controller.problems_of(data, joints):
        raise ValueError(f'{folder / controller.FILE}: ' + '; '.join(problems))
    path = folder / 'README.md'
    text = path.read_text(encoding='utf-8') if path.is_file() else f'# {folder.name}\n'
    path.write_text(controller_doc.with_section(text, controller_doc.readme_section(data, joints, language)), encoding='utf-8', newline='\n')
    return path


def recommended_modes(repo, write=False):
    """The table of recommended modes of all packs in content/robots; `write` puts it into content/robots/README.md."""
    root = Path(repo) / 'content/robots'
    rows = [(p.parent.name, p.parent.relative_to(root).as_posix(), controller.load(p.parent)) for p in sorted(root.glob('*/*/' + controller.FILE))]
    text, path = controller_doc.recommended_table(rows), root / 'README.md'
    readme = path.read_text(encoding='utf-8')
    begin, end = controller_doc.TABLE
    head, rest = readme.split(begin, 1)
    new = head + text + rest.split(end, 1)[1]
    if write:
        path.write_text(new, encoding='utf-8', newline='\n')
    return {'status': 'PASS' if write or new == readme else 'FAIL', 'table': text.splitlines()[1:-1],
            'missing': [name for name, _, data in rows if 'parts' not in data and not controller.recommendation(data)]}


def template_text():
    return json.dumps(controller_doc.template(), indent=2, ensure_ascii=False) + '\n'
