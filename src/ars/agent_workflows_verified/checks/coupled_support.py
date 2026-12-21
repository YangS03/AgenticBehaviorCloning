"""Support estimates from the coupled rollout's saved body and particle positions."""
import numpy as np


def supports(scene, state, i, liquids):
    label = state['body_names'][i].split('/')[0]
    boxes = {b['name']: b for b in scene.get('bodies', ())}
    pos = np.array(state['body_q'][i][:3])
    half = np.array(boxes.get(label, {}).get('half_extents', [0., 0., 0.]))
    bottom = pos[2]-half[2]
    found = set(state.get('rest_supports', {}).get(state['body_names'][i], ()))
    candidates = []
    if scene.get('implicit_ground', True):
        candidates.append((abs(bottom-scene.get('ground_height', 0)), 'floor'))
    for j, other in enumerate(state['body_names']):
        if j == i or other not in boxes:
            continue
        centre = np.array(state['body_q'][j][:3])
        size = np.array(boxes[other]['half_extents'])
        if np.all(abs(pos[:2]-centre[:2]) <= half[:2]+size[:2]) and centre[2] < pos[2]:
            candidates.append((abs(bottom-centre[2]-size[2]), other))
    particles = np.asarray(state.get('particle_q', []))
    for span in state.get('particle_spans', ()):
        if span['name'] in liquids:
            continue
        points = particles[span['start']:span['end']]
        under = points[np.all(abs(points[:, :2]-pos[:2]) <= half[:2]+.005, axis=1) & (points[:, 2] < pos[2])]
        if len(under):
            candidates.append((abs(under[:, 2]-bottom).min(), span['name']))
    found.update(name for gap, name in candidates if gap <= .01)
    return found


def liquid_spacings(ctx):
    """{liquid particle entity: seeded spacing (m)}, read in the ARS candidate (checks/task_probe.py)."""
    particles = ctx.scene.get('particles', [])
    if not particles:
        return {}
    from ars.agent_workflows_verified.checks.task_probe import probe
    return probe(ctx, 'liquid_spacings', particles=particles)


def _mean_square_speed(sample, region):
    velocity = np.asarray(sample['particle_qd'][region])
    if 'particle_flags' in sample:
        velocity = velocity[(np.asarray(sample['particle_flags'][region]) & 1) != 0]
    return float(np.mean(np.sum(velocity**2, axis=1))) if len(velocity) else 0.


def soft_lines(initial, tail, final, liquids, findings=None):
    """({entity: what is wrong}, liquid kinetics); `findings` also receives each as a row (process/stability.finding)."""
    from ars.base.process.stability import finding, measured_text
    lines, kinetic = {}, {}
    findings = [] if findings is None else findings
    for span in final.get('particle_spans', ()):
        name = span['name']
        region = slice(span['start'], span['end'])
        end = np.asarray(final['particle_q'][region])
        velocity = np.asarray(final['particle_qd'][region])
        if not (np.isfinite(end).all() and np.isfinite(velocity).all()):
            lines[name] = f'{name} has a non-finite pose or velocity: possible initial overlap or unconstrained motion.'
            findings.append(finding(name, 'diverges'))
            break
        if name in liquids:
            samples = (tail, final) if tail is not None else (final,)
            mean_square = float(np.mean([_mean_square_speed(sample, region) for sample in samples]))
            if not np.isfinite(mean_square):
                lines[name] = f'{name} has a non-finite particle velocity.'
                findings.append(finding(name, 'diverges'))
                continue
            rms = float(np.sqrt(mean_square))
            window = final['time_s'] - tail['time_s'] if tail is not None else 0.
            state = 'unknown'
            if window:
                state = 'quiet' if rms * window <= liquids[name] else 'flowing'
            kinetic[name] = dict(specific_kinetic_energy_j_kg=.5 * mean_square, rms_speed_mps=rms,
                                 window_s=window, spacing_m=liquids[name], state=state)
            continue
        if tail is None:
            continue
        motion = end-np.asarray(tail['particle_q'][region])
        moving = (np.linalg.norm(motion, axis=1) > .003) & (np.linalg.norm(velocity, axis=1) > .001)
        if moving.any():
            x, y, z = np.mean(initial['particle_q'][region], axis=0)
            action = 'falls' if motion[moving, 2].mean() < -.003 else 'slides off'
            row = finding(name, action, ('moved', 1000*np.linalg.norm(motion[moving], axis=1).max(), 3., 'mm'),
                          ('moves', 1000*np.linalg.norm(velocity[moving], axis=1).max(), 1., 'mm/s'))
            findings.append(row)
            lines[name] = (f'{name} {action} near ({x:.2f}, {y:.2f}, {z:.2f}): material keeps moving. '
                           f'At the end it {measured_text(row)}.')
    return lines, kinetic
