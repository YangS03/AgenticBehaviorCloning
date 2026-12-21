"""Explicit revision iterations through the shared worker and command contracts."""
import math
from pathlib import Path
from ars.base.contracts.validate import object_fields, number, read_json, reject_graph
from ars.base.records.state import validate_state


def check_rest(before, after, *, objects, settle_mm):
    validate_state(before); validate_state(after)
    if before['schema'] == 'ars.deformable-topology.v1':
        raise ValueError('rest observations require state snapshots')
    for key in ('schema', 'generation', 'world_id', 'config_sha256', 'body_names'):
        if before.get(key) != after.get(key):
            raise ValueError('rest observations have different scene/generation/world identity')
    skipped = {}
    if 'particle_spans' in before:
        skipped['particles'] = [span['name'] for span in before['particle_spans']]
    if 'cloth_uipc' in before:
        skipped['cloth_uipc'] = list(before['cloth_uipc'].get('cloths', {}))
    rods = before.get('rod_spans', [])
    if rods:
        skipped['rods'] = [span['name'] for span in rods]
    if 'gas' in before:
        skipped['gas'] = []
    if 'actor' in before:
        skipped[before['actor']['kind']] = [before['actor']['name']]
    rod_bodies = {name for span in rods for name in before['body_names'][span['start']:span['end']]}
    def positions(state):
        return {name: pose[:3] for name, pose in zip(state.get('body_names', []), state.get('body_q', []))
                if name not in rod_bodies}
    first, last = positions(before), positions(after)
    soft_names = rod_bodies.union(name for names in skipped.values() for name in names)
    wanted = [name for name in objects if name in first or name not in soft_names] if objects else list(first)
    missing = [name for name in wanted if name not in first]
    drift = {name: 1000. * math.sqrt(sum((b-a)**2 for a,b in zip(first[name],last[name]))) for name in wanted if name in first}
    warnings = ['Rest check skipped ' + ', '.join(skipped) + ' state.'] if skipped else []
    not_checked = ['camera', 'penetration']
    rest = {'name': 'rest', 'ok': max(drift.values(), default=0.) <= settle_mm}
    if not drift and (not first or not missing):
        rest.update(ok=None, status='SKIPPED')
        not_checked.append('rest')
        warnings.append('Rest check skipped: no selected rigid/joint body state.')
    checks = [{'name': 'builds', 'ok': True}, {'name': 'finite', 'ok': True},
              {'name': 'objects', 'ok': not missing, 'missing': missing}, rest,
              {'name': 'finite_after', 'ok': True}]
    result = {'scope': 'build_finite_objects_rest', 'full_gate': 'NOT_IMPLEMENTED',
              'not_checked': not_checked, 'passed': all(item['ok'] is not False for item in checks),
              'checks': checks, 'drift_mm': {name: round(value,2) for name,value in drift.items()}}
    if warnings:
        result['warnings'] = warnings
    return result


def check_camera(camera, photo):
    """Use unrounded input dimensions, matching the source gate's aspect calculation."""
    error = abs((photo['width']/photo['height'])/(camera['width']/camera['height'])-1.)
    return {'name':'camera','ok':error<=.02,'relative_aspect_error':error,
            'camera_size':[camera['width'],camera['height']], 'photo_size':[photo['width'],photo['height']]}


def visual_acceptance(comparison, threshold):
    """Accept only measured complete object sets at the explicitly chosen score."""
    return comparison['measurement']=='MEASURED' and not comparison['missing_objects'] and comparison['score']>=threshold


def load_iterations(path):
    value = read_json(path); reject_graph(value)
    object_fields(value, {'schema', 'revisions'}, 'iteration script')
    if value.get('schema') != 'ars.real2sim-iterations.v1' or not isinstance(value.get('revisions'), list) or not value['revisions']:
        raise ValueError('nonempty versioned iteration script required')
    result = []
    for item in value['revisions']:
        object_fields(item, {'config', 'steps', 'settle_mm', 'objects', 'reference', 'penetration_mm'}, 'revision')
        if not isinstance(item.get('config'),str) or not item['config']:
            raise ValueError('revision config path required')
        steps = item.get('steps',60)
        if type(steps) is not int or not 1 <= steps <= 10000:
            raise ValueError('iteration steps must be in [1,10000]')
        settle = number(item.get('settle_mm',2.), 'settle_mm', nonnegative=True)
        objects = item.get('objects',[])
        if not isinstance(objects,list) or any(not isinstance(name,str) or not name for name in objects) or len(set(objects)) != len(objects):
            raise ValueError('objects must be distinct names')
        penetration_mm = item.get('penetration_mm')
        if 'penetration_mm' in item:penetration_mm=number(penetration_mm,'penetration_mm',nonnegative=True)
        reference = item.get('reference')
        if reference is not None:
            raise ValueError('reference image gate removed with observe; use external segmented-image comparison')
        result.append({'config':Path(path).resolve().parent/item['config'],'steps':steps,'settle_mm':settle,'objects':objects,'reference':reference,'penetration_mm':penetration_mm})
    return result


def run(script, context, *, workers):
    """workers is the injected worker port: start(config, index) -> (revision, started worker)."""
    active = None; active_revision = None; rows = []; closures = []
    try:
        revisions = load_iterations(script)
        for index, item in enumerate(revisions):
            row = {'index': index, 'config': str(item['config']), 'status': 'STARTING'}
            candidate = None
            try:
                revision, candidate = workers.start(item['config'], index)
                initial = candidate.command('snapshot')
                previous = active
                active, active_revision = candidate, revision
                candidate = None
                row.update(status='ACTIVATED', revision=revision, session_id=active.ready['session_id'],
                           worker_run_id=active.ready['run_id'], initial=initial)
                if previous is not None:
                    retired = previous.close(); closures.append(retired); row['previous_close'] = retired
                penetration = active.command('penetration') if item['penetration_mm'] is not None else None
                stepped = active.command('step', payload={'count':item['steps']})
                final = active.command('snapshot')
                row.update(step=stepped, final=final,
                           check=check_rest(initial['data'],final['data'],objects=item['objects'],settle_mm=item['settle_mm']))
                if penetration is not None:
                    row['penetration']=penetration
                    measured=penetration['data']
                    passed=measured['measurement']=='MEASURED' and measured['worst_penetration_mm']<=item['penetration_mm']
                    row['check']['checks'].insert(3,{'name':'penetration','ok':passed,'threshold_mm':item['penetration_mm'],'worst_mm':measured['worst_penetration_mm']})
                    row['check']['passed'] = row['check']['passed'] and passed
                    row['check']['scope']='build_finite_objects_native_penetration_rest'
                    row['check']['not_checked'].remove('penetration')
                row['status'] = 'CHECKED' if row['check']['passed'] else 'CHECK_FAILED'
            except Exception as exc:
                row.update(status='FAILED_AFTER_ACTIVATION' if row['status']=='ACTIVATED' else 'REJECTED',
                           error=f'{type(exc).__name__}: {exc}')
                if candidate is not None:
                    closures.append(candidate.close())
                if active is not None:
                    row['retained_revision'] = active_revision
                    row['retained_session_id'] = active.ready['session_id']
                    try:row['retained_state'] = active.command('snapshot')
                    except Exception as observation_error:row['retained_error'] = str(observation_error)
            rows.append(row)
            context.write(f'iteration-{index:04d}.json',row)
    except BaseException as exc:
        context.write('failure.json',{**context.identity(),'status':'INCOMPLETE','error':f'{type(exc).__name__}: {exc}','completed_iterations':len(rows)})
        raise
    finally:
        if active is not None:closures.append(active.close())
    complete = all(row['status']=='CHECKED' for row in rows) and all(item['status']=='CLOSED' for item in closures)
    result = {**context.identity(), 'schema':'ars.real2sim-iterations-result.v1',
              'status':'COMPLETE' if complete else 'INCOMPLETE','iterations':rows,'closures':closures,
              'scope':'explicit single-world rigid/joint revisions; gate coverage is recorded per iteration; no file watcher'}
    context.write('manifest.json',result)
    return result


def receipt(result, context, *, full_stdout):
    """Publish the CLI receipt while preserving the full manifest and iteration records."""
    full = {**result, 'artifact_path': str(context.path)}
    path = context.write('receipt.json', full)
    if full_stdout:
        return full
    rows = []
    for row in result['iterations']:
        summary = {'index': row['index'], 'status': row['status']}
        for key in ('revision', 'retained_revision'):
            if key in row:
                summary[key] = {field: row[key][field] for field in ('index', 'config_sha256')}
        observation = row.get('retained_state') or row.get('final') or row.get('initial')
        if observation:
            summary['step'] = observation['data']['step']
        if 'error' in row:
            kind, _, message = row['error'].partition(': ')
            summary['error'] = {'type': kind, 'message': message}
        if 'retained_error' in row:
            summary['retained_error'] = row['retained_error']
        if 'check' in row:
            check = row['check']
            summary['passed'] = check['passed']
            summary['max_drift_mm'] = max(check['drift_mm'].values(), default=None)
            summary['checks'] = {item['name']: item['ok'] for item in check['checks']}
            if 'warnings' in check:
                summary['warnings'] = check['warnings']
            if 'penetration' in row:
                summary['worst_penetration_mm'] = row['penetration']['data']['worst_penetration_mm']
        rows.append(summary)
    return {**context.identity(), 'schema': 'ars.real2sim-iterations-receipt.v1',
            'status': result['status'], 'iterations': rows, 'closures': result['closures'],
            'artifact_path': str(context.path), 'receipt_path': str(path)}
