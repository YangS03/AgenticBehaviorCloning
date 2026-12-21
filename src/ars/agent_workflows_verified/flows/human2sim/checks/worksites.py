"""HUM-06 and HUM-07: work sites and relocations (human2sim's own checker; real2sim has no such items).

Evidence (glossary "Work site", "Relocation"): evidence/video.json `embodiment.sites` and `embodiment.relocations`,
scene.json object positions and robots, and the scene's committed log.md (records.log). Missing evidence gives unknown, never pass.
A compressed layout declares `sites[].moved` (glossary "Work site"); HUM-06 then checks the video layout composed with those moves.

  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.worksites --scene <scene root> [--profile video-human-single]
"""
import argparse
import json
import math
from pathlib import Path

from . import records
from ....driver.base import checker_error

KINDS = ('walk', 'turn', 'walk+turn')
CAUSES = ('reach', 'space', 'unavailable')
# Until recordings carry the base pose (docs/dev/README.md, "Needs from shared code"), base motion is a recorded unknown (HUM-07 does not
# block on unknown).
NO_BASE_POSE = 'trial records carry no base pose yet, so base motion cannot be verified (README: Needs from shared code)'


class Missing(Exception):
    pass


def _row(item, verdict, target='scene', reason=None, measure=None):
    return dict(id=item, target=target, verdict=verdict, level='model', reason=reason, measure=measure)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def _section(embodiment, key):
    value = embodiment.get(key)
    if value is None:
        raise Missing(f'missing embodiment.{key} in evidence/video.json')
    return value


def _cited(row):
    return bool(row.get('level')) and bool(row.get('cue'))


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _angle(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _moved(i, site):
    """(dx, dy) of a declared site move, or None, and the problems of the declaration."""
    moved = site['moved']
    shift = moved.get('translation_m') if isinstance(moved, dict) else None
    if not (isinstance(shift, list) and len(shift) == 2 and all(map(_number, shift))
            and _number(moved.get('rotation_deg')) and moved.get('reason')):
        return None, [f'sites[{i}].moved needs translation_m [dx, dy], rotation_deg and a reason']
    return tuple(shift), []


def _sites(embodiment, objects, frames):
    """{id: anchor (x, y)}, {id: declared move (dx, dy)} and the structural problems of embodiment.sites."""
    sites, moved, problems = {}, {}, []
    for i, site in enumerate(_section(embodiment, 'sites')):
        names = site.get('objects') or []
        if not site.get('id') or site['id'] in sites:
            problems.append(f'sites[{i}] needs a unique id')
            continue
        if not names or any(n not in objects for n in names):
            problems.append(f'sites[{i}].objects must name scene objects')
            continue
        if not _cited(site):
            problems.append(f'sites[{i}] lacks level/cue')
        if not site.get('frames') or not set(site['frames']) <= frames:
            problems.append(f'sites[{i}].frames not in video.json frames')
        if site.get('moved') is not None:
            shift, bad = _moved(i, site)
            problems += bad
            if shift:
                moved[site['id']] = shift
        points = [objects[n]['position'] for n in names]
        sites[site['id']] = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
    return sites, moved, problems


def _relocation_problems(i, move, sites, frames):
    problems = []
    if move.get('from') not in sites or move.get('to') not in sites:
        problems.append(f'relocations[{i}] from/to must be site ids')
    if move.get('kind') not in KINDS:
        problems.append(f'relocations[{i}].kind must be one of {KINDS}')
    if not _cited(move):
        problems.append(f'relocations[{i}] lacks level/cue')
    if not move.get('frames') or not set(move['frames']) <= frames:
        problems.append(f'relocations[{i}].frames not in video.json frames')
    if not _number(move.get('distance_m')) or move['distance_m'] < 0 or not _number(move.get('heading_change_deg')):
        problems.append(f'relocations[{i}] needs distance_m >= 0 and heading_change_deg')
    return problems


def _expected(move, moved):
    """(distance, bearing or None, problems): the video separation composed with the declared moves of both sites."""
    if move['from'] not in moved and move['to'] not in moved:
        return move['distance_m'], move.get('bearing_deg'), []
    if move['distance_m'] > 0 and not _number(move.get('bearing_deg')):
        return None, None, ['bearing_deg missing (needed to compose a moved site)']
    bearing = math.radians(move.get('bearing_deg') or 0.0)
    (fx, fy), (tx, ty) = moved.get(move['from'], (0.0, 0.0)), moved.get(move['to'], (0.0, 0.0))
    dx = move['distance_m'] * math.cos(bearing) + tx - fx
    dy = move['distance_m'] * math.sin(bearing) + ty - fy
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx)), []


def layout(evidence, scene, thresholds):
    """HUM-06 rows: one per relocation (scene vs video separation and bearing, after declared site moves), or one scene row."""
    embodiment = (evidence or {}).get('embodiment') or {}
    objects = {o['name']: o for o in scene.get('objects') or []}
    frames = {f['frame'] for f in (evidence or {}).get('frames') or []}
    sites, moved, problems = _sites(embodiment, objects, frames)
    moves = embodiment.get('relocations')
    if moves is None and len(sites) > 1:
        raise Missing('missing embodiment.relocations in evidence/video.json')
    moves = moves or []
    for i, move in enumerate(moves):
        problems += _relocation_problems(i, move, sites, frames)
    order = list(sites)
    reached = {m.get('to') for m in moves}
    problems += [f'site {s} is not reached by a relocation' for s in order[1:] if s not in reached]
    if problems:
        return [_row('HUM-06', 'fail', reason=problems[0], measure=dict(problems=problems[:10]))]
    if not moves:
        return [_row('HUM-06', 'pass', measure=dict(sites=len(sites), relocations=0))]
    if any(thresholds.get(k) is None for k in ('separation_abs_m', 'separation_rel', 'bearing_max_deg', 'bearing_min_distance_m')):
        return [_row('HUM-06', 'unknown', reason='HUM-06 threshold not set')]
    rows = []
    for move in moves:
        target = f"{move['from']}->{move['to']}"
        shifted = [s for s in (move['from'], move['to']) if s in moved]
        if shifted and (move.get('by') or {}).get('base'):
            rows.append(_row('HUM-06', 'fail', target, f'a robot base follows this relocation (by.base), so its sites keep the '
                             f'video layout; moved: {shifted}', dict(moved=shifted)))
            continue
        video_m, video_deg, bad = _expected(move, moved)
        if bad:
            rows.append(_row('HUM-06', 'fail', target, bad[0], dict(moved=shifted)))
            continue
        reference = 'the video layout with the declared moves' if shifted else 'the video'
        (ax, ay), (bx, by) = sites[move['from']], sites[move['to']]
        scene_m = math.hypot(bx - ax, by - ay)
        tol = max(thresholds['separation_abs_m'], thresholds['separation_rel'] * video_m)
        measure = dict(scene_m=round(scene_m, 3), video_m=round(video_m, 3) if shifted else video_m, tolerance_m=round(tol, 3))
        if shifted:
            measure['moved'] = shifted
        if abs(scene_m - video_m) > tol:
            bad.append(f'separation {scene_m:.2f} m in the scene vs {video_m:.2f} m in {reference}')
        if video_m >= thresholds['bearing_min_distance_m']:
            if not _number(video_deg):
                bad.append('bearing_deg missing')
            else:
                scene_deg = math.degrees(math.atan2(by - ay, bx - ax))
                measure.update(scene_bearing_deg=round(scene_deg, 1), video_bearing_deg=round(video_deg, 1) if shifted else video_deg)
                if _angle(scene_deg, video_deg) > thresholds['bearing_max_deg']:
                    bad.append(f'bearing {scene_deg:.0f} deg in the scene vs {video_deg:.0f} deg in {reference}')
        rows.append(_row('HUM-06', 'fail' if bad else 'pass', target, '; '.join(bad) or None, measure))
    return rows


def relocation(evidence, scene, log_text):
    """HUM-07 rows: one per relocation (base motion or a declared fixed base), or one scene row."""
    embodiment = (evidence or {}).get('embodiment') or {}
    moves = embodiment.get('relocations')
    if moves is None:
        if len(_section(embodiment, 'sites')) > 1:
            raise Missing('missing embodiment.relocations in evidence/video.json')
        moves = []
    if not moves:
        return [_row('HUM-07', 'pass', measure=dict(relocations=0))]
    robots = {r['name'] for r in scene.get('robots') or []}
    moved = {s.get('id') for s in embodiment.get('sites') or [] if s.get('moved') is not None}
    rows = []
    for move in moves:
        target, by = f"{move.get('from')}->{move.get('to')}", move.get('by') or {}
        fixed = by.get('fixed') if isinstance(by.get('fixed'), dict) else None
        if by.get('base'):
            rows.append(_row('HUM-07', 'unknown', target, NO_BASE_POSE, dict(robot=by['base'])) if by['base'] in robots
                        else _row('HUM-07', 'fail', target, f"by.base {by['base']!r} is not a scene robot"))
        elif fixed and fixed.get('cause') in CAUSES and fixed.get('reason'):
            if fixed['cause'] == 'reach' and {move.get('from'), move.get('to')} & moved:
                rows.append(_row('HUM-07', 'fail', target, 'cause reach keeps both sites at video scale; a compressed '
                                 'layout (moved sites) declares cause space or unavailable'))
            elif fixed['reason'] not in log_text:
                rows.append(_row('HUM-07', 'fail', target, 'the fixed-base reason is not in log.md'))
            else:
                rows.append(_row('HUM-07', 'pass', target, None, fixed))
        else:
            rows.append(_row('HUM-07', 'fail', target,
                             f'needs by.base (a scene robot) or by.fixed with cause in {CAUSES} and a reason'))
    return rows


def run(scene_root, items, thresholds, context=None):
    """Verdict rows for the applicable `items` (HUM-06, HUM-07). An unreadable input or an error gives unknown."""
    root = Path(scene_root)
    functions = {'HUM-06': lambda e, s: layout(e, s, thresholds.get('HUM-06') or {}),
                 'HUM-07': lambda e, s: relocation(e, s, _read_text(records.log(root)))}
    rows = []
    for item in items:
        try:
            scene = _read(root / 'scene.json')
            if scene is None:
                raise Missing('missing scene.json')
            rows += functions[item](_read(root / 'evidence' / 'video.json'), scene)
        except Missing as exc:
            rows.append(_row(item, 'unknown', reason=str(exc)))
        except Exception as exc:  # a checker error stays visible as unknown, never pass
            rows.append(_row(item, 'unknown', reason=checker_error(exc)))
    return rows


def _read_text(path):
    return path.read_text(encoding='utf-8') if path.is_file() else ''


def main(argv=None):
    from ....driver.session import Session
    parser = argparse.ArgumentParser(prog='worksites', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--profile', default='video-human-single')
    args = parser.parse_args(argv)
    for row in Session(args.profile).own_verdicts(args.scene)['h2s.worksites']:
        print(f"{row['id']} {row['target']}: {row['verdict']}" + (f": {row['reason']}" if row['reason'] else ''))


if __name__ == '__main__':
    main()
