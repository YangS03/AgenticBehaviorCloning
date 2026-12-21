"""HUM-20 (was ROB-07): when the run gives no robot, the scene's robots are the robot drawn from the agent's candidates.

The driver commits `evidence/robot_draw.json` (ars.robot-draw.v1: seed, run requirements) and records the same draw in
robot_spec.json; `ars_scene_set_robots` `draw` fills in the checked candidates and the draws
(ars.base.contracts.robots.draw).
The check verifies three things: the draw repeats from the seed (each seeded pick, at most one redraw with its reason),
the drawn robot meets the run requirements, and every scene robot is the drawn pack (its manifest bytes, read at check
time, are the drawn manifest's; any number of instances). The candidates' check verdicts are information and are not checked.
"""
import json
from pathlib import Path

from ....driver.base import checker_error


def _row(item, verdict, reason=None):
    return dict(id=item, target='scene', verdict=verdict, level='model', reason=reason, measure=None)


def _provisioned(root):
    """The driver's draw (robot_spec.json `draw`), or None when the run names its robots or has no robot_spec."""
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace, load_json
    spec = Workspace.find(root).config['env'].get('robot_spec')
    return (load_json(spec) or {}).get('draw') if spec and Path(spec).is_file() else None


def problems(root, provisioned):
    """What keeps the scene robots from being the drawn robot (empty when they are, or when the run names its robots)."""
    from ars.base.contracts.robots import draw as rules
    path = root / rules.RECORD
    if not path.is_file():
        return [f'the run draws its robot but {rules.RECORD} is missing'] if provisioned else []
    record = json.loads(path.read_text(encoding='utf-8'))
    if provisioned and {k: record.get(k) for k in ('seed', 'requirements')} != provisioned:
        return [f'{rules.RECORD} seed or requirements differ from the driver\'s robot_spec.json']
    draws, candidates = record['draws'], record['candidates']
    if not draws:
        return ['no robot was drawn: ars_scene_set_robots `draw` with the checked candidates']
    found = []
    if len(draws) > 2 or any(not d.get('reason') for d in draws[1:]):
        found.append('more than one redraw, or a redraw without its reason')
    drawn = []
    for entry in draws:
        if rules.pick(record['seed'], candidates, drawn)['manifest'] != entry['manifest']:
            found.append(f'draw {len(drawn) + 1} ({entry["manifest"]}) is not the seeded pick')
        drawn.append(entry['manifest'])
    pick = next(c for c in candidates if c['manifest'] == draws[-1]['manifest'])
    found += ['the drawn robot misses ' + m for m in rules.unmet(pick['identity'], record['requirements'])]
    robots = json.loads((root / 'scene.json').read_text(encoding='utf-8')).get('robots') or []
    from ars.base.contracts.scene.repo import resolve_reference
    from ars.agent_workflows_verified.scene_tools.lib import sha256_file
    def drawn_pack(robot):
        pack = resolve_reference(root, robot['pack']) if isinstance(robot.get('pack'), str) else None
        return pack is not None and pack.is_file() and sha256_file(pack) == draws[-1]['pack_sha256']
    wrong = [r.get('name') for r in robots if not drawn_pack(r)]
    if not robots or wrong:
        found.append(f'scene robots {wrong or "none"} are not the drawn robot {draws[-1]["manifest"]}')
    return found


def run(scene_root, items, thresholds, context=None):
    root, rows = Path(scene_root), []
    for item in items:
        try:
            found = problems(root, _provisioned(root))
            rows.append(_row(item, 'fail', '; '.join(found)) if found else _row(item, 'pass'))
        except Exception as exc:  # a checker error stays visible as unknown, never pass
            rows.append(_row(item, 'unknown', checker_error(exc)))
    return rows
