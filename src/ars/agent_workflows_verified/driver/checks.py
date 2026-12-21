"""`<C>` in the flow text (agent_workflows_verified/flows/*/FLOW.md): the shared checks on the committed scene, then human2sim's own checkers (HUM-06..13).

  "$ARS_PYTHON" -m ars.agent_workflows_verified.driver.checks [--scene <root>] [--phase all|pre-trial] [--only m,..]
      [--no-scorecard] [--verbose] [--profile video-human-single] [--plan-store <store> --plan-id <id>] [--shared-only]
      [--id PHY-01,HUM-06] [--robot-evidence] [--world-request DEVICE | --world-results DIR | --world-job JSON]

The shared part writes verdicts and prints its summary and scorecard as `checks.run` does, judged with this agent's
rubric (thresholds, items, applicability). The human2sim rows are printed only: the driver runs the same checkers
itself, at the seal. --shared-only (the driver's own check runs) skips them. Each item with a fail or unknown row
gets its rubric record's `fix` and `doc` printed once, after its first such row. --id runs only the modules that
write these items and prints only their rows. --robot-evidence first writes the ROB-01..03 evidence of the scene
robots (pre-assembled, library or composed) for the committed scene (`checks/seal.publish_robots`, as the seal gate
does; ~1 s per robot). --world-request / --world-results / --world-job: the ars_checks tool's check world (checks/run.py).
"""
import argparse
import json

from .base import read_verdicts, run_checks
from ..rubric.loader import hint
from .session import Session, _modules

SHOWN = 20  # non-passing rows printed per module


def _compact(value, limit=120):
    text = ' '.join(json.dumps(value, separators=(',', ':'), default=str).split())
    return text if len(text) <= limit else text[:limit - 3] + '...'


def _robot_evidence(scene):
    """The seal gate's ROB-01..03 evidence (publish_robots) of every scene robot for the committed HEAD; the run's
    robot_spec.json, when there is one, names the driver's library entry."""
    from pathlib import Path
    from ars.agent_workflows_verified.checks.seal import publish_robots
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace, head, load_json
    ws = Workspace.find(scene)
    spec = ws.config['env'].get('robot_spec')
    provisioned = load_json(spec) if spec and Path(spec).is_file() else None
    publish_robots(ws.run_dir(head(ws.root)), ws.root, provisioned, Path(ws.config['ars']['src']).parent)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='checks', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scene')
    parser.add_argument('--phase', choices=('all', 'pre-trial'), default='all')
    parser.add_argument('--profile', default='video-human-single')
    parser.add_argument('--plan-store')
    parser.add_argument('--plan-id')
    parser.add_argument('--shared-only', action='store_true')
    parser.add_argument('--id', help='comma-separated rubric item ids')
    parser.add_argument('--robot-evidence', action='store_true', help='write the scene robots ROB-01..03 evidence first')
    parser.add_argument('--world-request', metavar='DEVICE', help='print the check world job of this run (ars_checks)')
    args, rest = parser.parse_known_args(argv)
    agent = Session(args.profile)
    ids = [i for i in (args.id or '').split(',') if i]
    unknown = sorted(set(ids) - set(agent.rubric.by_id))
    if unknown:
        parser.error(f'unknown rubric items {unknown}')
    shared = not ids or any(not m.startswith('h2s.') for i in ids for m in _modules(agent.rubric.by_id[i]))
    shared_argv = rest + ['--phase', args.phase] + (['--scene', args.scene] if args.scene else []) + (['--id', ','.join(ids)] if ids else [])
    if args.world_request:  # the ars_checks tool asks what the worker's check world should run, and nothing else runs
        if shared:
            run_checks(shared_argv + ['--world-request', args.world_request], args.scene, agent.for_checks())
        else:
            print('null')
        return 0
    if args.robot_evidence:
        _robot_evidence(args.scene)
    if shared:
        root, commit = run_checks(shared_argv, args.scene, agent.for_checks())
    else:  # only human2sim's own items
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, head
        root = Workspace.find(args.scene).root
        commit = head(root)
    if args.shared_only:
        return 0
    plan = dict(store=args.plan_store, plan_id=args.plan_id) if args.plan_store and args.plan_id else None
    verdicts = read_verdicts(root, commit, agent.seal_modules(), phase=args.phase)
    for module, rows in agent.own_verdicts(root, verdicts, plan, ids=ids or None).items():
        counts = {v: sum(r['verdict'] == v for r in rows) for v in ('pass', 'fail', 'unknown')}
        print(f"[{module}] " + ', '.join(f'{n} {v}' for v, n in counts.items()))
        hinted = set()
        for row in [r for r in rows if r['verdict'] != 'pass'][:SHOWN]:
            print(f"  {row['id']} {row['target']}: {row['verdict']}" + (f": {row['reason']}" if row['reason'] else '')
                  + ''.join(f' {k}={_compact(row[k])}' for k in ('measure', 'threshold') if row.get(k) is not None))
            if row['id'] not in hinted:  # the item's fix and doc once, after its first row
                hinted.add(row['id'])
                for key, value in hint(agent.rubric.by_id.get(row['id'], {}), agent.feature('knowledge_tree')).items():
                    print(f'    {key}: {value}')
    return 0


if __name__ == '__main__':
    from ars.base.process.job import bind_children
    bind_children()
    main()
